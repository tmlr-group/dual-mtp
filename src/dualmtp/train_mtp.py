#!/usr/bin/env python3
"""
Backbone and draft-head training with optional LoRA.
Supports NTP (head_num=0), MTP, and Dual-MTP modes via YAML config.

Dual-MTP enables causal prefix reuse (CPR) by default. With dropout disabled,
CPR preserves the two-forward loss and gradients up to numerical precision.
With stochastic dropout, equivalence is in expectation; individual steps can
differ. Unsupported runtime settings use the two-forward path.
"""

import os
import json
import math
import yaml
import argparse
from collections.abc import Mapping
from pathlib import Path


import torch
import torch.nn as nn
import torch.nn.functional as F

# NPU support
try:
    import torch_npu  # noqa: F401 - registers the NPU backend
    TORCH_NPU_AVAILABLE = True
except ImportError:
    TORCH_NPU_AVAILABLE = False


def get_device_map(npu_id=None):
    """Return device_map for model loading."""
    if TORCH_NPU_AVAILABLE and torch.npu.is_available():
        return f"npu:{npu_id}" if npu_id is not None else "npu:0"
    return "auto"

import transformers
from torch.nn import CrossEntropyLoss
from transformers import (
    Trainer,
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoConfig,
    DataCollatorForLanguageModeling,
)
from transformers.trainer_utils import get_last_checkpoint
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from peft import LoraConfig, get_peft_model, PeftModel, TaskType
from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict
from transformers.modeling_utils import load_sharded_checkpoint

from dualmtp.models.model import DualMTPModel
from dualmtp.utils import to_namespace
from dualmtp.settings import ablation_mode_for, normalize_cpr_settings

IGNORE_TOKEN_ID = -100


def _save_backbone(model, tokenizer, output_dir):
    use_lora = isinstance(model, PeftModel)
    destination = Path(output_dir) / ('lora_adapter' if use_lora else 'backbone')
    model.save_pretrained(str(destination))
    if tokenizer is not None:
        tokenizer.save_pretrained(output_dir)
        if not use_lora:
            tokenizer.save_pretrained(str(destination))
    print(f"  Saved {'LoRA adapter' if use_lora else 'backbone'} to {destination}")


def _check_backbone_checkpoint_keys(model, incompatible):
    """Allow omitted tied aliases only when the checkpoint loaded their weight."""
    missing = set(incompatible.missing_keys)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    loaded_parameters = {id(parameter) for name, parameter in parameters.items()
                         if name not in missing}
    missing = sorted(name for name in missing
                     if name not in parameters or id(parameters[name]) not in loaded_parameters)
    unexpected = incompatible.unexpected_keys
    if missing or unexpected:
        raise RuntimeError(
            f"Invalid backbone checkpoint for {type(model).__name__}: "
            f"missing keys={missing}, unexpected keys={unexpected}")


def _check_sharded_checkpoint_index(checkpoint):
    """Validate actual shard keys before Transformers loads from the index."""
    safe_index = checkpoint / "model.safetensors.index.json"
    use_safe = safe_index.is_file()
    index_path = safe_index if use_safe else checkpoint / "pytorch_model.bin.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    expected_by_shard = {}
    for name, shard in weight_map.items():
        expected_by_shard.setdefault(shard, set()).add(name)
    for shard, expected in expected_by_shard.items():
        if use_safe:
            with safe_open(checkpoint / shard, framework="pt", device="cpu") as state:
                actual = set(state.keys())
        else:
            state = torch.load(checkpoint / shard, map_location="cpu", weights_only=True)
            actual = set(state)
            del state
        if actual != expected:
            raise RuntimeError(
                f"Checkpoint shard {shard} does not match its index: "
                f"missing keys={sorted(expected - actual)}, unexpected keys={sorted(actual - expected)}")


def _find_nonzero_dropout_settings(config_dict, prefix=""):
    """Find explicit non-zero stochastic-dropout settings in a nested config.

    Backbone dropout is often functional (no instantiated nn.Dropout module),
    so pathwise CPR validation must scan the model config as well.
    """
    offenders = []
    if not isinstance(config_dict, Mapping):
        return offenders
    for key, value in config_dict.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            offenders.extend(_find_nonzero_dropout_settings(value, path))
            continue
        key_lower = str(key).lower()
        is_dropout = "dropout" in key_lower and not key_lower.startswith("disable_")
        is_related_noise = key_lower in {
            "layerdrop",
            "drop_path_rate",
            "stochastic_depth_prob",
            "router_jitter_noise",
        }
        if not (is_dropout or is_related_noise):
            continue
        if isinstance(value, (int, float, bool)) and float(value) != 0.0:
            offenders.append((path, value))
    return offenders


def _head_linear_flops_per_token(head):
    """Return a multiply-add=2 FLOP proxy for token-wise Linear modules."""
    return float(
        sum(
            2 * module.in_features * module.out_features
            for module in head.modules()
            if isinstance(module, nn.Linear)
        )
    )


def _compute_cpr_reused_head_losses(
    dualmtp_model,
    full_hidden,
    masked_hidden,
    labels,
    recompute_start,
):
    """Compute both MTP branches while evaluating their shared-prefix head once.

    This helper targets a CPR batch with one common recomputation boundary.
    For each head, only source
    positions that participate in its shifted objective are evaluated:

    ``[full sources 0:S-shift | masked suffix sources p:S-shift]``.

    Cross entropy over the shared prefix is computed once. The original two
    branch means are then reconstructed with the same per-branch non-ignored
    target count, preserving ``CrossEntropyLoss(ignore_index=-100, mean)``.
    """
    sequence_length = full_hidden.shape[1]

    heads = dualmtp_model.dualmtp_heads
    unmask_loss = full_hidden.new_zeros(())
    mask_loss = full_hidden.new_zeros(())
    per_head_unmask_losses = []
    per_head_mask_losses = []
    actual_tokens = 0
    naive_tokens = 0
    objective_tokens = 0
    actual_flops = 0.0
    naive_flops = 0.0
    objective_flops = 0.0

    for head_offset, head in enumerate(heads):
        shift = 2 + head_offset
        source_length = sequence_length - shift
        if source_length <= 0:
            raise ValueError(
                f"sequence length {sequence_length} is too short for MTP head shift {shift}"
            )
        shared_source_length = min(recompute_start, source_length)
        masked_suffix_length = source_length - shared_source_length

        full_source_hidden = full_hidden[:, :source_length]
        packed_source_hidden = torch.cat(
            (
                full_source_hidden,
                masked_hidden[:, shared_source_length:source_length],
            ),
            dim=1,
        )
        shift_labels = labels[:, shift:].to(packed_source_hidden.device)
        valid_target_count = (shift_labels != IGNORE_TOKEN_ID).sum()

        # One CE launch covers all unique head evaluations. The shared prefix
        # loss is then reused algebraically by both branch means.
        packed_labels = torch.cat(
            (shift_labels, shift_labels[:, shared_source_length:]),
            dim=1,
        )
        head_module = heads[head_offset]
        low_rank = head_module.head[0](packed_source_hidden)
        classifier = head_module.head[1]
        try:
            from liger_kernel.transformers.functional import (
                liger_fused_linear_cross_entropy,
            )
        except ImportError:
            packed_logits = classifier(low_rank)
            packed_token_losses = F.cross_entropy(
                packed_logits.reshape(-1, packed_logits.shape[-1]),
                packed_labels.reshape(-1),
                ignore_index=IGNORE_TOKEN_ID,
                reduction="none",
            ).view_as(packed_labels)
        else:
            # Fusing the vocabulary linear with CE keeps the loss and gradients
            # equivalent without materializing [B, ~2S, vocab] logits.
            packed_token_losses = liger_fused_linear_cross_entropy(
                low_rank.reshape(-1, low_rank.shape[-1]),
                classifier.weight,
                packed_labels.reshape(-1),
                bias=classifier.bias,
                ignore_index=IGNORE_TOKEN_ID,
                reduction="none",
            ).view_as(packed_labels)
        shared_loss_sum = packed_token_losses[:, :shared_source_length].sum()
        full_suffix_loss_sum = packed_token_losses[
            :, shared_source_length:source_length
        ].sum()
        masked_suffix_loss_sum = packed_token_losses[:, source_length:].sum()

        # Match CrossEntropyLoss(mean): all-ignored targets produce NaN.
        head_unmask_loss = (shared_loss_sum + full_suffix_loss_sum) / valid_target_count
        head_mask_loss = (shared_loss_sum + masked_suffix_loss_sum) / valid_target_count
        unmask_loss = unmask_loss + head_unmask_loss
        mask_loss = mask_loss + head_mask_loss
        per_head_unmask_losses.append(head_unmask_loss)
        per_head_mask_losses.append(head_mask_loss)

        batch_size = full_hidden.shape[0]
        head_actual_tokens = batch_size * (source_length + masked_suffix_length)
        head_naive_tokens = batch_size * 2 * sequence_length
        head_objective_tokens = batch_size * 2 * source_length
        flops_per_token = _head_linear_flops_per_token(head)
        actual_tokens += head_actual_tokens
        naive_tokens += head_naive_tokens
        objective_tokens += head_objective_tokens
        actual_flops += head_actual_tokens * flops_per_token
        naive_flops += head_naive_tokens * flops_per_token
        objective_flops += head_objective_tokens * flops_per_token

    stats = {
        "actual_tokens": actual_tokens,
        "naive_dual_tokens": naive_tokens,
        "objective_tokens": objective_tokens,
        "avoided_tokens": naive_tokens - actual_tokens,
        "token_ratio": actual_tokens / naive_tokens if naive_tokens else 1.0,
        "estimated_forward_flops": actual_flops,
        "estimated_naive_dual_forward_flops": naive_flops,
        "estimated_objective_forward_flops": objective_flops,
        "flop_ratio": actual_flops / naive_flops if naive_flops else 1.0,
    }
    return (
        unmask_loss,
        mask_loss,
        per_head_unmask_losses,
        per_head_mask_losses,
        stats,
    )


class MTPTrainer(Trainer):
    """
    Joint backbone and MTP-head training with optional LoRA.
    Computes both unmask loss and mask loss (DualMTP objective).
    """
    def __init__(self, *args, **kwargs):
        self.ablation_mode = kwargs.pop("ablation_mode", "dual-mtp")
        self.sa_initial_rate = kwargs.pop("sa_initial_rate", 0.2)
        self.sa_final_rate = kwargs.pop("sa_final_rate", 0.05)
        self.mask_loss_weight = kwargs.pop("mask_loss_weight", 0.5)
        self.unmask_loss_weight = kwargs.pop("unmask_loss_weight", 1.0)
        self.mask_warmup_lambda = kwargs.pop("mask_warmup_lambda", None)
        self.ntp_loss_weight = kwargs.pop("ntp_loss_weight", 0.0)
        self.head_lr_multiplier = kwargs.pop("head_lr_multiplier", 1.0)
        self.residual_lmhead = kwargs.pop("residual_lmhead", False)
        reduction = kwargs.pop("gradient_accumulation_reduction", "mean")
        if reduction not in {"mean", "sum"}:
            raise ValueError("gradient_accumulation_reduction must be 'mean' or 'sum'")
        self.gradient_accumulation_reduction = reduction
        self.cpr_enabled = bool(kwargs.pop("causal_prefix_reuse_enabled", False))
        self.cpr_prefix_bucket_size = int(kwargs.pop("cpr_prefix_bucket_size", 1))
        self.cpr_backend = kwargs.pop("cpr_backend", "cache")
        self.cpr_gradient_equivalence = kwargs.pop("cpr_gradient_equivalence", "expectation")
        self.cpr_flex_block_size = int(kwargs.pop("cpr_flex_block_size", 128))
        self.cpr_flex_packed_length_bucket = int(
            kwargs.pop("cpr_flex_packed_length_bucket", 128)
        )
        self._cpr_head_fallback_warnings = set()
        super().__init__(*args, **kwargs)
        # Trainer uses this flag to skip its 1/accumulation_steps loss scaling.
        # The paper configurations use summed microbatch gradients.
        self.model_accepts_loss_kwargs = reduction == "sum"
        self._resolve_cpr_runtime()

    def _resolve_cpr_runtime(self):
        """Select the two-forward path when the CPR kernel cannot run."""
        self.cpr_fallback_reason = None
        if not self.cpr_enabled:
            return
        downgrade = None
        if self.ablation_mode != "dual-mtp":
            downgrade = f"CPR applies to dual-mtp runs only (mode={self.ablation_mode!r})"
        elif int(getattr(self.args, "world_size", 1)) != 1 or int(
            getattr(self.args, "n_gpu", 1)
        ) > 1:
            downgrade = "CPR currently supports one training process on one device"
        elif bool(getattr(self.args, "gradient_checkpointing", False)):
            downgrade = (
                "training_args.gradient_checkpointing=true conflicts with "
                "differentiable prefix KV reuse; the reference dual-forward "
                "path is used instead"
            )
        else:
            dualmtp_model = (
                self.model.module if hasattr(self.model, "module") else self.model
            )
            model_config = getattr(dualmtp_model, "config", None)
            text_config = getattr(model_config, "text_config", model_config)
            model_type = str(getattr(text_config, "model_type", "")).lower()
            supported = {"cache": {"qwen2", "llama"}, "flex": {"qwen2", "llama"}}.get(
                self.cpr_backend, set()
            )
            if model_type not in supported:
                downgrade = (
                    f"CPR backend={self.cpr_backend!r} supports model_type in "
                    f"{sorted(supported)} (got {model_type or '<missing>'!r}); "
                    "the reference dual-forward path is used instead"
                )
            elif (
                self.cpr_backend == "flex"
                and int(self.args.per_device_train_batch_size) != 1
            ):
                downgrade = (
                    "packed FlexAttention CPR requires per_device_train_batch_size=1; "
                    "the reference dual-forward path is used instead"
                )
            elif any(
                bool(getattr(module, "gradient_checkpointing", False))
                for _, module in dualmtp_model.named_modules()
            ):
                downgrade = "CPR requires gradient checkpointing disabled on every module"
            elif any(
                getattr(layer, "attention_type", "full_attention") != "full_attention"
                for layer in dualmtp_model._get_transformer_backbone().layers
            ):
                downgrade = "CPR does not support sliding-window attention"
            elif self.cpr_backend == "flex" and float(
                getattr(text_config, "attention_dropout", 0.0)
            ) != 0.0:
                downgrade = "FlexAttention CPR requires attention_dropout=0"
            elif self.cpr_backend == "flex" and self.args.device.type != "cuda":
                downgrade = "FlexAttention CPR requires CUDA"
            elif self.args.device.type not in {"cpu", "cuda"}:
                downgrade = "CPR supports CUDA and CPU cache execution"
            elif self.cpr_gradient_equivalence == "pathwise":
                config_dict = (
                    text_config.to_dict() if hasattr(text_config, "to_dict") else {}
                )
                config_offenders = _find_nonzero_dropout_settings(
                    config_dict, "model_config"
                )
                dropout_modules = [
                    f"{name or '<root>'}(p={float(module.p)})"
                    for name, module in dualmtp_model.named_modules()
                    if isinstance(module, nn.modules.dropout._DropoutNd)
                    and float(module.p) != 0.0
                ]
                if config_offenders or dropout_modules:
                    details = ", ".join(
                        [f"{n}={v}" for n, v in config_offenders] + dropout_modules
                    )
                    downgrade = (
                        "pathwise CPR requires every backbone/head dropout to be "
                        f"zero (non-zero: {details}); the reference dual-forward "
                        "path is used instead"
                    )
        if downgrade is not None:
            print(f"  CPR disabled for this run: {downgrade}")
            self.cpr_enabled = False
            self.cpr_fallback_reason = downgrade
        else:
            print(
                f"  CPR enabled: backend={self.cpr_backend}, "
                f"prefix_bucket_size={self.cpr_prefix_bucket_size}, "
                f"gradient_equivalence={self.cpr_gradient_equivalence}"
            )

    def _warn_cpr_head_reuse_fallback(self, reason):
        if reason in self._cpr_head_fallback_warnings:
            return
        print(f"  CPR MTP-head prefix reuse disabled for this path: {reason}")
        self._cpr_head_fallback_warnings.add(reason)

    def _cpr_head_recompute_start(self, cpr_stats):
        """Return the common prefix boundary, or None for separate head computation."""
        if self.residual_lmhead:
            self._warn_cpr_head_reuse_fallback(
                "residual_lmhead=true is not supported by the fused head path"
            )
            return None
        starts = (
            cpr_stats.get("recompute_start_positions")
            if isinstance(cpr_stats, Mapping)
            else None
        )
        if starts is None:
            self._warn_cpr_head_reuse_fallback("missing batch recomputation boundaries")
            return None
        if any(start != starts[0] for start in starts[1:]):
            # Cache-based CPR can have a different valid prefix for each row.
            # Keep backbone reuse and evaluate the heads separately for both
            # views: this preserves the objective and its gradients.
            self._warn_cpr_head_reuse_fallback(
                "different recomputation boundaries across rows"
            )
            return None
        return starts[0]

    def create_optimizer(self):
        """Differential LR: backbone LoRA params at base_lr, MTP heads at base_lr * head_lr_multiplier."""
        if self.head_lr_multiplier == 1.0:
            return super().create_optimizer()

        dualmtp_model = self.model
        if hasattr(dualmtp_model, 'module'):
            dualmtp_model = dualmtp_model.module

        head_params = set(id(p) for p in dualmtp_model.dualmtp_heads.parameters() if p.requires_grad)
        backbone_group = [p for p in self.model.parameters() if p.requires_grad and id(p) not in head_params]
        head_group = [p for p in self.model.parameters() if p.requires_grad and id(p) in head_params]

        base_lr = self.args.learning_rate
        self.optimizer = torch.optim.AdamW([
            {"params": backbone_group, "lr": base_lr},
            {"params": head_group, "lr": base_lr * self.head_lr_multiplier},
        ], betas=(0.9, 0.999), eps=1e-8, weight_decay=self.args.weight_decay)
        print(f"  Differential LR: backbone={base_lr}, heads={base_lr * self.head_lr_multiplier} "
              f"(multiplier={self.head_lr_multiplier})")
        print(f"  Backbone params: {sum(p.numel() for p in backbone_group):,}, "
              f"Head params: {sum(p.numel() for p in head_group):,}")
        return self.optimizer

    def _get_mask_rate(self):
        if self.ablation_mode == "full-only" or self.sa_initial_rate == 0.0:
            return 0.0
        if self.state.max_steps <= 0:
            return self.sa_initial_rate
        progress = min(self.state.global_step / self.state.max_steps, 1.0)
        # Exponential decay (matching ablation script)
        decay = math.exp(-5 * progress)
        rate = self.sa_final_rate + (self.sa_initial_rate - self.sa_final_rate) * decay
        # Stochastic perturbation
        temp = math.exp(-10 * progress)
        if temp > 0.01:
            perturbation = torch.randn(1, device=next(self.model.parameters()).device).item() * 0.15 * temp
            rate += perturbation
        return max(0.0, min(0.6, rate))

    def _get_lm_head(self, dualmtp_model):
        """Get the lm_head from the model, navigating PEFT wrapper if needed."""
        return dualmtp_model.base_model.get_output_embeddings()

    def _apply_head(self, dualmtp_model, hidden_states, head_index):
        """Apply MTP head, optionally with residual lm_head connection."""
        logits = dualmtp_model.apply_head(hidden_states, head_index=head_index)
        if self.residual_lmhead:
            with torch.no_grad():
                lm_logits = self._get_lm_head(dualmtp_model)(hidden_states)
            logits = logits + lm_logits
        return logits

    def _compute_head_loss(self, dualmtp_model, hidden_states, labels, *, log=None):
        """Sum the shifted cross-entropy objectives across draft heads."""
        loss_fn = CrossEntropyLoss(ignore_index=IGNORE_TOKEN_ID)
        total = torch.tensor(0.0, device=hidden_states.device)
        for i in range(len(dualmtp_model.dualmtp_heads)):
            logits = self._apply_head(dualmtp_model, hidden_states, head_index=i + 1)
            shift_logits = logits[:, :-(2 + i)].contiguous().view(-1, logits.shape[-1])
            shift_labels = labels[..., 2 + i:].contiguous().view(-1).to(shift_logits.device)
            loss = loss_fn(shift_logits, shift_labels)
            total = total + loss
            if log is not None:
                log[f"head{i}_unmask_loss"] = loss.item()
            del logits, shift_logits, shift_labels
        return total

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # DualMTPModel wraps the backbone and draft heads.
        # DualMTPModel has dualmtp_heads and get_hidden_states/apply_head methods
        dualmtp_model = model
        if hasattr(model, 'module'):  # DataParallel wrapper
            dualmtp_model = model.module

        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        labels = inputs["labels"]
        loss_fn = CrossEntropyLoss(ignore_index=IGNORE_TOKEN_ID)
        log = {}

        total_loss = torch.tensor(0.0, device=input_ids.device, requires_grad=True)

        # CPR path: sample the exact masked attention pattern first, then
        # evaluate the full and masked branches through one shared-prefix model
        # call. This is algebraically equivalent to the two separate forwards
        # used when CPR is inactive.
        cpr_full_hidden = None
        cpr_masked_hidden = None
        cpr_reused_mask_loss = None
        mask_rate = None
        if self.cpr_enabled:
            mask_rate = self._get_mask_rate()
            if mask_rate > 0:
                masked_attn = attention_mask.clone()
                rand_val = torch.rand(masked_attn.shape, device=masked_attn.device)
                mask_indices = (rand_val < mask_rate) & (masked_attn == 1)
                masked_attn = masked_attn.masked_fill(mask_indices, 0)

                if self.cpr_backend == "flex":
                    cpr_result = dualmtp_model.get_dual_hidden_states_cpr_flex(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        masked_attention_mask=masked_attn,
                        prefix_bucket_size=self.cpr_prefix_bucket_size,
                        block_size=self.cpr_flex_block_size,
                        packed_length_bucket=self.cpr_flex_packed_length_bucket,
                        validate_mask_values=False,
                    )
                else:
                    cpr_result = dualmtp_model.get_dual_hidden_states_cpr(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        masked_attention_mask=masked_attn,
                        prefix_bucket_size=self.cpr_prefix_bucket_size,
                    )
                cpr_full_hidden, cpr_masked_hidden, cpr_stats = cpr_result
                expected_prefix = tuple(input_ids.shape)
                if (cpr_full_hidden.ndim != 3 or cpr_masked_hidden.ndim != 3
                        or tuple(cpr_full_hidden.shape[:2]) != expected_prefix
                        or cpr_full_hidden.shape != cpr_masked_hidden.shape):
                    raise RuntimeError(
                        "CPR returned unexpected hidden-state shapes: "
                        f"full={tuple(cpr_full_hidden.shape)}, "
                        f"masked={tuple(cpr_masked_hidden.shape)}, input={expected_prefix}"
                    )
                starts = cpr_stats.get("recompute_start_positions")
                if (not isinstance(starts, (list, tuple)) or len(starts) != input_ids.shape[0]
                        or any(not isinstance(start, int) or not 0 <= start <= input_ids.shape[1]
                               for start in starts)):
                    raise RuntimeError(
                        "CPR requires one integer boundary per batch row within the sequence"
                    )
                log["cpr_reuse_fraction"] = cpr_stats["reuse_fraction"]

        # Full-context loss updates the trainable backbone parameters and heads.
        if self.ablation_mode != "masked-only":
            if cpr_full_hidden is not None:
                hidden_states = cpr_full_hidden
            else:
                hidden_states = dualmtp_model.get_hidden_states(
                    input_ids=input_ids, attention_mask=attention_mask)

            # NTP loss (token+1 via lm_head) — preserves generation ability
            if self.ntp_loss_weight > 0:
                lm_head_module = self._get_lm_head(dualmtp_model)
                ntp_logits = lm_head_module(hidden_states)
                ntp_shift_logits = ntp_logits[:, :-1].contiguous().view(-1, ntp_logits.shape[-1])
                ntp_shift_labels = labels[..., 1:].contiguous().view(-1).to(ntp_shift_logits.device)
                ntp_loss = loss_fn(ntp_shift_logits, ntp_shift_labels)
                total_loss = total_loss + self.ntp_loss_weight * ntp_loss
                log["ntp_loss"] = ntp_loss.item()
                del ntp_logits, ntp_shift_logits, ntp_shift_labels

            head_recompute_start = (
                self._cpr_head_recompute_start(cpr_stats)
                if cpr_masked_hidden is not None
                else None
            )
            if head_recompute_start is not None:
                # One packed head evaluation covers both branches; the shared
                # prefix CE is reused algebraically by each branch mean.
                (unmask_loss, cpr_reused_mask_loss,
                 per_head_unmask_losses, _per_head_mask_losses, head_stats) = (
                    _compute_cpr_reused_head_losses(
                        dualmtp_model, cpr_full_hidden, cpr_masked_hidden,
                        labels, head_recompute_start))
                for i, loss_i in enumerate(per_head_unmask_losses):
                    log[f"head{i}_unmask_loss"] = loss_i.item()
                log["cpr_head_prefix_reuse_active"] = 1.0
                log["cpr_head_token_ratio"] = head_stats["token_ratio"]
            else:
                if cpr_masked_hidden is not None:
                    log["cpr_head_prefix_reuse_active"] = 0.0
                unmask_loss = self._compute_head_loss(
                    dualmtp_model, hidden_states, labels, log=log)

            total_loss = total_loss + self.unmask_loss_weight * unmask_loss
            log["unmask_loss"] = unmask_loss.item()
            del hidden_states

        # Mask loss (DualMTP)
        if mask_rate is None:
            # Preserve the original non-CPR ordering: full forward first, then
            # sample the SA rate and masked attention pattern.
            mask_rate = self._get_mask_rate()
        if self.ablation_mode != "full-only" and mask_rate > 0:
            if cpr_reused_mask_loss is not None:
                mask_loss = cpr_reused_mask_loss
                del masked_attn
            elif cpr_masked_hidden is not None:
                masked_hidden = cpr_masked_hidden
                mask_loss = self._compute_head_loss(dualmtp_model, masked_hidden, labels)
                del masked_hidden, masked_attn
            else:
                masked_attn = attention_mask.clone()
                rand_val = torch.rand(masked_attn.shape, device=masked_attn.device)
                mask_indices = (rand_val < mask_rate) & (masked_attn == 1)
                masked_attn = masked_attn.masked_fill(mask_indices, 0)

                masked_hidden = dualmtp_model.get_hidden_states(
                    input_ids=input_ids, attention_mask=masked_attn)

                mask_loss = self._compute_head_loss(dualmtp_model, masked_hidden, labels)

                del masked_hidden, masked_attn

            warmup = (self.mask_warmup_lambda if self.mask_warmup_lambda is not None
                      else min(1.0, self.state.global_step / 1000))
            total_loss = total_loss + warmup * self.mask_loss_weight * mask_loss
            log["mask_loss"] = mask_loss.item()

        log["mask_rate"] = mask_rate
        log["total_loss"] = total_loss.item()
        # Log gradient balance: ntp_contrib vs mtp_contrib
        ntp_contrib = log.get("ntp_loss", 0.0) * self.ntp_loss_weight
        mtp_contrib = log.get("unmask_loss", 0.0) * self.unmask_loss_weight
        log["ntp_contrib"] = ntp_contrib
        log["mtp_contrib"] = mtp_contrib

        if self.state.global_step % 10 == 0:
            self.log(log)
        if self.state.global_step % 100 == 0:
            print(f"Step {self.state.global_step}: total={total_loss.item():.4f} "
                  f"ntp_c={ntp_contrib:.4f} mtp_c={mtp_contrib:.4f} "
                  f"mask_rate={mask_rate:.4f} mode={self.ablation_mode}")

        return (total_loss, None) if return_outputs else total_loss

    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)

        # model is DualMTPModel, its base_model is PeftModel (if LoRA enabled)
        dualmtp_model = self.model
        if hasattr(dualmtp_model, 'module'):
            dualmtp_model = dualmtp_model.module

        _save_backbone(dualmtp_model.base_model, self.processing_class, output_dir)

        # Save MTP heads
        heads_state = {k: v.clone() for k, v in dualmtp_model.dualmtp_heads.state_dict().items()}
        save_file(heads_state, os.path.join(output_dir, "dualmtp_lm_head.safetensors"))
        print(f"  [save_model] MTP heads saved to {output_dir}")

        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        checkpoint = Path(resume_from_checkpoint)
        heads_path = checkpoint / "dualmtp_lm_head.safetensors"
        if not heads_path.is_file():
            return super()._load_from_checkpoint(resume_from_checkpoint, model=model)

        target = self.accelerator.unwrap_model(self.model if model is None else model)
        backbone = target.base_model
        backbone_path = checkpoint / ('lora_adapter' if isinstance(backbone, PeftModel) else 'backbone')
        if not backbone_path.is_dir():
            backbone_path = checkpoint / 'lora_adapter'
        if isinstance(backbone, PeftModel):
            state = load_peft_weights(str(backbone_path), device="cpu")
            set_peft_model_state_dict(backbone, state, adapter_name=backbone.active_adapter)
        elif (backbone_path / "model.safetensors").is_file():
            incompatible = backbone.load_state_dict(
                load_file(str(backbone_path / "model.safetensors")), strict=False)
            _check_backbone_checkpoint_keys(backbone, incompatible)
        elif (backbone_path / "pytorch_model.bin").is_file():
            backbone.load_state_dict(torch.load(
                backbone_path / "pytorch_model.bin", map_location="cpu", weights_only=True))
        else:
            _check_sharded_checkpoint_index(backbone_path)
            incompatible = load_sharded_checkpoint(backbone, str(backbone_path), strict=False)
            _check_backbone_checkpoint_keys(backbone, incompatible)
        target.dualmtp_heads.load_state_dict(load_file(str(heads_path)))


from dualmtp.data import ParquetDataset


def main():
    parser = argparse.ArgumentParser(description="Backbone and MTP head training with optional LoRA")
    parser.add_argument("--config_path", "--config", type=str, required=True, help="YAML config file")
    parser.add_argument("--data_path", type=str, default=None, help="Override data path from config")
    parser.add_argument("--output_dir", type=str, default=None, help="Override output dir from config")
    parser.add_argument("--npu_id", type=int, default=None, help="NPU device ID (e.g. 0-7)")
    parser.add_argument("--override-batch-size", type=int, default=None, help="Override per_device_train_batch_size")
    args = parser.parse_args()

    # Load config
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Seed before model loading, embedding resizing, LoRA and draft-head initialization.
    training_seed = 42
    transformers.set_seed(training_seed)

    model_path = config['model_name_or_path']
    data_path = args.data_path or config.get('data_path', 'data/train_20k.parquet')
    output_dir = args.output_dir or config['training_args']['output_dir']

    # Determine mode from config
    sa_config = config.get('simulated_annealing', {})
    initial_rate = sa_config.get('initial_rate', 0.2)
    final_rate = sa_config.get('final_rate', 0.05)
    loss_weights = config.get('loss_weights', {})
    mask_weight = loss_weights.get('mask', 0.5)
    unmask_weight = loss_weights.get('unmask', 0.5)
    ntp_weight = float(loss_weights.get('ntp', 0.0))
    head_lr_multiplier = float(config.get('head_lr_multiplier', 1.0))

    head_num = config.get('head_num', 3)
    ntp_only = (head_num == 0)

    heads_only = config.get('heads_only', False)

    # Resolve CPR: enabled by default for dual runs, with automatic fallback
    # to the reference dual-forward path inside the trainer.
    cpr = normalize_cpr_settings(config)
    # Gradient checkpointing is off by default (CPR is the standard path).
    # Enabling it explicitly keeps CPR configured, but the trainer falls back
    # to the reference dual-forward path because the two are incompatible.
    gradient_checkpointing = bool(
        config.get('training_args', {}).get('gradient_checkpointing', False))

    if heads_only:
        # Heads-only mode: skip NTP loss (backbone is frozen)
        ntp_weight = 0.0
        head_lr_multiplier = 1.0  # no differential LR needed

    ablation_mode = ablation_mode_for(ntp_only, initial_rate, mask_weight)

    print("=" * 70)
    stage_str = "Heads-only (frozen backbone)" if heads_only else "Joint"
    print(f"  Training: {ablation_mode} [{stage_str}]")
    print("=" * 70)
    print(f"  Model: {model_path}")
    print(f"  Data: {data_path}")
    print(f"  Output: {output_dir}")
    if not ntp_only:
        print(f"  Mask Rate: {initial_rate} -> {final_rate}")
        print(f"  Loss Weights: unmask={unmask_weight}, mask={mask_weight}, ntp={ntp_weight}")
        if head_lr_multiplier != 1.0:
            print(f"  Head LR Multiplier: {head_lr_multiplier}")
        print(f"  Causal Prefix Reuse: {'on (%s backend)' % cpr['backend'] if cpr['enabled'] else 'off (reference dual-forward)'}")
    else:
        print("  Mode: NTP (no MTP heads)")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, use_fast=True, trust_remote_code=True,
        model_max_length=2048, padding_side="right")
    # Use a dedicated pad token instead of eos_token to avoid
    # the model learning to ignore EOS during training
    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
        # Resize embeddings to accommodate new token
        # (will be done after model loading below)

    # Load base model
    model_config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model_config.use_cache = False
    base_model = AutoModelForCausalLM.from_pretrained(
        model_path, config=model_config, torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True, device_map=get_device_map(args.npu_id))
    if gradient_checkpointing:
        # PEFT installs its input-gradient hook when wrapping a checkpointed model.
        base_model.gradient_checkpointing_enable()

    # Resize embeddings if pad token was added
    if len(tokenizer) > base_model.get_input_embeddings().weight.shape[0]:
        base_model.resize_token_embeddings(len(tokenizer))
        print(f"  Resized embeddings to {len(tokenizer)} for pad token")

    # Freeze base model
    for param in base_model.parameters():
        param.requires_grad = False

    # Apply LoRA to base CausalLM model BEFORE wrapping with DualMTPModel
    # This avoids PEFT issues with ModuleList (dualmtp_heads)
    lora_cfg = config.get('lora_config', {})
    lora_enabled = lora_cfg.get('enabled', False)
    pretrained_lora_path = config.get('pretrained_lora_path', None)
    if pretrained_lora_path:
        # Stage 2: Load pre-trained LoRA and freeze it
        print(f"\n  Loading pre-trained LoRA from: {pretrained_lora_path}")
        base_model = PeftModel.from_pretrained(base_model, pretrained_lora_path)
        # Freeze ALL parameters (LoRA + base)
        for param in base_model.parameters():
            param.requires_grad = False
        lora_trainable = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
        print(f"  LoRA loaded and frozen (trainable={lora_trainable})")
    elif lora_enabled:
        print(f"\n  Applying LoRA to base CausalLM: rank={lora_cfg.get('rank', 32)}, alpha={lora_cfg.get('alpha', 16)}")
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_cfg.get('rank', 32),
            lora_alpha=lora_cfg.get('alpha', 16),
            lora_dropout=lora_cfg.get('dropout', 0.01),
            target_modules=lora_cfg.get('target_modules', 'all-linear'),
            bias=lora_cfg.get('bias', 'none'),
        )
        base_model = get_peft_model(base_model, peft_config)
        base_model.print_trainable_parameters()
    else:
        print("\n  LoRA disabled — training MTP heads only")

    if heads_only:
        for parameter in base_model.parameters():
            parameter.requires_grad = False

    if ntp_only:
        # NTP-only mode: no MTP heads, use base model directly
        train_model = base_model
    else:
        # Create DualMTPModel wrapper with MTP heads
        head_config = config.get('head_config', {})
        dualmtp_cfg = to_namespace({
            "model_name_or_path": model_path,
            "head_num": head_num,
            "head_config": head_config,
        })
        train_model = DualMTPModel(base_model, dualmtp_cfg)

        # Initialize MTP heads from lm_head via truncated SVD
        init_heads_from_lmhead = config.get('init_heads_from_lmhead', False)
        if init_heads_from_lmhead:
            # Get lm_head weight: shape (vocab_size, hidden_size)
            lm_weight = base_model.get_output_embeddings().weight.data
            # Move to CPU for SVD (NPU may not support SVD well)
            lm_weight_cpu = lm_weight.float().cpu()
            head_rank = head_config.get('rank', 256)
            # SVD: lm_weight (V, H) = U (V, H) @ diag(S) @ Vh (H, H)
            U, S, Vh = torch.linalg.svd(lm_weight_cpu, full_matrices=False)
            # Truncate to head_rank
            sqrt_S = torch.sqrt(S[:head_rank])
            A = sqrt_S.unsqueeze(1) * Vh[:head_rank, :]  # (rank, H)
            B = U[:, :head_rank] * sqrt_S.unsqueeze(0)   # (V, rank)
            for i, head in enumerate(train_model.dualmtp_heads):
                head.head[0].weight.data.copy_(A.to(head.head[0].weight.dtype))
                head.head[1].weight.data.copy_(B.to(head.head[1].weight.dtype))
            # Verify: check reconstruction error and initial loss estimate
            recon = B @ A
            rel_err = (recon - lm_weight_cpu).norm() / lm_weight_cpu.norm()
            print(f"  [lm_head init] SVD rank={head_rank}, relative recon error={rel_err:.4f}")
            del U, S, Vh, sqrt_S, A, B, recon, lm_weight_cpu

        # Make MTP heads trainable
        for p in train_model.dualmtp_heads.parameters():
            p.requires_grad = True

    trainable = sum(p.numel() for p in train_model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in train_model.parameters())
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Load data
    train_dataset = ParquetDataset(data_path, tokenizer, 2048)
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Training args
    train_cfg = config.get('training_args', {})
    training_args = transformers.TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=train_cfg.get('num_train_epochs', 1),
        per_device_train_batch_size=args.override_batch_size or train_cfg.get('per_device_train_batch_size', 4),
        gradient_accumulation_steps=train_cfg.get('gradient_accumulation_steps', 4),
        learning_rate=float(train_cfg.get('learning_rate', 2e-4)),
        warmup_steps=train_cfg.get('warmup_steps', 100),
        logging_steps=train_cfg.get('logging_steps', 10),
        save_steps=train_cfg.get('save_steps', 500),
        save_strategy="steps",
        save_total_limit=train_cfg.get('save_total_limit', 2),
        bf16=True,
        optim="adamw_torch",
        gradient_checkpointing=gradient_checkpointing,
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=train_cfg.get('dataloader_num_workers', 4),
        dataloader_pin_memory=True,
        save_safetensors=False,
        seed=training_seed,
    )

    # Create trainer
    if ntp_only:
        # NTP-only: use standard HF Trainer (no MTP loss computation)
        trainer = Trainer(
            model=train_model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
        )
    else:
        trainer = MTPTrainer(
            model=train_model,
            tokenizer=tokenizer,
            args=training_args,
            train_dataset=train_dataset,
            data_collator=data_collator,
            ablation_mode=ablation_mode,
            sa_initial_rate=initial_rate,
            sa_final_rate=final_rate,
            mask_loss_weight=mask_weight,
            mask_warmup_lambda=config.get("mask_warmup_lambda"),
            unmask_loss_weight=unmask_weight,
            ntp_loss_weight=ntp_weight,
            head_lr_multiplier=head_lr_multiplier,
            gradient_accumulation_reduction=train_cfg.get("gradient_accumulation_reduction", "mean"),
            residual_lmhead=config.get('residual_lmhead', False),
            causal_prefix_reuse_enabled=cpr["enabled"],
            cpr_backend=cpr["backend"],
            cpr_prefix_bucket_size=cpr["prefix_bucket_size"],
            cpr_gradient_equivalence=cpr["gradient_equivalence"],
            cpr_flex_block_size=cpr["flex_block_size"],
            cpr_flex_packed_length_bucket=cpr["flex_packed_length_bucket"],
        )

    # Check for checkpoint
    checkpoint = None
    if os.path.isdir(output_dir):
        checkpoint = get_last_checkpoint(output_dir)
        if checkpoint:
            print(f"  Resuming from checkpoint: {checkpoint}")

    # Train
    trainer.train(resume_from_checkpoint=checkpoint)

    # Save final model
    os.makedirs(output_dir, exist_ok=True)
    if ntp_only:
        _save_backbone(train_model, tokenizer, output_dir)
    else:
        trainer.save_model(output_dir)

    # Save training config
    with open(os.path.join(output_dir, "training_config.json"), "w") as f:
        json.dump({
            "config_path": args.config_path,
            "model_path": model_path,
            "data_path": data_path,
            "output_dir": output_dir,
            "ablation_mode": ablation_mode,
            "ntp_only": ntp_only,
            "lora_enabled": lora_cfg.get('enabled', False),
            "lora_rank": lora_cfg.get('rank', 32),
            "initial_mask_rate": initial_rate,
            "final_mask_rate": final_rate,
            "gradient_checkpointing": gradient_checkpointing,
            "gradient_accumulation_reduction": (
                trainer.gradient_accumulation_reduction if not ntp_only else "transformers"),
            "causal_prefix_reuse": {
                **cpr,
                "enabled": trainer.cpr_enabled if not ntp_only else False,
                "fallback_reason": trainer.cpr_fallback_reason if not ntp_only else None,
            },
        }, f, indent=2)

    print(f"\n  Training complete! Mode={ablation_mode} Output: {output_dir}")


if __name__ == "__main__":
    main()
