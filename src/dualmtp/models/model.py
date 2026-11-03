"""Shared draft-head wrapper for the main experiments."""
import random
import numpy as np
import torch
from torch import nn
from .modules import DualMTPHead


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _unwrap_causal_model(model):
    """Return the underlying Transformers causal model behind PEFT wrappers."""
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        unwrapped = get_base_model()
        if unwrapped is not model:
            return unwrapped
    return model


def language_backbone(model):
    """Return the module producing final token hidden states."""
    causal_model = _unwrap_causal_model(model)
    backbone = causal_model.model
    return getattr(backbone, "language_model", backbone)


def lm_head(model):
    """Return the model's output projection through PEFT wrappers."""
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    if callable(get_output_embeddings):
        head = get_output_embeddings()
        if head is not None:
            return head
    return _unwrap_causal_model(model).lm_head


class DualMTPModel(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.dualmtp_config = config
        self.base_model = model
        if self.dualmtp_config.head_num > 0:
            self._initialize_draft_heads()

    @property
    def config(self):
        """Forward to base model's config for PEFT compatibility"""
        return self.base_model.config

    def prepare_inputs_for_generation(self, *args, **kwargs):
        """Forward to base model's method for PEFT compatibility"""
        return self.base_model.prepare_inputs_for_generation(*args, **kwargs)

    def get_input_embeddings(self):
        """Forward to base model's method for PEFT compatibility"""
        return self.base_model.get_input_embeddings()

    def get_output_embeddings(self):
        """Forward to base model's method for PEFT compatibility"""
        return self.base_model.get_output_embeddings()

    def _initialize_draft_heads(self):
        self.org_head = lm_head(self.base_model)
        self.dualmtp_heads = nn.ModuleList([
            DualMTPHead(
                self.org_head.in_features,
                self.org_head.out_features,
                rank=self.dualmtp_config.head_config.rank,
            ).to(self.base_model.device).to(self.base_model.lm_head.weight.dtype)
            for _ in range(self.dualmtp_config.head_num)
        ])

    def _get_transformer_backbone(self):
        """Return the transformer backbone for a PEFT-wrapped or unwrapped model."""
        return language_backbone(self.base_model)

    def get_hidden_states(self, input_ids, attention_mask=None):
        """Compute base model hidden states once, to be reused across all heads."""
        backbone = self._get_transformer_backbone()
        outputs = backbone(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state

    def get_dual_hidden_states_cpr(
        self,
        input_ids,
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size=1,
    ):
        """Compute full and masked hidden states with causal-prefix reuse.

        CPR reuses the full-forward KV cache strictly before the first newly
        masked token in each sample. Samples with the same (downward-bucketed)
        recomputation start are grouped into one suffix forward. The prefix KV
        tensors are intentionally kept attached to the full-forward autograd
        graph so masked-loss gradients also reach the shared prefix.

        This path supports Qwen2 and Llama backbones with non-sliding
        attention and requires gradient checkpointing to be disabled while
        training, because Transformers disables KV-cache use inside
        checkpointed decoder layers.

        Returns:
            tuple: ``(full_hidden, masked_hidden, stats)`` where both hidden
            tensors have shape ``[batch, sequence, hidden]``. ``stats`` contains
            JSON-friendly prefix/recomputation accounting based on the padded
            input tensor length.
        """
        from transformers.cache_utils import DynamicCache
        from transformers.models.llama.modeling_llama import LlamaModel
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

        backbone = self._get_transformer_backbone()
        if not isinstance(backbone, (Qwen2Model, LlamaModel)):
            raise TypeError(
                "get_dual_hidden_states_cpr supports Qwen2 and Llama "
                f"backbone, got {type(backbone).__name__}"
            )

        if input_ids.ndim != 2 or attention_mask.ndim != 2 or masked_attention_mask.ndim != 2:
            raise ValueError("input_ids and both attention masks must be rank-2 tensors")
        if (
            input_ids.shape != attention_mask.shape
            or input_ids.shape != masked_attention_mask.shape
        ):
            raise ValueError(
                "input_ids, attention_mask, and masked_attention_mask must have identical shapes"
            )
        if (
            input_ids.device != attention_mask.device
            or input_ids.device != masked_attention_mask.device
        ):
            raise ValueError("input_ids and both attention masks must be on the same device")
        if input_ids.shape[0] == 0 or input_ids.shape[1] == 0:
            raise ValueError("CPR requires a non-empty batch and sequence")
        if isinstance(prefix_bucket_size, bool) or not isinstance(prefix_bucket_size, int):
            raise TypeError("prefix_bucket_size must be a positive integer")
        if prefix_bucket_size <= 0:
            raise ValueError("prefix_bucket_size must be a positive integer")

        for name, mask in (
            ("attention_mask", attention_mask),
            ("masked_attention_mask", masked_attention_mask),
        ):
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError(f"{name} must contain only binary 0/1 values")

        # CPR assumes masking only removes keys from the original attention mask.
        if torch.any((attention_mask == 0) & (masked_attention_mask != 0)):
            raise ValueError("masked_attention_mask cannot unmask positions from attention_mask")

        if backbone.training and any(
            getattr(layer, "gradient_checkpointing", False) for layer in backbone.layers
        ):
            raise RuntimeError(
                "CPR KV-cache reuse is incompatible with training-time gradient checkpointing; "
                "disable gradient checkpointing before calling get_dual_hidden_states_cpr"
            )

        batch_size, sequence_length = input_ids.shape
        full_cache_position = torch.arange(sequence_length, device=input_ids.device)
        full_outputs = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            cache_position=full_cache_position,
            position_ids=full_cache_position.unsqueeze(0),
        )
        full_hidden = full_outputs.last_hidden_state
        full_cache = full_outputs.past_key_values
        if not isinstance(full_cache, DynamicCache):
            raise RuntimeError(
                "CPR expected a DynamicCache from the full forward, "
                f"got {type(full_cache).__name__ if full_cache is not None else 'None'}"
            )
        if any(getattr(layer, "is_sliding", False) for layer in full_cache.layers):
            raise NotImplementedError("CPR does not currently support sliding-window KV caches")
        if len(full_cache.layers) != len(backbone.layers):
            raise RuntimeError(
                "Full-forward cache does not contain one KV entry per decoder layer"
            )

        # p is the first position removed by the masked branch. With no newly
        # masked position, p=S and the full hidden states can be reused directly.
        newly_masked = (attention_mask == 1) & (masked_attention_mask == 0)
        positions = torch.arange(sequence_length, device=input_ids.device).unsqueeze(0)
        sentinel = torch.full_like(positions, sequence_length)
        prefix_lengths_tensor = torch.where(newly_masked, positions, sentinel).amin(dim=1)
        has_new_mask = newly_masked.any(dim=1)
        bucketed_starts = (
            torch.div(prefix_lengths_tensor, prefix_bucket_size, rounding_mode="floor")
            * prefix_bucket_size
        )
        # Fully masked leading queries can attend to the suffix in eager attention.
        # Recompute left-padded rows to preserve their hidden states and gradients.
        bucketed_starts = bucketed_starts.masked_fill(attention_mask[:, 0] == 0, 0)
        recompute_starts_tensor = torch.where(
            has_new_mask,
            bucketed_starts,
            torch.full_like(prefix_lengths_tensor, sequence_length),
        )

        prefix_lengths = [int(value) for value in prefix_lengths_tensor.detach().cpu().tolist()]
        recompute_starts = [int(value) for value in recompute_starts_tensor.detach().cpu().tolist()]
        masked_rows = [None] * batch_size
        unique_starts = sorted(set(recompute_starts))

        for recompute_start in unique_starts:
            row_ids = [
                row_idx
                for row_idx, row_start in enumerate(recompute_starts)
                if row_start == recompute_start
            ]
            input_indices = torch.tensor(row_ids, dtype=torch.long, device=input_ids.device)
            output_indices = input_indices.to(full_hidden.device)

            if recompute_start == sequence_length:
                group_hidden = full_hidden.index_select(0, output_indices)
            elif recompute_start == 0:
                # With no reusable prefix, take the ordinary full masked path.
                group_cache_position = torch.arange(sequence_length, device=input_ids.device)
                group_hidden = backbone(
                    input_ids=input_ids.index_select(0, input_indices),
                    attention_mask=masked_attention_mask.index_select(0, input_indices),
                    use_cache=False,
                    cache_position=group_cache_position,
                    position_ids=group_cache_position.unsqueeze(0),
                ).last_hidden_state
            else:
                # Build an independent cache for this group. index_select, slicing,
                # and DynamicCache.update all preserve the full-prefix autograd path.
                prefix_cache_data = []
                for cache_layer in full_cache.layers:
                    cache_indices = input_indices.to(cache_layer.keys.device)
                    prefix_keys = cache_layer.keys.index_select(0, cache_indices)[
                        ..., :recompute_start, :
                    ]
                    prefix_values = cache_layer.values.index_select(0, cache_indices)[
                        ..., :recompute_start, :
                    ]
                    prefix_cache_data.append((prefix_keys, prefix_values))

                prefix_cache = DynamicCache(
                    ddp_cache_data=prefix_cache_data,
                    config=backbone.config,
                )
                suffix_cache_position = torch.arange(
                    recompute_start,
                    sequence_length,
                    device=input_ids.device,
                )
                suffix_hidden = backbone(
                    input_ids=input_ids.index_select(0, input_indices)[:, recompute_start:],
                    attention_mask=masked_attention_mask.index_select(0, input_indices),
                    past_key_values=prefix_cache,
                    use_cache=True,
                    cache_position=suffix_cache_position,
                    position_ids=suffix_cache_position.unsqueeze(0),
                ).last_hidden_state
                full_prefix = full_hidden.index_select(0, output_indices)[:, :recompute_start, :]
                group_hidden = torch.cat((full_prefix, suffix_hidden), dim=1)

            for group_row, original_row in enumerate(row_ids):
                masked_rows[original_row] = group_hidden[group_row : group_row + 1]

        if any(row is None for row in masked_rows):
            raise RuntimeError("CPR failed to reconstruct every masked batch row")
        masked_hidden = torch.cat(masked_rows, dim=0)

        full_tokens = batch_size * sequence_length
        recomputed_tokens = sum(sequence_length - start for start in recompute_starts)
        reused_tokens = full_tokens - recomputed_tokens
        stats = {
            "prefix_lengths": prefix_lengths,
            "recompute_start_positions": recompute_starts,
            "recomputed_tokens": recomputed_tokens,
            "full_tokens": full_tokens,
            "reuse_fraction": reused_tokens / full_tokens,
            "reused_tokens": reused_tokens,
            "num_recompute_groups": sum(start < sequence_length for start in unique_starts),
            "prefix_bucket_size": prefix_bucket_size,
        }
        return full_hidden, masked_hidden, stats

    def get_dual_hidden_states_cpr_flex(
        self,
        input_ids,
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size=1,
        block_size=128,
        packed_length_bucket=128,
        kernel_options=None,
        validate_mask_values=True,
    ):
        """Run the B=1 packed CPR path with a fused FlexAttention kernel.

        This is an explicit opt-in so the existing differentiable KV-cache CPR
        implementation remains available as a correctness fallback.
        """
        from transformers.models.llama.modeling_llama import LlamaModel
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Model

        backbone = self._get_transformer_backbone()
        if isinstance(backbone, Qwen2Model):
            from .qwen2 import qwen2_packed_flex_cpr

            packed_flex_cpr = qwen2_packed_flex_cpr
        elif isinstance(backbone, LlamaModel):
            from .llama import llama_packed_flex_cpr

            packed_flex_cpr = llama_packed_flex_cpr
        else:
            raise TypeError(
                "get_dual_hidden_states_cpr_flex requires a Qwen2Model or "
                f"LlamaModel backbone, got {type(backbone).__name__}"
            )

        return packed_flex_cpr(
            backbone,
            input_ids,
            attention_mask,
            masked_attention_mask,
            prefix_bucket_size=prefix_bucket_size,
            block_size=block_size,
            packed_length_bucket=packed_length_bucket,
            kernel_options=kernel_options,
            validate_mask_values=validate_mask_values,
        )

    def apply_head(self, hidden_states, head_index):
        """Apply a specific dualmtp head to pre-computed hidden states."""
        if head_index <= 0 or head_index > len(self.dualmtp_heads):
            raise ValueError(f'head_index must be between 1 and {len(self.dualmtp_heads)}')
        curr_head = self.dualmtp_heads[head_index - 1]
        return curr_head(hidden_states)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        """Enable gradient checkpointing on the base model."""
        if hasattr(self.base_model, 'gradient_checkpointing_enable'):
            self.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs)
        else:
            self.base_model.gradient_checkpointing = True

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing on the base model."""
        if hasattr(self.base_model, 'gradient_checkpointing_disable'):
            self.base_model.gradient_checkpointing_disable()
        else:
            self.base_model.gradient_checkpointing = False

    def forward(self, input_ids=None, attention_mask=None, head_index=0, **kwargs):
        """
        Forward pass that supports both DualMTPModel and PEFT.
        kwargs may include: inputs_embeds, past_key_values, etc.
        """
        if head_index == 0 or self.dualmtp_config.head_num == 0:
            return self.base_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        else:
            kwargs_copy = kwargs.copy()
            kwargs_copy.pop('output_hidden_states', None)
            outputs = self.base_model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, **kwargs_copy)
            if hasattr(outputs, 'hidden_states'):
                logits = outputs.hidden_states[-1].clone()
            else:
                raise ValueError("Model outputs don't contain hidden_states. Ensure output_hidden_states=True")
            curr_head = self.dualmtp_heads[head_index - 1]
            head_out = curr_head(logits)
            return head_out
