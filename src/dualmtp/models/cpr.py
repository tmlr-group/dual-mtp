"""Shared packed FlexAttention kernel for causal-prefix reuse.

The ordinary CPR implementation first evaluates the full sequence and then
launches a second model traversal for the masked suffix with a differentiable
KV cache.  For a microbatch of one, the two
branches can instead be represented by one packed sequence at every decoder
layer::

    [ full tokens 0:S | masked-branch tokens p:S ]

The block mask makes the first region an ordinary causal sequence.  Queries in
the second region can see the shared full-prefix keys ``0:p`` and causal keys
from their own packed suffix, but never the full branch's keys ``p:S``.  Thus
the packed graph computes each shared-prefix activation once while preserving
the exact (dropout-free) objective and its gradients.

FlexAttention generates fused Triton forward/backward kernels for this block
mask for Qwen2 and Llama decoder backbones with a microbatch of one.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def _gather_token_metadata(
    flat_token_metadata: torch.Tensor,
    batch_idx: torch.Tensor,
    token_idx: torch.Tensor,
    *,
    packed_length: int,
    metadata_width: int,
    column: int,
) -> torch.Tensor:
    """Read one metadata field without data-dependent tensor indexing.

    ``create_block_mask`` evaluates mask functions under nested ``vmap``.
    On PyTorch 2.9, indexing a captured tensor with its scalar BatchedTensor
    indices tries to extract those indices with ``.item()``.  A flattened
    linear index passed to ``gather`` remains entirely tensorized and has a
    native batching rule.
    """
    flat_idx = (batch_idx * packed_length + token_idx) * metadata_width + column
    index_shape = flat_idx.shape
    gathered = torch.gather(flat_token_metadata, 0, flat_idx.reshape(-1))
    return gathered.reshape(index_shape)


def _validate_inputs(
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    masked_attention_mask: torch.Tensor,
    prefix_bucket_size: int,
    validate_mask_values: bool,
) -> None:
    if input_ids.ndim != 2 or attention_mask.ndim != 2 or masked_attention_mask.ndim != 2:
        raise ValueError("input_ids and both attention masks must be rank-2 tensors")
    if input_ids.shape != attention_mask.shape or input_ids.shape != masked_attention_mask.shape:
        raise ValueError(
            "input_ids, attention_mask, and masked_attention_mask must have identical shapes"
        )
    if input_ids.shape[0] != 1:
        raise ValueError("packed FlexAttention CPR currently requires per-device microbatch size 1")
    if input_ids.shape[1] == 0:
        raise ValueError("packed FlexAttention CPR requires a non-empty sequence")
    if (
        input_ids.device != attention_mask.device
        or input_ids.device != masked_attention_mask.device
    ):
        raise ValueError("input_ids and both attention masks must be on the same device")
    if isinstance(prefix_bucket_size, bool) or not isinstance(prefix_bucket_size, int):
        raise TypeError("prefix_bucket_size must be a positive integer")
    if prefix_bucket_size <= 0:
        raise ValueError("prefix_bucket_size must be a positive integer")
    if not isinstance(validate_mask_values, bool):
        raise TypeError("validate_mask_values must be a boolean")
    if validate_mask_values:
        for name, mask in (
            ("attention_mask", attention_mask),
            ("masked_attention_mask", masked_attention_mask),
        ):
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError(f"{name} must contain only binary 0/1 values")
        if torch.any((attention_mask == 0) & (masked_attention_mask != 0)):
            raise ValueError("masked_attention_mask cannot unmask positions from attention_mask")


def _first_recompute_position(
    attention_mask: torch.Tensor,
    masked_attention_mask: torch.Tensor,
    prefix_bucket_size: int,
) -> tuple[int, int]:
    """Return the exact first newly masked token and its downward bucket."""
    sequence_length = attention_mask.shape[1]
    newly_masked = (attention_mask[0] == 1) & (masked_attention_mask[0] == 0)
    positions = torch.arange(sequence_length, device=attention_mask.device)
    first_masked = torch.where(
        newly_masked,
        positions,
        torch.full_like(positions, sequence_length),
    ).amin()
    prefix_length = int(first_masked.item())
    if prefix_length == sequence_length:
        return prefix_length, sequence_length
    return prefix_length, (prefix_length // prefix_bucket_size) * prefix_bucket_size


def _make_packed_block_mask(
    *,
    token_metadata: torch.Tensor,
    packed_length: int,
    block_size: int,
):
    """Create the exact two-branch sparse mask consumed by FlexAttention."""
    try:
        from torch.nn.attention.flex_attention import create_block_mask
    except (ImportError, AttributeError) as exc:  # pragma: no cover - version guard
        raise RuntimeError("packed CPR requires torch.nn.attention.flex_attention") from exc

    # token_metadata has a bucket-stable shape [1, packed_length, 4]:
    #   0: branch (0=full, 1=masked suffix, 2=filler)
    #   1: original/logical token position
    #   2: whether this packed key is visible in its branch
    #   3: whether a full-branch key belongs to the shared prefix
    #
    # Keeping all sample-specific values in one fixed-shape tensor is important:
    # FlexAttention lifts it as a runtime kernel input, so different S/p values
    # within one packed-length bucket reuse the same compiled Triton graph.
    metadata_width = token_metadata.shape[-1]
    flat_token_metadata = token_metadata.reshape(-1)

    def packed_cpr_mask(batch_idx, _head_idx, query_idx, key_idx):
        def lookup(token_idx, column):
            return _gather_token_metadata(
                flat_token_metadata,
                batch_idx,
                token_idx,
                packed_length=packed_length,
                metadata_width=metadata_width,
                column=column,
            )

        query_branch = lookup(query_idx, 0)
        key_branch = lookup(key_idx, 0)
        query_position = lookup(query_idx, 1)
        key_position = lookup(key_idx, 1)
        key_visible = lookup(key_idx, 2).to(torch.bool)
        key_is_shared_prefix = lookup(key_idx, 3).to(torch.bool)

        query_is_full = query_branch == 0
        key_is_full = key_branch == 0
        full_branch = query_is_full & key_is_full & (key_position <= query_position) & key_visible

        query_is_suffix = query_branch == 1
        key_is_suffix = key_branch == 1
        key_belongs_to_masked_branch = (key_is_full & key_is_shared_prefix) | key_is_suffix
        masked_branch = (
            query_is_suffix
            & key_belongs_to_masked_branch
            & (key_position <= query_position)
            & key_visible
        )
        return full_branch | masked_branch

    return create_block_mask(
        packed_cpr_mask,
        B=1,
        H=None,
        Q_LEN=packed_length,
        KV_LEN=packed_length,
        device=token_metadata.device,
        BLOCK_SIZE=block_size,
    )


def _packed_flex_cpr(
    backbone,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    masked_attention_mask: torch.Tensor,
    *,
    backbone_type,
    backbone_name: str,
    attention_mask_mapping: bool,
    prefix_bucket_size: int = 1,
    block_size: int = 128,
    packed_length_bucket: int = 128,
    kernel_options: Mapping[str, Any] | None = None,
    validate_mask_values: bool = True,
):
    """Return exact full/masked decoder hidden states using one packed traversal.

    Args:
        backbone: A supported decoder backbone (PEFT-injected linears are fine).
        input_ids: One sequence, shape ``[1, S]``.
        attention_mask: Original binary key mask, shape ``[1, S]``.
        masked_attention_mask: Masked-branch binary key mask, shape ``[1, S]``.
        prefix_bucket_size: Downward recomputation bucket, as in cache CPR.
        block_size: FlexAttention sparse mask block size.
        packed_length_bucket: Round the actual packed token count up to this
            multiple, avoiding a Triton recompilation for every dynamic length.
        kernel_options: Optional PyTorch FlexAttention Triton kernel options.
        validate_mask_values: Check binary/subset mask invariants. The trainer
            disables these synchronizing checks because it constructs the
            masked tensor directly from a validated tokenizer attention mask.
    """
    if not isinstance(backbone, backbone_type):
        raise TypeError(
            f"packed FlexAttention CPR requires a {backbone_name} backbone, "
            f"got {type(backbone).__name__}"
        )
    _validate_inputs(
        input_ids,
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size,
        validate_mask_values,
    )
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    if (
        isinstance(packed_length_bucket, bool)
        or not isinstance(packed_length_bucket, int)
        or packed_length_bucket <= 0
    ):
        raise ValueError("packed_length_bucket must be a positive integer")
    if any(
        getattr(layer, "attention_type", "full_attention") != "full_attention"
        for layer in backbone.layers
    ):
        raise NotImplementedError("packed FlexAttention CPR does not support sliding attention")
    if backbone.training and any(
        getattr(layer, "gradient_checkpointing", False) for layer in backbone.layers
    ):
        raise RuntimeError(
            "packed FlexAttention CPR requires training-time gradient checkpointing disabled"
        )
    if backbone.training and float(getattr(backbone.config, "attention_dropout", 0.0)) != 0.0:
        raise RuntimeError("packed FlexAttention CPR requires attention_dropout=0 during training")

    sequence_length = input_ids.shape[1]
    prefix_length, recompute_start = _first_recompute_position(
        attention_mask,
        masked_attention_mask,
        prefix_bucket_size,
    )
    full_tokens = sequence_length
    recomputed_tokens = sequence_length - recompute_start
    stats = {
        "prefix_lengths": [prefix_length],
        "recompute_start_positions": [recompute_start],
        "recomputed_tokens": recomputed_tokens,
        "full_tokens": full_tokens,
        "reuse_fraction": recompute_start / full_tokens,
        "reused_tokens": recompute_start,
        "num_recompute_groups": int(recompute_start < sequence_length),
        "prefix_bucket_size": prefix_bucket_size,
        "packed_tokens": full_tokens + recomputed_tokens,
        "actual_packed_tokens": full_tokens + recomputed_tokens,
        "kernel_packed_tokens": full_tokens,
        "packed_padding_tokens": 0,
        "flex_block_size": block_size,
        "packed_length_bucket": packed_length_bucket,
    }

    # No mask was sampled. Reusing the very same tensor is both exact and the
    # cheapest possible graph; losses from both callers accumulate naturally.
    if recompute_start == sequence_length:
        full_hidden = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        return full_hidden, full_hidden, stats

    actual_packed_input_ids = torch.cat((input_ids, input_ids[:, recompute_start:]), dim=1)
    actual_packed_positions = torch.cat(
        (
            torch.arange(sequence_length, device=input_ids.device),
            torch.arange(recompute_start, sequence_length, device=input_ids.device),
        )
    )
    actual_packed_length = actual_packed_input_ids.shape[1]
    packed_length = (
        (actual_packed_length + packed_length_bucket - 1) // packed_length_bucket
    ) * packed_length_bucket
    packed_padding_tokens = packed_length - actual_packed_length
    if packed_padding_tokens:
        filler_input_ids = input_ids.new_zeros((1, packed_padding_tokens))
        packed_input_ids = torch.cat((actual_packed_input_ids, filler_input_ids), dim=1)
        filler_positions = actual_packed_positions.new_zeros(packed_padding_tokens)
        packed_positions = torch.cat((actual_packed_positions, filler_positions)).unsqueeze(0)
    else:
        packed_input_ids = actual_packed_input_ids
        packed_positions = actual_packed_positions.unsqueeze(0)

    # See _make_packed_block_mask for the metadata schema. Filler tokens have
    # branch id 2 and no visible keys, so they cannot affect either real branch.
    token_metadata = torch.zeros(
        (1, packed_length, 4),
        dtype=torch.long,
        device=input_ids.device,
    )
    token_metadata[:, :, 0] = 2
    token_metadata[0, :sequence_length, 0] = 0
    token_metadata[0, sequence_length:actual_packed_length, 0] = 1
    token_metadata[0, :sequence_length, 1] = torch.arange(
        sequence_length,
        device=input_ids.device,
    )
    token_metadata[0, sequence_length:actual_packed_length, 1] = torch.arange(
        recompute_start,
        sequence_length,
        device=input_ids.device,
    )
    token_metadata[0, :sequence_length, 2] = attention_mask[0]
    token_metadata[0, sequence_length:actual_packed_length, 2] = masked_attention_mask[
        0, recompute_start:
    ]
    token_metadata[0, :recompute_start, 3] = 1

    stats["kernel_packed_tokens"] = packed_length
    stats["packed_padding_tokens"] = packed_padding_tokens
    packed_cache_position = torch.arange(packed_length, device=input_ids.device)
    block_mask = _make_packed_block_mask(
        token_metadata=token_metadata,
        packed_length=packed_length,
        block_size=block_size,
    )

    # Qwen2 uses a per-attention-type mask mapping, while Llama consumes the
    # BlockMask directly. Temporarily selecting FlexAttention leaves the model's
    # projections, RoPE, residuals, norms, MLP, and PEFT adapters untouched.
    previous_attention_implementation = backbone.config._attn_implementation
    backbone.config._attn_implementation = "flex_attention"
    try:
        # Packed training has Q_LEN == KV_LEN. Force the standard Triton
        # attention kernel so PyTorch's short-query decode heuristic is never
        # selected for short examples (that kernel is intended for generation).
        selected_kernel_options = {"FORCE_USE_FLEX_ATTENTION": True}
        if kernel_options is not None:
            selected_kernel_options.update(kernel_options)
        packed_attention_mask = (
            {"full_attention": block_mask} if attention_mask_mapping else block_mask
        )
        packed_hidden = backbone(
            input_ids=packed_input_ids,
            attention_mask=packed_attention_mask,
            position_ids=packed_positions,
            cache_position=packed_cache_position,
            use_cache=False,
            kernel_options=selected_kernel_options,
        ).last_hidden_state
    finally:
        backbone.config._attn_implementation = previous_attention_implementation

    full_hidden = packed_hidden[:, :sequence_length]
    masked_hidden = torch.cat(
        (
            full_hidden[:, :recompute_start],
            packed_hidden[:, sequence_length:actual_packed_length],
        ),
        dim=1,
    )
    return full_hidden, masked_hidden, stats
