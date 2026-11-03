"""Packed FlexAttention causal-prefix reuse for Qwen2 decoder backbones."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch

from .cpr import _packed_flex_cpr


def qwen2_packed_flex_cpr(
    backbone,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    masked_attention_mask: torch.Tensor,
    *,
    prefix_bucket_size: int = 1,
    block_size: int = 128,
    packed_length_bucket: int = 128,
    kernel_options: Mapping[str, Any] | None = None,
    validate_mask_values: bool = True,
):
    """Return exact full/masked Qwen2 hidden states using one packed traversal."""
    try:
        from transformers.models.qwen2.modeling_qwen2 import Qwen2Model
    except ImportError as exc:  # pragma: no cover - pinned dependency guard
        raise RuntimeError("packed CPR requires Transformers with Qwen2Model") from exc

    return _packed_flex_cpr(
        backbone,
        input_ids,
        attention_mask,
        masked_attention_mask,
        backbone_type=Qwen2Model,
        backbone_name="Qwen2Model",
        attention_mask_mapping=True,
        prefix_bucket_size=prefix_bucket_size,
        block_size=block_size,
        packed_length_bucket=packed_length_bucket,
        kernel_options=kernel_options,
        validate_mask_values=validate_mask_values,
    )
