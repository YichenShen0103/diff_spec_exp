from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch


@dataclass
class ModelForwardOutput:
    logits: torch.FloatTensor
    present: Optional[list[tuple[torch.Tensor, torch.Tensor]]]


@dataclass
class KVCache:
    """Layerwise rotated keys and values in the same order as attention mask columns."""

    layers: list[tuple[torch.Tensor, torch.Tensor]]
    positions: torch.LongTensor

    @staticmethod
    def from_present(
        present: list[tuple[torch.Tensor, torch.Tensor]],
        rows: list[int] | torch.LongTensor,
        positions: list[int] | torch.LongTensor,
    ) -> "KVCache":
        row_indices = torch.as_tensor(rows, dtype=torch.long, device=present[0][0].device)
        position_ids = torch.as_tensor(positions, dtype=torch.long, device="cpu")
        if row_indices.numel() != position_ids.numel():
            raise ValueError("Cache rows and position count must match")
        cached_layers = [
            (key.index_select(-2, row_indices), value.index_select(-2, row_indices))
            for key, value in present
        ]
        return KVCache(cached_layers, position_ids)

    def concat(self, other: "KVCache") -> "KVCache":
        if len(self.layers) != len(other.layers):
            raise ValueError("Cannot concatenate caches with different layer counts")
        layers = [
            (torch.cat((key_a, key_b), dim=-2), torch.cat((value_a, value_b), dim=-2))
            for (key_a, value_a), (key_b, value_b) in zip(self.layers, other.layers)
        ]
        return KVCache(layers, torch.cat((self.positions, other.positions)))

    def __len__(self) -> int:
        return self.positions.numel()


def model_forward(
    model: Any,
    input_ids: torch.LongTensor,
    position_ids: torch.LongTensor,
    attn_mask: Optional[torch.BoolTensor],
    past_kv: Optional[KVCache],
    use_cache: bool,
    logits_rows: torch.LongTensor,
    *, reuse_mask_bias: bool = False, reuse_rope: bool = False,
) -> ModelForwardOutput:
    """Run the patched LLaDA model using the decoding engine's stable forward contract."""
    if input_ids.ndim != 2 or position_ids.shape != input_ids.shape:
        raise ValueError("input_ids and position_ids must both have shape [1, Q]")
    if input_ids.shape[0] != 1 or logits_rows.ndim != 1:
        raise ValueError("M1 supports batch size one and one-dimensional logits_rows")
    if attn_mask is not None:
        past_length = 0 if past_kv is None else len(past_kv)
        expected = (1, 1, input_ids.shape[1], past_length + input_ids.shape[1])
        if attn_mask.dtype != torch.bool or tuple(attn_mask.shape) != expected:
            raise ValueError(f"attn_mask must be boolean with shape {expected}")

    backbone = getattr(model, "model", model)
    options = {}
    if (reuse_mask_bias or reuse_rope) and getattr(backbone, "supports_forward_reuse", False):
        options.update(reuse_mask_bias=reuse_mask_bias, reuse_rope=reuse_rope)
    output = backbone(
        **options,
        input_ids=input_ids,
        position_ids=position_ids,
        attn_mask=attn_mask,
        past_key_values=None if past_kv is None else past_kv.layers,
        use_cache=use_cache,
        logits_rows=logits_rows,
    )
    return ModelForwardOutput(
        logits=output.logits,
        present=output.attn_key_values if use_cache else None,
    )
