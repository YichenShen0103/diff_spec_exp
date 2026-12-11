from __future__ import annotations

from dataclasses import dataclass

import torch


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
        position_ids = torch.as_tensor(positions, dtype=torch.long, device=row_indices.device)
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
