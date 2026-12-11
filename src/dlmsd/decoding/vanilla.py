from __future__ import annotations

import torch


def choose_commits(
    token_ids: torch.Tensor,
    confidence: torch.Tensor,
    rule: str,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose local unresolved indices and predicted ids for one active block."""
    if confidence.numel() == 0:
        raise ValueError("Cannot decode a block without unresolved positions")
    best = torch.argmax(confidence)
    if rule == "vanilla_top1":
        selected = best.reshape(1)
    elif rule == "threshold":
        selected = torch.nonzero(confidence >= threshold, as_tuple=False).flatten()
        if not torch.any(selected == best):
            selected = torch.cat((best.reshape(1), selected))
        selected = torch.unique(selected, sorted=True)
    else:
        raise ValueError(f"Unknown base decoding rule {rule!r}")
    return selected, token_ids.index_select(0, selected)
