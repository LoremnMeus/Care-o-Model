from __future__ import annotations

import torch
from torch import Tensor


def collate_trajectories(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    keys = items[0].keys()
    return {key: torch.stack([item[key] for item in items], dim=0) for key in keys}
