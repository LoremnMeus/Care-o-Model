from __future__ import annotations

import torch
from torch import Tensor


def collate_trajectories(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    keys = items[0].keys()
    return {key: torch.stack([item[key] for item in items], dim=0) for key in keys}


def collate_observation_sets(items: list[dict[str, Tensor]]) -> dict[str, Tensor]:
    """把不等长的一次访视观察补到同一宽度。补出来的位置 padding_mask 为 0。"""
    if not items:
        raise ValueError("空的观察批次")
    width = max(int(item["concept_id"].shape[0]) for item in items)
    integer_keys = ("concept_id", "unit_id", "status_id", "provenance_id")
    float_keys = ("value", "time_delta", "value_defined", "padding_mask")
    batch: dict[str, Tensor] = {
        key: torch.zeros(len(items), width, dtype=torch.long) for key in integer_keys
    }
    batch.update({key: torch.zeros(len(items), width, dtype=torch.float32) for key in float_keys})
    for row, item in enumerate(items):
        length = int(item["concept_id"].shape[0])
        if length == 0:
            continue
        for key in integer_keys + float_keys:
            batch[key][row, :length] = item[key]
    return batch
