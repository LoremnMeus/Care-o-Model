from __future__ import annotations

import torch
from torch import Tensor, nn


class ActionEncoder(nn.Module):
    def __init__(self, num_types: int, num_targets: int, out_dim: int = 128) -> None:
        super().__init__()
        self.kind = nn.Embedding(num_types, out_dim)
        self.target = nn.Embedding(num_targets, out_dim)
        self.time_proj = nn.Linear(1, out_dim)
        self.proj = nn.Sequential(nn.SiLU(), nn.LayerNorm(out_dim))

    def forward(self, action_type: Tensor, target: Tensor, time_horizon: Tensor) -> Tensor:
        time_embed = self.time_proj(time_horizon.to(dtype=torch.float32).unsqueeze(-1))
        return self.proj(self.kind(action_type) + self.target(target) + time_embed)


class ResourceEncoder(nn.Module):
    def __init__(self, num_resources: int, out_dim: int = 128) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_resources, out_dim)

    def forward(self, resource_id: Tensor) -> Tensor:
        return self.embedding(resource_id)
