from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class LatentState:
    deterministic: Tensor
    stochastic: Tensor

    @property
    def features(self) -> Tensor:
        return torch.cat([self.deterministic, self.stochastic], dim=-1)

    def detach(self) -> "LatentState":
        return LatentState(self.deterministic.detach(), self.stochastic.detach())

    def repeat_batch(self, repeats: int) -> "LatentState":
        pad = (repeats,) + (1,) * (self.deterministic.ndim - 1)
        return LatentState(self.deterministic.repeat(*pad), self.stochastic.repeat(*pad))

    def expand_queries(self, queries: int) -> "LatentState":
        batch = self.deterministic.shape[0]
        deterministic = self.deterministic[:, None, :].expand(batch, queries, -1)
        stochastic = self.stochastic[:, None, :].expand(batch, queries, -1)
        return LatentState(
            deterministic.reshape(batch * queries, -1),
            stochastic.reshape(batch * queries, -1),
        )


@dataclass(frozen=True)
class DualWorldState:
    patient: LatentState
    clinical: LatentState
