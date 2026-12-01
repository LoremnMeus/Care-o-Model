from __future__ import annotations

from torch import Tensor, nn


class TransitionHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_stages: int,
        num_transitions: int,
        num_dispositions: int,
        num_reasons: int,
    ) -> None:
        super().__init__()
        self.stage = nn.Linear(in_dim, num_stages)
        self.transition = nn.Linear(in_dim, num_transitions)
        self.disposition = nn.Linear(in_dim, num_dispositions)
        self.reason = nn.Linear(in_dim, num_reasons)

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        return {
            "stage": self.stage(features),
            "transition": self.transition(features),
            "disposition": self.disposition(features),
            "reason": self.reason(features),
        }
