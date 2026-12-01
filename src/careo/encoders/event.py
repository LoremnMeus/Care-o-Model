from __future__ import annotations

import torch
from torch import Tensor, nn


class EventEncoder(nn.Module):
    """真实临床过程事件的嵌入。present=0 时输出精确为 0，不能拿预测类别冒充事件。"""

    def __init__(
        self,
        num_stages: int,
        num_transitions: int,
        num_dispositions: int,
        num_reasons: int,
        out_dim: int,
    ) -> None:
        super().__init__()
        self.stage = nn.Embedding(num_stages, out_dim)
        self.transition = nn.Embedding(num_transitions, out_dim)
        self.disposition = nn.Embedding(num_dispositions, out_dim)
        self.reason = nn.Embedding(num_reasons, out_dim)
        self.proj = nn.Sequential(
            nn.Linear(out_dim, out_dim),
            nn.SiLU(),
            nn.LayerNorm(out_dim),
        )

    def forward(
        self,
        stage: Tensor,
        transition: Tensor,
        disposition: Tensor,
        reason: Tensor,
        present: Tensor,
    ) -> Tensor:
        hidden = (
            self.stage(stage)
            + self.transition(transition)
            + self.disposition(disposition)
            + self.reason(reason)
        )
        return self.proj(hidden) * present.to(dtype=torch.float32).unsqueeze(-1)
