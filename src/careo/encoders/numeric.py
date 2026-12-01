from __future__ import annotations

import torch
from torch import Tensor, nn


class NumericEncoder(nn.Module):
    """单项医学指标：概念、数值、单位、时间、状态、来源分开嵌入后再相加。

    未询问、否认、未检查、正常和结果未回是不同的 status id。数值缺失时不把原始值
    送进 value MLP，只保留 value_defined 标志，避免和“测得为 0”混淆。
    """

    def __init__(
        self,
        num_concepts: int,
        num_units: int,
        num_statuses: int,
        num_provenances: int,
        out_dim: int = 512,
    ) -> None:
        super().__init__()
        self.concept = nn.Embedding(num_concepts, out_dim)
        self.unit = nn.Embedding(num_units, out_dim)
        self.status = nn.Embedding(num_statuses, out_dim)
        self.provenance = nn.Embedding(num_provenances, out_dim)
        self.value_mlp = nn.Sequential(
            nn.Linear(2, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.time_mlp = nn.Sequential(
            nn.Linear(1, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.out_norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        concept_id: Tensor,
        value: Tensor,
        unit_id: Tensor,
        time_delta: Tensor,
        status_id: Tensor,
        provenance_id: Tensor,
        value_defined: Tensor,
    ) -> Tensor:
        defined = value_defined.to(dtype=torch.float32)
        numeric = value.to(dtype=torch.float32) * defined
        delta = time_delta.to(dtype=torch.float32)
        value_embed = self.value_mlp(torch.stack([numeric, defined], dim=-1))
        time_embed = self.time_mlp(delta.unsqueeze(-1))
        hidden = (
            self.concept(concept_id)
            + value_embed
            + self.unit(unit_id)
            + time_embed
            + self.status(status_id)
            + self.provenance(provenance_id)
        )
        return self.out_norm(hidden)
