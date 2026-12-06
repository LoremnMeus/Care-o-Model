from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

FAMILIES = ("gaussian", "bernoulli", "ordinal", "categorical")


class ConceptObservationHead(nn.Module):
    """按被查询的医学概念选择输出分布，而不是一次吐出固定的全部指标。"""

    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int,
        concept_dim: int,
        num_concepts: int,
        max_ordinal_cuts: int,
        max_categories: int,
    ) -> None:
        super().__init__()
        self.max_ordinal_cuts = max_ordinal_cuts
        self.max_categories = max_categories
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim + latent_dim + concept_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.to_gaussian = nn.Linear(hidden_dim, 2)
        self.to_bernoulli = nn.Linear(hidden_dim, 1)
        self.to_ordinal = nn.Linear(hidden_dim, max_ordinal_cuts)
        self.to_categorical = nn.Linear(hidden_dim, max_categories)
        nn.init.zeros_(self.to_gaussian.weight)
        nn.init.zeros_(self.to_gaussian.bias)
        nn.init.zeros_(self.to_ordinal.weight)
        nn.init.zeros_(self.to_ordinal.bias)
        nn.init.zeros_(self.to_bernoulli.weight)
        nn.init.zeros_(self.to_bernoulli.bias)
        nn.init.zeros_(self.to_categorical.weight)
        nn.init.zeros_(self.to_categorical.bias)
        self.register_buffer("family_of", torch.zeros(num_concepts, dtype=torch.long))
        self.register_buffer("classes_of", torch.ones(num_concepts, dtype=torch.long))

    def load_contract(self, family: dict[str, str], n_classes: dict[str, int], input_index: dict[str, int]) -> None:
        for concept_id, index in input_index.items():
            self.family_of[index] = FAMILIES.index(family[concept_id])
            self.classes_of[index] = n_classes[concept_id]

    def forward(self, features: Tensor, concept_emb: Tensor, time_delta: Tensor) -> Tensor:
        time = time_delta.to(dtype=features.dtype).unsqueeze(-1)
        return self.fuse(torch.cat([features, concept_emb, time], dim=-1))

    def nll(
        self,
        hidden: Tensor,
        stochastic: Tensor,
        concept_emb: Tensor,
        time_delta: Tensor,
        concept_index: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> Tensor:
        fused = self.forward(torch.cat([hidden, stochastic], dim=-1), concept_emb, time_delta)
        per_item = self._per_item_nll(fused, concept_index, target)
        weight = mask.to(dtype=per_item.dtype)
        return (per_item * weight).sum() / weight.sum().clamp(min=1.0)

    def predict(
        self,
        hidden: Tensor,
        stochastic: Tensor,
        concept_emb: Tensor,
        time_delta: Tensor,
        concept_index: Tensor,
    ) -> dict[str, Tensor]:
        fused = self.forward(torch.cat([hidden, stochastic], dim=-1), concept_emb, time_delta)
        mean, log_std = self.to_gaussian(fused).chunk(2, dim=-1)
        return {
            "gaussian_mean": mean.squeeze(-1),
            "gaussian_log_std": log_std.squeeze(-1).clamp(-5.0, 2.0),
            "bernoulli_logits": self.to_bernoulli(fused).squeeze(-1),
            "ordinal_logits": self.to_ordinal(fused),
            "categorical_logits": self.to_categorical(fused),
            "family": self.family_of[concept_index],
            "n_classes": self.classes_of[concept_index],
        }

    def _per_item_nll(self, fused: Tensor, concept_index: Tensor, target: Tensor) -> Tensor:
        family = self.family_of[concept_index]
        n_classes = self.classes_of[concept_index]
        zeros = torch.zeros_like(target)
        mean, log_std = self.to_gaussian(fused).chunk(2, dim=-1)
        gaussian = _gaussian_elements(mean.squeeze(-1), log_std.squeeze(-1), target)
        bernoulli = F.binary_cross_entropy_with_logits(
            self.to_bernoulli(fused).squeeze(-1),
            torch.where(family == 1, target, zeros).clamp(0, 1),
            reduction="none",
        )
        ordinal = _ordinal_elements(
            self.to_ordinal(fused),
            torch.where(family == 2, target, zeros),
            n_classes,
            self.max_ordinal_cuts,
        )
        categorical = _categorical_elements(
            self.to_categorical(fused),
            torch.where(family == 3, target, zeros).clamp(0, self.max_categories - 1),
            n_classes,
        )
        out = gaussian
        out = torch.where(family == 1, bernoulli, out)
        out = torch.where(family == 2, ordinal, out)
        out = torch.where(family == 3, categorical, out)
        return out


def _gaussian_elements(mean: Tensor, log_std: Tensor, target: Tensor) -> Tensor:
    log_std = log_std.clamp(-5.0, 2.0)
    inv_var = torch.exp(-2.0 * log_std)
    return 0.5 * (math.log(2.0 * math.pi) + 2.0 * log_std + (target - mean).square() * inv_var)


def _ordinal_elements(logits: Tensor, target: Tensor, n_classes: Tensor, max_cuts: int) -> Tensor:
    cuts = torch.arange(max_cuts, device=logits.device)
    valid = cuts.unsqueeze(0) < (n_classes - 1).unsqueeze(1)
    binary = target.unsqueeze(-1) > cuts
    losses = F.binary_cross_entropy_with_logits(logits, binary.to(dtype=logits.dtype), reduction="none")
    return (losses * valid.to(dtype=losses.dtype)).sum(dim=-1)


def _categorical_elements(logits: Tensor, target: Tensor, n_classes: Tensor) -> Tensor:
    width = logits.shape[-1]
    allowed = torch.arange(width, device=logits.device).unsqueeze(0) < n_classes.unsqueeze(1)
    masked = logits.masked_fill(~allowed, -1e9)
    return F.cross_entropy(masked, target.long().clamp(min=0), reduction="none")
