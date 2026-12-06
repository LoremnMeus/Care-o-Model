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
        calibrate: bool = False,
        ordinal_likelihood: str = "cumulative",
    ) -> None:
        super().__init__()
        self.max_ordinal_cuts = max_ordinal_cuts
        self.max_categories = max_categories
        self.gaussian_scale = nn.Parameter(torch.ones(num_concepts)) if calibrate else None
        self.gaussian_bias = nn.Parameter(torch.zeros(num_concepts)) if calibrate else None
        self.gaussian_log_std_shift = nn.Parameter(torch.zeros(num_concepts)) if calibrate else None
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
        if ordinal_likelihood not in {"cumulative", "class"}:
            raise ValueError(f"未知有序似然: {ordinal_likelihood}")
        self.ordinal_likelihood = ordinal_likelihood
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
        total, count = self.nll_total(
            hidden, stochastic, concept_emb, time_delta, concept_index, target, mask
        )
        return total / count.clamp(min=1.0)

    def nll_total(
        self,
        hidden: Tensor,
        stochastic: Tensor,
        concept_emb: Tensor,
        time_delta: Tensor,
        concept_index: Tensor,
        target: Tensor,
        mask: Tensor,
    ) -> tuple[Tensor, Tensor]:
        fused = self.forward(torch.cat([hidden, stochastic], dim=-1), concept_emb, time_delta)
        per_item = self._per_item_nll(fused, concept_index, target)
        weight = mask.to(dtype=per_item.dtype)
        return (per_item * weight).sum(), weight.sum()

    def predict(
        self,
        hidden: Tensor,
        stochastic: Tensor,
        concept_emb: Tensor,
        time_delta: Tensor,
        concept_index: Tensor,
    ) -> dict[str, Tensor]:
        fused = self.forward(torch.cat([hidden, stochastic], dim=-1), concept_emb, time_delta)
        mean, log_std = self._gaussian_params(fused, concept_index)
        return {
            "gaussian_mean": mean,
            "gaussian_log_std": log_std.clamp(-5.0, 2.0),
            "bernoulli_logits": self.to_bernoulli(fused).squeeze(-1),
            "ordinal_logits": self._ordinal_logits(fused),
            "categorical_logits": self.to_categorical(fused),
            "family": self.family_of[concept_index],
            "n_classes": self.classes_of[concept_index],
        }

    def _per_item_nll(self, fused: Tensor, concept_index: Tensor, target: Tensor) -> Tensor:
        family = self.family_of[concept_index]
        n_classes = self.classes_of[concept_index]
        zeros = torch.zeros_like(target)
        mean, log_std = self._gaussian_params(fused, concept_index)
        gaussian = _gaussian_elements(mean, log_std, target)
        bernoulli = F.binary_cross_entropy_with_logits(
            self.to_bernoulli(fused).squeeze(-1),
            torch.where(family == 1, target, zeros).clamp(0, 1),
            reduction="none",
        )
        ordinal_target = torch.where(family == 2, target, zeros)
        if self.ordinal_likelihood == "class":
            ordinal = -ordinal_class_log_prob(self.to_ordinal(fused), ordinal_target, n_classes)
        else:
            ordinal = _ordinal_elements(
                self.to_ordinal(fused),
                ordinal_target,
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

    def _gaussian_params(self, fused: Tensor, concept_index: Tensor) -> tuple[Tensor, Tensor]:
        mean, log_std = self.to_gaussian(fused).chunk(2, dim=-1)
        mean = mean.squeeze(-1)
        log_std = log_std.squeeze(-1)
        if self.gaussian_scale is None:
            return mean, log_std
        scale = self.gaussian_scale[concept_index]
        return scale * mean + self.gaussian_bias[concept_index], log_std + self.gaussian_log_std_shift[concept_index]

    def _ordinal_logits(self, fused: Tensor) -> Tensor:
        raw = self.to_ordinal(fused)
        if self.ordinal_likelihood == "class":
            return monotone_ordinal_logits(raw)
        return raw


def build_concept_head(contract, model_cfg: dict) -> ConceptObservationHead:
    representation = model_cfg["representation"]
    patient = model_cfg["patient_world"]
    ordinal_cuts = [
        contract.classes_of(concept_id) - 1
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "ordinal"
    ]
    categories = [
        contract.classes_of(concept_id)
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "categorical"
    ]
    head = ConceptObservationHead(
        hidden_dim=patient["hidden_dim"],
        latent_dim=patient["latent_dim"],
        concept_dim=representation["evidence_dim"],
        num_concepts=representation["num_concepts"],
        max_ordinal_cuts=max(ordinal_cuts, default=1),
        max_categories=max(categories, default=2),
        calibrate=model_cfg["observation"].get("calibration") == "concept",
        ordinal_likelihood=str(model_cfg["observation"].get("ordinal_likelihood", "cumulative")),
    )
    head.load_contract(contract.family, contract.n_classes, contract.input_index)
    return head


def ordinal_class_log_prob(raw: Tensor, target: Tensor, n_classes: Tensor) -> Tensor:
    """有序分类的真实类别对数概率。只使用该概念自己的前 n-1 个单调阈值。"""
    logits = monotone_ordinal_logits(raw).float()
    log_gt = F.logsigmoid(logits)
    log_le = F.logsigmoid(-logits)
    max_cuts = raw.shape[-1]
    chosen = target.long().clamp(min=0)
    width = n_classes.long().clamp(min=2)
    first = chosen == 0
    last = chosen == (width - 1)
    prev_index = (chosen - 1).clamp(0, max_cuts - 1)
    next_index = chosen.clamp(0, max_cuts - 1)
    log_prev = log_gt.gather(1, prev_index.unsqueeze(1)).squeeze(1)
    log_next = log_gt.gather(1, next_index.unsqueeze(1)).squeeze(1)
    # 相邻阈值重合时类别概率为 0，log1p(-1) 的梯度无定义。保底间距让这项损失保持有限。
    gap = (log_prev - log_next).clamp(min=1e-4)
    log_mid = log_prev + torch.log1p(-torch.exp(-gap))
    log_prob = torch.where(last, log_prev, log_mid)
    return torch.where(first, log_le[:, 0], log_prob)


def monotone_ordinal_logits(raw: Tensor) -> Tensor:
    """把自由参数变成严格递减的累积阈值。"""
    first = raw[..., :1]
    if raw.shape[-1] == 1:
        return first
    decrement = torch.nn.functional.softplus(raw[..., 1:]).cumsum(dim=-1)
    return torch.cat([first, first - decrement], dim=-1)


def _gaussian_elements(mean: Tensor, log_std: Tensor, target: Tensor) -> Tensor:
    mean = mean.float()
    log_std = log_std.float()
    target = target.float()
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
