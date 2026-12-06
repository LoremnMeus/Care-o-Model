from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from careo.data.real_batch import VisitBatcher
from careo.data.visit_sequences import SequenceIndex, adjacent_pairs
from careo.models.heads.concept_observation import (
    _categorical_elements,
    _gaussian_elements,
    _ordinal_elements,
    ordinal_class_log_prob,
)
from careo.models.time_encoding import elapsed_units


class VisitForecaster(nn.Module):
    """用上一访视或一条 GRU 历史预测下一次访视。不使用患者世界模型。"""

    def __init__(
        self,
        n_concepts: int,
        hidden: int,
        mode: str,
        max_ordinal_cuts: int,
        max_categories: int,
    ) -> None:
        super().__init__()
        if mode not in {"mlp", "gru"}:
            raise ValueError(f"未知预测基线: {mode}")
        self.mode = mode
        self.n_concepts = n_concepts
        in_dim = n_concepts * 2 + 1
        if mode == "gru":
            self.rnn = nn.GRU(in_dim, hidden, batch_first=True)
            feature_dim = hidden + 1
        else:
            self.mlp = nn.Sequential(
                nn.Linear(in_dim + 1, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )
            feature_dim = hidden
        self.concept = nn.Embedding(n_concepts, 32)
        head_dim = feature_dim + 32
        self.to_gaussian = nn.Linear(head_dim, 2)
        self.to_bernoulli = nn.Linear(head_dim, 1)
        self.to_ordinal = nn.Linear(head_dim, max_ordinal_cuts)
        self.to_categorical = nn.Linear(head_dim, max_categories)
        self.max_ordinal_cuts = max_ordinal_cuts
        self.max_categories = max_categories

    def predict(self, history: Tensor, upcoming: Tensor, concept: Tensor) -> dict[str, Tensor]:
        """history 是 [批量, 访视, 特征]，upcoming 是到目标访视的间隔尺度。"""
        gap = upcoming.to(dtype=history.dtype)
        if self.mode == "gru":
            output, _hidden = self.rnn(history)
            features = torch.cat([output[:, -1, :], gap.unsqueeze(-1)], dim=-1)
        else:
            features = self.mlp(torch.cat([history[:, -1, :], gap.unsqueeze(-1)], dim=-1))
        return self._distribute(features, concept)

    def _distribute(self, features: Tensor, concept: Tensor) -> dict[str, Tensor]:
        queries = concept.shape[1]
        expanded = features[:, None, :].expand(-1, queries, -1)
        joined = torch.cat([expanded, self.concept(concept)], dim=-1)
        flat = joined.reshape(-1, joined.shape[-1])
        mean, log_std = self.to_gaussian(flat).chunk(2, dim=-1)
        return {
            "gaussian_mean": mean.squeeze(-1),
            "gaussian_log_std": log_std.squeeze(-1),
            "bernoulli_logits": self.to_bernoulli(flat).squeeze(-1),
            "ordinal_logits": self.to_ordinal(flat),
            "categorical_logits": self.to_categorical(flat),
        }


class StateLinearProbe(nn.Module):
    """冻结患者状态之后的线性读出。概念嵌入来自已经训练的编码器，本身不更新。"""

    def __init__(self, state_dim: int, concept_dim: int, max_ordinal_cuts: int, max_categories: int) -> None:
        super().__init__()
        width = state_dim + concept_dim + 1
        self.to_gaussian = nn.Linear(width, 2)
        self.to_bernoulli = nn.Linear(width, 1)
        self.to_ordinal = nn.Linear(width, max_ordinal_cuts)
        self.to_categorical = nn.Linear(width, max_categories)
        self.max_ordinal_cuts = max_ordinal_cuts
        self.max_categories = max_categories

    def predict(self, state: Tensor, concept_emb: Tensor, time_delta: Tensor) -> dict[str, Tensor]:
        features = torch.cat([state, concept_emb, time_delta.to(dtype=state.dtype).unsqueeze(-1)], dim=-1)
        mean, log_std = self.to_gaussian(features).chunk(2, dim=-1)
        return {
            "gaussian_mean": mean.squeeze(-1),
            "gaussian_log_std": log_std.squeeze(-1),
            "bernoulli_logits": self.to_bernoulli(features).squeeze(-1),
            "ordinal_logits": self.to_ordinal(features),
            "categorical_logits": self.to_categorical(features),
        }


def prediction_nll(
    prediction: dict[str, Tensor],
    concept: Tensor,
    target: Tensor,
    mask: Tensor,
    family: Tensor,
    n_classes: Tensor,
    *,
    ordinal_likelihood: str = "cumulative",
    max_ordinal_cuts: int,
    max_categories: int,
) -> Tensor:
    flat_concept = concept.reshape(-1)
    flat_target = target.reshape(-1)
    chosen_family = family[flat_concept]
    chosen_classes = n_classes[flat_concept]
    zeros = torch.zeros_like(flat_target)
    gaussian = _gaussian_elements(prediction["gaussian_mean"], prediction["gaussian_log_std"], flat_target)
    bernoulli = torch.nn.functional.binary_cross_entropy_with_logits(
        prediction["bernoulli_logits"],
        torch.where(chosen_family == 1, flat_target, zeros).clamp(0, 1),
        reduction="none",
    )
    ordinal_target = torch.where(chosen_family == 2, flat_target, zeros)
    if ordinal_likelihood == "class":
        ordinal = -ordinal_class_log_prob(prediction["ordinal_logits"], ordinal_target, chosen_classes)
    else:
        ordinal = _ordinal_elements(prediction["ordinal_logits"], ordinal_target, chosen_classes, max_ordinal_cuts)
    categorical = _categorical_elements(
        prediction["categorical_logits"],
        torch.where(chosen_family == 3, flat_target, zeros).clamp(0, max_categories - 1),
        chosen_classes,
    )
    per_item = gaussian
    per_item = torch.where(chosen_family == 1, bernoulli, per_item)
    per_item = torch.where(chosen_family == 2, ordinal, per_item)
    per_item = torch.where(chosen_family == 3, categorical, per_item)
    weight = mask.reshape(-1).to(dtype=per_item.dtype)
    return (per_item * weight).sum() / weight.sum().clamp(min=1.0)


def visit_matrix(batcher: VisitBatcher, rows: np.ndarray, elapsed_days: np.ndarray) -> np.ndarray:
    values = batcher.model_values[rows].astype(np.float32, copy=False)
    flags = batcher.observed[rows].astype(np.float32)
    gap = elapsed_units(torch.tensor(np.asarray(elapsed_days), dtype=torch.float32)).numpy()
    return np.concatenate([values, flags, gap.reshape(-1, 1)], axis=1).astype(np.float32)


def fit_carry_forward(batcher: VisitBatcher, index: SequenceIndex) -> dict:
    """最近一次观测的概率版本：连续值沿用上次测量，离散值使用训练集上的条件频数。"""
    previous, following, _gaps = adjacent_pairs(index, "train")
    gaussian = {}
    discrete = {}
    for concept_id in batcher.contract.target_ids:
        column = batcher.contract.input_index[concept_id]
        family = batcher.contract.family_of(concept_id)
        next_observed = batcher.observed[following, column]
        if family == "gaussian":
            prediction = np.where(batcher.observed[previous, column], batcher.model_values[previous, column], 0.0)
            residual = batcher.model_values[following, column][next_observed] - prediction[next_observed]
            deviation = float(residual.std()) if residual.size > 1 else 1.0
            gaussian[concept_id] = max(deviation, 1e-3)
            continue
        width = batcher.contract.classes_of(concept_id)
        levels = batcher.levels[following, column]
        source = np.where(batcher.observed[previous, column], batcher.levels[previous, column], -1)
        table = np.ones((width + 1, width), dtype=np.float64)
        valid = next_observed & (levels >= 0)
        prev_index = np.clip(source[valid], -1, width - 1) + 1
        np.add.at(table, (prev_index, levels[valid]), 1.0)
        table /= table.sum(axis=1, keepdims=True)
        discrete[concept_id] = table
    return {"gaussian_std": gaussian, "discrete": discrete}


def carry_forward_nll(batcher: VisitBatcher, fitted: dict, previous: np.ndarray, following: np.ndarray) -> dict[str, float]:
    total = 0.0
    count = 0
    gaussian_total = 0.0
    gaussian_count = 0
    covered = 0.0
    for concept_id in batcher.contract.target_ids:
        column = batcher.contract.input_index[concept_id]
        family = batcher.contract.family_of(concept_id)
        observed = batcher.observed[following, column]
        if not observed.any():
            continue
        if family == "gaussian":
            prediction = np.where(batcher.observed[previous, column], batcher.model_values[previous, column], 0.0)
            target = batcher.model_values[following, column]
            deviation = fitted["gaussian_std"][concept_id]
            residual = target[observed] - prediction[observed]
            nll = 0.5 * (
                math.log(2.0 * math.pi) + 2.0 * math.log(deviation) + (residual / deviation) ** 2
            )
            gaussian_total += float(nll.sum())
            gaussian_count += int(nll.size)
            covered += float(np.sum(np.abs(residual) <= 1.6448536269514722 * deviation))
            total += float(nll.sum())
            count += int(nll.size)
            continue
        table = fitted["discrete"][concept_id]
        source = np.where(batcher.observed[previous, column], batcher.levels[previous, column], -1)
        levels = batcher.levels[following, column]
        valid = observed & (levels >= 0)
        prev_index = np.clip(source[valid], -1, table.shape[0] - 2) + 1
        probability = table[prev_index, levels[valid]]
        total += float((-np.log(np.clip(probability, 1e-8, None))).sum())
        count += int(probability.size)
    return {
        "mixed_nll": total / max(count, 1),
        "gaussian_nll": gaussian_total / max(gaussian_count, 1),
        "gaussian_coverage90": covered / max(gaussian_count, 1),
        "n": count,
        "gaussian_n": gaussian_count,
    }
