from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from careo.data.preparation.normalizer import ConceptNormalizer
from careo.data.real_batch import VisitBatcher
class RunningScore:
    def __init__(self) -> None:
        self.n = 0
        self.n_nonfinite = 0
        self.nll = 0.0
        self.n_error = 0
        self.abs_error = 0.0
        self.sq_error = 0.0
        self.n_cover = 0
        self.coverage = 0.0
        self.n_brier = 0
        self.brier = 0.0
        self.n_correct = 0
        self.correct = 0.0
        self.scores: list[float] = []
        self.labels: list[int] = []

    def add(
        self,
        *,
        nll: float,
        abs_error: float | None = None,
        sq_error: float | None = None,
        covered: bool | None = None,
        brier: float | None = None,
        correct: bool | None = None,
        positive_score: float | None = None,
        positive_label: int | None = None,
        failed: bool = False,
    ) -> None:
        self.n += 1
        if failed:
            self.n_nonfinite += 1
            return
        self.nll += nll
        if abs_error is not None:
            self.n_error += 1
            self.abs_error += abs_error
            self.sq_error += float(sq_error)
        if covered is not None:
            self.n_cover += 1
            self.coverage += float(covered)
        if brier is not None:
            self.n_brier += 1
            self.brier += brier
        if correct is not None:
            self.n_correct += 1
            self.correct += float(correct)
        if positive_score is not None and positive_label is not None:
            self.scores.append(float(positive_score))
            self.labels.append(int(positive_label))

    def export(self) -> dict:
        if self.n == 0:
            return {"n": 0}
        scored = self.n - self.n_nonfinite
        payload = {
            "n": self.n,
            "n_nonfinite": self.n_nonfinite,
            "nll": self.nll / scored if scored else None,
        }
        if self.n_error:
            payload["mae"] = self.abs_error / self.n_error
            payload["rmse"] = math.sqrt(self.sq_error / self.n_error)
        if self.n_cover:
            payload["coverage90"] = self.coverage / self.n_cover
        if self.n_brier:
            payload["brier"] = self.brier / self.n_brier
        if self.n_correct:
            payload["accuracy"] = self.correct / self.n_correct
        if self.labels:
            labels = np.array(self.labels)
            scores = np.array(self.scores)
            payload["auroc"] = _auroc(labels, scores)
            payload["auprc"] = _auprc(labels, scores)
        return payload


class TabularPredictor(nn.Module):
    """用可见数值和是否测到的标志预测被遮住的概念。"""

    def __init__(
        self,
        n_concepts: int,
        hidden: int,
        n_gaussian: int,
        n_ordinal: int,
        n_categorical: int,
        max_ordinal_cuts: int,
        max_categories: int,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_concepts * 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.to_gaussian = nn.Linear(hidden, max(n_gaussian, 1) * 2)
        self.to_ordinal = nn.Linear(hidden, max(n_ordinal, 1) * max_ordinal_cuts)
        self.to_categorical = nn.Linear(hidden, max(n_categorical, 1) * max_categories)
        self.max_ordinal_cuts = max_ordinal_cuts
        self.max_categories = max_categories
        self.n_gaussian = n_gaussian
        self.n_ordinal = n_ordinal
        self.n_categorical = n_categorical
        for layer in (self.to_gaussian, self.to_ordinal, self.to_categorical):
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features: Tensor) -> dict[str, Tensor]:
        hidden = self.net(features)
        if self.n_gaussian:
            packed = self.to_gaussian(hidden).reshape(features.shape[0], self.n_gaussian, 2)
            mean = packed[:, :, 0]
            log_std = packed[:, :, 1].clamp(-5.0, 2.0)
        else:
            mean = hidden[:, :0]
            log_std = hidden[:, :0]
        ordinal = self.to_ordinal(hidden).reshape(features.shape[0], -1, self.max_ordinal_cuts)
        categorical = self.to_categorical(hidden).reshape(features.shape[0], -1, self.max_categories)
        return {
            "mean": mean,
            "log_std": log_std,
            "ordinal": ordinal[:, : self.n_ordinal],
            "categorical": categorical[:, : self.n_categorical],
        }


def visible_matrix(batch: dict[str, Tensor], n_concepts: int) -> Tensor:
    values = torch.zeros(batch["token_concept"].shape[0], n_concepts, dtype=torch.float32)
    flags = torch.zeros_like(values)
    mask = batch["token_mask"]
    concept = batch["token_concept"].clamp(0, n_concepts - 1)
    values.scatter_add_(1, concept, batch["token_value"] * mask.to(dtype=torch.float32))
    flags.scatter_add_(1, concept, mask.to(dtype=torch.float32))
    return torch.cat([values, flags], dim=-1)


def fit_population(batcher: VisitBatcher) -> dict:
    train = batcher.store.rows("train")
    gaussian = {}
    discrete = {}
    for concept_id in batcher.contract.target_ids:
        column = batcher.contract.input_index[concept_id]
        family = batcher.contract.family_of(concept_id)
        if family == "gaussian":
            gaussian[concept_id] = {"mean": 0.0, "std": 1.0}
            continue
        levels = batcher.store.levels[train, column]
        seen = batcher.observed[train, column]
        counts = np.bincount(levels[seen].astype(np.int64), minlength=batcher.contract.classes_of(concept_id))
        discrete[concept_id] = (counts.astype(np.float64) + 1.0)
        discrete[concept_id] /= discrete[concept_id].sum()
    return {"gaussian": gaussian, "discrete": discrete}


def fit_conditional(batcher: VisitBatcher, minimum: int = 30) -> dict:
    population_discrete = fit_population(batcher)["discrete"]
    train = np.flatnonzero(batcher.store.rows("train"))
    groups = _group_index(batcher, train)
    tables: dict[str, list[dict]] = {}
    for concept_id in batcher.contract.target_ids:
        column = batcher.contract.input_index[concept_id]
        family = batcher.contract.family_of(concept_id)
        tables[concept_id] = []
        for group in range(8):
            chosen = train[groups == group]
            seen = batcher.observed[chosen, column]
            picked = chosen[seen]
            if family == "gaussian":
                column_values = batcher.normalized[picked, column]
                column_values = column_values[np.isfinite(column_values)]
                if column_values.size < minimum:
                    tables[concept_id].append({"mean": 0.0, "std": 1.0, "n": int(column_values.size)})
                else:
                    tables[concept_id].append(
                        {
                            "mean": float(column_values.mean()),
                            "std": max(float(column_values.std()), 1e-3),
                            "n": int(column_values.size),
                        }
                    )
            else:
                counts = np.bincount(
                    batcher.store.levels[picked, column].astype(np.int64),
                    minlength=batcher.contract.classes_of(concept_id),
                ).astype(np.float64)
                observed_count = int(counts.sum())
                if observed_count < minimum:
                    probs = population_discrete[concept_id].copy()
                else:
                    counts += 1.0
                    probs = counts / counts.sum()
                tables[concept_id].append({"probs": probs, "n": observed_count})
    return tables


def group_of_rows(batcher: VisitBatcher, rows: np.ndarray) -> np.ndarray:
    return _group_index(batcher, rows)


def _group_index(batcher: VisitBatcher, rows: np.ndarray) -> np.ndarray:
    age_column = batcher.contract.input_index["age_years"]
    sex_column = batcher.contract.input_index["sex"]
    age = batcher.store.values[rows, age_column]
    sex = batcher.store.levels[rows, sex_column]
    bins = np.digitize(np.nan_to_num(age, nan=-1.0), [40.0, 50.0, 60.0])
    missing = ~np.isfinite(age) | (sex < 0)
    group = sex.astype(np.int64) * 4 + bins.astype(np.int64)
    group[missing] = -1
    return group


def gaussian_nll(mean: float, std: float, target: float) -> float:
    std = max(std, 1e-6)
    return 0.5 * (math.log(2.0 * math.pi) + 2.0 * math.log(std) + ((target - mean) / std) ** 2)


def population_gaussian_nll(target: float) -> float:
    return gaussian_nll(0.0, 1.0, target)


def score_gaussian(
    bucket: RunningScore,
    *,
    mean: float,
    std: float,
    normalized: float,
    raw: float,
    normalizer: ConceptNormalizer,
    concept_id: str,
) -> None:
    nll = gaussian_nll(mean, std, normalized)
    if not math.isfinite(nll):
        bucket.add(nll=0.0, failed=True)
        return
    try:
        predicted = normalizer.inverse(concept_id, mean)
    except OverflowError:
        predicted = math.inf
    error = abs(raw - predicted)
    covered = abs(normalized - mean) <= 1.6448536269514722 * max(std, 1e-6)
    if math.isfinite(error):
        bucket.add(nll=nll, abs_error=error, sq_error=error * error, covered=covered)
    else:
        bucket.add(nll=nll, covered=covered)


def score_discrete(
    bucket: RunningScore,
    probs: np.ndarray,
    level: int,
    *,
    binary_positive: bool,
    ordinal: bool = False,
) -> None:
    probs = np.clip(probs, 1e-8, None)
    probs = probs / probs.sum()
    one_hot = np.zeros_like(probs)
    one_hot[level] = 1.0
    mode = int(np.argmax(probs))
    point_error = abs(mode - level) if ordinal else None
    bucket.add(
        nll=float(-math.log(probs[level])),
        abs_error=point_error,
        sq_error=None if point_error is None else point_error ** 2,
        brier=float(np.square(probs - one_hot).sum()),
        correct=mode == level,
        positive_score=(float(1.0 - probs[0]) if binary_positive else None),
        positive_label=(1 if level > 0 else 0) if binary_positive else None,
    )


def ordinal_probs(logits: np.ndarray, n_classes: int) -> np.ndarray:
    cuts = 1.0 / (1.0 + np.exp(-logits[: n_classes - 1]))
    greater = np.minimum.accumulate(cuts)
    probs = np.empty(n_classes, dtype=np.float64)
    probs[0] = 1.0 - greater[0]
    for index in range(1, n_classes - 1):
        probs[index] = greater[index - 1] - greater[index]
    probs[-1] = greater[-1]
    probs = np.clip(probs, 1e-8, None)
    return probs / probs.sum()


def categorical_probs(logits: np.ndarray, n_classes: int) -> np.ndarray:
    chosen = logits[:n_classes]
    chosen = chosen - np.max(chosen)
    probs = np.exp(chosen)
    return probs / probs.sum()


def tabular_query_nll(
    prediction: dict[str, Tensor],
    concept: Tensor,
    target: Tensor,
    mask: Tensor,
    family: Tensor,
    n_classes: Tensor,
    slot: Tensor,
    max_cuts: int,
    max_categories: int,
) -> Tensor:
    from careo.models.heads.concept_observation import (
        _categorical_elements,
        _gaussian_elements,
        _ordinal_elements,
    )

    chosen_family = family[concept]
    chosen_slot = slot[concept]
    gauss_slot = torch.where(chosen_family == 0, chosen_slot, torch.zeros_like(chosen_slot)).clamp(
        0, max(prediction["mean"].shape[1] - 1, 0)
    )
    ordinal_slot = torch.where(chosen_family == 2, chosen_slot, torch.zeros_like(chosen_slot)).clamp(
        0, max(prediction["ordinal"].shape[1] - 1, 0)
    )
    categorical_slot = torch.where(chosen_family == 3, chosen_slot, torch.zeros_like(chosen_slot)).clamp(
        0, max(prediction["categorical"].shape[1] - 1, 0)
    )
    mean = torch.gather(prediction["mean"], 1, gauss_slot)
    log_std = torch.gather(prediction["log_std"], 1, gauss_slot)
    gaussian = _gaussian_elements(mean, log_std, target)
    ordinal_index = ordinal_slot.unsqueeze(-1).expand(-1, -1, max_cuts)
    ordinal_logits = torch.gather(prediction["ordinal"], 1, ordinal_index)
    safe_ordinal = torch.where(chosen_family == 2, target, torch.zeros_like(target))
    ordinal = _ordinal_elements(
        ordinal_logits.reshape(-1, max_cuts),
        safe_ordinal.reshape(-1),
        n_classes[concept].reshape(-1),
        max_cuts,
    ).reshape_as(target)
    categorical_index = categorical_slot.unsqueeze(-1).expand(-1, -1, max_categories)
    categorical_logits = torch.gather(prediction["categorical"], 1, categorical_index)
    safe_categorical = torch.where(chosen_family == 3, target, torch.zeros_like(target)).clamp(0, max_categories - 1)
    categorical = _categorical_elements(
        categorical_logits.reshape(-1, max_categories),
        safe_categorical.reshape(-1),
        n_classes[concept].reshape(-1),
    ).reshape_as(target)
    per_item = gaussian
    per_item = torch.where(chosen_family == 2, ordinal, per_item)
    per_item = torch.where(chosen_family == 3, categorical, per_item)
    weight = mask.to(dtype=per_item.dtype)
    return (per_item * weight).sum() / weight.sum().clamp(min=1.0)


def _auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if positive.size == 0 or negative.size == 0:
        return None
    order = np.argsort(scores)
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1)
    # 相同分数取平均名次
    sorted_scores = scores[order]
    start = 0
    while start < scores.size:
        stop = start + 1
        while stop < scores.size and sorted_scores[stop] == sorted_scores[start]:
            stop += 1
        if stop > start + 1:
            average = ranks[order[start:stop]].mean()
            ranks[order[start:stop]] = average
        start = stop
    return float((ranks[labels == 1].sum() - positive.size * (positive.size + 1) / 2.0) / (positive.size * negative.size))


def _auprc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    if labels.sum() == 0 or labels.sum() == labels.size:
        return None
    order = np.argsort(-scores, kind="mergesort")
    truth = labels[order].astype(np.float64)
    ranked = scores[order]
    distinct = np.flatnonzero(np.diff(ranked))
    thresholds = np.concatenate([distinct, [truth.size - 1]])
    hits = np.cumsum(truth)[thresholds]
    precision = hits / (thresholds + 1)
    recall = np.concatenate([[0.0], hits / hits[-1]])
    return float(np.sum(np.diff(recall) * precision))
