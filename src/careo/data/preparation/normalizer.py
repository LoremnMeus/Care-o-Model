from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

TRANSFORMS = ("zscore", "log_zscore", "log1p_zscore")


@dataclass
class ConceptNormalizer:
    """每个连续概念自己的变换。分类等级不经过这里。"""

    transforms: dict[str, str]
    mu: dict[str, float]
    sigma: dict[str, float]

    def transform(self, concept_id: str, value: float) -> float:
        changed = _apply(self.transforms[concept_id], value)
        return (changed - self.mu[concept_id]) / self.sigma[concept_id]

    def inverse(self, concept_id: str, normalized: float) -> float:
        restored = normalized * self.sigma[concept_id] + self.mu[concept_id]
        kind = self.transforms[concept_id]
        if kind == "log_zscore":
            return math.exp(restored)
        if kind == "log1p_zscore":
            return math.expm1(restored)
        return restored

    def transform_array(self, concept_id: str, values: np.ndarray) -> np.ndarray:
        changed = _apply_array(self.transforms[concept_id], values)
        return (changed - self.mu[concept_id]) / self.sigma[concept_id]

    def inverse_array(self, concept_id: str, normalized: np.ndarray) -> np.ndarray:
        restored = normalized * self.sigma[concept_id] + self.mu[concept_id]
        kind = self.transforms[concept_id]
        if kind == "log_zscore":
            return np.exp(restored)
        if kind == "log1p_zscore":
            return np.expm1(restored)
        return restored

    def to_dict(self) -> dict:
        return {
            "transforms": self.transforms,
            "mu": self.mu,
            "sigma": self.sigma,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "ConceptNormalizer":
        return cls(
            transforms={key: str(value) for key, value in payload["transforms"].items()},
            mu={key: float(value) for key, value in payload["mu"].items()},
            sigma={key: float(value) for key, value in payload["sigma"].items()},
        )


def fit_normalizer(
    values: np.ndarray,
    concept_ids: list[str] | tuple[str, ...],
    train_rows: np.ndarray,
    continuous_ids: list[str] | tuple[str, ...],
    transforms: dict[str, str],
    default: str = "zscore",
) -> ConceptNormalizer:
    """values 为原始单位，train_rows 是布尔掩码。校准集和测试集不参与拟合。"""
    chosen: dict[str, str] = {}
    mu: dict[str, float] = {}
    sigma: dict[str, float] = {}
    index = {concept_id: pos for pos, concept_id in enumerate(concept_ids)}
    for concept_id in continuous_ids:
        kind = transforms.get(concept_id, default)
        if kind not in TRANSFORMS:
            raise ValueError(f"未知归一化: {kind}")
        column = values[train_rows, index[concept_id]]
        column = column[np.isfinite(column)]
        if kind == "log_zscore":
            column = column[column > 0]
            column = np.log(column)
        elif kind == "log1p_zscore":
            column = column[column >= 0]
            column = np.log1p(column)
        if column.size < 2:
            center, scale = 0.0, 1.0
        else:
            center = float(column.mean())
            scale = float(column.std())
            if scale < 1e-3:
                scale = 1.0
        chosen[concept_id] = kind
        mu[concept_id] = center
        sigma[concept_id] = scale
    return ConceptNormalizer(chosen, mu, sigma)


def _apply(kind: str, value: float) -> float:
    if kind == "log_zscore":
        return math.log(value)
    if kind == "log1p_zscore":
        return math.log1p(value)
    return value


def _apply_array(kind: str, values: np.ndarray) -> np.ndarray:
    if kind == "log_zscore":
        return np.log(values)
    if kind == "log1p_zscore":
        return np.log1p(values)
    return values
