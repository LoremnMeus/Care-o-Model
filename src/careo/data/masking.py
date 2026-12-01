from __future__ import annotations

import numpy as np


def visible_count(n_observed: int, hide_ratio: float) -> int:
    keep = int(round((1.0 - hide_ratio) * n_observed))
    return min(n_observed, max(1, keep))


def split_visible(
    n_observed: int,
    hide_ratio: float,
    rng: np.random.Generator,
    forced: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """把同一时点的已测量指标分成可见证据和预测目标。

    这只构造信息揭示任务，不代表纵向疾病过程，也不能用来学习治疗因果。
    """
    count = visible_count(n_observed, hide_ratio)
    forced_ids = np.array([], dtype=np.int64) if forced is None else np.unique(forced.astype(np.int64))
    forced_ids = forced_ids[(forced_ids >= 0) & (forced_ids < n_observed)]
    if len(forced_ids) > count:
        forced_ids = forced_ids[:count]
    rest = np.setdiff1d(np.arange(n_observed), forced_ids, assume_unique=False)
    rng.shuffle(rest)
    visible = np.concatenate([forced_ids, rest[: count - len(forced_ids)]])
    hidden = rest[count - len(forced_ids) :]
    rng.shuffle(visible)
    rng.shuffle(hidden)
    return visible.astype(np.int64), hidden.astype(np.int64)
