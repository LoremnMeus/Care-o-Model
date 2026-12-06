from __future__ import annotations

import numpy as np

from careo.data.targets import TargetContract

TASKS = ("random", "community_basic", "community_plus_routine")


def choose_task(rng: np.random.Generator, weights: dict[str, float]) -> str:
    names = list(TASKS)
    probs = np.array([weights[name] for name in names], dtype=np.float64)
    probs = probs / probs.sum()
    return str(rng.choice(names, p=probs))


def constrain_visibility(
    observed: np.ndarray,
    hidden: np.ndarray,
    *,
    pinned: np.ndarray,
    excluded: np.ndarray,
    bmi: int,
    height: int,
    weight: int,
) -> tuple[np.ndarray, np.ndarray]:
    """年龄和性别留在输入里。体质指数不是预测目标，也不能在身高或体重被隐藏时继续可见。"""
    hidden = hidden & observed & ~pinned & ~excluded
    visible = observed & ~hidden
    visible[pinned] = observed[pinned]
    if hidden[height] or hidden[weight] or not visible[height] or not visible[weight]:
        visible[bmi] = False
    hidden[bmi] = False
    hidden[pinned] = False
    hidden &= ~visible
    return visible, hidden


def mask_visit(
    observed: np.ndarray,
    *,
    task: str,
    rng: np.random.Generator,
    target_concepts: np.ndarray,
    pinned: np.ndarray,
    excluded: np.ndarray,
    hidden_by_task: dict[str, np.ndarray],
    bmi: int,
    height: int,
    weight: int,
    hide_ratio_min: float,
    hide_ratio_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    eligible = observed & target_concepts & ~pinned
    hidden = np.zeros(observed.shape, dtype=bool)
    if task == "random":
        if eligible.any():
            ratio = float(rng.uniform(hide_ratio_min, hide_ratio_max))
            picked = eligible & (rng.random(observed.shape[0]) < ratio)
            if not picked.any():
                picked[int(rng.choice(np.flatnonzero(eligible)))] = True
            if picked.sum() == eligible.sum() and int(eligible.sum()) > 1:
                picked[int(rng.choice(np.flatnonzero(picked)))] = False
            hidden = picked
    else:
        hidden = eligible & hidden_by_task[task]
    return constrain_visibility(
        observed,
        hidden,
        pinned=pinned,
        excluded=excluded,
        bmi=bmi,
        height=height,
        weight=weight,
    )
