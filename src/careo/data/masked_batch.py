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


def constrain_visibility_batch(
    observed: np.ndarray,
    hidden: np.ndarray,
    *,
    pinned: np.ndarray,
    excluded: np.ndarray,
    bmi: int,
    height: int,
    weight: int,
) -> tuple[np.ndarray, np.ndarray]:
    """与逐访视约束相同，作用在一批访视上。"""
    hidden = hidden & observed & ~pinned & ~excluded
    visible = observed & ~hidden
    visible[:, pinned] = observed[:, pinned]
    drop_bmi = hidden[:, height] | hidden[:, weight] | ~visible[:, height] | ~visible[:, weight]
    visible[drop_bmi, bmi] = False
    hidden[:, bmi] = False
    hidden[:, pinned] = False
    hidden &= ~visible
    return visible, hidden


def mask_visits(
    observed: np.ndarray,
    tasks: np.ndarray,
    rng: np.random.Generator,
    *,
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
    """整批生成可见和隐藏掩码。查询名额在此之后单独裁剪，不把未选中的隐藏项放回可见证据。"""
    eligible = observed & target_concepts & ~pinned
    hidden = np.zeros(observed.shape, dtype=bool)
    random_rows = tasks == "random"
    if random_rows.any():
        chosen = eligible[random_rows]
        ratios = rng.uniform(hide_ratio_min, hide_ratio_max, size=(int(random_rows.sum()), 1))
        scores = rng.random(chosen.shape)
        picked = chosen & (scores < ratios)
        counts = chosen.sum(axis=1)
        empty = (picked.sum(axis=1) == 0) & (counts > 0)
        if empty.any():
            priority = np.where(chosen, scores, -np.inf)
            picked[np.flatnonzero(empty), priority.argmax(axis=1)[empty]] = True
        full = np.all(picked == chosen, axis=1) & (counts > 1)
        if full.any():
            priority = np.where(picked, scores, -np.inf)
            picked[np.flatnonzero(full), priority.argmax(axis=1)[full]] = False
        hidden[random_rows] = picked
    for task in ("community_basic", "community_plus_routine"):
        rows = tasks == task
        if rows.any():
            hidden[rows] = eligible[rows] & hidden_by_task[task]
    return constrain_visibility_batch(
        observed,
        hidden,
        pinned=pinned,
        excluded=excluded,
        bmi=bmi,
        height=height,
        weight=weight,
    )


def limit_hidden(hidden: np.ndarray, rng: np.random.Generator, queries: int) -> np.ndarray:
    """只减少参与损失的隐藏项。已经不可见的位置保持不可见。"""
    if queries <= 0 or queries >= hidden.shape[1]:
        return hidden
    scores = np.where(hidden, rng.random(hidden.shape), -np.inf)
    top = np.argpartition(-scores, kth=queries - 1, axis=1)[:, :queries]
    kept = np.zeros_like(hidden)
    kept[np.arange(hidden.shape[0])[:, None], top] = True
    return hidden & kept
