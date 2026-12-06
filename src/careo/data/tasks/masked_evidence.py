from __future__ import annotations

import numpy as np

from careo.data.concepts import ConceptRegistry, ResourceProfile
from careo.data.masking import split_visible
from careo.schemas.observation import Observation


def mask_observations(
    observations: list[Observation] | tuple[Observation, ...],
    registry: ConceptRegistry,
    *,
    mode: str,
    rng: np.random.Generator,
    hide_ratio: float = 0.5,
    profile: ResourceProfile | None = None,
) -> tuple[list[Observation], list[Observation]]:
    """划分可见证据和预测目标。只遮已经测到的概念，不把空白当成未检查。"""
    items = list(observations)
    if mode == "random":
        observed = [item for item in items if item.status == "observed"]
        context = [item for item in items if item.status != "observed"]
        if not observed:
            return context, []
        visible_index, hidden_index = split_visible(len(observed), hide_ratio, rng)
        visible = context + [observed[int(index)] for index in visible_index]
        hidden = [observed[int(index)] for index in hidden_index]
    elif mode == "resource":
        if profile is None:
            raise ValueError("资源遮盖需要 profile")
        visible = [item for item in items if registry.get(item.concept).resource in profile.visible]
        hidden = [
            item
            for item in items
            if registry.get(item.concept).resource in profile.hidden and item.status == "observed"
        ]
    else:
        raise ValueError(f"未知遮盖方式: {mode}")
    return seal_derived(visible, hidden, registry)


def seal_derived(
    visible: list[Observation],
    hidden: list[Observation],
    registry: ConceptRegistry,
) -> tuple[list[Observation], list[Observation]]:
    """来源概念不可见时，衍生指标不能留在输入里。它改为预测目标，而不是继续充当证据。"""
    visible_ids = {item.concept for item in visible}
    hidden_ids = {item.concept for item in hidden}
    kept: list[Observation] = []
    moved: list[Observation] = []
    for item in visible:
        parents = registry.get(item.concept).derived_from
        if parents and any(parent not in visible_ids for parent in parents):
            moved.append(item)
        else:
            kept.append(item)
    for item in moved:
        if item.status == "observed" and item.concept not in hidden_ids:
            hidden.append(item)
            hidden_ids.add(item.concept)
    return kept, hidden
