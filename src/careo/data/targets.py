from __future__ import annotations

from dataclasses import dataclass

from careo.data.concepts import ConceptRegistry


@dataclass(frozen=True)
class TargetContract:
    """输入概念下标和查询目标下标显式成对，不靠列表顺序碰巧对齐。"""

    input_index: dict[str, int]
    query_index: dict[str, int]
    family: dict[str, str]
    n_classes: dict[str, int]
    output_slot: dict[str, int]
    pinned: tuple[str, ...]
    excluded: tuple[str, ...]
    anthropometry: tuple[str, ...]
    target_ids: tuple[str, ...]

    def family_of(self, concept_id: str) -> str:
        return self.family[concept_id]

    def classes_of(self, concept_id: str) -> int:
        return self.n_classes[concept_id]


def build_target_contract(
    registry: ConceptRegistry,
    *,
    pinned: tuple[str, ...] = ("age_years", "sex"),
    excluded: tuple[str, ...] = ("age_years", "sex", "body_mass_index"),
    anthropometry: tuple[str, ...] = ("height", "body_weight", "body_mass_index"),
) -> TargetContract:
    input_index = {concept_id: index for index, concept_id in enumerate(registry.ids)}
    family: dict[str, str] = {}
    n_classes: dict[str, int] = {}
    slots: dict[str, int] = {}
    counters = {"gaussian": 0, "bernoulli": 0, "ordinal": 0, "categorical": 0}
    targets: list[str] = []
    for concept in registry.concepts:
        kind, classes = _family(concept.value_type, concept.levels)
        family[concept.id] = kind
        n_classes[concept.id] = classes
        if concept.id in excluded or concept.role != "measurement":
            continue
        if concept.id in pinned:
            continue
        slots[concept.id] = counters[kind]
        counters[kind] += 1
        targets.append(concept.id)
    query_index = {concept_id: input_index[concept_id] for concept_id in targets}
    for concept_id, index in query_index.items():
        if index != input_index[concept_id]:
            raise ValueError(f"{concept_id} 的查询下标和输入下标不一致")
    return TargetContract(
        input_index=input_index,
        query_index=query_index,
        family=family,
        n_classes=n_classes,
        output_slot=slots,
        pinned=pinned,
        excluded=excluded,
        anthropometry=anthropometry,
        target_ids=tuple(targets),
    )


def _family(value_type: str, levels: tuple[str, ...]) -> tuple[str, int]:
    if value_type == "continuous":
        return "gaussian", 1
    if value_type == "ordinal":
        return "ordinal", len(levels)
    if len(levels) == 2:
        return "bernoulli", 2
    return "categorical", len(levels)
