from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from careo.data.concepts import ConceptRegistry
from careo.schemas.observation import STATUSES, Observation


@dataclass(frozen=True)
class TensorSpec:
    """概念、单位、状态、来源到张量下标。分类和有序变量的数值通道只保存等级下标。"""

    concept_index: dict[str, int]
    unit_index: dict[str, int]
    status_index: dict[str, int]
    provenance_index: dict[str, int]

    @classmethod
    def from_registry(cls, registry: ConceptRegistry) -> "TensorSpec":
        return cls(
            concept_index={concept_id: index for index, concept_id in enumerate(registry.ids)},
            unit_index={unit: index for index, unit in enumerate(registry.units())},
            status_index={status: index for index, status in enumerate(STATUSES)},
            provenance_index={name: index for index, name in enumerate(registry.provenances())},
        )


def tensorize_observations(
    observations: tuple[Observation, ...] | list[Observation],
    registry: ConceptRegistry,
    spec: TensorSpec,
) -> dict[str, Tensor]:
    """缺失值用 value_defined=0 和数值 0，避免把未测写成测得为 0，也避免 NaN 进入编码器。"""
    concept_ids: list[int] = []
    values: list[float] = []
    units: list[int] = []
    times: list[float] = []
    statuses: list[int] = []
    provenances: list[int] = []
    defined: list[float] = []
    for observation in observations:
        concept = registry.get(observation.concept)
        concept_ids.append(spec.concept_index[observation.concept])
        units.append(spec.unit_index.get(concept.canonical_unit or "", 0))
        times.append(float(observation.time_delta))
        statuses.append(spec.status_index[observation.status])
        provenances.append(spec.provenance_index[observation.provenance])
        number, flag = _numeric_channel(observation, registry)
        values.append(number)
        defined.append(flag)
    width = len(concept_ids)
    return {
        "concept_id": torch.tensor(concept_ids, dtype=torch.long),
        "value": torch.tensor(values, dtype=torch.float32),
        "unit_id": torch.tensor(units, dtype=torch.long),
        "time_delta": torch.tensor(times, dtype=torch.float32),
        "status_id": torch.tensor(statuses, dtype=torch.long),
        "provenance_id": torch.tensor(provenances, dtype=torch.long),
        "value_defined": torch.tensor(defined, dtype=torch.float32),
        "padding_mask": torch.ones(width, dtype=torch.float32),
    }


def _numeric_channel(observation: Observation, registry: ConceptRegistry) -> tuple[float, float]:
    if observation.status != "observed" or observation.value is None:
        return 0.0, 0.0
    if isinstance(observation.value, bool):
        return (1.0 if observation.value else 0.0), 1.0
    if isinstance(observation.value, (int, float)):
        number = float(observation.value)
        if number != number:
            return 0.0, 0.0
        return number, 1.0
    index = registry.level_index(observation.concept, str(observation.value))
    return float(index), 1.0
