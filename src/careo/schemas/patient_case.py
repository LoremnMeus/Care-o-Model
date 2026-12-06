from __future__ import annotations

from dataclasses import dataclass

from careo.schemas.observation import Observation
from careo.schemas.trajectory import Step, Trajectory

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class Encounter:
    encounter_id: str
    type: str
    age_years: int | None
    time_days: int
    observations: tuple[Observation, ...]
    n_source_rows: int = 1


@dataclass(frozen=True)
class PatientCase:
    """一名患者的可用医学档案。训练轨迹从这个档案再切，不直接等同于 Excel 的一行。"""

    schema_version: str
    patient_id: str
    source: str
    sex: str | None
    split: str
    encounters: tuple[Encounter, ...]

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"不支持的病例版本: {self.schema_version}")
        if self.sex not in {None, "female", "male"}:
            raise ValueError(f"未知性别: {self.sex}")


def case_to_trajectory(case: PatientCase) -> Trajectory:
    """把档案收成一条按访视排列的事实轨迹。这里不生成问诊动作。"""
    steps = []
    previous = 0
    for index, encounter in enumerate(case.encounters):
        elapsed = encounter.time_days - previous
        previous = encounter.time_days
        steps.append(
            Step(
                step=index,
                available_evidence=encounter.observations,
                elapsed_time=float(elapsed),
                evidence_time=float(encounter.time_days),
            )
        )
    return Trajectory(
        patient_id=case.patient_id,
        episode_id=f"{case.patient_id}:timeline",
        source=case.source,
        steps=tuple(steps),
    )


def patient_case_to_dict(case: PatientCase) -> dict:
    return {
        "schema_version": case.schema_version,
        "patient_id": case.patient_id,
        "source": case.source,
        "split": case.split,
        "demographics": {"sex": case.sex},
        "encounters": [
            {
                "encounter_id": encounter.encounter_id,
                "type": encounter.type,
                "age_years": encounter.age_years,
                "time_days": encounter.time_days,
                "n_source_rows": encounter.n_source_rows,
                "observations": [_observation_dict(item) for item in encounter.observations],
                "clinical_events": [],
                "actions": [],
            }
            for encounter in case.encounters
        ],
    }


def patient_case_from_dict(payload: dict) -> PatientCase:
    encounters = []
    for item in payload["encounters"]:
        observations = tuple(_observation_from(obs) for obs in item.get("observations", []))
        age = item.get("age_years")
        encounters.append(
            Encounter(
                encounter_id=str(item["encounter_id"]),
                type=str(item.get("type", "health_examination")),
                age_years=None if age is None else int(age),
                time_days=int(item["time_days"]),
                observations=observations,
                n_source_rows=int(item.get("n_source_rows", 1)),
            )
        )
    sex = payload.get("demographics", {}).get("sex", payload.get("sex"))
    return PatientCase(
        schema_version=str(payload.get("schema_version", SCHEMA_VERSION)),
        patient_id=str(payload["patient_id"]),
        source=str(payload["source"]),
        sex=None if sex in {None, ""} else str(sex),
        split=str(payload.get("split", "")),
        encounters=tuple(encounters),
    )


def _observation_dict(item: Observation) -> dict:
    return {
        "concept": item.concept,
        "value": item.value,
        "status": item.status,
        "unit": item.unit,
        "time_delta": item.time_delta,
        "provenance": item.provenance,
        "modality": item.modality,
    }


def _observation_from(payload: dict) -> Observation:
    return Observation(
        concept=str(payload["concept"]),
        value=payload.get("value"),
        status=str(payload.get("status", "observed")),
        unit=payload.get("unit"),
        time_delta=float(payload.get("time_delta", 0.0)),
        provenance=str(payload.get("provenance", "unknown")),
        modality=str(payload.get("modality", "numeric")),
    )
