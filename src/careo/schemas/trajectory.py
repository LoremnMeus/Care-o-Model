from __future__ import annotations

from dataclasses import dataclass, field

from careo.schemas.action import Action
from careo.schemas.clinical_event import ClinicalEvent
from careo.schemas.observation import Observation


@dataclass(frozen=True)
class Step:
    step: int
    available_evidence: tuple[Observation, ...] = ()
    action: Action | None = None
    returned_observation: Observation | None = None
    clinical_transition: ClinicalEvent | None = None
    supervision_mask: dict[str, bool] = field(default_factory=dict)
    elapsed_time: float = 0.0
    evidence_time: float | None = None


@dataclass(frozen=True)
class Trajectory:
    patient_id: str
    episode_id: str
    source: str
    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        if self.source == "ukb_cross_section":
            for step in self.steps:
                if step.action is not None:
                    raise ValueError(
                        "UKB 同期记录没有真实问诊动作，应走 Masked Evidence Modeling，不能伪造动作。"
                    )
