from __future__ import annotations

from torch import Tensor

from careo.models.patient_world import PatientWorldModel


def masked_evidence_loss(patient_world: PatientWorldModel, batch: dict[str, Tensor]) -> Tensor:
    """有限可见证据 -> 患者状态 -> 被遮住的观察。调用前不得把目标写进 token。"""
    state = patient_world.initial_state(batch)
    return patient_world.query_nll(
        state,
        batch["held_action_type"],
        batch["held_action_target"],
        batch["held_action_time"],
        batch["held_cont"],
        batch["held_cont_mask"],
        batch["held_binary"],
        batch["held_binary_mask"],
        batch["held_ordinal"],
        batch["held_ordinal_mask"],
        batch["held_supervision"],
    )
