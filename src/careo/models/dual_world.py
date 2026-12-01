from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from careo.models.clinical_world import ClinicalWorldModel
from careo.models.heads.observation import ObservationDistribution
from careo.models.latent_state import DualWorldState, LatentState
from careo.models.patient_world import PatientWorldModel
from careo.schemas.observation import STATUSES
from careo.training.losses import LossBundle

OBSERVED_STATUS = STATUSES.index("observed")


@dataclass
class RolloutResult:
    distribution: ObservationDistribution
    samples: Tensor
    patient_states: LatentState
    clinical_logits: dict[str, Tensor]


class DualWorldModel(nn.Module):
    """单向耦合：P-WM 先给出患者状态，C-WM 再预测过程转移。本类不做临床决策。"""

    def __init__(
        self,
        patient_world: PatientWorldModel,
        clinical_world: ClinicalWorldModel,
        num_samples: int = 8,
    ) -> None:
        super().__init__()
        self.patient_world = patient_world
        self.clinical_world = clinical_world
        self.num_samples = num_samples
        clinical_world.bind_representation(patient_world.representation)

    def initial_state(self, batch: dict[str, Tensor]) -> DualWorldState:
        return DualWorldState(
            self.patient_world.initial_state(batch),
            self.clinical_world.initial_state(batch),
        )

    def rollout(
        self,
        state: DualWorldState,
        action: dict[str, Tensor],
        resources: Tensor,
        horizon: Tensor | float | None = None,
        num_samples: int | None = None,
    ) -> RolloutResult:
        samples = self.num_samples if num_samples is None else num_samples
        action_type = action["type"]
        action_target = action["target"]
        action_time = self._action_time(action, horizon)
        representation = self.patient_world.representation
        action_emb = representation.action(action_type, action_target, action_time)
        prediction = self.patient_world.predict_observation(
            state.patient, action_emb, action_time, latent="sample"
        )
        observed = prediction.dist.sample_target_values(action_target, samples)
        flat_state = state.patient.repeat_batch(samples)
        flat_action = action_emb.repeat(samples, 1)
        flat_time = action_time.repeat(samples)
        flat_target = action_target.repeat(samples)
        flat_value = observed.reshape(-1)
        obs_emb = representation.encode_flat_observation(
            flat_target,
            flat_value,
            torch.zeros_like(flat_target),
            flat_time,
            torch.full_like(flat_target, OBSERVED_STATUS),
            torch.zeros_like(flat_target),
            torch.ones_like(flat_value),
        )
        patient_next = self.patient_world.simulate_update(
            flat_state, flat_action, obs_emb, flat_time
        )
        resource_emb = self.clinical_world.resource_encoder(resources).repeat(samples, 1)
        transition = self.clinical_world.predict_transition(
            state.clinical.repeat_batch(samples),
            state.patient.repeat_batch(samples),
            patient_next,
            flat_action,
            obs_emb,
            resource_emb,
        )
        batch = action_target.shape[0]
        logits = {
            name: value.view(samples, batch, -1) for name, value in transition.logits.items()
        }
        return RolloutResult(
            distribution=prediction.dist,
            samples=observed,
            patient_states=patient_next,
            clinical_logits=logits,
        )

    def factual_step(
        self,
        state: DualWorldState,
        action: dict[str, Tensor],
        observation: dict[str, Tensor],
        clinical_event: dict[str, Tensor],
        resources: Tensor,
        elapsed_time: Tensor,
    ) -> DualWorldState:
        representation = self.patient_world.representation
        action_emb = representation.action(action["type"], action["target"], elapsed_time)
        obs_emb = representation.encode_flat_observation(
            observation["concept"],
            observation["value"],
            observation["unit"],
            elapsed_time,
            observation["status"],
            observation["provenance"],
            observation["defined"],
        )
        patient = self.patient_world.factual_update(
            state.patient, action_emb, obs_emb, elapsed_time
        )
        clinical = self.clinical_world.factual_update(
            state.clinical,
            state.patient,
            patient,
            action_emb,
            obs_emb,
            clinical_event["stage"],
            clinical_event["transition"],
            clinical_event["disposition"],
            clinical_event["reason"],
            clinical_event["present"],
            self.clinical_world.resource_encoder(resources),
        )
        return DualWorldState(patient, clinical)

    def compute_patient_loss(self, batch: dict[str, Tensor]) -> LossBundle:
        return self.patient_world.compute_loss(batch)

    def compute_clinical_loss(self, batch: dict[str, Tensor]) -> LossBundle:
        states = self.patient_world.rollout_states(batch)
        return self.clinical_world.compute_loss(batch, states)

    def compute_loss(self, batch: dict[str, Tensor]) -> LossBundle:
        patient = self.compute_patient_loss(batch)
        clinical = self.compute_clinical_loss(batch)
        return LossBundle(
            patient.loss + clinical.loss,
            {**patient.parts, **clinical.parts},
        )

    @staticmethod
    def _action_time(action: dict[str, Tensor], horizon: Tensor | float | None) -> Tensor:
        if horizon is None:
            return action["time"].to(dtype=torch.float32)
        if torch.is_tensor(horizon):
            return horizon.to(dtype=torch.float32)
        return torch.full_like(action["target"], float(horizon), dtype=torch.float32)
