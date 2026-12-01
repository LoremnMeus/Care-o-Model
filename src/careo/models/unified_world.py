from __future__ import annotations

import torch
from torch import Tensor, nn

from careo.encoders.event import EventEncoder
from careo.models.heads.transition import TransitionHead
from careo.models.latent_state import LatentState
from careo.models.patient_world import PatientWorldModel
from careo.training.losses import LossBundle


class UnifiedWorldModel(nn.Module):
    """M3 对照：同一个 RSSM 同时预测观察和临床转移，不拆成两套潜在状态。"""

    def __init__(
        self,
        world: PatientWorldModel,
        transition_head: TransitionHead,
        event_encoder: EventEncoder,
        evidence_dim: int,
    ) -> None:
        super().__init__()
        self.world = world
        self.transition_head = transition_head
        self.event_encoder = event_encoder
        self.event_mix = nn.Sequential(
            nn.Linear(evidence_dim * 2, evidence_dim),
            nn.SiLU(),
            nn.LayerNorm(evidence_dim),
        )

    def compute_loss(self, batch: dict[str, Tensor]) -> LossBundle:
        observation = self.world.compute_loss(batch)
        state = self.world.initial_state(batch)
        terms = []
        steps = batch["action_type"].shape[1]
        for step in range(steps):
            prediction = self.world.predict_from_state(
                state,
                batch["action_type"][:, step],
                batch["action_target"][:, step],
                batch["action_time"][:, step],
                latent="mean",
            )
            obs_emb = self.world.representation.encode_return(batch, step)
            posterior = self.world.rssm.posterior(
                prediction.h_bar, obs_emb, prediction.context
            )
            z_obs = posterior.mean
            features = self.world.feature_proj(
                torch.cat([prediction.h_bar, z_obs, prediction.action_emb], dim=-1)
            )
            logits = self.transition_head(features)
            terms.append(self._transition_nll(logits, batch, step))
            event_emb = self.event_encoder(
                batch["stage"][:, step],
                batch["transition"][:, step],
                batch["disposition"][:, step],
                batch["reason"][:, step],
                batch["event_present"][:, step],
            )
            mixed = self.event_mix(torch.cat([obs_emb, event_emb], dim=-1))
            mixed_posterior = self.world.rssm.posterior(
                prediction.h_bar, mixed, prediction.context
            )
            state = LatentState(prediction.h_bar, mixed_posterior.rsample())
        transition = torch.stack(terms).mean()
        return LossBundle(
            observation.loss + transition,
            {**observation.parts, "unified_transition": transition.detach()},
        )

    @staticmethod
    def _transition_nll(logits: dict[str, Tensor], batch: dict[str, Tensor], step: int) -> Tensor:
        from careo.models.clinical_world import ClinicalWorldModel

        return ClinicalWorldModel._transition_nll(logits, batch, step)
