from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from careo.encoders.action import ResourceEncoder
from careo.encoders.event import EventEncoder
from careo.models.heads.transition import TransitionHead
from careo.models.latent_state import LatentState
from careo.models.representation import Representation
from careo.models.rssm import RSSM
from careo.training.losses import LossBundle, categorical_nll, kl_normal


@dataclass
class TransitionPrediction:
    logits: dict[str, Tensor]
    h_bar: Tensor
    prior: Normal
    context: Tensor


class ClinicalWorldModel(nn.Module):
    """临床过程状态。只吸收真实过程事件，预测头在看见事件标签之前计算。"""

    def __init__(
        self,
        rssm: RSSM,
        transition_head: TransitionHead,
        event_encoder: EventEncoder,
        resource_encoder: ResourceEncoder,
        *,
        evidence_dim: int,
        hidden_dim: int,
        context_dim: int,
        patient_feature_dim: int,
        action_dim: int,
        resource_dim: int,
        attention_heads: int,
        dropout: float,
        free_nats: float,
        detach_patient_state: bool,
    ) -> None:
        super().__init__()
        self.rssm = rssm
        self.transition_head = transition_head
        self.event_encoder = event_encoder
        self.resource_encoder = resource_encoder
        self.q_clinical = nn.Parameter(torch.randn(1, 1, evidence_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            evidence_dim, attention_heads, dropout=dropout, batch_first=True
        )
        self.init_proj = nn.Sequential(
            nn.LayerNorm(evidence_dim),
            nn.Linear(evidence_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        context_in = patient_feature_dim * 2 + action_dim + evidence_dim + resource_dim
        self.context_proj = nn.Sequential(
            nn.Linear(context_in, context_dim),
            nn.SiLU(),
            nn.LayerNorm(context_dim),
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(hidden_dim + rssm.latent_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.free_nats = free_nats
        self.detach_inputs = detach_patient_state
        self.representation: Representation | None = None

    def bind_representation(self, representation: Representation) -> None:
        # 不注册为子模块。表示层属于 P-WM，C-WM 训练时只消费切断梯度后的张量。
        self.__dict__["representation"] = representation

    def _representation(self) -> Representation:
        if self.representation is None:
            raise RuntimeError("ClinicalWorldModel 尚未绑定 Representation。")
        return self.representation

    def _pool(self, fused: Tensor, keep: Tensor) -> Tensor:
        batch = fused.shape[0]
        attended, _ = self.pool_attn(
            self.q_clinical.expand(batch, -1, -1),
            fused,
            fused,
            key_padding_mask=~keep,
            need_weights=False,
        )
        return attended.squeeze(1)

    def _cut(self, tensor: Tensor) -> Tensor:
        return tensor.detach() if self.detach_inputs else tensor

    def _cut_state(self, state: LatentState) -> LatentState:
        return state.detach() if self.detach_inputs else state

    def _shared(self, builder):
        representation = self._representation()
        if not self.detach_inputs:
            return builder()
        training = representation.training
        representation.eval()
        with torch.no_grad():
            value = builder()
        if training:
            representation.train()
        return value

    def initial_state(self, batch: dict[str, Tensor]) -> LatentState:
        representation = self._representation()

        def encode():
            tokens = representation.encode_tokens(batch)
            return representation.fusion.encode(
                tokens,
                batch["token_mask"],
                batch["patient_visible"],
                which="clinical",
            )

        encoded = self._shared(encode)
        fused, keep = encoded["clinical"]
        pooled = self._pool(fused, keep)
        deterministic = self.init_proj(pooled)
        stochastic = self.rssm.initial_stochastic(
            deterministic.shape[0], deterministic.device, deterministic.dtype
        )
        return LatentState(deterministic, stochastic)

    def predict_transition(
        self,
        clinical_state: LatentState,
        patient_state: LatentState,
        updated_patient_state: LatentState,
        action_emb: Tensor,
        observation_emb: Tensor,
        resource_emb: Tensor,
    ) -> TransitionPrediction:
        patient_state = self._cut_state(patient_state)
        updated_patient_state = self._cut_state(updated_patient_state)
        action_emb = self._cut(action_emb)
        observation_emb = self._cut(observation_emb)
        context = self.context_proj(
            torch.cat(
                [
                    patient_state.features,
                    updated_patient_state.features,
                    action_emb,
                    observation_emb,
                    resource_emb,
                ],
                dim=-1,
            )
        )
        h_bar, prior = self.rssm.prior(clinical_state, context)
        features = self.feature_proj(torch.cat([h_bar, prior.mean], dim=-1))
        return TransitionPrediction(
            logits=self.transition_head(features),
            h_bar=h_bar,
            prior=prior,
            context=context,
        )

    def factual_update(
        self,
        clinical_state: LatentState,
        patient_state: LatentState,
        updated_patient_state: LatentState,
        action_emb: Tensor,
        observation_emb: Tensor,
        stage: Tensor,
        transition: Tensor,
        disposition: Tensor,
        reason: Tensor,
        event_present: Tensor,
        resource_emb: Tensor,
    ) -> LatentState:
        prediction = self.predict_transition(
            clinical_state,
            patient_state,
            updated_patient_state,
            action_emb,
            observation_emb,
            resource_emb,
        )
        event_emb = self.event_encoder(stage, transition, disposition, reason, event_present)
        posterior = self.rssm.posterior(prediction.h_bar, event_emb, prediction.context)
        present = event_present.to(dtype=torch.bool).unsqueeze(-1)
        post_z = posterior.rsample() if self.training else posterior.mean
        prior_z = prediction.prior.rsample() if self.training else prediction.prior.mean
        stochastic = torch.where(present, post_z, prior_z)
        return LatentState(prediction.h_bar, stochastic)

    def compute_loss(
        self,
        batch: dict[str, Tensor],
        patient_states: list[tuple[LatentState, LatentState]],
    ) -> LossBundle:
        representation = self._representation()
        state = self.initial_state(batch)
        transition_terms = []
        kl_terms = []
        steps = batch["action_type"].shape[1]
        for step, (before, after) in enumerate(patient_states):
            action_emb = self._shared(
                lambda step=step: representation.action(
                    batch["action_type"][:, step],
                    batch["action_target"][:, step],
                    batch["action_time"][:, step],
                )
            )
            obs_emb = self._shared(lambda step=step: representation.encode_return(batch, step))
            resource_emb = self.resource_encoder(batch["resource"][:, step])
            prediction = self.predict_transition(
                state, before, after, action_emb, obs_emb, resource_emb
            )
            transition_terms.append(self._transition_nll(prediction.logits, batch, step))
            event_present = batch["event_present"][:, step]
            event_emb = self.event_encoder(
                batch["stage"][:, step],
                batch["transition"][:, step],
                batch["disposition"][:, step],
                batch["reason"][:, step],
                event_present,
            )
            posterior = self.rssm.posterior(prediction.h_bar, event_emb, prediction.context)
            present = event_present.to(dtype=torch.bool).unsqueeze(-1)
            post_z = posterior.rsample() if self.training else posterior.mean
            prior_z = prediction.prior.rsample() if self.training else prediction.prior.mean
            stochastic = torch.where(present, post_z, prior_z)
            kl = kl_normal(posterior, prediction.prior) / self.rssm.latent_dim
            kl_terms.append(kl * event_present)
            state = LatentState(prediction.h_bar, stochastic)
        transition_loss = torch.stack(transition_terms).mean()
        kl_loss = torch.clamp(
            torch.stack([item.mean() for item in kl_terms]).mean() - self.free_nats,
            min=0.0,
        )
        loss = transition_loss + kl_loss
        return LossBundle(
            loss,
            {"transition": transition_loss.detach(), "clinical_kl": kl_loss.detach()},
        )

    @staticmethod
    def _transition_nll(logits: dict[str, Tensor], batch: dict[str, Tensor], step: int) -> Tensor:
        return (
            categorical_nll(logits["stage"], batch["stage"][:, step], batch["stage_mask"][:, step])
            + categorical_nll(
                logits["transition"],
                batch["transition"][:, step],
                batch["transition_mask"][:, step],
            )
            + categorical_nll(
                logits["disposition"],
                batch["disposition"][:, step],
                batch["disposition_mask"][:, step],
            )
            + categorical_nll(
                logits["reason"], batch["reason"][:, step], batch["reason_mask"][:, step]
            )
        )
