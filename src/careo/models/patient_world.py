from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from careo.models.heads.observation import ObservationDistribution, ObservationHead
from careo.models.latent_state import LatentState
from careo.models.representation import Representation
from careo.models.rssm import RSSM
from careo.models.time_encoding import elapsed_units
from careo.training.losses import LossBundle, bernoulli_nll, kl_normal


@dataclass
class PatientPrediction:
    dist: ObservationDistribution
    h_bar: Tensor
    prior: Normal
    z: Tensor
    context: Tensor
    action_emb: Tensor


class PatientWorldModel(nn.Module):
    """患者潜在信念状态。先验预测不读取本次尚未返回的观察。"""

    def __init__(
        self,
        representation: Representation,
        rssm: RSSM,
        obs_head: ObservationHead,
        *,
        evidence_dim: int,
        action_dim: int,
        hidden_dim: int,
        context_dim: int,
        num_aux: int,
        free_nats: float,
        lambda_prediction: float,
        lambda_reconstruction: float,
        lambda_kl: float,
        lambda_clinical: float,
        lambda_heldout: float,
    ) -> None:
        super().__init__()
        self.representation = representation
        self.rssm = rssm
        self.obs_head = obs_head
        self.q_patient = nn.Parameter(torch.randn(1, 1, evidence_dim) * 0.02)
        self.init_proj = nn.Sequential(
            nn.LayerNorm(evidence_dim),
            nn.Linear(evidence_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.context_proj = nn.Sequential(
            nn.Linear(action_dim + 1, context_dim),
            nn.SiLU(),
            nn.LayerNorm(context_dim),
        )
        self.feature_proj = nn.Sequential(
            nn.Linear(hidden_dim + rssm.latent_dim + action_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.aux_head = nn.Linear(hidden_dim + rssm.latent_dim, num_aux) if num_aux else None
        self.action_dim = action_dim
        self.free_nats = free_nats
        self.lambda_prediction = lambda_prediction
        self.lambda_reconstruction = lambda_reconstruction
        self.lambda_kl = lambda_kl
        self.lambda_clinical = lambda_clinical
        self.lambda_heldout = lambda_heldout
        self.posterior_draw = "sample"

    def _reject_fixed_head(self) -> None:
        if getattr(self, "concept_head", None) is not None:
            raise RuntimeError(
                "概念条件化模型不能使用固定预测头。同期查询使用 query_observation()，已有状态使用 decode_observation()。"
            )

    def initial_state(self, batch: dict[str, Tensor]) -> LatentState:
        tokens = self.representation.encode_tokens(batch)
        encoded = self.representation.fusion.encode(
            tokens,
            batch["token_mask"],
            batch["patient_visible"],
            which="patient",
        )
        fused, keep = encoded["patient"]
        pooled = self.representation.fusion.pool(self.q_patient, fused, keep)
        deterministic = self.init_proj(pooled)
        stochastic = self.rssm.initial_stochastic(
            deterministic.shape[0], deterministic.device, deterministic.dtype
        )
        visible = batch["token_mask"].bool() & batch["patient_visible"].bool()
        summary = self._evidence_summary(tokens, visible)
        null_action = deterministic.new_zeros(deterministic.shape[0], self.action_dim)
        null_time = deterministic.new_zeros(deterministic.shape[0])
        return self._absorb(LatentState(deterministic, stochastic), null_action, summary, null_time)

    @staticmethod
    def _evidence_summary(tokens: Tensor, visible: Tensor) -> Tensor:
        """可见证据的均值。单个已测指标时就是它的数值编码，不会被注意力冲掉。"""
        weight = visible.to(dtype=tokens.dtype).unsqueeze(-1)
        return (tokens * weight).sum(dim=1) / weight.sum(dim=1).clamp(min=1.0)

    def predict_observation(
        self,
        patient_state: LatentState,
        action_emb: Tensor,
        time_horizon: Tensor,
        latent: str = "mean",
    ) -> PatientPrediction:
        self._reject_fixed_head()
        context = self.context_proj(
            torch.cat([action_emb, time_horizon.to(dtype=action_emb.dtype).unsqueeze(-1)], dim=-1)
        )
        h_bar, prior = self.rssm.prior(patient_state, context)
        z = prior.mean if latent == "mean" else prior.rsample()
        return PatientPrediction(
            dist=self.decode(h_bar, z, action_emb),
            h_bar=h_bar,
            prior=prior,
            z=z,
            context=context,
            action_emb=action_emb,
        )

    def predict_from_state(
        self,
        state: LatentState,
        action_type: Tensor,
        action_target: Tensor,
        action_time: Tensor,
        latent: str = "mean",
    ) -> PatientPrediction:
        self._reject_fixed_head()
        action_emb = self.representation.action(action_type, action_target, action_time)
        return self.predict_observation(state, action_emb, action_time, latent=latent)

    def query_observation(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        state = self.initial_state(batch)
        return self.decode_observation(state, batch["query_concept"], batch["query_time"])

    def decode_observation(self, state: LatentState, concept: Tensor, time_delta: Tensor) -> dict[str, Tensor]:
        if getattr(self, "concept_head", None) is None:
            raise RuntimeError("当前患者模型没有概念条件化预测头。")
        batch, queries = concept.shape
        expanded = state.expand_queries(queries)
        flat_concept = concept.reshape(batch * queries)
        embedding = self.representation.numeric.concept(flat_concept)
        prediction = self.concept_head.predict(
            expanded.deterministic,
            expanded.stochastic,
            embedding,
            time_delta.reshape(batch * queries),
            flat_concept,
        )
        return {key: value.reshape(batch, queries, *value.shape[1:]) for key, value in prediction.items()}

    def concept_nll(self, batch: dict[str, Tensor]) -> Tensor:
        total, count = self.concept_nll_total(batch)
        return total / count.clamp(min=1.0)

    def concept_nll_total(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        state = self.initial_state(batch)
        return self.nll_from_latent(state.deterministic, state.stochastic, batch, batch["query_time"])

    def nll_from_latent(
        self,
        deterministic: Tensor,
        stochastic: Tensor,
        batch: dict[str, Tensor],
        time_delta: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if getattr(self, "concept_head", None) is None:
            raise RuntimeError("当前患者模型没有概念条件化预测头。")
        queries = batch["query_concept"].shape[1]
        expanded = LatentState(deterministic, stochastic).expand_queries(queries)
        concept = batch["query_concept"].reshape(-1)
        if time_delta.ndim == 1:
            time = time_delta[:, None].expand(-1, queries).reshape(-1)
        else:
            time = time_delta.reshape(-1)
        return self.concept_head.nll_total(
            expanded.deterministic,
            expanded.stochastic,
            self.representation.numeric.concept(concept),
            time,
            concept,
            batch["query_target"].reshape(-1),
            batch["query_mask"].reshape(-1),
        )

    def evidence_of(self, batch: dict[str, Tensor]) -> Tensor:
        tokens = self.representation.encode_tokens(batch)
        visible = batch["token_mask"].bool() & batch["patient_visible"].bool()
        return self._evidence_summary(tokens, visible)

    def _elapsed_context(self, elapsed_days: Tensor) -> tuple[Tensor, Tensor]:
        encoded = elapsed_units(elapsed_days)
        action = encoded.new_zeros(encoded.shape[0], self.action_dim)
        context = self.context_proj(torch.cat([action, encoded.unsqueeze(-1)], dim=-1))
        return context, encoded

    def observational_transition(
        self,
        state: LatentState,
        evidence: Tensor,
        elapsed_days: Tensor,
    ) -> tuple[Tensor, Normal, Normal, Tensor, Tensor]:
        """用真实间隔推进状态。动作槽保持为零，未来观察只进入后验。"""
        context, encoded = self._elapsed_context(elapsed_days)
        deterministic, prior = self.rssm.prior(state, context)
        posterior = self.rssm.posterior(deterministic, evidence, context)
        return deterministic, prior, posterior, context, encoded

    def forecast_observation(
        self,
        state: LatentState,
        elapsed_days: Tensor,
        concept: Tensor,
        latent: str = "mean",
    ) -> dict[str, Tensor]:
        """从当前患者状态预测下一次访视。不读取那一次的观察，也不构造治疗动作。"""
        if getattr(self, "concept_head", None) is None:
            raise RuntimeError("当前患者模型没有概念条件化预测头。")
        if latent not in {"mean", "sample"}:
            raise ValueError(f"未知潜变量取值: {latent}")
        context, encoded = self._elapsed_context(elapsed_days)
        deterministic, prior = self.rssm.prior(state, context)
        stochastic = prior.rsample() if latent == "sample" else prior.mean
        prediction = self.decode_observation(
            LatentState(deterministic, stochastic),
            concept,
            encoded[:, None].expand_as(concept),
        )
        prediction["prior_mean"] = prior.mean
        prediction["prior_stddev"] = prior.stddev
        return prediction

    def absorb_visit(self, state: LatentState, batch: dict[str, Tensor], elapsed_days: Tensor) -> LatentState:
        deterministic, _prior, posterior, _context, _encoded = self.observational_transition(
            state, self.evidence_of(batch), elapsed_days
        )
        draw = self.training and self.posterior_draw != "mean"
        stochastic = posterior.rsample() if draw else posterior.mean
        return LatentState(deterministic, stochastic)

    def _draw(self, distribution: Normal) -> Tensor:
        draw = self.training and self.posterior_draw != "mean"
        return distribution.rsample() if draw else distribution.mean

    def decode(self, h_bar: Tensor, z: Tensor, action_emb: Tensor) -> ObservationDistribution:
        self._reject_fixed_head()
        features = self.feature_proj(torch.cat([h_bar, z, action_emb], dim=-1))
        return self.obs_head(features)

    def _absorb(
        self,
        state: LatentState,
        action_emb: Tensor,
        obs_emb: Tensor,
        time_horizon: Tensor,
    ) -> LatentState:
        context = self.context_proj(
            torch.cat([action_emb, time_horizon.to(dtype=action_emb.dtype).unsqueeze(-1)], dim=-1)
        )
        deterministic = self.rssm.transition_hidden(state, context)
        posterior = self.rssm.posterior(deterministic, obs_emb, context)
        draw = self.training and self.posterior_draw != "mean"
        stochastic = posterior.rsample() if draw else posterior.mean
        return LatentState(deterministic, stochastic)

    def simulate_update(
        self,
        patient_state: LatentState,
        action_emb: Tensor,
        simulated_observation: Tensor,
        time_horizon: Tensor,
    ) -> LatentState:
        return self._absorb(patient_state, action_emb, simulated_observation, time_horizon)

    def factual_update(
        self,
        patient_state: LatentState,
        action_emb: Tensor,
        factual_observation: Tensor,
        time_horizon: Tensor,
    ) -> LatentState:
        return self._absorb(patient_state, action_emb, factual_observation, time_horizon)

    def rollout_states(self, batch: dict[str, Tensor]) -> list[tuple[LatentState, LatentState]]:
        state = self.initial_state(batch)
        pairs: list[tuple[LatentState, LatentState]] = []
        steps = batch["action_type"].shape[1]
        for step in range(steps):
            before = state
            action_emb = self.representation.action(
                batch["action_type"][:, step],
                batch["action_target"][:, step],
                batch["action_time"][:, step],
            )
            obs_emb = self.representation.encode_return(batch, step)
            state = self.factual_update(
                state, action_emb, obs_emb, batch["action_time"][:, step]
            )
            pairs.append((before, state))
        return pairs

    def query_nll(
        self,
        state: LatentState,
        action_type: Tensor,
        action_target: Tensor,
        action_time: Tensor,
        cont: Tensor,
        cont_mask: Tensor,
        binary: Tensor,
        binary_mask: Tensor,
        ordinal: Tensor,
        ordinal_mask: Tensor,
        supervision: Tensor,
    ) -> Tensor:
        batch, queries = action_target.shape
        prediction = self.predict_from_state(
            state.expand_queries(queries),
            action_type.reshape(batch * queries),
            action_target.reshape(batch * queries),
            action_time.reshape(batch * queries),
            latent="mean",
        )
        return self._distribution_nll(
            prediction.dist,
            cont.reshape(batch * queries, *cont.shape[2:]),
            cont_mask.reshape(batch * queries, *cont_mask.shape[2:]) * supervision.reshape(-1, 1),
            binary.reshape(batch * queries, *binary.shape[2:]),
            binary_mask.reshape(batch * queries, *binary_mask.shape[2:]) * supervision.reshape(-1, 1),
            ordinal.reshape(batch * queries, *ordinal.shape[2:]),
            ordinal_mask.reshape(batch * queries, *ordinal_mask.shape[2:]) * supervision.reshape(-1, 1),
        )

    def compute_loss(self, batch: dict[str, Tensor]) -> LossBundle:
        state = self.initial_state(batch)
        heldout = self.query_nll(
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
        clinical = self._clinical_aux(state, batch)
        prediction_terms = []
        reconstruction_terms = []
        kl_terms = []
        step0_mean = None
        steps = batch["action_type"].shape[1]
        for step in range(steps):
            prediction = self.predict_from_state(
                state,
                batch["action_type"][:, step],
                batch["action_target"][:, step],
                batch["action_time"][:, step],
                latent="mean",
            )
            if step0_mean is None:
                step0_mean = prediction.dist.cont_mean.detach()
            supervision = batch["obs_supervision"][:, step]
            prediction_terms.append(
                self._step_nll(prediction.dist, batch, step, supervision)
            )
            obs_emb = self.representation.encode_return(batch, step)
            posterior = self.rssm.posterior(prediction.h_bar, obs_emb, prediction.context)
            z_post = posterior.rsample()
            reconstruction = self.decode(prediction.h_bar, z_post, prediction.action_emb)
            reconstruction_terms.append(
                self._step_nll(reconstruction, batch, step, supervision)
            )
            kl = kl_normal(posterior, prediction.prior) / self.rssm.latent_dim
            kl_terms.append(kl * supervision)
            state = LatentState(prediction.h_bar, z_post)
        prediction_loss = torch.stack(prediction_terms).mean()
        reconstruction_loss = torch.stack(reconstruction_terms).mean()
        kl_loss = torch.clamp(torch.stack([item.mean() for item in kl_terms]).mean() - self.free_nats, min=0.0)
        loss = (
            self.lambda_prediction * prediction_loss
            + self.lambda_reconstruction * reconstruction_loss
            + self.lambda_kl * kl_loss
            + self.lambda_clinical * clinical
            + self.lambda_heldout * heldout
        )
        return LossBundle(
            loss,
            {
                "prediction": prediction_loss.detach(),
                "reconstruction": reconstruction_loss.detach(),
                "kl": kl_loss.detach(),
                "clinical": clinical.detach(),
                "heldout": heldout.detach(),
                "step0_cont_mean": step0_mean,
            },
        )

    def _clinical_aux(self, state: LatentState, batch: dict[str, Tensor]) -> Tensor:
        if self.aux_head is None or self.lambda_clinical == 0.0 or "aux_target" not in batch:
            return state.deterministic.new_zeros(())
        logits = self.aux_head(state.features)
        return bernoulli_nll(logits, batch["aux_target"], batch["aux_mask"])

    def _step_nll(
        self,
        dist: ObservationDistribution,
        batch: dict[str, Tensor],
        step: int,
        supervision: Tensor,
    ) -> Tensor:
        weight = supervision.unsqueeze(-1)
        return self._distribution_nll(
            dist,
            batch["cont"][:, step],
            batch["cont_mask"][:, step] * weight,
            batch["binary"][:, step],
            batch["binary_mask"][:, step] * weight,
            batch["ordinal"][:, step],
            batch["ordinal_mask"][:, step] * weight,
        )

    @staticmethod
    def _distribution_nll(
        dist: ObservationDistribution,
        cont: Tensor,
        cont_mask: Tensor,
        binary: Tensor,
        binary_mask: Tensor,
        ordinal: Tensor,
        ordinal_mask: Tensor,
    ) -> Tensor:
        return dist.nll(cont, cont_mask, binary, binary_mask, ordinal, ordinal_mask)
