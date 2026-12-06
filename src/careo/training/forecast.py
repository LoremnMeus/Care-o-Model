from __future__ import annotations

import torch
from torch import Tensor

from careo.models.latent_state import LatentState
from careo.models.patient_world import PatientWorldModel
from careo.training.losses import LossBundle, kl_normal


def longitudinal_loss(model: PatientWorldModel, window: dict) -> LossBundle:
    """未来预测、后验重建、先验后验 KL，以及每一访视上的同期遮盖。"""
    full = window["full"]
    masked = window["masked"]
    elapsed = window["elapsed_days"]
    step_mask = window["step_mask"]
    future_total = elapsed.new_zeros(())
    future_count = elapsed.new_zeros(())
    recon_total = elapsed.new_zeros(())
    recon_count = elapsed.new_zeros(())
    same_total = elapsed.new_zeros(())
    same_count = elapsed.new_zeros(())
    kl_total = elapsed.new_zeros(())
    kl_count = elapsed.new_zeros(())
    opened = model.concept_nll_total(masked[0])
    same_total = same_total + opened[0]
    same_count = same_count + opened[1]
    state = model.initial_state(full[0])
    for step in range(1, len(full)):
        active = step_mask[:, step]
        evidence = model.evidence_of(full[step])
        deterministic, prior, posterior, context, encoded = model.observational_transition(
            state, evidence, elapsed[:, step]
        )
        prior_z = model._draw(prior)
        posterior_z = model._draw(posterior)
        future = model.nll_from_latent(deterministic, prior_z, full[step], encoded)
        recon = model.nll_from_latent(deterministic, posterior_z, full[step], encoded)
        masked_posterior = model.rssm.posterior(deterministic, model.evidence_of(masked[step]), context)
        same = model.nll_from_latent(
            deterministic,
            model._draw(masked_posterior),
            masked[step],
            torch.zeros_like(encoded),
        )
        future_total = future_total + future[0]
        future_count = future_count + future[1]
        recon_total = recon_total + recon[0]
        recon_count = recon_count + recon[1]
        same_total = same_total + same[0]
        same_count = same_count + same[1]
        kl_each = kl_normal(posterior, prior).float() / model.rssm.latent_dim
        weight = active.to(dtype=kl_each.dtype)
        kl_total = kl_total + (kl_each * weight).sum()
        kl_count = kl_count + weight.sum()
        updated = LatentState(deterministic, posterior_z)
        keep = active.view(-1, 1)
        state = LatentState(
            torch.where(keep, updated.deterministic, state.deterministic),
            torch.where(keep, updated.stochastic, state.stochastic),
        )
    future_loss = future_total / future_count.clamp(min=1.0)
    recon_loss = recon_total / recon_count.clamp(min=1.0)
    same_loss = same_total / same_count.clamp(min=1.0)
    kl_loss = torch.clamp(kl_total / kl_count.clamp(min=1.0) - model.free_nats, min=0.0)
    loss = (
        model.lambda_prediction * future_loss
        + model.lambda_reconstruction * recon_loss
        + model.lambda_kl * kl_loss
        + model.lambda_heldout * same_loss
    )
    return LossBundle(
        loss,
        {
            "future": future_loss.detach(),
            "reconstruction": recon_loss.detach(),
            "kl": kl_loss.detach(),
            "same_visit": same_loss.detach(),
        },
    )


def latent_gradient_report(model: PatientWorldModel) -> dict[str, float]:
    latent = model.rssm.latent_dim
    posterior_weight = model.rssm.posterior_net[-1].weight.grad
    prior_weight = model.rssm.prior_net[-1].weight.grad
    action = [
        parameter.grad
        for name, parameter in model.named_parameters()
        if name.startswith("representation.action")
    ]
    action_nonzero = 0.0
    if any(grad is not None and float(grad.abs().sum()) > 0 for grad in action):
        action_nonzero = 1.0
    return {
        "prior_nonzero": _nonzero_fraction(prior_weight),
        "posterior_mean_nonzero": _nonzero_fraction(None if posterior_weight is None else posterior_weight[:latent]),
        "posterior_std_nonzero": _nonzero_fraction(None if posterior_weight is None else posterior_weight[latent:]),
        "action_nonzero": action_nonzero,
    }


def _nonzero_fraction(grad: Tensor | None) -> float:
    if grad is None or grad.numel() == 0:
        return 0.0
    return float((grad.abs() > 0).float().mean())


def score_careo_window(model: PatientWorldModel, window: dict) -> dict[str, float]:
    """完整前缀和仅上一访视两种历史，比较同一次未来查询。评估时使用先验均值。"""
    was_training = model.training
    model.eval()
    totals = {key: 0.0 for key in (
        "full_sum", "full_count", "reset_sum", "reset_count",
        "gaussian_full_sum", "gaussian_full_count", "gaussian_reset_sum", "gaussian_reset_count",
        "covered_full", "covered_reset", "prior_std_sum", "prior_std_count",
    )}
    full = window["full"]
    elapsed = window["elapsed_days"]
    step_mask = window["step_mask"]
    with torch.no_grad():
        state = model.initial_state(full[0])
        for step in range(1, len(full)):
            active = step_mask[:, step]
            deterministic, prior, posterior, _context, encoded = model.observational_transition(
                state, model.evidence_of(full[step]), elapsed[:, step]
            )
            _add_prediction(totals, "full", model, deterministic, prior.mean, full[step], encoded)
            _add_coverage(totals, "covered_full", model, deterministic, prior.mean, full[step], encoded)
            reset = model.initial_state(full[step - 1])
            reset_det, reset_prior, _posterior, _context, reset_encoded = model.observational_transition(
                reset, model.evidence_of(full[step]), elapsed[:, step]
            )
            _add_prediction(totals, "reset", model, reset_det, reset_prior.mean, full[step], reset_encoded)
            _add_coverage(totals, "covered_reset", model, reset_det, reset_prior.mean, full[step], reset_encoded)
            if bool(active.any()):
                totals["prior_std_sum"] += float(prior.stddev[active].detach().mean())
                totals["prior_std_count"] += 1.0
            updated = LatentState(deterministic, posterior.mean)
            keep = active.view(-1, 1)
            state = LatentState(
                torch.where(keep, updated.deterministic, state.deterministic),
                torch.where(keep, updated.stochastic, state.stochastic),
            )
    model.train(was_training)
    return totals


def _add_prediction(totals, name, model, deterministic, stochastic, batch, encoded) -> None:
    total, count = model.nll_from_latent(deterministic, stochastic, batch, encoded)
    totals[f"{name}_sum"] += float(total.detach())
    totals[f"{name}_count"] += float(count.detach())
    concept = batch["query_concept"]
    gaussian = batch["query_mask"] & (model.concept_head.family_of[concept] == 0)
    copied = dict(batch)
    copied["query_mask"] = gaussian
    gaussian_total, gaussian_count = model.nll_from_latent(deterministic, stochastic, copied, encoded)
    totals[f"gaussian_{name}_sum"] += float(gaussian_total.detach())
    totals[f"gaussian_{name}_count"] += float(gaussian_count.detach())


def _add_coverage(totals, name, model, deterministic, stochastic, batch, encoded) -> None:
    concept = batch["query_concept"]
    gaussian = batch["query_mask"] & (model.concept_head.family_of[concept] == 0)
    if not bool(gaussian.any()):
        return
    prediction = model.decode_observation(
        LatentState(deterministic, stochastic),
        concept,
        encoded[:, None].expand_as(concept),
    )
    error = (batch["query_target"] - prediction["gaussian_mean"]).abs()
    limit = 1.6448536269514722 * prediction["gaussian_log_std"].exp()
    totals[name] += float((error[gaussian] <= limit[gaussian]).float().sum())


def empty_score() -> dict[str, float]:
    return {key: 0.0 for key in (
        "full_sum", "full_count", "reset_sum", "reset_count",
        "gaussian_full_sum", "gaussian_full_count", "gaussian_reset_sum", "gaussian_reset_count",
        "covered_full", "covered_reset", "prior_std_sum", "prior_std_count",
    )}


def combine_scores(items: list[dict[str, float]]) -> dict[str, float]:
    merged = empty_score()
    for item in items:
        for key, value in item.items():
            merged[key] += value
    return merged


def export_score(totals: dict[str, float]) -> dict[str, float]:
    def ratio(total: str, count: str) -> float:
        return totals[total] / totals[count] if totals[count] else 0.0

    return {
        "mixed_nll_full_history": ratio("full_sum", "full_count"),
        "mixed_nll_previous_visit": ratio("reset_sum", "reset_count"),
        "gaussian_nll_full_history": ratio("gaussian_full_sum", "gaussian_full_count"),
        "gaussian_nll_previous_visit": ratio("gaussian_reset_sum", "gaussian_reset_count"),
        "gaussian_coverage90_full_history": ratio("covered_full", "gaussian_full_count"),
        "gaussian_coverage90_previous_visit": ratio("covered_reset", "gaussian_reset_count"),
        "queries": totals["full_count"],
        "gaussian_queries": totals["gaussian_full_count"],
        "mean_prior_stddev": ratio("prior_std_sum", "prior_std_count"),
    }
