from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW

from careo.data.synthetic import OBSERVED, SyntheticClinic
from careo.inference.calibration import gaussian_calibration
from careo.inference.state_manager import StateManager
from careo.models.build import build_unified, parameter_report
from careo.models.dual_world import DualWorldModel
from careo.training.checkpoint import load_checkpoint, save_checkpoint

MASK_KEYS = (
    "cont_mask",
    "binary_mask",
    "ordinal_mask",
    "obs_supervision",
    "held_cont_mask",
    "held_binary_mask",
    "held_ordinal_mask",
    "held_supervision",
    "aux_mask",
    "stage_mask",
    "transition_mask",
    "disposition_mask",
    "reason_mask",
    "event_present",
)


def clone_batch(batch: dict) -> dict:
    return {key: value.detach().clone() if torch.is_tensor(value) else value for key, value in batch.items()}


def _finite_loss(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    batch = clinic.sample_batch(4, 3, 3, device)
    bundle = model.compute_patient_loss(batch)
    bundle.loss.backward()
    assert torch.isfinite(bundle.loss), "患者损失不是有限数"
    model.zero_grad(set_to_none=True)


def _status_and_fusion(model: DualWorldModel) -> None:
    numeric = model.patient_world.representation.numeric
    concept = torch.zeros(5, dtype=torch.long)
    value = torch.zeros(5)
    unit = torch.zeros(5, dtype=torch.long)
    delta = torch.zeros(5)
    provenance = torch.zeros(5, dtype=torch.long)
    defined = torch.tensor([0, 1, 0, 1, 0], dtype=torch.float32)
    status = torch.arange(5)
    encoded = numeric(concept, value, unit, delta, status, provenance, defined)
    for left in range(5):
        for right in range(left + 1, 5):
            assert not torch.allclose(encoded[left], encoded[right]), "不同观察状态被编成了同一个向量"

    model.eval()
    fusion = model.patient_world.representation.fusion
    batch, count, dim = 2, 3, fusion.null.shape[-1]
    tokens = torch.randn(batch, count, dim)
    mask = torch.ones(batch, count, dtype=torch.bool)
    visible = torch.ones(batch, count, dtype=torch.bool)
    visible[:, -1] = False
    first = fusion.encode(tokens, mask, visible, which="both")
    changed = tokens.clone()
    changed[:, -1] = changed[:, -1] + 5
    second = fusion.encode(changed, mask, visible, which="both")
    patient_a = fusion.pool(model.patient_world.q_patient, first["patient"][0], first["patient"][1])
    patient_b = fusion.pool(model.patient_world.q_patient, second["patient"][0], second["patient"][1])
    clinical_a = model.clinical_world._pool(first["clinical"][0], first["clinical"][1])
    clinical_b = model.clinical_world._pool(second["clinical"][0], second["clinical"][1])
    assert torch.allclose(patient_a, patient_b, atol=1e-5), "患者查询读到了不可见的临床 token"
    assert not torch.allclose(clinical_a, clinical_b, atol=1e-4), "临床查询没有使用可见范围内的 token"


def _future_does_not_enter_prior(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    model.eval()
    batch = clinic.sample_batch(4, 3, 3, device)
    original = model.compute_patient_loss(batch).parts["step0_cont_mean"]
    leaked = clone_batch(batch)
    leaked["cont"][:, 1:] = leaked["cont"][:, 1:] + 4
    leaked["ret_value"][:, 1:] = leaked["ret_value"][:, 1:] + 4
    leaked["binary"][:, 1:] = 1.0 - leaked["binary"][:, 1:]
    leaked["held_cont"] = leaked["held_cont"] + 3
    leaked["stage"][:, 1:] = (leaked["stage"][:, 1:] + 1) % 4
    changed = model.compute_patient_loss(leaked).parts["step0_cont_mean"]
    assert torch.allclose(original, changed, atol=1e-5), "未来观察改变了当前先验预测"
    action_changed = clone_batch(batch)
    action_changed["action_target"][:, 0] = (action_changed["action_target"][:, 0] + 1) % clinic.n_cont
    moved = model.compute_patient_loss(action_changed).parts["step0_cont_mean"]
    assert not torch.allclose(original, moved, atol=1e-4), "动作没有进入先验预测"


def _state_isolation(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    model.eval()
    batch = clinic.sample_batch(4, 3, 3, device)
    manager = StateManager(model)
    state = manager.reset(batch)
    before_patient = state.patient.deterministic.clone()
    before_clinical = state.clinical.deterministic.clone()
    action = {
        "type": batch["action_type"][:, 0],
        "target": batch["action_target"][:, 0],
        "time": batch["action_time"][:, 0],
    }
    result = manager.simulate(action, batch["resource"][:, 0], num_samples=4)
    assert torch.equal(state.patient.deterministic, before_patient), "模拟改写了患者持久状态"
    assert torch.equal(state.clinical.deterministic, before_clinical), "模拟改写了临床持久状态"
    assert result.samples.shape[0] == 4
    assert result.clinical_logits["stage"].shape[0] == 4


def _missing_supervision_has_no_gradient(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    model.train()
    batch = clinic.sample_batch(4, 3, 3, device)
    for key in MASK_KEYS:
        batch[key] = torch.zeros_like(batch[key])
    model.zero_grad(set_to_none=True)
    loss = model.compute_patient_loss(batch).loss
    loss.backward()
    for parameter in model.patient_world.parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all()
            assert float(parameter.grad.abs().max()) < 1e-6, "缺失监督仍然产生了患者梯度"


def _gradient_paths(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    batch = clinic.sample_batch(4, 3, 3, device)
    for key in ("stage_mask", "transition_mask", "disposition_mask", "reason_mask", "event_present"):
        batch[key] = torch.ones_like(batch[key])
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    clinical_loss = model.compute_clinical_loss(batch).loss
    clinical_loss.backward()
    for parameter in model.patient_world.parameters():
        if parameter.grad is not None:
            assert float(parameter.grad.abs().max()) < 1e-6, "临床损失流进了患者世界模型"
    assert any(
        parameter.grad is not None and float(parameter.grad.abs().sum()) > 0
        for parameter in model.clinical_world.parameters()
    ), "临床损失没有训练 C-WM"
    model.zero_grad(set_to_none=True)
    model.compute_patient_loss(batch).loss.backward()
    for parameter in model.clinical_world.parameters():
        assert parameter.grad is None, "患者损失流进了临床世界模型"


def _observation_changes_clinical(model: DualWorldModel, clinic: SyntheticClinic, device: str) -> None:
    model.eval()
    batch = clinic.sample_batch(4, 3, 3, device)
    state = model.initial_state(batch)
    action_emb = model.patient_world.representation.action(
        batch["action_type"][:, 0], batch["action_target"][:, 0], batch["action_time"][:, 0]
    )
    resource = model.clinical_world.resource_encoder(batch["resource"][:, 0])
    evidence = model.patient_world.representation.fusion.null.shape[-1]
    base = torch.zeros(batch["action_type"].shape[0], evidence, device=device)
    alt = base + 3
    first = model.clinical_world.predict_transition(
        state.clinical, state.patient, state.patient, action_emb, base, resource
    ).logits["stage"]
    second = model.clinical_world.predict_transition(
        state.clinical, state.patient, state.patient, action_emb, alt, resource
    ).logits["stage"]
    assert not torch.allclose(first, second, atol=1e-4), "不同观察没有改变 C-WM 预测"


def _unified_control(model_cfg: dict[str, Any], clinic: SyntheticClinic, device: str) -> None:
    unified = build_unified(model_cfg).to(device)
    batch = clinic.sample_batch(2, 2, 2, device)
    bundle = unified.compute_loss(batch)
    bundle.loss.backward()
    assert torch.isfinite(bundle.loss)
    assert len([module for module in unified.modules() if isinstance(module, nn.GRUCell)]) == 1


def _checkpoint_resume(model: DualWorldModel, clinic: SyntheticClinic, device: str, tmp: Path) -> None:
    batches = [clinic.sample_batch(2, 2, 2, device) for _ in range(2)]
    optimizer = AdamW(model.patient_world.parameters(), lr=1e-3)
    model.patient_world.train()

    def run(local_model: DualWorldModel, local_optimizer: AdamW) -> list[float]:
        losses = []
        for batch in batches:
            local_optimizer.zero_grad(set_to_none=True)
            loss = local_model.compute_patient_loss(batch).loss
            loss.backward()
            local_optimizer.step()
            losses.append(float(loss.detach()))
        return losses

    run(model, optimizer)
    path = tmp / "resume.pt"
    save_checkpoint(path, model, step=2, config={"ok": True}, patient_optimizer=optimizer)
    continued = run(model, optimizer)
    restored = build_same_device(model, device)
    restored_optimizer = AdamW(restored.patient_world.parameters(), lr=1e-3)
    load_checkpoint(path, restored, patient_optimizer=restored_optimizer, restore_rng=True)
    repeated = run(restored, restored_optimizer)
    for left, right in zip(continued, repeated):
        assert abs(left - right) < 1e-4, f"checkpoint 恢复后的损失不一致: {left} vs {right}"


def build_same_device(model: DualWorldModel, device: str) -> DualWorldModel:
    from careo.models.build import build_dual

    # 结构由调用方重建。这里只为类型占位，实际在 run_structural 里注入工厂。
    del model, device
    raise RuntimeError("使用 run_structural 传入的工厂恢复模型")


def run_structural(
    model: DualWorldModel,
    model_cfg: dict[str, Any],
    clinic: SyntheticClinic,
    device: str,
    tmp: Path,
    rebuilder,
) -> None:
    global build_same_device

    def build_same_device(model: DualWorldModel, device: str) -> DualWorldModel:
        del model
        return rebuilder().to(device)

    _finite_loss(model, clinic, device)
    _status_and_fusion(model)
    _future_does_not_enter_prior(model, clinic, device)
    _state_isolation(model, clinic, device)
    _missing_supervision_has_no_gradient(model, clinic, device)
    _gradient_paths(model, clinic, device)
    _observation_changes_clinical(model, clinic, device)
    _unified_control(model_cfg, clinic, device)
    _checkpoint_resume(model, clinic, device, tmp)
    grus = [module for module in model.modules() if isinstance(module, nn.GRUCell)]
    assert len(grus) == 2
    assert grus[0].weight_hh.data_ptr() != grus[1].weight_hh.data_ptr()


def _score_patient(model: DualWorldModel, clinic: SyntheticClinic, training: dict[str, Any], batches: int) -> dict[str, float]:
    model.patient_world.eval()
    heldout = []
    prediction = []
    for _ in range(batches):
        batch = clinic.sample_batch(
            int(training["batch_size"]),
            int(training["prefix_len"]),
            int(training["heldout_queries"]),
            training["device"],
        )
        parts = model.compute_patient_loss(batch).as_floats()
        heldout.append(parts["heldout"])
        prediction.append(parts["prediction"])
    return {"heldout": float(np.mean(heldout)), "prediction": float(np.mean(prediction))}


def _sibling_mse(model: DualWorldModel, clinic: SyntheticClinic, device: str, n: int = 64) -> tuple[float, float]:
    rng = np.random.default_rng(12345)
    factors = rng.normal(size=(n, clinic.n_factors))
    signal = factors @ clinic.W.T + clinic.bias
    continuous = signal[:, : clinic.n_cont] + rng.normal(0.0, clinic.noise, size=(n, clinic.n_cont))
    evidence = clinic.evidence_batch(
        np.zeros((n, 1), dtype=np.int64),
        continuous[:, :1].astype(np.float32),
        np.full((n, 1), OBSERVED, dtype=np.int64),
        device,
    )
    empty = clinic.evidence_batch(None, np.zeros(n, dtype=np.float32), None, device)
    target = torch.ones(n, dtype=torch.long, device=device)
    action_type = torch.ones(n, dtype=torch.long, device=device)
    time = torch.zeros(n, device=device)

    def predict(batch: dict) -> torch.Tensor:
        state = model.patient_world.initial_state(batch)
        distribution = model.patient_world.predict_from_state(
            state, action_type, target, time, latent="mean"
        ).dist
        return distribution.cont_mean[:, 1]

    truth = torch.tensor(continuous[:, 1], dtype=torch.float32, device=device)
    with_evidence = predict(evidence)
    without_evidence = predict(empty)
    mse_with = float((with_evidence - truth).square().mean())
    mse_without = float((without_evidence - truth).square().mean())
    std = model.patient_world.predict_from_state(
        model.patient_world.initial_state(evidence), action_type, target, time, latent="mean"
    ).dist.cont_logstd[:, 1]
    calibration = gaussian_calibration(with_evidence, std, truth, torch.ones_like(truth))
    return mse_with, mse_without, calibration


def _factual_update_helps(model: DualWorldModel, clinic: SyntheticClinic, device: str, n: int = 64) -> tuple[float, float]:
    rng = np.random.default_rng(99)
    factors = rng.normal(size=(n, clinic.n_factors))
    signal = factors @ clinic.W.T + clinic.bias
    continuous = signal[:, : clinic.n_cont] + rng.normal(0.0, clinic.noise, size=(n, clinic.n_cont))
    evidence = clinic.evidence_batch(None, np.zeros(n, dtype=np.float32), None, device)
    state = model.patient_world.initial_state(evidence)
    target = torch.ones(n, dtype=torch.long, device=device)
    action_type = torch.ones(n, dtype=torch.long, device=device)
    time = torch.zeros(n, device=device)
    before = model.patient_world.predict_from_state(state, action_type, target, time).dist.cont_mean[:, 1]
    action_emb = model.patient_world.representation.action(
        torch.ones(n, dtype=torch.long, device=device),
        torch.zeros(n, dtype=torch.long, device=device),
        time,
    )
    obs = model.patient_world.representation.encode_flat_observation(
        torch.zeros(n, dtype=torch.long, device=device),
        torch.tensor(continuous[:, 0], dtype=torch.float32, device=device),
        torch.zeros(n, dtype=torch.long, device=device),
        time,
        torch.full((n,), OBSERVED, dtype=torch.long, device=device),
        torch.zeros(n, dtype=torch.long, device=device),
        torch.ones(n, device=device),
    )
    updated = model.patient_world.factual_update(state, action_emb, obs, time)
    after = model.patient_world.predict_from_state(updated, action_type, target, time).dist.cont_mean[:, 1]
    truth = torch.tensor(continuous[:, 1], dtype=torch.float32, device=device)
    assert not torch.allclose(before, after, atol=1e-5), "事实更新没有改变后续预测"
    before_mse = float((before - truth).square().mean())
    after_mse = float((after - truth).square().mean())
    return before_mse, after_mse


def _clinical_accuracy(model: DualWorldModel, clinic: SyntheticClinic, training: dict[str, Any], batches: int) -> float:
    model.patient_world.eval()
    model.clinical_world.eval()
    correct = 0.0
    total = 0.0
    device = training["device"]
    for _ in range(batches):
        batch = clinic.sample_batch(
            int(training["batch_size"]),
            int(training["prefix_len"]),
            int(training["heldout_queries"]),
            device,
        )
        pairs = model.patient_world.rollout_states(batch)
        state = model.clinical_world.initial_state(batch)
        steps = batch["action_type"].shape[1]
        for step, (before, after) in enumerate(pairs):
            action_emb = model.patient_world.representation.action(
                batch["action_type"][:, step],
                batch["action_target"][:, step],
                batch["action_time"][:, step],
            )
            obs_emb = model.patient_world.representation.encode_return(batch, step)
            resource = model.clinical_world.resource_encoder(batch["resource"][:, step])
            prediction = model.clinical_world.predict_transition(
                state, before, after, action_emb, obs_emb, resource
            )
            chosen = prediction.logits["stage"].argmax(dim=-1)
            stage = batch["stage"][:, step]
            mask = batch["stage_mask"][:, step] > 0
            correct += float((chosen[mask] == stage[mask]).sum())
            total += float(mask.sum())
            state = model.clinical_world.factual_update(
                state,
                before,
                after,
                action_emb,
                obs_emb,
                batch["stage"][:, step],
                batch["transition"][:, step],
                batch["disposition"][:, step],
                batch["reason"][:, step],
                batch["event_present"][:, step],
                resource,
            )
    return correct / max(total, 1.0)


def learning_report(
    model: DualWorldModel,
    clinic: SyntheticClinic,
    training: dict[str, Any],
    before: dict[str, float],
) -> dict[str, float]:
    after = _score_patient(model, clinic, training, batches=6)
    mse_with, mse_without, calibration = _sibling_mse(model, clinic, training["device"])
    before_update, after_update = _factual_update_helps(model, clinic, training["device"])
    accuracy = _clinical_accuracy(model, clinic, training, batches=6)
    report = {
        "heldout_before": before["heldout"],
        "heldout_after": after["heldout"],
        "prediction_before": before["prediction"],
        "prediction_after": after["prediction"],
        "sibling_mse_with_evidence": mse_with,
        "sibling_mse_without_evidence": mse_without,
        "update_mse_before": before_update,
        "update_mse_after": after_update,
        "clinical_accuracy": accuracy,
        "calibration_nll": calibration["nll"],
        "calibration_z_square": calibration["z_square"],
    }
    print(report)
    if after["heldout"] >= before["heldout"] * 0.97 and after["prediction"] >= before["prediction"] * 0.97:
        raise AssertionError(f"损失没有稳定下降: {report}")
    if mse_with >= mse_without * 0.95:
        raise AssertionError(f"潜在状态没能利用相关证据: {report}")
    if after_update >= before_update * 0.98:
        raise AssertionError(f"事实更新没有改善后续预测: {report}")
    if accuracy <= 0.40:
        raise AssertionError(f"C-WM 没有学到观察条件化的过程转移: {report}")
    counts = parameter_report(model)
    report["trainable"] = counts["trainable"]
    report["world"] = counts["world"]
    return report
