import importlib.util

import numpy as np
import torch
import yaml
from torch.optim import AdamW

from careo.data.hualiao_store import VisitStore
from careo.data.visit_sequences import SequenceIndex, build_sequence_index
from careo.models.build import build_clinical, build_patient
from careo.models.dual_world import DualWorldModel
from careo.models.heads.concept_observation import ordinal_class_log_prob
from careo.models.latent_state import DualWorldState
from careo.models.time_encoding import elapsed_units
from careo.training.checkpoint import save_checkpoint
from careo.training.forecast import latent_gradient_report, longitudinal_loss
from careo.training.resume import assert_resume_contract, prepare_resume

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _load(name: str, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_elapsed_encoding_uses_one_year_as_the_unit():
    assert float(elapsed_units(torch.tensor(0.0))) == 0.0
    assert torch.allclose(elapsed_units(torch.tensor(365.0)), torch.tensor(1.0))


def test_ordinal_class_likelihood_matches_the_monotone_probabilities():
    raw = torch.tensor([[0.2, -0.4, 1.5, 0.0, -2.0]])
    classes = torch.tensor([3])
    log_probs = torch.stack([ordinal_class_log_prob(raw, torch.tensor([item]), classes) for item in range(3)])
    probs = log_probs.exp()
    assert torch.allclose(probs.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.allclose(-log_probs[1], -ordinal_class_log_prob(raw, torch.tensor([1]), classes))


def test_collapsed_ordinal_thresholds_keep_a_finite_gradient():
    raw = torch.zeros(4, 4, requires_grad=True)
    loss = -ordinal_class_log_prob(raw, torch.tensor([1, 1, 2, 2]), torch.full((4,), 4)).mean()
    loss.backward()
    assert torch.isfinite(loss).item()
    assert torch.isfinite(raw.grad).all()


def test_same_day_visits_keep_the_richer_row_and_patient_splits():
    store = VisitStore(
        concept_ids=("marker",),
        patient_ids=np.array(["p0", "p0", "p0", "p1", "p2", "p2", "p2", "p2", "p3", "p3"], dtype="U8"),
        encounter_ids=np.array(["a", "b", "c", "d", "e", "g", "f", "h", "i", "j"], dtype="U8"),
        split=np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=np.int8),
        time_days=np.array([0, 0, 100, 5, 1, 8, 8, 20, 0, 30], dtype=np.int32),
        values=np.zeros((10, 1), dtype=np.float32),
        levels=np.zeros((10, 1), dtype=np.int16),
        observed=np.ones((10, 1), dtype=bool),
    )
    index = build_sequence_index(store, np.array([1, 4, 2, 3, 0, 2, 2, 1, 1, 1]))
    assert index.dropped_same_day == 2
    assert index.dropped_empty == 1
    assert list(index.patient_ids) == ["p0", "p2", "p3"]
    assert list(index.split) == [0, 0, 1]
    assert list(index.rows) == [1, 2, 6, 7, 8, 9]
    assert list(index.days) == [0, 100, 8, 20, 0, 30]
    assert list(index.ids_for("train")) == [0, 1]
    assert list(index.ids_for("calib")) == [2]


def test_forecast_does_not_read_the_future_visit_or_the_action_encoder():
    model, batcher, glucose = _concept_model()
    model.eval()
    full = _visit(batcher, 0, glucose, hidden_from_input=False)
    future = _visit(batcher, 1, glucose, hidden_from_input=False)
    state = model.initial_state(full)
    concept = future["query_concept"]
    elapsed = torch.tensor([365.0])
    before = model.forecast_observation(state, elapsed, concept, latent="mean")
    changed = {key: value.clone() for key, value in future.items()}
    changed["token_value"] = changed["token_value"] + 3
    with torch.no_grad():
        for parameter in model.representation.action.parameters():
            parameter.add_(1)
    after = model.forecast_observation(state, elapsed, concept, latent="mean")
    assert torch.allclose(before["gaussian_mean"], after["gaussian_mean"])
    assert torch.allclose(before["prior_mean"], after["prior_mean"])
    with torch.no_grad():
        model.rssm.posterior_net[-1].weight.normal_(0.0, 0.05)
    _prior, posterior_before = _posteriors(model, state, future, elapsed)
    _prior_after, posterior_after = _posteriors(model, state, changed, elapsed)
    assert torch.allclose(_prior.mean, _prior_after.mean)
    assert not torch.allclose(posterior_before.mean, posterior_after.mean)


def test_longitudinal_loss_trains_the_prior_and_posterior_scale_without_the_action_encoder():
    torch.manual_seed(0)
    model, batcher, glucose = _concept_model()
    model.posterior_draw = "sample"
    model.free_nats = 0.0
    model.train()
    window = _window(batcher, glucose)
    optimizer = AdamW(model.parameters(), lr=1e-2)
    model.eval()
    before = float(longitudinal_loss(model, window).loss.detach())
    model.train()
    report = None
    for step in range(6):
        optimizer.zero_grad(set_to_none=True)
        loss = longitudinal_loss(model, window)
        assert torch.isfinite(loss.loss)
        loss.loss.backward()
        if step == 5:
            report = latent_gradient_report(model)
        optimizer.step()
    model.eval()
    after = float(longitudinal_loss(model, window).loss.detach())
    assert report["prior_nonzero"] > 0
    assert report["posterior_std_nonzero"] > 0
    assert report["action_nonzero"] == 0
    assert after < before


def test_dual_rollout_cannot_enter_the_untrained_fixed_head():
    model, batcher, glucose = _concept_model()
    cfg = _debug_config()
    clinical = build_clinical(cfg)
    dual = DualWorldModel(model, clinical, num_samples=2)
    batch = _visit(batcher, 0, glucose, hidden_from_input=True)
    state = DualWorldState(model.initial_state(batch), clinical.initial_state(batch))
    try:
        dual.rollout(
            state,
            {"type": torch.zeros(1, dtype=torch.long), "target": torch.zeros(1, dtype=torch.long), "time": torch.zeros(1)},
            torch.zeros(1, dtype=torch.long),
        )
    except RuntimeError as exc:
        assert "query_observation" in str(exc)
    else:
        raise AssertionError("双世界 rollout 仍进入了固定预测头")


def test_resume_checks_the_contract_before_replacing_weights(tmp_path):
    cfg = _debug_config()
    model = build_patient(cfg)
    saved = tmp_path / "last.pt"
    save_checkpoint(saved, model, 1, {"epoch_losses": [1.0], "best_calib": 1.0}, extra={"concept_ids": ["age"], "normalizer": {}})
    fresh = build_patient(cfg)
    with torch.no_grad():
        next(iter(fresh.parameters())).add_(1)
    snapshot = next(iter(fresh.parameters())).detach().clone()
    manifest = {
        "concept_ids": ["sex"],
        "normalizer": {},
        "posterior_draw": "sample",
        "concept_definitions": [],
        "model_config": {},
        "data_fingerprint": "abc",
    }
    try:
        prepare_resume(saved, fresh, None, manifest)
    except RuntimeError as exc:
        assert "概念索引" in str(exc)
    else:
        raise AssertionError("不一致的 checkpoint 被载入了模型")
    assert torch.equal(next(iter(fresh.parameters())).detach(), snapshot)
    matching = dict(manifest)
    matching["concept_ids"] = ["age"]
    try:
        assert_resume_contract(
            {"extra": {"concept_ids": ["age"], "normalizer": {}, "posterior_draw": "mean"}},
            {**matching, "posterior_draw": "sample"},
        )
    except RuntimeError as exc:
        assert "后验采样" in str(exc)
    else:
        raise AssertionError("后验采样模式不一致时仍允许续训")
    assert_resume_contract({"extra": {"concept_ids": ["age"], "normalizer": {}}}, matching)


def test_default_evaluation_writes_inside_the_run_directory():
    module = _load("evaluate_real_under_test", ROOT / "scripts" / "evaluate_real.py")
    assert module.default_metrics_path(ROOT / "runs" / "example") == ROOT / "runs" / "example" / "metrics.json"


def _concept_model():
    cfg = _debug_config()
    cfg["representation"]["num_units"] = 64
    cfg["representation"]["num_provenances"] = 32
    cfg["observation"]["head_type"] = "concept_conditioned"
    cfg["observation"]["num_aux"] = 0
    cfg["loss"]["lambda_clinical"] = 0.0
    batcher, contract = _batcher()
    model = build_patient(cfg, contract=contract)
    return model, batcher, contract.input_index["fasting_blood_glucose"]


def _debug_config():
    return yaml.safe_load((ROOT / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]


def _batcher():
    module = _load("real_v211_helpers", ROOT / "tests" / "test_real_v211.py")
    return module._batcher()


def _visit(batcher, row: int, glucose: int, hidden_from_input: bool):
    rows = np.array([row])
    visible = batcher.observed[rows].copy()
    hidden = np.zeros_like(visible)
    hidden[0, glucose] = True
    if hidden_from_input:
        visible &= ~hidden
    return batcher._collate(rows, visible, hidden, "compact")


def _window(batcher, glucose: int):
    batcher.normalized[1] = batcher.normalized[0] + 0.7
    batcher.model_values[1] = np.where(batcher.continuous, batcher.normalized[1], batcher.model_values[1])
    full = [_visit(batcher, row, glucose, hidden_from_input=False) for row in (0, 1)]
    masked = [_visit(batcher, row, glucose, hidden_from_input=True) for row in (0, 1)]
    return {
        "elapsed_days": torch.tensor([[0.0, 400.0]]),
        "step_mask": torch.tensor([[True, True]]),
        "full": full,
        "masked": masked,
    }


def _posteriors(model, state, batch, elapsed):
    _deterministic, prior, posterior, _context, _encoded = model.observational_transition(
        state, model.evidence_of(batch), elapsed
    )
    return prior, posterior
