import numpy as np
import torch
import yaml
from torch.optim import AdamW

from careo.data.concepts import load_concepts
from careo.data.hualiao_store import VisitStore
from careo.data.masked_batch import limit_hidden, mask_visits
from careo.data.preparation.normalizer import fit_normalizer
from careo.data.real_batch import VisitBatcher, load_normalization_config
from careo.data.targets import build_target_contract
from careo.data.tensorization import TensorSpec
from careo.models.build import build_patient
from careo.models.heads.concept_observation import monotone_ordinal_logits
from careo.training.checkpoint import load_checkpoint, save_checkpoint
from careo.training.real_pretrain import attach_concept_head

ROOT_CONFIG = __import__("pathlib").Path(__file__).resolve().parents[1]


def _batcher():
    registry = load_concepts()
    policy = load_normalization_config()
    contract = build_target_contract(
        registry,
        pinned=tuple(policy["pinned_visible"]),
        excluded=tuple(policy["excluded_targets"]),
        anthropometry=tuple(policy["anthropometry_group"]),
    )
    width = len(registry.ids)
    values = np.full((4, width), 5.0, dtype=np.float32)
    store = VisitStore(
        concept_ids=tuple(registry.ids),
        patient_ids=np.array(["p0", "p1", "p2", "p3"], dtype="U8"),
        encounter_ids=np.array(["e0", "e1", "e2", "e3"], dtype="U8"),
        split=np.zeros(4, dtype=np.int8),
        time_days=np.zeros(4, dtype=np.int32),
        values=values,
        levels=np.zeros((4, width), dtype=np.int16),
        observed=np.ones((4, width), dtype=bool),
    )
    continuous = tuple(concept.id for concept in registry.concepts if concept.value_type == "continuous")
    normalizer = fit_normalizer(values, registry.ids, np.ones(4, dtype=bool), continuous, {"alt": "log_zscore"})
    return VisitBatcher(store, normalizer, contract, registry, TensorSpec.from_registry(registry)), contract


def test_vectorized_masks_keep_the_training_constraints():
    batcher, contract = _batcher()
    observed = batcher.observed[:3]
    tasks = np.array(["random", "community_basic", "community_plus_routine"], dtype=object)
    visible, hidden = mask_visits(
        observed,
        tasks,
        np.random.default_rng(1),
        target_concepts=batcher.targets,
        pinned=batcher.pinned,
        excluded=batcher.excluded,
        hidden_by_task=batcher.hidden_by_task,
        bmi=batcher.bmi,
        height=batcher.height,
        weight=batcher.weight,
        hide_ratio_min=0.2,
        hide_ratio_max=0.8,
    )
    limited = limit_hidden(hidden, np.random.default_rng(2), 8)
    assert not np.any(visible & limited)
    assert np.all(visible[:, batcher.contract.input_index["age_years"]])
    assert not np.any(limited[:, batcher.bmi])
    assert limited.sum() <= hidden.sum()
    basic = visible[1]
    for column in np.flatnonzero(basic):
        assert batcher.resource[column] in {"demographics", "physical"}
    assert "body_mass_index" not in contract.target_ids


def test_fixed_and_compact_layouts_carry_the_same_visible_values():
    batcher, _ = _batcher()
    rows = np.array([0, 1])
    visible = batcher.observed[rows].copy()
    hidden = np.zeros_like(visible)
    hidden[:, batcher.contract.input_index["fasting_blood_glucose"]] = True
    visible &= ~hidden
    fixed = batcher._collate(rows, visible, hidden, "fixed")
    compact = batcher._collate(rows, visible, hidden, "compact")
    glucose = batcher.contract.input_index["fasting_blood_glucose"]
    assert torch.equal(fixed["query_mask"].any(dim=1), torch.ones(2, dtype=torch.bool))
    assert float(fixed["token_value"][0, glucose]) == 0.0
    compact_values = compact["token_value"][0, compact["token_mask"][0]]
    fixed_values = fixed["token_value"][0, fixed["token_mask"][0]]
    assert torch.allclose(torch.sort(compact_values).values, torch.sort(fixed_values).values)


def test_hidden_values_do_not_enter_the_fixed_batch():
    batcher, contract = _batcher()
    glucose = contract.input_index["fasting_blood_glucose"]
    rows = np.array([0])
    visible = batcher.observed[rows].copy()
    hidden = np.zeros_like(visible)
    hidden[0, glucose] = True
    visible &= ~hidden
    batcher.model_values[0, glucose] = 1.0
    first = batcher._collate(rows, visible, hidden, "fixed")
    batcher.model_values[0, glucose] = 9.0
    second = batcher._collate(rows, visible, hidden, "fixed")
    assert torch.equal(first["token_value"], second["token_value"])
    assert float(first["query_target"][0, first["query_mask"][0]][0]) == 1.0


def test_resident_fixed_batch_matches_cpu_values():
    batcher, contract = _batcher()
    glucose = contract.input_index["fasting_blood_glucose"]
    rows = np.array([0, 2])
    visible = batcher.observed[rows].copy()
    hidden = np.zeros_like(visible)
    hidden[:, glucose] = True
    visible &= ~hidden
    batcher.model_values[rows, glucose] = 1.25
    cpu = batcher._collate(rows, visible, hidden, "fixed")
    batcher.pin_matrices(torch.device("cpu"))
    resident = batcher._collate(rows, visible, hidden, "fixed")
    assert torch.equal(cpu["token_value"], resident["token_value"])
    assert torch.equal(cpu["token_mask"], resident["token_mask"])
    assert torch.allclose(cpu["query_target"], resident["query_target"])
    assert torch.equal(cpu["query_mask"], resident["query_mask"])
    assert float(resident["token_value"][0, glucose]) == 0.0
    assert float(resident["query_target"][0, resident["query_mask"][0]][0]) == 1.25


def test_monotone_ordinal_logits_do_not_increase():
    raw = torch.tensor([[0.2, -1.0, 0.4, 3.0]])
    cuts = monotone_ordinal_logits(raw)
    assert torch.all(cuts[:, 1:] <= cuts[:, :-1])


def test_eval_absorb_matches_the_explicit_posterior_and_fixed_head_is_rejected():
    model_cfg = yaml.safe_load((ROOT_CONFIG / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]
    model = build_patient(model_cfg)
    _, contract = _batcher()
    attach_concept_head(model, contract, model_cfg)
    model.eval()
    batch = {
        "token_concept": torch.tensor([[0, 1]]),
        "token_value": torch.tensor([[0.2, -0.1]]),
        "token_unit": torch.zeros(1, 2, dtype=torch.long),
        "token_time": torch.zeros(1, 2),
        "token_status": torch.zeros(1, 2, dtype=torch.long),
        "token_provenance": torch.zeros(1, 2, dtype=torch.long),
        "token_defined": torch.ones(1, 2),
        "token_mask": torch.ones(1, 2, dtype=torch.bool),
        "patient_visible": torch.ones(1, 2, dtype=torch.bool),
    }
    state = model.initial_state(batch)
    tokens = model.representation.encode_tokens(batch)
    summary = model._evidence_summary(tokens, batch["token_mask"])
    context = model.context_proj(torch.zeros(1, model.action_dim + 1))
    start = type(state)(
        model.init_proj(model.representation.fusion.pool(
            model.q_patient,
            *model.representation.fusion.encode(tokens, batch["token_mask"], batch["patient_visible"], which="patient")["patient"],
        )),
        model.rssm.initial_stochastic(1, state.deterministic.device, state.deterministic.dtype),
    )
    hidden = model.rssm.transition_hidden(start, context)
    posterior = model.rssm.posterior(hidden, summary, context)
    assert torch.allclose(state.deterministic, hidden)
    assert torch.allclose(state.stochastic, posterior.mean)
    for call in (
        lambda: model.predict_from_state(
            state,
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1),
        ),
        lambda: model.predict_observation(state, torch.zeros(1, model.action_dim), torch.zeros(1)),
        lambda: model.decode(state.deterministic, state.stochastic, torch.zeros(1, model.action_dim)),
    ):
        try:
            call()
        except RuntimeError as exc:
            assert "query_observation" in str(exc)
        else:
            raise AssertionError("固定预测头仍可被概念条件化模型调用")


def test_checkpoint_restores_weights_and_sampling_generator(tmp_path):
    model_cfg = yaml.safe_load((ROOT_CONFIG / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]
    model = build_patient(model_cfg)
    optimizer = AdamW(model.parameters(), lr=1e-2)
    parameter = next(model.parameters())
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    rng = np.random.default_rng(4)
    path = tmp_path / "last.pt"
    save_checkpoint(path, model, 1, {"epoch": 1}, optimizer, clinic_rng=rng)
    expected = rng.random()
    fresh = build_patient(model_cfg)
    restored = np.random.default_rng(0)
    load_checkpoint(path, fresh, clinic_rng=restored, restore_rng=False)
    left = torch.cat([item.detach().reshape(-1) for item in model.parameters()])
    right = torch.cat([item.detach().reshape(-1) for item in fresh.parameters()])
    assert torch.allclose(left, right)
    assert restored.random() == expected


def test_factory_requires_an_explicit_concept_contract():
    model_cfg = yaml.safe_load((ROOT_CONFIG / "configs" / "model_real_v21.yaml").read_text(encoding="utf-8"))["model"]
    try:
        build_patient(model_cfg)
    except ValueError as exc:
        assert "contract" in str(exc)
    else:
        raise AssertionError("工厂在没有 contract 时仍创建了概念预测头")


def test_concept_calibration_shifts_the_shared_gaussian():
    from careo.models.heads.concept_observation import build_concept_head

    _, contract = _batcher()
    model_cfg = yaml.safe_load((ROOT_CONFIG / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]
    model_cfg["observation"]["calibration"] = "concept"
    head = build_concept_head(contract, model_cfg)
    fused = torch.zeros(2, model_cfg["patient_world"]["hidden_dim"])
    concept = torch.tensor([contract.input_index["fasting_blood_glucose"], contract.input_index["creatinine"]])
    head.gaussian_scale.data.fill_(2.0)
    head.gaussian_bias.data.fill_(0.5)
    head.gaussian_log_std_shift.data.fill_(-0.25)
    mean, log_std = head._gaussian_params(fused, concept)
    assert torch.allclose(mean, torch.full_like(mean, 0.5))
    assert torch.allclose(log_std, torch.full_like(log_std, -0.25))


def test_missing_cache_fingerprint_is_not_accepted():
    from careo.data.hualiao_store import _cache_matches, _concept_definition_lines
    from careo.data.concepts import load_concepts

    assert not _cache_matches("", "abc", ("age_years",), ("age_years",))
    lines = _concept_definition_lines(load_concepts())
    assert lines[0].startswith("schema:")
    assert any(line.startswith("hbsag|") and "negative,weak_positive,positive" in line for line in lines)


def test_resume_restores_the_previous_best_and_optimizer_step(tmp_path):
    import importlib.util

    from careo.training.checkpoint import load_checkpoint, save_checkpoint

    spec = importlib.util.spec_from_file_location("train_real_under_test", ROOT_CONFIG / "scripts" / "train_real.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _restore_progress = module._restore_progress

    model_cfg = yaml.safe_load((ROOT_CONFIG / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]
    first = build_patient(model_cfg)
    second = build_patient(model_cfg)
    second.load_state_dict(first.state_dict())
    opt_first = AdamW(first.parameters(), lr=1e-3)
    opt_second = AdamW(second.parameters(), lr=1e-3)

    def step(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = sum(parameter.square().mean() for parameter in model.parameters())
        loss.backward()
        optimizer.step()

    step(first, opt_first)
    step(second, opt_second)
    path = tmp_path / "last.pt"
    save_checkpoint(
        path,
        second,
        2,
        {"epoch_losses": [1.5, 1.2], "calib_losses": [1.1, 0.9], "epoch_seconds": [3.0, 2.0], "best_calib": 0.9},
        opt_second,
    )
    payload = {"step": 2, "config": {"epoch_losses": [1.5, 1.2], "calib_losses": [1.1, 0.9], "epoch_seconds": [3.0, 2.0], "best_calib": 0.9}}
    losses, calibs, seconds, best, start, stall = _restore_progress(payload)
    assert losses == [1.5, 1.2]
    assert calibs == [1.1, 0.9]
    assert seconds == [3.0, 2.0]
    assert best == 0.9
    assert start == 3
    assert stall == 0
    stalled = dict(payload)
    stalled["config"] = dict(payload["config"])
    stalled["config"]["stall"] = 4
    assert _restore_progress(stalled)[-1] == 4
    try:
        _restore_progress({"step": 1, "config": {}})
    except RuntimeError as exc:
        assert "best_calib" in str(exc)
    else:
        raise AssertionError("缺少最佳校准损失时仍允许续训")
    resumed = build_patient(model_cfg)
    opt_resumed = AdamW(resumed.parameters(), lr=1e-3)
    load_checkpoint(path, resumed, opt_resumed, restore_rng=False, strict=True)
    step(first, opt_first)
    step(resumed, opt_resumed)
    for left, right in zip(first.parameters(), resumed.parameters()):
        assert torch.allclose(left, right)
