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
    try:
        model.predict_from_state(
            state,
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1, dtype=torch.long),
            torch.zeros(1),
        )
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
