import math
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.optim import AdamW

from careo.data.concepts import load_concepts
from careo.data.hualiao_store import VisitStore
from careo.data.masked_batch import constrain_visibility
from careo.data.preparation.normalizer import fit_normalizer
from careo.data.real_batch import VisitBatcher, load_normalization_config
from careo.data.targets import build_target_contract
from careo.data.tensorization import TensorSpec
from careo.models.build import build_patient
from careo.models.heads.concept_observation import _categorical_elements, _ordinal_elements
from careo.schemas.observation import STATUSES
from careo.training.checkpoint import load_checkpoint, save_checkpoint
from careo.training.real_pretrain import (
    assert_model_capacity,
    attach_concept_head,
    build_real_model,
    concept_nll,
)

ROOT = Path(__file__).resolve().parents[1]


def _contract():
    registry = load_concepts()
    policy = load_normalization_config()
    contract = build_target_contract(
        registry,
        pinned=tuple(policy["pinned_visible"]),
        excluded=tuple(policy["excluded_targets"]),
        anthropometry=tuple(policy["anthropometry_group"]),
    )
    return registry, policy, contract


def test_concept_and_query_indices_match():
    registry, _, contract = _contract()
    for concept_id in ("urine_protein", "urine_glucose", "urine_ketone", "urine_occult_blood", "urine_leukocyte"):
        assert contract.family_of(concept_id) == "ordinal"
        assert contract.classes_of(concept_id) == 6
        assert concept_id in contract.target_ids
    for concept_id in ("hbsag", "hbsab", "hbeag", "hbeab", "hbcab"):
        assert contract.family_of(concept_id) == "categorical"
        assert contract.classes_of(concept_id) == 3
    assert contract.family_of("fasting_blood_glucose") == "gaussian"
    for concept_id in ("age_years", "sex", "body_mass_index"):
        assert concept_id not in contract.target_ids
    for concept_id in contract.target_ids:
        assert contract.query_index[concept_id] == contract.input_index[concept_id]
    assert len(registry.ids) == 43


def test_real_config_keeps_fixed_head_and_disables_backbone():
    registry, _, contract = _contract()
    model_cfg = yaml.safe_load((ROOT / "configs" / "model_real_v21.yaml").read_text(encoding="utf-8"))["model"]
    spec = TensorSpec.from_registry(registry)
    assert_model_capacity(model_cfg, spec, contract)
    assert model_cfg["observation"]["ordinal_classes"] == 4
    assert model_cfg["backbone"]["enabled"] is False


def test_normalizer_uses_only_train_rows_and_roundtrips():
    values = np.array([[0.0, 1.0], [2.0, math.e], [100.0, 80.0]], dtype=np.float32)
    train = np.array([True, True, False])
    normalizer = fit_normalizer(values, ["creatinine", "tsh"], train, ["creatinine", "tsh"], {"tsh": "log_zscore"})
    assert abs(normalizer.mu["creatinine"] - 1.0) < 1e-5
    assert abs(normalizer.inverse("creatinine", normalizer.transform("creatinine", 2.0)) - 2.0) < 1e-4
    assert abs(normalizer.inverse("tsh", normalizer.transform("tsh", math.e)) - math.e) < 1e-4
    logged = fit_normalizer(
        np.array([[0.0], [math.e - 1.0], [50.0]], dtype=np.float32),
        ["hs_crp"],
        np.array([True, True, False]),
        ["hs_crp"],
        {"hs_crp": "log1p_zscore"},
    )
    assert abs(logged.inverse("hs_crp", logged.transform("hs_crp", math.e - 1.0)) - (math.e - 1.0)) < 1e-4


def test_mask_keeps_age_and_drops_bmi_when_height_is_hidden():
    _, _, contract = _contract()
    width = len(contract.input_index)
    observed = np.ones(width, dtype=bool)
    hidden = np.zeros(width, dtype=bool)
    hidden[contract.input_index["height"]] = True
    visible, hidden = constrain_visibility(
        observed,
        hidden,
        pinned=np.array([concept_id in contract.pinned for concept_id in contract.input_index]),
        excluded=np.array([concept_id not in contract.query_index for concept_id in contract.input_index]),
        bmi=contract.input_index["body_mass_index"],
        height=contract.input_index["height"],
        weight=contract.input_index["body_weight"],
    )
    assert visible[contract.input_index["age_years"]]
    assert visible[contract.input_index["sex"]]
    assert not visible[contract.input_index["body_mass_index"]]
    assert not hidden[contract.input_index["body_mass_index"]]
    assert hidden[contract.input_index["height"]]


def test_resource_mask_does_not_reveal_unsampled_labs():
    registry, _, contract = _contract()
    width = len(registry.ids)
    values = np.full((2, width), 5.0, dtype=np.float32)
    levels = np.zeros((2, width), dtype=np.int16)
    observed = np.ones((2, width), dtype=bool)
    store = VisitStore(
        concept_ids=tuple(registry.ids),
        patient_ids=np.array(["a", "b"], dtype="U8"),
        encounter_ids=np.array(["e0", "e1"], dtype="U8"),
        split=np.zeros(2, dtype=np.int8),
        time_days=np.zeros(2, dtype=np.int32),
        values=values,
        levels=levels,
        observed=observed,
    )
    continuous = tuple(concept.id for concept in registry.concepts if concept.value_type == "continuous")
    normalizer = fit_normalizer(values, registry.ids, np.array([True, True]), continuous, {"alt": "log_zscore"}, "zscore")
    batcher = VisitBatcher(store, normalizer, contract, registry, TensorSpec.from_registry(registry))
    batch = batcher.sample_batch(
        np.array([0]),
        np.random.default_rng(0),
        task_weights={"random": 0.5, "community_basic": 0.25, "community_plus_routine": 0.25},
        queries=2,
        hide_ratio_min=0.2,
        hide_ratio_max=0.8,
        fixed_tasks=["community_basic"],
    )
    visible = batch["token_concept"][0, batch["token_mask"][0]].tolist()
    hidden = batch["query_concept"][0, batch["query_mask"][0]].tolist()
    assert contract.input_index["age_years"] in visible
    assert len(hidden) <= 2
    for index in visible:
        assert registry.get(registry.ids[index]).resource in {"demographics", "physical"}
    for index in hidden:
        assert registry.ids[index] != "body_mass_index"
        assert registry.get(registry.ids[index]).resource in {"routine_lab", "extended_lab", "specialty"}


def test_ordinal_extra_cuts_do_not_enter_the_loss():
    logits = torch.zeros(1, 5, requires_grad=True)
    loss = _ordinal_elements(logits, torch.tensor([1.0]), torch.tensor([3]), 5)
    loss.backward()
    assert torch.all(logits.grad[0, 2:] == 0)
    assert logits.grad[0, :2].abs().sum() > 0
    wide = torch.zeros(1, 3, requires_grad=True)
    categorical = _categorical_elements(wide, torch.tensor([2.0]), torch.tensor([3]))
    categorical.backward()
    assert torch.isfinite(categorical)


def test_real_batch_backward_and_checkpoint_roundtrip(tmp_path):
    registry, _, contract = _contract()
    model_cfg = yaml.safe_load((ROOT / "configs" / "model_debug.yaml").read_text(encoding="utf-8"))["model"]
    model = build_patient(model_cfg)
    assert model.obs_head.n_ord_classes == 4
    attach_concept_head(model, contract, model_cfg)
    glucose = contract.input_index["fasting_blood_glucose"]
    urine = contract.input_index["urine_protein"]
    age = contract.input_index["age_years"]
    status = STATUSES.index("observed")
    batch = {
        "token_concept": torch.tensor([[age, glucose, 0, 0], [age, urine, 0, 0]]),
        "token_value": torch.tensor([[0.1, 0.2, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        "token_unit": torch.zeros(2, 4, dtype=torch.long),
        "token_time": torch.zeros(2, 4),
        "token_status": torch.full((2, 4), status),
        "token_provenance": torch.zeros(2, 4, dtype=torch.long),
        "token_defined": torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]),
        "token_mask": torch.tensor([[True, True, False, False], [True, True, False, False]]),
        "patient_visible": torch.tensor([[True, True, False, False], [True, True, False, False]]),
        "query_concept": torch.tensor([[glucose, urine], [urine, glucose]]),
        "query_target": torch.tensor([[0.3, 2.0], [4.0, -0.2]]),
        "query_time": torch.zeros(2, 2),
        "query_mask": torch.ones(2, 2, dtype=torch.bool),
    }
    model.train()
    loss = concept_nll(model, batch)
    loss.backward()
    assert torch.isfinite(loss)
    before = model.concept_head.to_gaussian.bias.detach().clone()
    AdamW(model.parameters(), lr=1e-2).step()
    assert not torch.equal(before, model.concept_head.to_gaussian.bias)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, 1, {"stage": "test"})
    fresh = build_real_model(model_cfg, contract)
    load_checkpoint(path, fresh, restore_rng=False)
    left = torch.cat([parameter.detach().reshape(-1) for parameter in model.parameters()])
    right = torch.cat([parameter.detach().reshape(-1) for parameter in fresh.parameters()])
    assert torch.allclose(left, right)


def test_patient_splits_are_disjoint_when_archive_is_present():
    path = Path(r"F:\Care-o_Data\careo_processed\v1\canonical\hualiao\patients.parquet")
    if not path.exists():
        return
    import pandas as pd

    frame = pd.read_parquet(path, columns=["patient_id", "split"])
    assert frame["patient_id"].is_unique
    groups = [set(frame.loc[frame["split"] == name, "patient_id"]) for name in ("train", "calib", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
