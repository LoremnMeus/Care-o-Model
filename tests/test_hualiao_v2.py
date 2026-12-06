import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from careo.data.adapters.hualiao import ConversionStats, case_from_drafts, draft_from_row
from careo.data.adapters.trajectory_json import trajectory_from_dict, trajectory_to_dict
from careo.data.collator import collate_observation_sets
from careo.data.concepts import load_concepts, load_resource_profiles
from careo.data.preparation.identity import anonymize
from careo.data.preparation.splitting import assign_splits
from careo.data.preparation.validation import (
    assert_case_structure,
    assert_case_text_clean,
    assert_output_outside_repo,
)
from careo.data.tasks.masked_evidence import mask_observations, seal_derived
from careo.data.tensorization import TensorSpec, tensorize_observations
from careo.encoders.numeric import NumericEncoder
from careo.schemas.observation import Observation
from careo.schemas.patient_case import case_to_trajectory, patient_case_to_dict

ROOT = Path(__file__).resolve().parents[1]
KEY = b"test-key-32-bytes-long-value!!"


def test_registry_covers_first_batch():
    registry = load_concepts()
    assert 40 <= len(registry) <= 50
    glucose = registry.get("fasting_blood_glucose")
    assert glucose.canonical_unit == "mmol/L"
    assert glucose.columns == ("血清葡萄糖",)
    assert registry.get("tsh").columns[0] == "促甲状腺激素_x"
    assert registry.get("body_mass_index").derived_from == ("height", "body_weight")
    profiles = load_resource_profiles()
    assert "community_basic" in profiles


def test_hualiao_case_keeps_measurements_and_drops_blanks():
    cases, stats, registry = _build(
        [
            _row(),
            _row(检查日期=datetime(2022, 1, 1, 9, 0), 血清葡萄糖=6.4, 身高=None),
        ]
    )
    assert len(cases) == 1
    case = cases[0]
    assert_case_structure(case, registry)
    assert case.sex == "male"
    assert [item.time_days for item in case.encounters] == [0, 31]
    first = {item.concept: item for item in case.encounters[0].observations}
    assert first["fasting_blood_glucose"].value == 5.25
    assert first["urine_protein"].value == "2+"
    assert first["tsh"].value == 1.59
    assert first["hbsag"].value == "negative"
    assert "hbsab" not in first
    assert stats.outcome["hbsab"]["censored"] == 2
    assert abs(first["body_mass_index"].value - 25.32) < 0.02
    assert "身高" not in json.dumps(patient_case_to_dict(case), ensure_ascii=False)
    text = json.dumps(patient_case_to_dict(case), ensure_ascii=False)
    assert_case_text_clean(text)
    assert "P-1001" not in text
    second = {item.concept: item for item in case.encounters[1].observations}
    assert "height" not in second
    assert "body_mass_index" not in second


def test_same_day_conflict_and_thyroid_duplicate():
    conflict_cases, conflict_stats, _ = _build(
        [
            _row(血清葡萄糖=5.2),
            _row(血清葡萄糖=8.8, 检查日期=datetime(2021, 12, 1, 18, 0)),
        ]
    )
    concepts = {item.concept for item in conflict_cases[0].encounters[0].observations}
    assert "fasting_blood_glucose" not in concepts
    assert conflict_stats.outcome["fasting_blood_glucose"]["conflict"] == 1
    assert conflict_cases[0].encounters[0].n_source_rows == 2
    agree_cases, _, _ = _build(
        [
            _row(促甲状腺激素_x=2.0, 促甲状腺激素_y=2.0),
        ]
    )
    values = {item.concept: item.value for item in agree_cases[0].encounters[0].observations}
    assert values["tsh"] == 2.0
    disagree, disagree_stats, _ = _build([_row(促甲状腺激素_x=1.0, 促甲状腺激素_y=4.0)])
    assert "tsh" not in {item.concept for item in disagree[0].encounters[0].observations}
    assert disagree_stats.outcome["tsh"]["conflict"] == 1


def test_explicit_not_done_inverted_pressure_and_rescaled_gravity():
    cases, stats, _ = _build(
        [
            _row(
                HBEAG="改日做",
                收缩压=80,
                舒张压=120,
                尿比重=1023,
            )
        ]
    )
    found = {item.concept: item for item in cases[0].encounters[0].observations}
    assert found["hbeag"].status == "not_performed"
    assert "systolic_blood_pressure" not in found
    assert "diastolic_blood_pressure" not in found
    assert stats.bp_order_encounters == 1
    assert found["urine_specific_gravity"].value == 1.023
    trace_cases, _, _ = _build([_row(尿蛋白质="?à")])
    trace = {item.concept: item.value for item in trace_cases[0].encounters[0].observations}
    assert trace["urine_protein"] == "trace"


def test_trajectory_roundtrip_has_no_invented_action():
    cases, _, _ = _build([_row()])
    trajectory = case_to_trajectory(cases[0])
    restored = trajectory_from_dict(trajectory_to_dict(trajectory))
    assert restored == trajectory
    assert restored.source == "hualiao"
    assert restored.steps[0].action is None
    assert restored.steps[0].elapsed_time == 0


def test_split_is_exact_and_ids_do_not_echo_the_source_key():
    identifiers = [f"hl_{index:020d}" for index in range(94600)]
    assigned = assign_splits(identifiers)
    assert Counter(assigned.values()) == {"train": 75680, "calib": 9460, "test": 9460}
    anonymized = anonymize("疗养-1000000001", KEY, domain="hualiao-patient", prefix="hl_")
    assert anonymized.startswith("hl_")
    assert "疗养-1000000001" not in anonymized
    again = anonymize("疗养-1000000001", KEY, domain="hualiao-patient", prefix="hl_")
    assert again == anonymized


def test_missing_mask_and_real_pipeline_forward():
    registry = load_concepts()
    spec = TensorSpec.from_registry(registry)
    missing = Observation(
        "fasting_blood_glucose",
        None,
        "not_performed",
        "mmol/L",
        provenance="laboratory",
        modality="numeric",
    )
    undefined = tensorize_observations([missing], registry, spec)
    defined = tensorize_observations(
        [Observation("fasting_blood_glucose", 0.0, "observed", "mmol/L", provenance="laboratory")],
        registry,
        spec,
    )
    assert undefined["value_defined"].item() == 0
    assert defined["value_defined"].item() == 1
    assert torch.isfinite(undefined["value"]).all()
    encoder = NumericEncoder(len(spec.concept_index), len(spec.unit_index), len(spec.status_index), len(spec.provenance_index), 32)
    left = encoder(
        undefined["concept_id"].unsqueeze(0),
        undefined["value"].unsqueeze(0),
        undefined["unit_id"].unsqueeze(0),
        undefined["time_delta"].unsqueeze(0),
        undefined["status_id"].unsqueeze(0),
        undefined["provenance_id"].unsqueeze(0),
        undefined["value_defined"].unsqueeze(0),
    )
    right = encoder(
        defined["concept_id"].unsqueeze(0),
        defined["value"].unsqueeze(0),
        defined["unit_id"].unsqueeze(0),
        defined["time_delta"].unsqueeze(0),
        defined["status_id"].unsqueeze(0),
        defined["provenance_id"].unsqueeze(0),
        defined["value_defined"].unsqueeze(0),
    )
    assert torch.isfinite(left).all() and torch.isfinite(right).all()
    assert not torch.allclose(left, right)
    cases, _, _ = _build([_row(), _row(检查日期=datetime(2022, 1, 1), 身高=None, 心率=66)])
    batch = collate_observation_sets(
        [tensorize_observations(item.observations, registry, spec) for item in cases[0].encounters]
    )
    assert batch["padding_mask"].shape[0] == 2
    assert int(batch["padding_mask"][0].sum()) > int(batch["padding_mask"][1].sum())
    hidden = encoder(
        batch["concept_id"],
        batch["value"],
        batch["unit_id"],
        batch["time_delta"],
        batch["status_id"],
        batch["provenance_id"],
        batch["value_defined"],
    )
    assert torch.isfinite(hidden).all()


def test_resource_mask_blocks_derived_leakage():
    registry = load_concepts()
    height = Observation("height", 170.0, "observed", "cm", provenance="physical_exam")
    weight = Observation("body_weight", 70.0, "observed", "kg", provenance="physical_exam")
    bmi = Observation("body_mass_index", 24.2, "observed", "kg/m2", provenance="derived")
    glucose = Observation("fasting_blood_glucose", 5.6, "observed", "mmol/L", provenance="laboratory")
    visible, hidden = seal_derived([height, bmi, glucose], [weight], registry)
    assert {item.concept for item in visible} == {"height", "fasting_blood_glucose"}
    assert {item.concept for item in hidden} == {"body_weight", "body_mass_index"}
    profile = load_resource_profiles()["community_basic"]
    visible, hidden = mask_observations(
        [height, weight, bmi, glucose],
        registry,
        mode="resource",
        rng=np.random.default_rng(1),
        profile=profile,
    )
    assert {item.concept for item in hidden} == {"fasting_blood_glucose"}
    assert "body_mass_index" in {item.concept for item in visible}


def test_processed_output_cannot_be_written_into_the_repo():
    try:
        assert_output_outside_repo(ROOT / "tmp_cases", ROOT)
    except ValueError:
        return
    raise AssertionError("仓库内路径应当被拒绝")


def _build(rows: list[dict]):
    registry = load_concepts()
    stats = ConversionStats()
    buckets: dict[str, list] = {}
    for order, row in enumerate(rows):
        drafted = draft_from_row(
            row,
            registry,
            stats,
            person_column="疗养号",
            birth_column="出生日期",
            exam_column="检查日期",
            order=order,
        )
        assert drafted is not None
        person, draft = drafted
        buckets.setdefault(person, []).append(draft)
    cases = [
        case_from_drafts(person, drafts, registry, stats, KEY, split="train")
        for person, drafts in buckets.items()
    ]
    return cases, stats, registry


def _row(**overrides):
    payload = {
        "疗养号": "P-1001",
        "性别": "男",
        "出生日期": datetime(1963, 8, 21),
        "检查日期": datetime(2021, 12, 1, 15, 9),
        "身高": 168.5,
        "体重": 71.9,
        "收缩压": 110,
        "舒张压": 74,
        "血清葡萄糖": 5.25,
        "尿蛋白质": "2+",
        "促甲状腺激素_x": 1.59,
        "促甲状腺激素_y": 1.59,
        "HBSAG": "阴性(-)",
        "HBSAB": "> 1000.00",
        "尿比重": 1.020,
    }
    payload.update(overrides)
    return payload
