"""复核已经写好的华疗 Parquet，不读取原始疗养号。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careo.data.concepts import load_concepts
from careo.schemas.observation import STATUSES


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    problems = audit_hualiao(args.root, load_concepts())
    if problems:
        for item in problems:
            print(item)
        raise SystemExit(1)
    print("华疗档案复核通过")


def audit_hualiao(root: Path, registry) -> list[str]:
    import pyarrow.parquet as pq

    problems: list[str] = []
    patients = pq.read_table(root / "canonical" / "hualiao" / "patients.parquet").to_pylist()
    encounters = pq.read_table(root / "canonical" / "hualiao" / "encounters.parquet").to_pylist()
    known = {item.id for item in registry.concepts}
    patient_ids = [item["patient_id"] for item in patients]
    if len(patient_ids) != len(set(patient_ids)):
        problems.append("患者标识有重复")
    allowed = set(patient_ids)
    splits: dict[str, set[str]] = {"train": set(), "calib": set(), "test": set()}
    for item in patients:
        if item["split"] not in splits:
            problems.append(f"未知划分: {item['split']}")
            continue
        splits[item["split"]].add(item["patient_id"])
        if not str(item["patient_id"]).startswith("hl_"):
            problems.append("患者标识格式不对")
    if splits["train"] & splits["calib"] or splits["train"] & splits["test"] or splits["calib"] & splits["test"]:
        problems.append("划分之间有重叠患者")
    by_patient: dict[str, list] = {}
    for item in encounters:
        if item["patient_id"] not in allowed:
            problems.append("访视中有患者表没有的标识")
            break
        by_patient.setdefault(item["patient_id"], []).append(item)
    for rows in by_patient.values():
        ordered = sorted(rows, key=lambda item: item["encounter_index"])
        times = [item["time_days"] for item in ordered]
        if times != sorted(times) or (times and times[0] != 0) or len(times) != len(set(times)):
            problems.append("访视时间顺序不正确")
            break
    observation_file = pq.ParquetFile(root / "canonical" / "hualiao" / "observations.parquet")
    current_encounter = None
    seen_concepts: set[str] = set()
    for batch in observation_file.iter_batches(batch_size=200000, columns=["patient_id", "encounter_id", "concept", "status", "value_number"]):
        data = batch.to_pydict()
        for patient_id, encounter_id, concept, status, number in zip(
            data["patient_id"],
            data["encounter_id"],
            data["concept"],
            data["status"],
            data["value_number"],
        ):
            if patient_id not in allowed:
                problems.append("观察中有患者表没有的标识")
                return problems
            if concept not in known:
                problems.append(f"未注册概念: {concept}")
                return problems
            if status not in STATUSES:
                problems.append(f"未知状态: {status}")
                return problems
            if encounter_id != current_encounter:
                current_encounter = encounter_id
                seen_concepts = set()
            if concept in seen_concepts:
                problems.append("同一次访视的概念重复")
                return problems
            seen_concepts.add(concept)
            if number is not None and number != number:
                problems.append("观察中出现 NaN")
                return problems
    return problems


if __name__ == "__main__":
    main()
