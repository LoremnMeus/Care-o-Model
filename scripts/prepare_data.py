"""把华疗体检表转换成匿名的数值患者档案。

原始 xlsx 只读。结果写到 F:\\Care-o_Data\\careo_processed\\v1，不进入 Git。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from careo.data.adapters.hualiao import ConversionStats, case_from_drafts, draft_from_row
from careo.data.collator import collate_observation_sets
from careo.data.concepts import DEFAULT_CONCEPTS, load_concepts, load_resource_profiles
from careo.data.preparation.identity import load_or_create_key
from careo.data.preparation.rendering import render_case
from careo.data.preparation.splitting import assign_splits, choose_review_ids
from careo.data.preparation.validation import assert_case_text_clean, assert_output_outside_repo
from careo.data.tasks.masked_evidence import mask_observations
from careo.data.tensorization import TensorSpec, tensorize_observations
from careo.encoders.numeric import NumericEncoder
from careo.schemas.patient_case import patient_case_to_dict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", choices=["hualiao"])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "data" / "hualiao.yaml")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=0)
    args = parser.parse_args()
    if args.source != "hualiao":
        raise SystemExit("当前只实现华疗数值病例")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.max_rows and args.output is None:
        raise SystemExit("抽样运行必须显式指定 --output，避免覆盖全量结果")
    output = Path(args.output) if args.output is not None else Path(config["output_dir"])
    assert_output_outside_repo(output, ROOT)
    source = Path(config["source_path"])
    if not source.exists():
        raise SystemExit(f"找不到原始表: {source}")
    key_path = Path(config["key_path"]) if args.output is None else output / "secrets" / "hualiao_hmac.key"
    key = load_or_create_key(key_path)
    registry = load_concepts()
    profiles = load_resource_profiles()
    print(f"读取 {source.name}", flush=True)
    buckets, stats = _read_rows(source, registry, config, args.max_rows)
    print(f"读入 {stats.rows} 行，{len(buckets)} 人", flush=True)
    summaries, encounter_path, observation_path = _write_cases(buckets, registry, stats, key, output)
    if args.max_rows == 0 and stats.patients < 90000:
        raise SystemExit(f"患者数只有 {stats.patients}，不像完整的华疗表，已停止")
    splits = assign_splits(
        [item["patient_id"] for item in summaries],
        train=float(config["split_train"]),
        calib=float(config["split_calib"]),
    )
    for item in summaries:
        item["split"] = splits[item["patient_id"]]
    _write_patients(summaries, output)
    review_cases = _rebuild_review(buckets, summaries, registry, key, config)
    _write_review(review_cases, registry, output)
    audit = stats.public_dict()
    audit["splits"] = dict(Counter(item["split"] for item in summaries))
    audit["visit_buckets"] = _visit_buckets(stats.encounter_hist)
    audit["repeated_patients"] = sum(
        count for visits, count in stats.encounter_hist.items() if visits >= 2
    )
    audit["concepts_sha256"] = hashlib.sha256(DEFAULT_CONCEPTS.read_bytes()).hexdigest()
    audit["encoder_forward"] = _forward_check(review_cases, registry)
    audit["resource_mask"] = _mask_check(review_cases, registry, profiles["community_basic"])
    audit["source_file"] = source.name
    audit["output_dir"] = str(output)
    report_path = output / "reports" / "hualiao_v1_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "dataset": "hualiao",
        "schema_version": "1.0",
        "patients": stats.patients,
        "encounters": stats.encounters,
        "observations": stats.observations,
        "concepts_sha256": audit["concepts_sha256"],
        "files": [
            "canonical/hualiao/patients.parquet",
            "canonical/hualiao/encounters.parquet",
            "canonical/hualiao/observations.parquet",
            "splits/hualiao_patients.parquet",
            "reports/hualiao_v1_audit.json",
        ],
    }
    manifest_path = output / "manifests" / "hualiao_v1.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"完成 {stats.patients} 人，{stats.encounters} 次访视，{stats.observations} 条观察",
        flush=True,
    )
    print(f"审计 {report_path}", flush=True)
    print(f"访视文件 {encounter_path.name}，观察文件 {observation_path.name}", flush=True)


def _read_rows(source: Path, registry, config: dict, max_rows: int):
    import openpyxl

    needed = {config["person_column"], config["birth_column"], config["exam_column"]}
    for concept in registry.concepts:
        needed.update(concept.columns)
    stats = ConversionStats()
    buckets: dict[str, list] = defaultdict(list)
    workbook = openpyxl.load_workbook(source, read_only=True, data_only=True)
    try:
        sheet = workbook[workbook.sheetnames[0]]
        iterator = sheet.iter_rows(values_only=True)
        header = next(iterator)
        names = ["" if cell is None else str(cell).strip() for cell in header]
        missing = sorted(column for column in needed if column not in names)
        if missing:
            raise SystemExit(f"原始表缺少列: {missing}")
        index = {name: pos for pos, name in enumerate(names)}
        order = 0
        for record in iterator:
            if record is None or all(cell is None for cell in record):
                continue
            row = {
                column: record[index[column]] if index[column] < len(record) else None
                for column in needed
            }
            drafted = draft_from_row(
                row,
                registry,
                stats,
                person_column=config["person_column"],
                birth_column=config["birth_column"],
                exam_column=config["exam_column"],
                order=order,
            )
            order += 1
            if drafted is not None:
                person, draft = drafted
                buckets[person].append(draft)
            if order % 20000 == 0:
                print(f"已读 {order} 行", flush=True)
            if max_rows and order >= max_rows:
                break
    finally:
        workbook.close()
    return buckets, stats


def _write_cases(buckets, registry, stats: ConversionStats, key: bytes, output: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    canonical = output / "canonical" / "hualiao"
    canonical.mkdir(parents=True, exist_ok=True)
    encounter_schema = pa.schema(
        [
            ("patient_id", pa.string()),
            ("encounter_id", pa.string()),
            ("encounter_index", pa.int32()),
            ("age_years", pa.int32()),
            ("time_days", pa.int32()),
            ("n_source_rows", pa.int32()),
            ("n_observations", pa.int32()),
        ]
    )
    observation_schema = pa.schema(
        [
            ("patient_id", pa.string()),
            ("encounter_id", pa.string()),
            ("concept", pa.string()),
            ("value_number", pa.float64()),
            ("value_token", pa.string()),
            ("unit", pa.string()),
            ("status", pa.string()),
            ("provenance", pa.string()),
            ("modality", pa.string()),
            ("time_days", pa.int32()),
        ]
    )
    encounter_tmp = canonical / "encounters.parquet.tmp"
    observation_tmp = canonical / "observations.parquet.tmp"
    encounter_writer = pq.ParquetWriter(encounter_tmp, encounter_schema)
    observation_writer = pq.ParquetWriter(observation_tmp, observation_schema)
    encounters: list[dict] = []
    observations: list[dict] = []
    summaries = []
    try:
        for person, drafts in buckets.items():
            case = case_from_drafts(person, drafts, registry, stats, key)
            summaries.append(
                {
                    "person_key": person,
                    "patient_id": case.patient_id,
                    "sex": case.sex,
                    "n_encounters": len(case.encounters),
                    "span_days": case.encounters[-1].time_days,
                    "n_observations": sum(len(item.observations) for item in case.encounters),
                }
            )
            for index, encounter in enumerate(case.encounters):
                encounters.append(
                    {
                        "patient_id": case.patient_id,
                        "encounter_id": encounter.encounter_id,
                        "encounter_index": index,
                        "age_years": encounter.age_years,
                        "time_days": encounter.time_days,
                        "n_source_rows": encounter.n_source_rows,
                        "n_observations": len(encounter.observations),
                    }
                )
                for observation in encounter.observations:
                    number = observation.value if isinstance(observation.value, (int, float)) else None
                    token = observation.value if isinstance(observation.value, str) else None
                    observations.append(
                        {
                            "patient_id": case.patient_id,
                            "encounter_id": encounter.encounter_id,
                            "concept": observation.concept,
                            "value_number": None if number is None else float(number),
                            "value_token": token,
                            "unit": observation.unit,
                            "status": observation.status,
                            "provenance": observation.provenance,
                            "modality": observation.modality,
                            "time_days": encounter.time_days,
                        }
                    )
            if len(observations) >= 100000:
                _flush(observation_writer, observations, observation_schema)
            if len(encounters) >= 20000:
                _flush(encounter_writer, encounters, encounter_schema)
        _flush(observation_writer, observations, observation_schema)
        _flush(encounter_writer, encounters, encounter_schema)
    finally:
        encounter_writer.close()
        observation_writer.close()
    encounter_path = canonical / "encounters.parquet"
    observation_path = canonical / "observations.parquet"
    encounter_tmp.replace(encounter_path)
    observation_tmp.replace(observation_path)
    return summaries, encounter_path, observation_path


def _flush(writer, rows: list[dict], schema) -> None:
    import pyarrow as pa

    if not rows:
        return
    writer.write_table(pa.Table.from_pylist(rows, schema=schema))
    rows.clear()


def _write_patients(summaries: list[dict], output: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    patients = [
        {
            "patient_id": item["patient_id"],
            "source": "hualiao",
            "sex": item["sex"],
            "n_encounters": item["n_encounters"],
            "span_days": item["span_days"],
            "n_observations": item["n_observations"],
            "split": item["split"],
        }
        for item in summaries
    ]
    table = pa.Table.from_pylist(patients)
    canonical = output / "canonical" / "hualiao"
    pq.write_table(table, canonical / "patients.parquet")
    split_table = pa.Table.from_pylist(
        [{"patient_id": item["patient_id"], "split": item["split"]} for item in summaries]
    )
    split_dir = output / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(split_table, split_dir / "hualiao_patients.parquet")


def _rebuild_review(buckets, summaries, registry, key: bytes, config: dict):
    chosen = set(
        choose_review_ids(
            summaries,
            int(config["review_patients"]),
            int(config["review_seed"]),
        )
    )
    junk = ConversionStats()
    cases = []
    for item in summaries:
        if item["patient_id"] not in chosen:
            continue
        case = case_from_drafts(
            item["person_key"],
            buckets[item["person_key"]],
            registry,
            junk,
            key,
            split=item["split"],
        )
        if case.patient_id != item["patient_id"]:
            raise RuntimeError("同一人的匿名标识不稳定")
        cases.append(case)
    if len(cases) != len(chosen):
        raise RuntimeError("审阅样本没有全部重建")
    return cases


def _write_review(cases, registry, output: Path) -> None:
    review = output / "review" / "hualiao"
    if review.exists():
        shutil.rmtree(review)
    case_dir = review / "cases"
    preview_dir = review / "preview"
    case_dir.mkdir(parents=True)
    preview_dir.mkdir(parents=True)
    index = []
    for case in cases:
        payload = patient_case_to_dict(case)
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        assert_case_text_clean(text)
        case_name = f"{case.patient_id}.json"
        preview_name = f"{case.patient_id}.md"
        (case_dir / case_name).write_text(text + "\n", encoding="utf-8")
        (preview_dir / preview_name).write_text(render_case(case, registry), encoding="utf-8")
        index.append(
            {
                "patient_id": case.patient_id,
                "split": case.split,
                "sex": case.sex,
                "n_encounters": len(case.encounters),
                "span_days": case.encounters[-1].time_days if case.encounters else 0,
                "case_file": f"cases/{case_name}",
                "preview_file": f"preview/{preview_name}",
            }
        )
    (review / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def _forward_check(cases, registry) -> dict:
    spec = TensorSpec.from_registry(registry)
    tensors = [
        tensorize_observations(case.encounters[0].observations, registry, spec)
        for case in cases[:8]
        if case.encounters and case.encounters[0].observations
    ]
    if not tensors:
        raise RuntimeError("没有可用于前向检查的访视")
    batch = collate_observation_sets(tensors)
    encoder = NumericEncoder(
        num_concepts=len(spec.concept_index),
        num_units=max(len(spec.unit_index), 1),
        num_statuses=len(spec.status_index),
        num_provenances=len(spec.provenance_index),
        out_dim=32,
    )
    encoder.eval()
    with torch.no_grad():
        hidden = encoder(
            batch["concept_id"],
            batch["value"],
            batch["unit_id"],
            batch["time_delta"],
            batch["status_id"],
            batch["provenance_id"],
            batch["value_defined"],
        )
    if not torch.isfinite(hidden).all():
        raise RuntimeError("真实访视的数值编码出现非有限值")
    return {
        "encounters": len(tensors),
        "finite": True,
        "width": int(batch["concept_id"].shape[1]),
    }


def _mask_check(cases, registry, profile) -> dict:
    rng = np.random.default_rng(0)
    visible_counts = []
    hidden_counts = []
    for case in cases:
        for encounter in case.encounters:
            visible, hidden = mask_observations(
                encounter.observations,
                registry,
                mode="resource",
                rng=rng,
                profile=profile,
            )
            visible_ids = {item.concept for item in visible}
            for item in hidden:
                if item.concept in visible_ids:
                    raise RuntimeError("预测目标和可见证据重叠")
                parents = registry.get(item.concept).derived_from
                if parents and all(parent in visible_ids for parent in parents):
                    continue
            for item in visible:
                parents = registry.get(item.concept).derived_from
                if parents and any(parent not in visible_ids for parent in parents):
                    raise RuntimeError("衍生指标在来源被隐藏时仍然可见")
            visible_counts.append(len(visible))
            hidden_counts.append(len(hidden))
    if not visible_counts:
        raise RuntimeError("没有访视可做资源遮盖检查")
    return {
        "profile": profile.name,
        "encounters": len(visible_counts),
        "mean_visible": sum(visible_counts) / len(visible_counts),
        "mean_hidden": sum(hidden_counts) / len(hidden_counts),
    }


def _visit_buckets(hist: Counter) -> dict:
    buckets = {"1": 0, "2": 0, "3-4": 0, "5-9": 0, "10+": 0}
    for visits, count in hist.items():
        if visits <= 1:
            buckets["1"] += count
        elif visits == 2:
            buckets["2"] += count
        elif visits <= 4:
            buckets["3-4"] += count
        elif visits <= 9:
            buckets["5-9"] += count
        else:
            buckets["10+"] += count
    return buckets


if __name__ == "__main__":
    main()
