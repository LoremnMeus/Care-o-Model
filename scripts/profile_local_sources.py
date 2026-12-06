"""Profile local Care-o sources and write redacted catalogs.

Reads F:\\Care-o_Data only. Writes docs/data_inventory inside this repo.
Identity columns are counted, never copied into samples.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "docs" / "data_inventory"
CATALOG = OUT / "catalogs"
SAMPLES = OUT / "samples"
DATA = Path(r"F:\Care-o_Data")
EXCEL_DIR = DATA / "training_data" / "nicheng_hualiao"
HOSPITAL_CASES = DATA / "training_ready" / "cases"
HOSPITAL_MANIFESTS = DATA / "training_ready" / "manifests"
UKB_DIR = DATA / "UKB"

PII_NAME = re.compile(r"姓名|身份证|地址|电话|手机|证件|护照|nick", re.I)
ID_CARD = re.compile(r"\d{17}[\dXx]")
PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")


def ensure_dirs() -> None:
    for path in (OUT, CATALOG, SAMPLES):
        path.mkdir(parents=True, exist_ok=True)


def is_pii(name: str) -> bool:
    return bool(PII_NAME.search(str(name)))


def scrub(text: str) -> str:
    text = ID_CARD.sub("[REDACTED_ID]", text)
    text = PHONE.sub("[REDACTED_PHONE]", text)
    return text


def example_value(column: str, value) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if pd.isna(value):
        return None
    if is_pii(column):
        return "[REDACTED]"
    if isinstance(value, (datetime, pd.Timestamp)):
        return str(value)[:19]
    text = scrub(str(value).replace("\n", " ").strip())
    if not text or text.lower() == "nan":
        return None
    return text[:80]


def present_mask(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_numeric_dtype(series):
        return series.notna()
    text = series.astype(str).str.strip()
    return series.notna() & ~text.isin(["", "nan", "None", "NaT"])


def infer_kind(series: pd.Series, name: str) -> str:
    if pd.api.types.is_datetime64_any_dtype(series) or any(token in name for token in ("日期", "时间")):
        return "datetime"
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "text_or_code"


def profile_frame(frame: pd.DataFrame) -> list[dict]:
    rows = []
    total = len(frame)
    for column in frame.columns:
        series = frame[column]
        mask = present_mask(series)
        count = int(mask.sum())
        examples = []
        if count and not is_pii(str(column)):
            for value in series[mask].drop_duplicates().head(3).tolist():
                shown = example_value(str(column), value)
                if shown:
                    examples.append(shown)
        elif count and is_pii(str(column)):
            examples = ["[REDACTED]"]
        unique = int(series[mask].nunique(dropna=True)) if count else 0
        rows.append(
            {
                "column": str(column),
                "non_null": count,
                "non_null_pct": round(100.0 * count / total, 2) if total else 0.0,
                "nunique": unique,
                "kind": infer_kind(series, str(column)),
                "examples": examples,
            }
        )
    return rows


def write_catalog(name: str, rows: list[dict]) -> None:
    path = CATALOG / f"{name}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["column", "non_null", "non_null_pct", "nunique", "kind", "examples"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "examples": " | ".join(row["examples"])})


def section_of(column: str) -> str:
    name = column
    rules = [
        ("标识与人口学", ("姓名", "身份证", "性别", "出生", "年龄", "地址", "编号", "编码", "id", "ID", "流水")),
        ("时间", ("日期", "时间")),
        ("体格与血压", ("身高", "体重", "腰", "臀", "血压", "心率", "bmi", "BMI")),
        ("生活方式", ("吸烟", "饮酒", "饮食", "运动", "体力")),
        ("病史诊断与用药", ("糖尿病", "高血压", "血脂", "病史", "用药", "药物", "诊断", "手术", "家族")),
        ("实验室", ("血糖", "血红蛋白", "肌酐", "尿素", "尿酸", "胆固醇", "甘油", "转氨", "胆红素", "尿", "血常规", "生化", "白蛋白", "胰岛素", "C肽", "C_反应", "糖化")),
        ("眼底心电与影像", ("眼底", "眼压", "心电图", "彩超", "CT", "MR", "TCD", "超声", "骨密度")),
        ("结局", ("死亡", "发病", "肿瘤", "梗死", "卒中")),
        ("样本与质控标记", ("样本", "芯片", "粪便", "没有", "重复", "分析数据")),
    ]
    for label, tokens in rules:
        if any(token in name for token in tokens):
            return label
    return "其他问卷或未归类"


def grouped_counts(rows: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        label = section_of(row["column"])
        counts[label] = counts.get(label, 0) + 1
    return counts


def norm_id(value) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)) or pd.isna(value):
        return None
    if isinstance(value, float):
        if not value.is_integer():
            return str(value).strip() or None
        value = int(value)
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    if not text or text.lower() == "nan":
        return None
    return text


def norm_id_set(series: pd.Series) -> set[str]:
    return {item for item in (norm_id(value) for value in series.tolist()) if item}


def year_counts(series: pd.Series) -> dict[str, int]:
    parsed = pd.to_datetime(series, errors="coerce")
    counts = parsed.dt.year.value_counts(dropna=True).sort_index()
    return {str(int(year)): int(count) for year, count in counts.items()}


def span(series: pd.Series) -> tuple[str | None, str | None]:
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().sum() == 0:
        return None, None
    return str(parsed.min())[:19], str(parsed.max())[:19]


def redact_row(record: dict) -> dict:
    cleaned = {}
    for key, value in record.items():
        shown = example_value(str(key), value)
        if shown is not None:
            cleaned[str(key)] = shown
    return cleaned


def first_dense_row(frame: pd.DataFrame) -> dict:
    text = frame.astype(str)
    occupied = frame.notna() & ~text.isin(["", "nan", "None", "NaT"])
    index = int(occupied.sum(axis=1).idxmax())
    return redact_row(frame.loc[index].to_dict())


def load_excel(path: Path, sheet: str) -> pd.DataFrame:
    print(f"reading {path.name} [{sheet}]", flush=True)
    frame = pd.read_excel(path, sheet_name=sheet, dtype=object)
    frame.columns = [str(column).strip() for column in frame.columns]
    print(f"  rows={len(frame)} cols={frame.shape[1]}", flush=True)
    return frame


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def profile_excel() -> None:
    ensure_dirs()
    base_path = EXCEL_DIR / "1-基线数据库_20230413主要看这个(1).xlsx"
    follow_path = EXCEL_DIR / "1. 2016年随访数据库20180106(1).xlsx"
    dict_path = EXCEL_DIR / "2. 2016年随访数据库20180106变量说明.xlsx"
    wave_path = EXCEL_DIR / "2018年泥城数据库-吴量_20190821主要看这个.xlsx"
    hua_path = EXCEL_DIR / "2015-202301理化数据终版黄珊整理.xlsx"

    baseline = load_excel(base_path, "工作表1")
    follow = load_excel(follow_path, "LD数据")
    drugs = load_excel(follow_path, "用药")
    dictionary = pd.read_excel(dict_path, sheet_name="sheet1", header=1, dtype=object)
    wave = load_excel(wave_path, "2018年泥城数据库")
    labels = pd.read_excel(wave_path, sheet_name="变量标签", header=0, dtype=object)
    hualiao = load_excel(hua_path, "2015-202301理化数据终版")

    frames = {
        "nicheng_baseline": baseline,
        "nicheng_2016": follow,
        "nicheng_2016_medication": drugs,
        "nicheng_2018": wave,
        "hualiao": hualiao,
    }
    catalogs = {name: profile_frame(frame) for name, frame in frames.items()}
    for name, rows in catalogs.items():
        write_catalog(name, rows)

    dictionary.columns = [str(column).strip() for column in dictionary.columns]
    dict_rows = []
    for _, row in dictionary.iterrows():
        dict_rows.append({str(key): example_value(str(key), value) for key, value in row.to_dict().items()})
    write_json(SAMPLES / "nicheng_2016_dictionary.json", dict_rows)
    label_rows = []
    for _, row in labels.iterrows():
        label_rows.append({str(key): example_value(str(key), value) for key, value in row.to_dict().items()})
    write_json(SAMPLES / "nicheng_2018_variable_labels.json", label_rows)

    base_ids = norm_id_set(baseline["id"])
    base_cards = norm_id_set(baseline["导入身份证"])
    follow_cards = norm_id_set(follow["身份证号"])
    follow_link = norm_id_set(follow["基限表ID"])
    wave_ids = norm_id_set(wave["个人编码"])
    resort_ids = norm_id_set(hualiao["疗养号"])

    base_date = span(baseline["调查日期"])
    follow_date = span(follow["调查日期（日期格式）"])
    wave_date = span(wave["认证时间"])
    hua_date = span(hualiao["检查日期"])

    death_columns = [column for column in baseline.columns if "死亡" in column or "发病" in column]
    death_summary = []
    for column in death_columns:
        mask = present_mask(baseline[column])
        start, end = span(baseline[column]) if "日期" in column or "时间" in column else (None, None)
        death_summary.append(
            {
                "column": column,
                "non_null": int(mask.sum()),
                "start": start,
                "end": end,
                "examples": catalogs["nicheng_baseline"][list(baseline.columns).index(column)]["examples"],
            }
        )

    analysis_col = [column for column in follow.columns if column.startswith("分析数据3")][0]
    analysis_values = follow[analysis_col].map(lambda value: norm_id(value) or "")
    repeat_base = baseline["重复分类"].map(lambda value: norm_id(value) or "")
    repeat_follow = follow["重复登记、检查"].map(lambda value: norm_id(value) or "")

    hua_dates = pd.to_datetime(hualiao["检查日期"], errors="coerce")
    hua_birth = pd.to_datetime(hualiao["出生日期"], errors="coerce")
    age = (hua_dates - hua_birth).dt.days / 365.25
    person_counts = hualiao["疗养号"].map(norm_id).value_counts()
    day_key = hualiao["疗养号"].map(norm_id).astype(str) + "|" + hua_dates.dt.strftime("%Y-%m-%d").fillna("")
    same_day = int((day_key.value_counts() > 1).sum())

    samples = {
        "nicheng_baseline_row": first_dense_row(baseline),
        "nicheng_2016_row": first_dense_row(follow),
        "nicheng_2016_medication_row": first_dense_row(drugs),
        "nicheng_2018_row": first_dense_row(wave),
        "hualiao_row": first_dense_row(hualiao),
    }
    for name, payload in samples.items():
        write_json(SAMPLES / f"{name}.json", payload)

    summary = {
        "baseline": {
            "rows": int(len(baseline)),
            "columns": int(baseline.shape[1]),
            "unique_id": len(base_ids),
            "unique_card": len(base_cards),
            "duplicate_id_rows": int(len(baseline) - baseline["id"].map(norm_id).nunique(dropna=True)),
            "repeat_flag_1": int((repeat_base == "1").sum()),
            "cards_with_multiple_rows": int(baseline["导入身份证"].map(norm_id).value_counts().gt(1).sum()),
            "date_span": base_date,
            "years": year_counts(baseline["调查日期"]),
            "sections": grouped_counts(catalogs["nicheng_baseline"]),
            "death_columns": death_summary,
        },
        "follow_2016": {
            "rows": int(len(follow)),
            "columns": int(follow.shape[1]),
            "unique_survey": len(norm_id_set(follow["调查编号"])),
            "unique_card": len(follow_cards),
            "unique_baseline_link": len(follow_link),
            "repeat_flag_1": int((repeat_follow == "1").sum()),
            "cards_with_multiple_rows": int(follow["身份证号"].map(norm_id).value_counts().gt(1).sum()),
            "analysis_flag_1": int((analysis_values == "1").sum()),
            "date_span": follow_date,
            "years": year_counts(follow["调查日期（日期格式）"]),
            "sections": grouped_counts(catalogs["nicheng_2016"]),
            "link_id_in_baseline": len(follow_link & base_ids),
            "card_in_baseline": len(follow_cards & base_cards),
            "rows_card_in_baseline": int(follow["身份证号"].map(norm_id).isin(base_cards).sum()),
            "dictionary_rows": int(len(dictionary)),
        },
        "medication_2016": {
            "rows": int(len(drugs)),
            "columns": [str(column) for column in drugs.columns],
            "unique_survey": len(norm_id_set(drugs["调查编号"])),
        },
        "wave_2018": {
            "rows": int(len(wave)),
            "columns": int(wave.shape[1]),
            "unique_id": len(wave_ids),
            "duplicate_ids": int(len(wave) - len(wave_ids)),
            "ids_in_baseline": len(wave_ids & base_ids),
            "date_span": wave_date,
            "years": year_counts(wave["认证时间"]),
            "column_names": [str(column) for column in wave.columns],
            "label_rows": int(len(labels)),
        },
        "overlap": {
            "all_three_note": "2018 没有身份证。三期交集用基线 id、2016 基限表ID 和 2018 个人编码。",
            "all_three_by_id": len(base_ids & follow_link & wave_ids),
            "follow_cards_and_baseline_cards": len(follow_cards & base_cards),
            "wave_ids_and_baseline_ids": len(wave_ids & base_ids),
        },
        "hualiao": {
            "rows": int(len(hualiao)),
            "columns": int(hualiao.shape[1]),
            "unique_person": len(resort_ids),
            "date_span": hua_date,
            "years": year_counts(hualiao["检查日期"]),
            "sex": {str(key): int(value) for key, value in hualiao["性别"].value_counts(dropna=False).items()},
            "age_mean": None if age.dropna().empty else round(float(age.mean()), 2),
            "age_p05": None if age.dropna().empty else round(float(age.quantile(0.05)), 2),
            "age_p50": None if age.dropna().empty else round(float(age.quantile(0.50)), 2),
            "age_p95": None if age.dropna().empty else round(float(age.quantile(0.95)), 2),
            "visit_histogram": visit_histogram(person_counts),
            "repeat_people": int((person_counts >= 2).sum()),
            "max_visits": int(person_counts.max()) if len(person_counts) else 0,
            "same_day_person_days": same_day,
            "id_overlap_with_nicheng_id": len(resort_ids & base_ids),
            "empty_columns": [row["column"] for row in catalogs["hualiao"] if row["non_null"] == 0],
            "coverage_bands": coverage_bands(catalogs["hualiao"]),
        },
    }
    # 2018 没有身份证。三期按 id 已经写入 overlap。
    write_json(OUT / "_excel_summary.json", summary)
    print("excel summary written", flush=True)


def visit_histogram(counts: pd.Series) -> dict[str, int]:
    bins = {"1": 0, "2": 0, "3-4": 0, "5-9": 0, "10+": 0}
    for count in counts.tolist():
        if count <= 1:
            bins["1"] += 1
        elif count == 2:
            bins["2"] += 1
        elif count <= 4:
            bins["3-4"] += 1
        elif count <= 9:
            bins["5-9"] += 1
        else:
            bins["10+"] += 1
    return bins


def coverage_bands(rows: list[dict]) -> dict[str, list[str]]:
    bands = {"ge_90": [], "50_to_90": [], "10_to_50": [], "lt_10": []}
    for row in rows:
        rate = row["non_null_pct"]
        if rate >= 90:
            bands["ge_90"].append(row["column"])
        elif rate >= 50:
            bands["50_to_90"].append(row["column"])
        elif rate >= 10:
            bands["10_to_50"].append(row["column"])
        else:
            bands["lt_10"].append(row["column"])
    return bands


def profile_hospital() -> None:
    ensure_dirs()
    manifest_rows = []
    for path in sorted(HOSPITAL_MANIFESTS.glob("*.manifest.jsonl.gz")):
        print(f"manifest {path.name}", flush=True)
        department = path.name.split(".")[0]
        counter = Counter()
        diseases = Counter()
        hospitals = Counter()
        years = Counter()
        kept = Counter()
        messages = 0
        pages = 0
        cases = 0
        start = None
        end = None
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                cases += 1
                messages += int(record.get("n_messages") or 0)
                pages += int(record.get("n_pages") or 0)
                diseases[record.get("disease_label") or ""] += 1
                hospitals[record.get("hospital") or ""] += 1
                kept[str(record.get("kept"))] += 1
                stamp = record.get("start_time") or ""
                if stamp:
                    if start is None or stamp < start:
                        start = stamp
                    if end is None or stamp > end:
                        end = stamp
                    years[stamp[:4]] += 1
                if record.get("sub_department"):
                    counter[record["sub_department"]] += 1
        manifest_rows.append(
            {
                "department": department,
                "cases": cases,
                "messages": messages,
                "pages": pages,
                "kept_true": kept.get("True", 0),
                "start": start,
                "end": end,
                "years": dict(sorted(years.items())),
                "top_diseases": diseases.most_common(25),
                "top_hospitals": hospitals.most_common(15),
                "n_diseases": len(diseases),
                "n_hospitals": len(hospitals),
                "sub_departments": counter.most_common(20),
            }
        )

    content = []
    for path in sorted(HOSPITAL_CASES.glob("*.jsonl.gz")):
        print(f"cases {path.name}", flush=True)
        department = path.name.split(".")[0]
        sexes = Counter()
        services = Counter()
        roles = Counter()
        msg_types = Counter()
        fill = Counter()
        scanned = 0
        sample = None
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                scanned += 1
                patient = record.get("patient") or {}
                sexes[str(patient.get("sex") or "")] += 1
                services[str(record.get("service") or "")] += 1
                for key in ("chief_complaint", "disease_course", "pre_consultation", "disposal_plan"):
                    text = record.get(key)
                    if isinstance(text, str) and text.strip():
                        fill[key] += 1
                for message in record.get("messages") or []:
                    roles[str(message.get("role") or "")] += 1
                    msg_types[str(message.get("msg_type") or "")] += 1
                if sample is None and int(record.get("n_messages") or 0) >= 8:
                    sample = redact_case(record)
        content.append(
            {
                "department": department,
                "scanned": scanned,
                "sex": sexes.most_common(),
                "service": services.most_common(12),
                "fill": {key: fill.get(key, 0) for key in ("chief_complaint", "disease_course", "pre_consultation", "disposal_plan")},
                "roles": roles.most_common(),
                "msg_types": msg_types.most_common(),
            }
        )
        if sample:
            write_json(SAMPLES / f"hospital_{department}_case.json", sample)

    write_json(OUT / "_hospital_manifest.json", manifest_rows)
    write_json(OUT / "_hospital_content.json", content)
    print("hospital summary written", flush=True)


def redact_case(record: dict) -> dict:
    messages = []
    for message in (record.get("messages") or [])[:6]:
        messages.append(
            {
                "role": message.get("role"),
                "msg_type": message.get("msg_type"),
                "time": message.get("time"),
                "text": scrub(str(message.get("text") or ""))[:180],
                "nick_name": "[REDACTED_NAME]" if message.get("nick_name") else None,
            }
        )
    patient = record.get("patient") or {}
    return {
        "case_id": record.get("case_id"),
        "department": record.get("department"),
        "sub_department": record.get("sub_department"),
        "disease_label": record.get("disease_label"),
        "disease_name": record.get("disease_name"),
        "title": scrub(str(record.get("title") or ""))[:120],
        "hospital": record.get("hospital"),
        "faculty_name": record.get("faculty_name"),
        "doctor_name": "[REDACTED_NAME]",
        "doctor_grade": record.get("doctor_grade"),
        "service": record.get("service"),
        "start_time": record.get("start_time"),
        "patient": {"sex": patient.get("sex"), "age": patient.get("age"), "area": patient.get("area")},
        "chief_complaint": scrub(str(record.get("chief_complaint") or ""))[:240],
        "disease_course": scrub(str(record.get("disease_course") or ""))[:240],
        "pre_consultation": scrub(str(record.get("pre_consultation") or ""))[:240],
        "disposal_plan": scrub(str(record.get("disposal_plan") or ""))[:240],
        "n_messages": record.get("n_messages"),
        "n_pages": record.get("n_pages"),
        "messages_head": messages,
        "source_zip": record.get("source_zip"),
    }


def profile_ukb() -> None:
    ensure_dirs()
    tables = []
    for path in sorted(UKB_DIR.glob("*.csv")):
        print(f"ukb {path.name}", flush=True)
        tables.append(profile_ukb_csv(path))
    field_path = UKB_DIR / "field.csv"
    if field_path.exists():
        field = pd.read_csv(field_path, dtype=object, low_memory=False)
        write_json(
            OUT / "_ukb_field_dictionary_head.json",
            {
                "columns": [str(column) for column in field.columns],
                "rows": int(len(field)),
                "sample": [
                    {str(key): example_value(str(key), value) for key, value in row.items()}
                    for row in field.head(8).to_dict(orient="records")
                ],
            },
        )
    write_json(OUT / "_ukb_tables.json", tables)
    print("ukb summary written", flush=True)


def profile_ukb_csv(path: Path) -> dict:
    encodings = ("utf-8", "utf-8-sig", "gb18030")
    last_error = None
    for encoding in encodings:
        try:
            return _scan_csv(path, encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise RuntimeError(f"无法解码 {path.name}: {last_error}")


def _scan_csv(path: Path, encoding: str) -> dict:
    rows = 0
    eids: set[str] = set()
    date_bounds: dict[str, list[str | None]] = {}
    samples = []
    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.DictReader(handle)
        header = reader.fieldnames or []
        date_columns = [
            name
            for name in header
            if name and re.search(r"date|time", name, re.I)
        ]
        for name in date_columns:
            date_bounds[name] = [None, None]
        id_names = [name for name in header if name and re.search(r"\beid\b|participant id", name, re.I)]
        for record in reader:
            rows += 1
            for id_name in id_names:
                if record.get(id_name):
                    eids.add(record[id_name])
            for name in date_columns:
                value = (record.get(name) or "").strip()
                if not value:
                    continue
                start, end = date_bounds[name]
                if start is None or value < start:
                    date_bounds[name] = [value, end if end is not None else value]
                if date_bounds[name][1] is None or value > date_bounds[name][1]:
                    date_bounds[name][1] = value
            if len(samples) < 2:
                samples.append(
                    {
                        key: ("[REDACTED_ID]" if re.search(r"eid|participant", key, re.I) else scrub(value)[:80])
                        for key, value in record.items()
                        if value not in (None, "")
                    }
                )
    write_json(SAMPLES / f"ukb_{path.stem}_rows.json", {"encoding": encoding, "header": header, "rows": samples})
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "encoding": encoding,
        "columns": header,
        "n_columns": len(header),
        "rows": rows,
                "unique_participant": len(eids) if id_names else None,
                "id_columns": id_names,
        "date_columns": {key: value for key, value in date_bounds.items()},
    }


def main() -> None:
    import sys

    mode = sys.argv[1] if len(sys.argv) > 1 else "excel"
    if mode == "excel":
        profile_excel()
    elif mode == "hospital":
        profile_hospital()
    elif mode == "ukb":
        profile_ukb()
    else:
        raise SystemExit(f"unknown mode {mode}")


if __name__ == "__main__":
    main()
