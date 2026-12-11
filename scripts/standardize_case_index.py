"""把泥城/华疗源表整理成按编号关联的病例、事件、决策和模型输出表。

只读 F:\\Care-o_Data 里的源工作簿，不覆盖它们。派生表写到
F:\\Care-o_Data\\case_standard\\v20261211。姓名、身份证、电话和地址不进入派生表。
本脚本不运行模型，也不生成遮蔽后的模拟病例。
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DATA = Path(r"F:\Care-o_Data")
SOURCE_DIR = DATA / "training_data" / "nicheng_hualiao"
OUT_DIR = DATA / "case_standard" / "v20261211"
SUMMARY_PATH = REPO / "docs" / "data_inventory" / "_case_standard_summary.json"
CATALOG_PATH = REPO / "docs" / "data_inventory" / "catalogs" / "case_standard_fields.csv"

BASELINE_NAME = "1-基线数据库_20230413主要看这个(1).xlsx"
FOLLOWUP_NAME = "1. 2016年随访数据库20180106(1).xlsx"
DICT_NAME = "2. 2016年随访数据库20180106变量说明.xlsx"
LAB_NAME = "2015-202301理化数据终版黄珊整理.xlsx"
NICHENG_2018_NAME = "2018年泥城数据库-吴量_20190821主要看这个.xlsx"
RECOMMENDATION_NAME = "华疗2022年医生建议.xls"
ABSENT_SOURCES = ("cases_1.zip / cases_1",)

PII = re.compile(r"姓名|身份证|地址|电话|手机|证件|护照")
LABEL_WORD = re.compile(r"转诊|罕见|会诊|复杂|T_safe|Tsafe|安全时限")
TEXT_COLUMNS = (
    "综合结论",
    "循环系统",
    "内分泌系统",
    "手术",
    "心电图",
    "空腹彩超",
    "眼科结论",
    "呼吸睡眠结论",
    "备注",
    "医生修正后_结果",
)

CASE_COLUMNS = (
    "病例编号",
    "来源系统",
    "来源键名",
    "来源键",
    "来源文件",
    "来源工作表",
    "代表行号",
    "事件数",
    "最早事件日期",
    "最晚事件日期",
    "关联状态",
    "决策步骤数",
    "模型预测数",
    "有决策时间",
    "有行动时间",
    "有结果时间",
    "有T_safe裁定",
    "有临床参考处置裁定",
    "复杂标签",
    "罕见标签",
    "转诊敏感标签",
    "标签来源",
    "低信息决策病例",
    "数据类别",
    "可用范围",
    "不可用原因",
)
EVENT_COLUMNS = (
    "事件编号",
    "病例编号",
    "事件类型",
    "来源文件",
    "来源工作表",
    "来源行号",
    "来源键名",
    "来源键",
    "事件日期",
    "日期字段",
    "日期状态",
    "关联状态",
    "同日重复",
    "非空字段数",
    "字段总数",
    "数据类别",
    "可用范围",
)
DECISION_COLUMNS = (
    "决策步骤编号",
    "病例编号",
    "步骤序号",
    "决策时间",
    "当时可用信息",
    "信息时间",
    "复杂标签",
    "罕见标签",
    "转诊敏感标签",
    "标签来源",
    "实际行动",
    "行动时间",
    "结果",
    "结果时间",
    "临床参考处置",
    "参考处置来源",
    "T_safe裁定",
    "T_safe来源",
    "数据类别",
    "可用范围",
)
MODEL_COLUMNS = (
    "预测编号",
    "病例编号",
    "决策步骤编号",
    "模型运行编号",
    "模型名称",
    "预测时间",
    "输出摘要",
    "数据类别",
)

UNUSABLE_REASON = "源表没有决策时点、实际行动时间、结果返回时间和 T_safe 裁定"
REAL = "真实"
USE_CONTEXT = "仅队列或检查上下文"


def norm_id(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "none", "nat", "<na>"}:
        return ""
    if text.endswith(".0") and text[:-2].replace("-", "").isdigit():
        return text[:-2]
    return text


def excel_rows(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(frame.index + 2, index=frame.index, dtype="int64")


def parse_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce").dt.normalize()


def nonempty_mask(frame: pd.DataFrame) -> pd.DataFrame:
    masked = frame.notna()
    for column in frame.columns:
        if frame[column].dtype == object:
            text = frame[column].astype(str).str.strip()
            masked[column] = frame[column].notna() & ~text.str.lower().isin({"", "nan", "none", "nat"})
    return masked


def column_missingness(frame: pd.DataFrame, source: str, sheet: str) -> list[dict[str, object]]:
    present = nonempty_mask(frame)
    rows = max(len(frame), 1)
    records = []
    for column in frame.columns:
        name = str(column).strip()
        if not name or name.startswith("Unnamed:"):
            continue
        filled = int(present[column].sum())
        records.append(
            {
                "来源文件": source,
                "来源工作表": sheet,
                "字段": name,
                "记录数": int(len(frame)),
                "非空数": filled,
                "缺失数": int(len(frame) - filled),
                "缺失率": round(1 - filled / rows, 6),
                "直接身份字段": bool(PII.search(name)),
                "决策或标签字段名": bool(LABEL_WORD.search(name)),
            }
        )
    return records


def keyword_counts(frame: pd.DataFrame) -> dict[str, int]:
    pattern = re.compile(r"转诊|罕见|会诊|复杂")
    found: dict[str, int] = {}
    for name in TEXT_COLUMNS:
        if name not in frame.columns:
            continue
        text = frame[name].dropna().astype(str)
        found[name] = int(text.str.contains(pattern, regex=True).sum())
    return found


def blank_case(case_id: str, system: str, key_name: str, key: str, file_name: str, sheet: str, row: int, status: str) -> dict[str, object]:
    return {
        "病例编号": case_id,
        "来源系统": system,
        "来源键名": key_name,
        "来源键": key,
        "来源文件": file_name,
        "来源工作表": sheet,
        "代表行号": row,
        "事件数": 0,
        "最早事件日期": pd.NaT,
        "最晚事件日期": pd.NaT,
        "关联状态": status,
        "决策步骤数": 0,
        "模型预测数": 0,
        "有决策时间": "否",
        "有行动时间": "否",
        "有结果时间": "否",
        "有T_safe裁定": "否",
        "有临床参考处置裁定": "否",
        "复杂标签": "",
        "罕见标签": "",
        "转诊敏感标签": "",
        "标签来源": "",
        "低信息决策病例": "不适用",
        "数据类别": REAL,
        "可用范围": USE_CONTEXT,
        "不可用原因": UNUSABLE_REASON,
    }


def event_row(
    event_id: str,
    case_id: str,
    event_type: str,
    file_name: str,
    sheet: str,
    row: int,
    key_name: str,
    key: str,
    when: object,
    time_field: str,
    time_status: str,
    link_status: str,
    same_day: str,
    filled: int,
    total: int,
) -> dict[str, object]:
    return {
        "事件编号": event_id,
        "病例编号": case_id,
        "事件类型": event_type,
        "来源文件": file_name,
        "来源工作表": sheet,
        "来源行号": row,
        "来源键名": key_name,
        "来源键": key,
        "事件日期": when,
        "日期字段": time_field,
        "日期状态": time_status,
        "关联状态": link_status,
        "同日重复": same_day,
        "非空字段数": filled,
        "字段总数": total,
        "数据类别": REAL,
        "可用范围": USE_CONTEXT,
    }


def date_status(parsed: pd.Series, raw: pd.Series) -> pd.Series:
    raw_id = raw.map(norm_id)
    status = pd.Series("有效", index=parsed.index)
    status[raw_id.eq("")] = "缺失"
    status[raw_id.ne("") & parsed.isna()] = "无法解析"
    return status


def load_recommendations(lab_ids: set[str], lab_day_counts: dict[tuple[str, str], int]) -> tuple[list[dict[str, object]], list[dict[str, object]], pd.DataFrame, dict[str, int]]:
    """按诊疗号挂到已有疗养号病例。编号对不上就单独建病例，不用主检建议的文字去匹配。"""
    import xlrd

    path = DATA / RECOMMENDATION_NAME
    book = xlrd.open_workbook(path)
    sheet = book.sheet_by_name("SQL Results")
    cases: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    details: list[dict[str, object]] = []
    seen_new: set[str] = set()
    matched_ids: set[str] = set()
    unmatched_ids: set[str] = set()
    id_dates: set[tuple[str, str]] = set()
    matched_id_dates: set[tuple[str, str]] = set()
    same_day_rows = 0
    label_rows = 0
    label_pattern = re.compile(r"转诊|罕见|会诊|复杂")
    for index in range(1, sheet.nrows):
        source_id = norm_id(sheet.cell_value(index, 1))
        raw_date = sheet.cell_value(index, 2)
        text = str(sheet.cell_value(index, 3)).strip()
        if label_pattern.search(text):
            label_rows += 1
        row_number = index + 1
        if sheet.cell_type(index, 2) == xlrd.XL_CELL_DATE or isinstance(raw_date, float):
            admission = xlrd.xldate_as_datetime(raw_date, book.datemode)
        else:
            admission = pd.to_datetime(raw_date, errors="coerce")
            admission = None if pd.isna(admission) else admission.to_pydatetime()
        day = "" if admission is None else admission.strftime("%Y-%m-%d")
        when = pd.Timestamp(day) if day else pd.NaT
        same_day_n = lab_day_counts.get((source_id, day), 0) if source_id and day else 0
        if not source_id:
            case_id = f"JY-ROW-{row_number}"
            status = "诊疗号缺失"
        elif source_id in lab_ids:
            case_id = f"HL-{source_id}"
            matched_ids.add(source_id)
            status = "诊疗号与疗养号相同_同日有检查" if same_day_n else "诊疗号与疗养号相同_同日无检查"
        else:
            case_id = f"JY-{source_id}"
            unmatched_ids.add(source_id)
            status = "诊疗号不在检验表"
            if source_id not in seen_new:
                seen_new.add(source_id)
                cases.append(
                    blank_case(case_id, "华疗医生建议", "诊疗号", source_id, RECOMMENDATION_NAME, "SQL Results", row_number, status)
                )
        if source_id and day:
            id_dates.add((source_id, day))
            if same_day_n:
                matched_id_dates.add((source_id, day))
                same_day_rows += 1
        if not source_id:
            cases.append(blank_case(case_id, "华疗医生建议", "诊疗号", "", RECOMMENDATION_NAME, "SQL Results", row_number, status))
        events.append(
            event_row(
                f"JY-E-{row_number}",
                case_id,
                "医生建议",
                RECOMMENDATION_NAME,
                "SQL Results",
                row_number,
                "诊疗号",
                source_id,
                when,
                "入院日期",
                "有效" if day else "无法解析",
                status,
                "否",
                3 if text and day and source_id else int(bool(source_id)) + int(bool(day)) + int(bool(text)),
                3,
            )
        )
        details.append(
            {
                "事件编号": f"JY-E-{row_number}",
                "病例编号": case_id,
                "诊疗号": source_id,
                "入院时间": "" if admission is None else admission.strftime("%Y-%m-%d %H:%M:%S"),
                "入院日期": day,
                "关联状态": status,
                "同日检查行数": same_day_n,
                "主检建议": text,
                "数据类别": REAL,
            }
        )
    stats = {
        "recommendation_rows": sheet.nrows - 1,
        "recommendation_unique_ids": len(matched_ids | unmatched_ids),
        "recommendation_ids_matched_lab": len(matched_ids),
        "recommendation_ids_not_in_lab": len(unmatched_ids),
        "recommendation_unique_id_dates": len(id_dates),
        "recommendation_id_dates_with_same_day_lab": len(matched_id_dates),
        "recommendation_rows_with_same_day_lab": same_day_rows,
        "recommendation_new_cases": len(cases),
        "recommendation_label_word_rows": label_rows,
    }
    return cases, events, pd.DataFrame(details), stats


def attach_case_times(cases: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    if events.empty:
        return cases
    linked = events[events["病例编号"].astype(str).ne("")].copy()
    counts = linked.groupby("病例编号").size().rename("事件数_新")
    dates = linked.groupby("病例编号")["事件日期"].agg(最早事件日期_新="min", 最晚事件日期_新="max")
    rows = linked.groupby("病例编号")["来源行号"].min().rename("代表行号_新")
    summary = pd.concat([counts, dates, rows], axis=1).reset_index()
    merged = cases.merge(summary, on="病例编号", how="left", suffixes=("", "_新"))
    merged["事件数"] = merged["事件数_新"].fillna(merged["事件数"]).astype(int)
    merged["最早事件日期"] = merged["最早事件日期_新"].combine_first(merged["最早事件日期"])
    merged["最晚事件日期"] = merged["最晚事件日期_新"].combine_first(merged["最晚事件日期"])
    replace_row = merged["代表行号"].eq(0) & merged["代表行号_新"].notna()
    merged.loc[replace_row, "代表行号"] = merged.loc[replace_row, "代表行号_新"].astype(int)
    return merged.drop(columns=["事件数_新", "最早事件日期_新", "最晚事件日期_新", "代表行号_新"])


def load_sheet(file_name: str, sheet: str) -> pd.DataFrame:
    path = SOURCE_DIR / file_name
    print(f"read {file_name} {sheet}", flush=True)
    frame = pd.read_excel(path, sheet_name=sheet)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    missing_sources = [name for name in ABSENT_SOURCES]
    for file_name in (BASELINE_NAME, FOLLOWUP_NAME, DICT_NAME, LAB_NAME, NICHENG_2018_NAME):
        if not (SOURCE_DIR / file_name).exists():
            missing_sources.append(file_name)

    baseline = load_sheet(BASELINE_NAME, "工作表1")
    followup = load_sheet(FOLLOWUP_NAME, "LD数据")
    medication = load_sheet(FOLLOWUP_NAME, "用药")
    lab = load_sheet(LAB_NAME, "2015-202301理化数据终版")
    nicheng_2018 = load_sheet(NICHENG_2018_NAME, "2018年泥城数据库")

    field_rows: list[dict[str, object]] = []
    field_rows.extend(column_missingness(baseline, BASELINE_NAME, "工作表1"))
    field_rows.extend(column_missingness(followup, FOLLOWUP_NAME, "LD数据"))
    field_rows.extend(column_missingness(medication, FOLLOWUP_NAME, "用药"))
    field_rows.extend(column_missingness(lab, LAB_NAME, "2015-202301理化数据终版"))
    field_rows.extend(column_missingness(nicheng_2018, NICHENG_2018_NAME, "2018年泥城数据库"))
    label_fields = [row for row in field_rows if row["决策或标签字段名"]]

    baseline_id = baseline["id"].map(norm_id)
    baseline_rows = excel_rows(baseline)
    baseline_id_counts = baseline_id[baseline_id.ne("")].value_counts()
    duplicate_baseline = set(baseline_id_counts[baseline_id_counts > 1].index)
    cases: list[dict[str, object]] = []
    baseline_case_by_id: dict[str, str] = {}
    for source_id, row_number in zip(baseline_id, baseline_rows, strict=True):
        if source_id and source_id not in duplicate_baseline:
            case_id = f"NB-{source_id}"
            status = "基线编号唯一"
            baseline_case_by_id[source_id] = case_id
        elif source_id:
            case_id = f"NB-ROW-{int(row_number)}"
            status = "基线编号重复_按行保留"
        else:
            case_id = f"NB-ROW-{int(row_number)}"
            status = "基线编号缺失"
        cases.append(blank_case(case_id, "泥城基线", "id", source_id, BASELINE_NAME, "工作表1", int(row_number), status))

    follow_key = followup["基限表ID"].map(norm_id)
    follow_survey = followup["调查编号"].map(norm_id)
    follow_rows = excel_rows(followup)
    follow_key_counts = follow_key[follow_key.ne("")].value_counts()
    repeated_follow_keys = set(follow_key_counts[follow_key_counts > 1].index)
    survey_counts = follow_survey[follow_survey.ne("")].value_counts()
    follow_case_by_row: dict[int, str] = {}
    survey_to_cases: dict[str, set[str]] = {}
    follow_dates = parse_dates(followup["检查日期"]) if "检查日期" in followup.columns else pd.Series(pd.NaT, index=followup.index)
    follow_date_status = date_status(follow_dates, followup["检查日期"]) if "检查日期" in followup.columns else pd.Series("缺失", index=followup.index)
    follow_filled = nonempty_mask(followup).sum(axis=1)
    events: list[dict[str, object]] = []
    baseline_dates = parse_dates(baseline["调查日期"])
    baseline_date_status = date_status(baseline_dates, baseline["调查日期"])
    baseline_filled = nonempty_mask(baseline).sum(axis=1)
    for source_id, row_number, when, when_status, filled in zip(
        baseline_id, baseline_rows, baseline_dates, baseline_date_status, baseline_filled, strict=True
    ):
        row_number = int(row_number)
        if source_id and source_id not in duplicate_baseline:
            case_id = f"NB-{source_id}"
        else:
            case_id = f"NB-ROW-{row_number}"
        events.append(
            event_row(
                f"NB-E-{row_number}",
                case_id,
                "基线调查",
                BASELINE_NAME,
                "工作表1",
                row_number,
                "id",
                source_id,
                when,
                "调查日期",
                when_status,
                "基线记录本身",
                "否",
                int(filled),
                int(baseline.shape[1]),
            )
        )
    unmatched_follow = 0
    missing_follow_key = 0
    repeated_follow_rows = 0
    for source_id, survey, row_number, when, when_status, filled in zip(
        follow_key, follow_survey, follow_rows, follow_dates, follow_date_status, follow_filled, strict=True
    ):
        row_number = int(row_number)
        if not source_id:
            case_id = f"NF-UNMATCHED-{row_number}"
            status = "基限表ID缺失"
            missing_follow_key += 1
            unmatched_follow += 1
            cases.append(blank_case(case_id, "泥城2016随访", "基限表ID", "", FOLLOWUP_NAME, "LD数据", row_number, status))
        elif source_id not in baseline_case_by_id:
            case_id = f"NF-UNMATCHED-{row_number}"
            status = "基限表ID不在基线"
            unmatched_follow += 1
            cases.append(blank_case(case_id, "泥城2016随访", "基限表ID", source_id, FOLLOWUP_NAME, "LD数据", row_number, status))
        else:
            case_id = baseline_case_by_id[source_id]
            status = "基限表ID重复_已挂到基线病例" if source_id in repeated_follow_keys else "基限表ID匹配基线"
            if source_id in repeated_follow_keys:
                repeated_follow_rows += 1
        follow_case_by_row[row_number] = case_id
        if survey:
            survey_to_cases.setdefault(survey, set()).add(case_id)
        events.append(
            event_row(
                f"NF-E-{row_number}",
                case_id,
                "2016随访",
                FOLLOWUP_NAME,
                "LD数据",
                row_number,
                "调查编号",
                survey,
                when,
                "检查日期",
                when_status,
                status,
                "否",
                int(filled),
                int(followup.shape[1]),
            )
        )

    medication_survey = medication["调查编号"].map(norm_id)
    medication_rows = excel_rows(medication)
    medication_filled = nonempty_mask(medication).sum(axis=1)
    medication_linked = 0
    medication_ambiguous = 0
    medication_missing = 0
    for survey, row_number, filled in zip(medication_survey, medication_rows, medication_filled, strict=True):
        row_number = int(row_number)
        owners = survey_to_cases.get(survey, set()) if survey else set()
        if not survey:
            case_id = ""
            status = "调查编号缺失"
            medication_missing += 1
        elif len(owners) == 1:
            case_id = next(iter(owners))
            status = "调查编号匹配唯一随访病例"
            medication_linked += 1
        elif len(owners) > 1:
            case_id = ""
            status = "调查编号对应多个病例_不选取第一行"
            medication_ambiguous += 1
        else:
            case_id = ""
            status = "调查编号不在随访表"
            medication_missing += 1
        events.append(
            event_row(
                f"MED-E-{row_number}",
                case_id,
                "用药",
                FOLLOWUP_NAME,
                "用药",
                row_number,
                "调查编号",
                survey,
                pd.NaT,
                "",
                "源表无统一用药日期",
                status,
                "否",
                int(filled),
                int(medication.shape[1]),
            )
        )

    lab_id = lab["疗养号"].map(norm_id)
    lab_rows = excel_rows(lab)
    lab_dates = parse_dates(lab["检查日期"])
    lab_date_status = date_status(lab_dates, lab["检查日期"])
    lab_filled = nonempty_mask(lab).sum(axis=1)
    lab_day = pd.DataFrame({"疗养号": lab_id, "日期": lab_dates.dt.strftime("%Y-%m-%d").fillna("")})
    day_counts = lab_day[lab_day["疗养号"].ne("") & lab_day["日期"].ne("")].value_counts()
    repeated_days = set(map(tuple, day_counts[day_counts > 1].index.tolist()))
    lab_case_ids: dict[str, str] = {}
    orphan_lab = 0
    same_day_rows = 0
    for source_id, row_number, when, when_status, filled in zip(lab_id, lab_rows, lab_dates, lab_date_status, lab_filled, strict=True):
        row_number = int(row_number)
        day = "" if pd.isna(when) else when.strftime("%Y-%m-%d")
        same_day = "是" if (source_id, day) in repeated_days else "否"
        if same_day == "是":
            same_day_rows += 1
        if source_id:
            case_id = lab_case_ids.setdefault(source_id, f"HL-{source_id}")
            status = "疗养号重复就诊_同一病例" if same_day == "是" else "疗养号"
        else:
            case_id = f"HL-ROW-{row_number}"
            status = "疗养号缺失"
            orphan_lab += 1
            cases.append(blank_case(case_id, "华疗检验", "疗养号", "", LAB_NAME, "2015-202301理化数据终版", row_number, status))
        events.append(
            event_row(
                f"HL-E-{row_number}",
                case_id,
                "华疗检查",
                LAB_NAME,
                "2015-202301理化数据终版",
                row_number,
                "疗养号",
                source_id,
                when,
                "检查日期",
                when_status,
                status,
                same_day,
                int(filled),
                int(lab.shape[1]),
            )
        )
    for source_id, case_id in lab_case_ids.items():
        cases.append(blank_case(case_id, "华疗检验", "疗养号", source_id, LAB_NAME, "2015-202301理化数据终版", 0, "疗养号"))

    code_2018 = nicheng_2018["个人编码"].map(norm_id)
    rows_2018 = excel_rows(nicheng_2018)
    dates_2018 = parse_dates(nicheng_2018["认证时间"]) if "认证时间" in nicheng_2018.columns else pd.Series(pd.NaT, index=nicheng_2018.index)
    status_2018 = date_status(dates_2018, nicheng_2018["认证时间"]) if "认证时间" in nicheng_2018.columns else pd.Series("缺失", index=nicheng_2018.index)
    filled_2018 = nonempty_mask(nicheng_2018).sum(axis=1)
    code_counts = code_2018[code_2018.ne("")].value_counts()
    duplicate_2018 = set(code_counts[code_counts > 1].index)
    for source_id, row_number, when, when_status, filled in zip(code_2018, rows_2018, dates_2018, status_2018, filled_2018, strict=True):
        row_number = int(row_number)
        if source_id and source_id not in duplicate_2018:
            case_id = f"N18-{source_id}"
            status = "个人编码唯一_未与其他队列关联"
        elif source_id:
            case_id = f"N18-ROW-{row_number}"
            status = "个人编码重复_按行保留且不与其他队列关联"
        else:
            case_id = f"N18-ROW-{row_number}"
            status = "个人编码缺失_不与其他队列关联"
        cases.append(blank_case(case_id, "泥城2018", "个人编码", source_id, NICHENG_2018_NAME, "2018年泥城数据库", row_number, status))
        events.append(
            event_row(
                f"N18-E-{row_number}",
                case_id,
                "2018调查",
                NICHENG_2018_NAME,
                "2018年泥城数据库",
                row_number,
                "个人编码",
                source_id,
                when,
                "认证时间",
                when_status,
                status,
                "否",
                int(filled),
                int(nicheng_2018.shape[1]),
            )
        )

    lab_days: dict[tuple[str, str], int] = {}
    for item in events:
        if item["事件类型"] != "华疗检查" or not item["来源键"] or pd.isna(item["事件日期"]):
            continue
        day = pd.Timestamp(item["事件日期"]).strftime("%Y-%m-%d")
        key = (str(item["来源键"]), day)
        lab_days[key] = lab_days.get(key, 0) + 1
    recommendation_cases, recommendation_events, recommendation_detail, recommendation_stats = load_recommendations(
        set(lab_case_ids), lab_days
    )
    cases.extend(recommendation_cases)
    events.extend(recommendation_events)
    recommendation_detail.to_csv(OUT_DIR / "医生建议表.csv", index=False, encoding="utf-8-sig")

    case_frame = pd.DataFrame(cases, columns=CASE_COLUMNS)
    event_frame = pd.DataFrame(events, columns=EVENT_COLUMNS)
    case_frame = attach_case_times(case_frame, event_frame)
    case_frame = case_frame.drop_duplicates(subset=["病例编号"], keep="first")
    if case_frame["病例编号"].duplicated().any() or event_frame["事件编号"].duplicated().any():
        raise RuntimeError("派生编号出现重复")
    if len(case_frame) != case_frame["病例编号"].nunique():
        raise RuntimeError("病例编号不唯一")

    decision = pd.DataFrame(columns=DECISION_COLUMNS)
    model_output = pd.DataFrame(columns=MODEL_COLUMNS)
    print(f"write tables cases {len(case_frame)} events {len(event_frame)}", flush=True)
    case_frame.to_csv(OUT_DIR / "病例总表.csv", index=False, encoding="utf-8-sig")
    event_frame.to_csv(OUT_DIR / "检查事件表.csv", index=False, encoding="utf-8-sig")
    decision.to_csv(OUT_DIR / "决策步骤表.csv", index=False, encoding="utf-8-sig")
    model_output.to_csv(OUT_DIR / "模型输出表.csv", index=False, encoding="utf-8-sig")

    matched_follow_ids = set(follow_key[follow_key.ne("") & follow_key.isin(baseline_case_by_id)])
    medication_surveys = set(medication_survey[medication_survey.ne("")])
    follow_surveys = set(follow_survey[follow_survey.ne("")])
    lab_events = event_frame[event_frame["事件类型"].eq("华疗检查")]
    completeness = (lab_events["非空字段数"] / lab_events["字段总数"]).quantile([0.1, 0.5, 0.9]).round(4)
    summary = {
        "output_dir": str(OUT_DIR),
        "sources_read": [BASELINE_NAME, FOLLOWUP_NAME, DICT_NAME, LAB_NAME, NICHENG_2018_NAME, RECOMMENDATION_NAME],
        "sources_cited_but_absent": missing_sources,
        "simulated_mask_rows": 0,
        "decision_step_rows": 0,
        "model_output_rows": 0,
        "low_information_decision_cases": 0,
        "usable_for_real_timestamp_analysis": 0,
        "cases": int(len(case_frame)),
        "events": int(len(event_frame)),
        "baseline_rows": int(len(baseline)),
        "baseline_unique_ids": int(baseline_id[baseline_id.ne("")].nunique()),
        "baseline_missing_id": int(baseline_id.eq("").sum()),
        "baseline_duplicate_ids": int(len(duplicate_baseline)),
        "followup_rows": int(len(followup)),
        "followup_missing_baseline_id": int(missing_follow_key),
        "followup_repeated_baseline_id_rows": int(repeated_follow_rows),
        "followup_unique_matched_baseline_ids": int(len(matched_follow_ids)),
        "followup_unmatched_rows": int(unmatched_follow),
        "followup_duplicate_survey_ids": int((survey_counts > 1).sum()),
        "medication_rows": int(len(medication)),
        "medication_unique_surveys": int(len(medication_surveys)),
        "medication_surveys_found_in_followup": int(len(medication_surveys & follow_surveys)),
        "medication_events_linked": int(medication_linked),
        "medication_events_ambiguous": int(medication_ambiguous),
        "medication_events_unlinked": int(medication_missing),
        "lab_rows": int(len(lab)),
        "lab_unique_ids": int(lab_id[lab_id.ne("")].nunique()),
        "lab_missing_id_rows": int(orphan_lab),
        "lab_same_day_duplicate_rows": int(same_day_rows),
        "lab_nonempty_fraction_p10": float(completeness.loc[0.1]),
        "lab_nonempty_fraction_p50": float(completeness.loc[0.5]),
        "lab_nonempty_fraction_p90": float(completeness.loc[0.9]),
        "nicheng_2018_rows": int(len(nicheng_2018)),
        "nicheng_2018_unique_codes": int(code_2018[code_2018.ne("")].nunique()),
        "nicheng_2018_duplicate_codes": int(len(duplicate_2018)),
        "nicheng_2018_missing_codes": int(code_2018.eq("").sum()),
        **recommendation_stats,
        "label_named_fields": [row["字段"] for row in label_fields],
        "keyword_row_counts": {
            "baseline": keyword_counts(baseline),
            "followup": keyword_counts(followup),
            "lab": keyword_counts(lab),
            "nicheng_2018": keyword_counts(nicheng_2018),
        },
        "event_date_status": event_frame.groupby(["事件类型", "日期状态"]).size().astype(int).reset_index(name="行数").to_dict(orient="records"),
        "case_link_status": case_frame.groupby("关联状态").size().astype(int).to_dict(),
        "event_link_status": event_frame.groupby(["事件类型", "关联状态"]).size().astype(int).reset_index(name="行数").to_dict(orient="records"),
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(field_rows).to_csv(CATALOG_PATH, index=False, encoding="utf-8-sig")

    dictionary = pd.DataFrame(
        [
            {"表": "病例总表", "字段": name, "含义": text}
            for name, text in {
                "病例编号": "本表主键。由源系统前缀和源编号组成；源编号缺失或重复时改用源行号，避免并成同一人。",
                "来源键": "源表里用于关联的编号。不是姓名、诊断或行顺序。",
                "关联状态": "这条编号为什么能或不能挂到另一个表。",
                "决策步骤数": "本轮全部为 0。源表没有决策步骤。",
                "低信息决策病例": "全部为不适用。没有真实决策时点，就不能裁定低信息决策病例。",
                "数据类别": "本轮全部为真实。没有生成遮蔽模拟行。",
                "可用范围": "只能作为队列或检查上下文。不能做真实时间戳上的行动和结果分析。",
            }.items()
        ]
        + [
            {"表": "检查事件表", "字段": name, "含义": text}
            for name, text in {
                "事件编号": "本表主键，对应源文件的一行。",
                "病例编号": "挂到病例总表的外键。对不上时留空，不按姓名补。",
                "事件日期": "源表自己的检查、调查或认证日期，不是决策、行动或结果时间。",
                "同日重复": "同一疗养号在同一自然日有多行时标为是，行都保留。",
            }.items()
        ]
        + [
            {"表": "决策步骤表", "字段": name, "含义": "源数据没有这一列的记录。表只保留字段，等待以后有真实决策时点再写入。"}
            for name in DECISION_COLUMNS
        ]
        + [
            {"表": "模型输出表", "字段": name, "含义": "本轮没有运行模型。以后每次预测单独一行，并用病例编号和决策步骤编号关联。"}
            for name in MODEL_COLUMNS
        ]
    )
    flow = pd.DataFrame(
        [
            ["基线记录", summary["baseline_rows"]],
            ["基线唯一 id", summary["baseline_unique_ids"]],
            ["随访记录", summary["followup_rows"]],
            ["随访基限表ID缺失", summary["followup_missing_baseline_id"]],
            ["随访基限表ID能匹配基线的唯一编号", summary["followup_unique_matched_baseline_ids"]],
            ["随访未能挂到基线的行", summary["followup_unmatched_rows"]],
            ["用药记录", summary["medication_rows"]],
            ["用药调查编号能在随访中找到", summary["medication_surveys_found_in_followup"]],
            ["用药因调查编号对应多个病例而未挂接", summary["medication_events_ambiguous"]],
            ["华疗检查行", summary["lab_rows"]],
            ["华疗唯一疗养号", summary["lab_unique_ids"]],
            ["华疗同日重复行", summary["lab_same_day_duplicate_rows"]],
            ["2018记录", summary["nicheng_2018_rows"]],
            ["医生建议", summary["recommendation_rows"]],
            ["医生建议编号能对上疗养号", summary["recommendation_ids_matched_lab"]],
            ["医生建议编号不在检验表", summary["recommendation_ids_not_in_lab"]],
            ["医生建议同日能对上检查的编号-日期", summary["recommendation_id_dates_with_same_day_lab"]],
            ["病例总表", summary["cases"]],
            ["检查事件表", summary["events"]],
            ["真实决策步骤", 0],
            ["模型预测", 0],
            ["遮蔽模拟行", 0],
            ["可做真实时间戳分析的病例", 0],
        ],
        columns=["项目", "数量"],
    )
    with pd.ExcelWriter(OUT_DIR / "字段字典_缺失与流转.xlsx") as writer:
        dictionary.to_excel(writer, sheet_name="字段字典", index=False)
        pd.DataFrame(field_rows).to_excel(writer, sheet_name="源字段缺失", index=False)
        flow.to_excel(writer, sheet_name="病例流转", index=False)
        decision.to_excel(writer, sheet_name="决策步骤表", index=False)
        model_output.to_excel(writer, sheet_name="模型输出表", index=False)
    print(json.dumps({key: summary[key] for key in ("cases", "events", "decision_step_rows", "followup_missing_baseline_id", "lab_unique_ids")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
