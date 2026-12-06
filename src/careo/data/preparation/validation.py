from __future__ import annotations

import re
from pathlib import Path

from careo.data.concepts import ConceptRegistry
from careo.schemas.patient_case import PatientCase

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_FORBIDDEN = ("疗养号", "出生日期", "身份证", "姓名", "电话", "手机")


def assert_output_outside_repo(output: Path, repo: Path) -> None:
    resolved = output.resolve()
    root = repo.resolve()
    if resolved == root or root in resolved.parents:
        raise ValueError(f"处理结果不能写进仓库: {resolved}")


def assert_case_text_clean(text: str) -> None:
    for token in _FORBIDDEN:
        if token in text:
            raise ValueError(f"病例文本含有不应出现的字段名: {token}")
    if _DATE.search(text):
        raise ValueError("病例文本含有日历日期")


def assert_case_structure(case: PatientCase, registry: ConceptRegistry) -> None:
    if not case.patient_id.startswith("hl_"):
        raise ValueError("患者标识格式不对")
    times = [encounter.time_days for encounter in case.encounters]
    if times != sorted(times):
        raise ValueError("访视没有按相对时间排序")
    if times and times[0] != 0:
        raise ValueError("首次访视的相对时间不是 0")
    if len(times) != len(set(times)):
        raise ValueError("同一天的访视没有合并")
    for encounter in case.encounters:
        if not encounter.encounter_id.startswith("hlv_"):
            raise ValueError("访视标识格式不对")
        concepts = [item.concept for item in encounter.observations]
        if len(concepts) != len(set(concepts)):
            raise ValueError("同一次访视出现重复概念")
        for concept_id in concepts:
            if concept_id not in registry:
                raise ValueError(f"未注册的概念: {concept_id}")
        age = next((item for item in encounter.observations if item.concept == "age_years"), None)
        if encounter.age_years is None and age is not None:
            raise ValueError("年龄字段和观察不一致")
        if encounter.age_years is not None and (age is None or age.value != float(encounter.age_years)):
            raise ValueError("年龄字段和观察不一致")
