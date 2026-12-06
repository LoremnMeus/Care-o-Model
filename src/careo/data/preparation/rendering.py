from __future__ import annotations

from careo.data.concepts import ConceptRegistry
from careo.schemas.patient_case import PatientCase

_TOKEN = {
    "female": "女",
    "male": "男",
    "negative": "阴性",
    "trace": "±",
    "weak_positive": "弱阳性",
    "positive": "阳性",
}
_RESOURCE_TITLE = {
    "demographics": "基本信息",
    "physical": "体格检查",
    "routine_lab": "常规检验",
    "extended_lab": "扩展检验",
    "specialty": "专项检查",
}


def render_case(case: PatientCase, registry: ConceptRegistry) -> str:
    """由结构化档案生成固定模板文本。文本不是医学事实的另一份来源。"""
    sex = _TOKEN.get(case.sex or "", "未记录")
    span = case.encounters[-1].time_days if case.encounters else 0
    lines = [
        f"华疗 · 健康体检",
        f"标识：{case.patient_id}",
        f"划分：{case.split or '未划分'}",
        f"性别：{sex}",
        f"访视：{len(case.encounters)} 次，跨度 {span} 天",
        "",
    ]
    for index, encounter in enumerate(case.encounters, start=1):
        age = "年龄未记录" if encounter.age_years is None else f"{encounter.age_years} 岁"
        lines.append(
            f"第 {index} 次 · 距首次 {encounter.time_days} 天 · {age} · 源行 {encounter.n_source_rows}"
        )
        grouped: dict[str, list[str]] = {key: [] for key in _RESOURCE_TITLE}
        for observation in encounter.observations:
            if observation.concept in {"age_years", "sex"}:
                continue
            concept = registry.get(observation.concept)
            grouped.setdefault(concept.resource, []).append(_format_observation(observation, concept.name_zh))
        for resource, title in _RESOURCE_TITLE.items():
            values = grouped.get(resource) or []
            if values:
                lines.append(f"{title}：{'，'.join(values)}")
        lines.append("")
    lines.append("文本由程序按字段模板生成，未调用语言模型改写。")
    return "\n".join(lines).rstrip() + "\n"


def _format_observation(observation, name_zh: str) -> str:
    if observation.status == "not_performed":
        return f"{name_zh}未做"
    if observation.status != "observed" or observation.value is None:
        return f"{name_zh}（{observation.status}）"
    if isinstance(observation.value, str):
        shown = _TOKEN.get(observation.value, observation.value)
        return f"{name_zh} {shown}"
    number = _format_number(float(observation.value))
    unit = f" {observation.unit}" if observation.unit else ""
    return f"{name_zh} {number}{unit}"


def _format_number(value: float) -> str:
    text = f"{value:.4f}".rstrip("0").rstrip(".")
    return text or "0"
