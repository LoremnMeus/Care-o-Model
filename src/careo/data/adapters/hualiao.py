from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from careo.data.concepts import Concept, ConceptRegistry
from careo.data.preparation.identity import anonymize, normalize_person_key
from careo.data.preparation.normalization import (
    ParsedCell,
    canonicalize_number,
    completed_years,
    in_range,
    is_blank,
    numbers_agree,
    parse_datetime,
    parse_measurement,
    parse_sex,
)
from careo.schemas.observation import Observation
from careo.schemas.patient_case import SCHEMA_VERSION, Encounter, PatientCase


@dataclass
class VisitDraft:
    exam_at: datetime
    birth: datetime | None
    sex: str | None
    order: int
    cells: dict[str, list[ParsedCell]]


@dataclass
class ConversionStats:
    rows: int = 0
    skipped_no_id: int = 0
    skipped_bad_exam: int = 0
    invalid_sex_cells: int = 0
    patients: int = 0
    encounters: int = 0
    observations: int = 0
    same_day_person_days: int = 0
    collapsed_extra_rows: int = 0
    sex_conflict_patients: int = 0
    birth_conflict_patients: int = 0
    bp_order_encounters: int = 0
    max_encounters: int = 0
    years: Counter = field(default_factory=Counter)
    sex_patients: Counter = field(default_factory=Counter)
    encounter_hist: Counter = field(default_factory=Counter)
    column_non_null: Counter = field(default_factory=Counter)
    column_contributed: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    outcome: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    numbers: dict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    tokens: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    details: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    rescaled: Counter = field(default_factory=Counter)
    rejected_min: dict[str, float] = field(default_factory=dict)
    rejected_max: dict[str, float] = field(default_factory=dict)

    def public_dict(self) -> dict:
        def quantiles(values: list[float]) -> dict:
            if not values:
                return {"n": 0}
            ordered = sorted(values)
            def pick(q: float) -> float:
                pos = (len(ordered) - 1) * q
                low = int(pos)
                high = min(low + 1, len(ordered) - 1)
                weight = pos - low
                return ordered[low] * (1 - weight) + ordered[high] * weight
            return {
                "n": len(ordered),
                "min": ordered[0],
                "p01": pick(0.01),
                "p05": pick(0.05),
                "p50": pick(0.50),
                "p95": pick(0.95),
                "p99": pick(0.99),
                "max": ordered[-1],
            }

        concepts = {}
        for concept_id, counts in self.outcome.items():
            concepts[concept_id] = {
                "outcome": dict(counts),
                "quantiles": quantiles(self.numbers.get(concept_id, [])),
                "tokens": dict(self.tokens.get(concept_id, {})),
                "details": dict(self.details[concept_id].most_common(12)),
                "columns": dict(self.column_contributed.get(concept_id, {})),
                "rejected_min": self.rejected_min.get(concept_id),
                "rejected_max": self.rejected_max.get(concept_id),
            }
        return {
            "rows": self.rows,
            "skipped_no_id": self.skipped_no_id,
            "skipped_bad_exam": self.skipped_bad_exam,
            "invalid_sex_cells": self.invalid_sex_cells,
            "patients": self.patients,
            "encounters": self.encounters,
            "observations": self.observations,
            "same_day_person_days": self.same_day_person_days,
            "collapsed_extra_rows": self.collapsed_extra_rows,
            "sex_conflict_patients": self.sex_conflict_patients,
            "birth_conflict_patients": self.birth_conflict_patients,
            "bp_order_encounters": self.bp_order_encounters,
            "max_encounters": self.max_encounters,
            "years": dict(sorted(self.years.items())),
            "sex_patients": dict(self.sex_patients),
            "encounter_hist": {str(key): value for key, value in sorted(self.encounter_hist.items())},
            "column_non_null": dict(self.column_non_null),
            "rescaled": dict(self.rescaled),
            "concepts": concepts,
        }


def draft_from_row(
    row: dict,
    registry: ConceptRegistry,
    stats: ConversionStats,
    *,
    person_column: str,
    birth_column: str,
    exam_column: str,
    order: int,
) -> tuple[str, VisitDraft] | None:
    stats.rows += 1
    person = normalize_person_key(row.get(person_column))
    if person is None:
        stats.skipped_no_id += 1
        return None
    exam_at = parse_datetime(row.get(exam_column))
    if exam_at is None:
        stats.skipped_bad_exam += 1
        return None
    sex = parse_sex(row.get("性别"))
    if sex == "invalid":
        stats.invalid_sex_cells += 1
        sex = None
    cells: dict[str, list[ParsedCell]] = {}
    for concept in registry.measurements():
        parsed: list[ParsedCell] = []
        for column in concept.columns:
            raw = row.get(column)
            if not is_blank(raw):
                stats.column_non_null[column] += 1
            cell = parse_measurement(raw, column, concept.parser)
            if cell is not None:
                parsed.append(cell)
        if parsed:
            cells[concept.id] = parsed
    return person, VisitDraft(
        exam_at=exam_at,
        birth=parse_datetime(row.get(birth_column)),
        sex=sex,
        order=order,
        cells=cells,
    )


def case_from_drafts(
    person_key: str,
    drafts: list[VisitDraft],
    registry: ConceptRegistry,
    stats: ConversionStats,
    key: bytes,
    *,
    split: str = "",
) -> PatientCase:
    ordered = sorted(drafts, key=lambda item: (item.exam_at, item.order))
    groups = _group_same_day(ordered)
    extra = len(ordered) - len(groups)
    if extra:
        stats.collapsed_extra_rows += extra
        stats.same_day_person_days += sum(1 for group in groups if len(group) > 1)
    sexes = {item.sex for group in groups for item in group if item.sex in {"male", "female"}}
    if len(sexes) > 1:
        patient_sex = None
        stats.sex_conflict_patients += 1
    elif len(sexes) == 1:
        patient_sex = next(iter(sexes))
    else:
        patient_sex = None
    births = {item.birth.date() for group in groups for item in group if item.birth is not None}
    if len(births) > 1:
        birth = None
        stats.birth_conflict_patients += 1
    elif len(births) == 1:
        birth_date = next(iter(births))
        birth = datetime(birth_date.year, birth_date.month, birth_date.day)
    else:
        birth = None
    patient_id = anonymize(person_key, key, domain="hualiao-patient", prefix="hl_")
    first_day = groups[0][0].exam_at.date()
    encounters: list[Encounter] = []
    for index, group in enumerate(groups):
        exam_at = min(item.exam_at for item in group)
        time_days = (exam_at.date() - first_day).days
        stats.years[exam_at.year] += 1
        age = None if birth is None else completed_years(birth, exam_at)
        observations = _encounter_observations(group, registry, stats, time_days)
        if age is not None:
            observations.append(_observed("age_years", float(age), registry, time_days))
            stats.outcome["age_years"]["observed"] += 1
            stats.numbers["age_years"].append(float(age))
        else:
            stats.outcome["age_years"]["missing"] += 1
        if patient_sex is not None:
            observations.append(_categorical("sex", patient_sex, registry, time_days))
            stats.outcome["sex"]["observed"] += 1
            stats.tokens["sex"][patient_sex] += 1
        elif len(sexes) > 1:
            stats.outcome["sex"]["conflict"] += 1
        else:
            stats.outcome["sex"]["missing"] += 1
        order = {concept_id: pos for pos, concept_id in enumerate(registry.ids)}
        observations_sorted = tuple(sorted(observations, key=lambda item: order[item.concept]))
        encounters.append(
            Encounter(
                encounter_id=anonymize(
                    f"{person_key}|{exam_at.date().isoformat()}",
                    key,
                    domain="hualiao-encounter",
                    prefix="hlv_",
                ),
                type="health_examination",
                age_years=age,
                time_days=time_days,
                observations=observations_sorted,
                n_source_rows=len(group),
            )
        )
        stats.observations += len(observations_sorted)
    stats.patients += 1
    stats.encounters += len(encounters)
    stats.max_encounters = max(stats.max_encounters, len(encounters))
    stats.encounter_hist[len(encounters)] += 1
    stats.sex_patients[patient_sex or "unknown"] += 1
    return PatientCase(
        schema_version=SCHEMA_VERSION,
        patient_id=patient_id,
        source="hualiao",
        sex=patient_sex,
        split=split,
        encounters=tuple(encounters),
    )


def _group_same_day(drafts: list[VisitDraft]) -> list[list[VisitDraft]]:
    groups: list[list[VisitDraft]] = []
    for draft in drafts:
        if groups and groups[-1][0].exam_at.date() == draft.exam_at.date():
            groups[-1].append(draft)
        else:
            groups.append([draft])
    return groups


def _encounter_observations(
    group: list[VisitDraft],
    registry: ConceptRegistry,
    stats: ConversionStats,
    time_days: int,
) -> list[Observation]:
    merged: dict[str, list[ParsedCell]] = defaultdict(list)
    for draft in group:
        for concept_id, cells in draft.cells.items():
            merged[concept_id].extend(cells)
    decisions: dict[str, tuple[str, Observation | None, float | None]] = {}
    for concept in registry.measurements():
        decisions[concept.id] = _decide(concept, merged.get(concept.id, []), stats, time_days)
    _drop_inverted_blood_pressure(decisions, stats)
    observations: list[Observation] = []
    for concept in registry.measurements():
        outcome, observation, number = decisions[concept.id]
        stats.outcome[concept.id][outcome] += 1
        if observation is None:
            continue
        if outcome == "observed":
            if number is not None:
                stats.numbers[concept.id].append(number)
            elif isinstance(observation.value, str):
                stats.tokens[concept.id][observation.value] += 1
            columns = {
                cell.column
                for cell in merged.get(concept.id, [])
                if cell.kind in {"number", "token"}
            }
            for column in columns:
                stats.column_contributed[concept.id][column] += 1
        observations.append(observation)
    return _with_bmi(observations, registry, stats, time_days)


def _decide(
    concept: Concept,
    cells: list[ParsedCell],
    stats: ConversionStats,
    time_days: int,
) -> tuple[str, Observation | None, float | None]:
    if not cells:
        return "missing", None, None
    values = [cell for cell in cells if cell.kind in {"number", "token"}]
    rest = [cell for cell in cells if cell.kind not in {"number", "token"}]
    if values and rest:
        _note_details(stats, concept.id, rest)
        return "conflict", None, None
    if not values:
        kinds = {cell.kind for cell in rest}
        _note_details(stats, concept.id, rest)
        if kinds == {"not_performed"}:
            return "not_performed", _status_only(concept, "not_performed", time_days), None
        if kinds == {"censored"}:
            return "censored", None, None
        return "unparsed", None, None
    if concept.value_type == "continuous":
        numbers: list[float] = []
        for cell in values:
            assert cell.number is not None
            number, rescaled = canonicalize_number(cell.number, concept.rescale)
            if rescaled:
                stats.rescaled[concept.id] += 1
            numbers.append(number)
        if not numbers_agree(numbers):
            return "conflict", None, None
        number = round(sorted(numbers)[len(numbers) // 2], 6)
        if not in_range(number, concept.valid_min, concept.valid_max):
            _note_rejected(stats, concept.id, number)
            return "out_of_range", None, None
        return "observed", _observed(concept.id, number, _registry_from(concept), time_days), number
    tokens = {cell.token for cell in values}
    if len(tokens) != 1:
        return "conflict", None, None
    token = next(iter(tokens))
    if token not in concept.levels:
        stats.details[concept.id][token or ""] += 1
        return "unparsed", None, None
    return "observed", _categorical(concept.id, token, _registry_from(concept), time_days), None


def _drop_inverted_blood_pressure(
    decisions: dict[str, tuple[str, Observation | None, float | None]],
    stats: ConversionStats,
) -> None:
    systolic = decisions.get("systolic_blood_pressure")
    diastolic = decisions.get("diastolic_blood_pressure")
    if systolic is None or diastolic is None:
        return
    if systolic[0] != "observed" or diastolic[0] != "observed":
        return
    if systolic[2] is None or diastolic[2] is None or diastolic[2] < systolic[2]:
        return
    decisions["systolic_blood_pressure"] = ("bp_order", None, None)
    decisions["diastolic_blood_pressure"] = ("bp_order", None, None)
    stats.bp_order_encounters += 1


def _with_bmi(
    observations: list[Observation],
    registry: ConceptRegistry,
    stats: ConversionStats,
    time_days: int,
) -> list[Observation]:
    concept = registry.get("body_mass_index")
    height = next((item for item in observations if item.concept == "height"), None)
    weight = next((item for item in observations if item.concept == "body_weight"), None)
    if height is None or weight is None or not isinstance(height.value, float) or not isinstance(weight.value, float):
        stats.outcome["body_mass_index"]["missing"] += 1
        return observations
    meters = height.value / 100.0
    if meters <= 0:
        stats.outcome["body_mass_index"]["missing"] += 1
        return observations
    bmi = round(weight.value / (meters * meters), 2)
    if not in_range(bmi, concept.valid_min, concept.valid_max):
        stats.outcome["body_mass_index"]["out_of_range"] += 1
        _note_rejected(stats, concept.id, bmi)
        return observations
    stats.outcome["body_mass_index"]["observed"] += 1
    stats.numbers["body_mass_index"].append(bmi)
    observations.append(_observed("body_mass_index", bmi, registry, time_days))
    return observations


def _registry_from(concept: Concept) -> ConceptRegistry:
    return _SingleConcept(concept)


class _SingleConcept:
    """给观察构造函数提供 get()，避免在逐格决策时依赖整个注册表。"""

    def __init__(self, concept: Concept) -> None:
        self._concept = concept

    def get(self, concept_id: str) -> Concept:
        if concept_id != self._concept.id:
            raise KeyError(concept_id)
        return self._concept


def _observed(concept_id: str, number: float, registry: ConceptRegistry | _SingleConcept, time_days: int) -> Observation:
    concept = registry.get(concept_id)
    return Observation(
        concept=concept_id,
        value=number,
        status="observed",
        unit=concept.canonical_unit,
        time_delta=float(time_days),
        provenance=concept.provenance,
        modality="numeric",
    )


def _categorical(concept_id: str, token: str, registry: ConceptRegistry | _SingleConcept, time_days: int) -> Observation:
    concept = registry.get(concept_id)
    return Observation(
        concept=concept_id,
        value=token,
        status="observed",
        unit=concept.canonical_unit,
        time_delta=float(time_days),
        provenance=concept.provenance,
        modality=concept.value_type,
    )


def _status_only(concept: Concept, status: str, time_days: int) -> Observation:
    return Observation(
        concept=concept.id,
        value=None,
        status=status,
        unit=concept.canonical_unit,
        time_delta=float(time_days),
        provenance=concept.provenance,
        modality=concept.value_type if concept.value_type != "continuous" else "numeric",
    )


def _note_details(stats: ConversionStats, concept_id: str, cells: list[ParsedCell]) -> None:
    for cell in cells:
        if cell.detail:
            stats.details[concept_id][cell.detail] += 1


def _note_rejected(stats: ConversionStats, concept_id: str, number: float) -> None:
    current_min = stats.rejected_min.get(concept_id)
    current_max = stats.rejected_max.get(concept_id)
    stats.rejected_min[concept_id] = number if current_min is None else min(current_min, number)
    stats.rejected_max[concept_id] = number if current_max is None else max(current_max, number)
