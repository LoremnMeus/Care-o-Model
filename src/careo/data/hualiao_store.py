from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from careo.data.concepts import ConceptRegistry

CACHE_NAME = "hualiao_visits_v21.npz"
CACHE_SCHEMA = "hualiao_visits_v22"


@dataclass
class VisitStore:
    concept_ids: tuple[str, ...]
    patient_ids: np.ndarray
    encounter_ids: np.ndarray
    split: np.ndarray
    time_days: np.ndarray
    values: np.ndarray
    levels: np.ndarray
    observed: np.ndarray

    def rows(self, name: str) -> np.ndarray:
        return self.split == {"train": 0, "calib": 1, "test": 2}[name]


def load_hualiao_store(root: Path, registry: ConceptRegistry) -> VisitStore:
    """只读打开病例档案。缓存写在 cache/，不改 canonical parquet。"""
    root = Path(root)
    cache = root / "cache" / CACHE_NAME
    fingerprint = _source_fingerprint(root, registry)
    record = cache.with_name(cache.stem + ".fingerprint")
    if cache.exists() and record.exists():
        cached = _read_cache(cache)
        recorded = record.read_text(encoding="utf-8").strip()
        if _cache_matches(recorded, fingerprint, cached.concept_ids, tuple(registry.ids)):
            return cached
    store = _read_parquet(root, registry)
    _write_cache(store, cache)
    record.write_text(fingerprint + "\n", encoding="utf-8")
    return store


def assert_splits_disjoint(store: VisitStore) -> None:
    groups = [set(store.patient_ids[store.split == code].tolist()) for code in (0, 1, 2)]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("训练、校准、测试患者有交集")


def _read_parquet(root: Path, registry: ConceptRegistry) -> VisitStore:
    import pandas as pd

    canonical = root / "canonical" / "hualiao"
    patients = pd.read_parquet(canonical / "patients.parquet", columns=["patient_id", "split"])
    encounters = pd.read_parquet(
        canonical / "encounters.parquet",
        columns=["patient_id", "encounter_id", "time_days"],
    )
    observations = pd.read_parquet(
        canonical / "observations.parquet",
        columns=["encounter_id", "concept", "value_number", "value_token", "status"],
    )
    split_code = {"train": 0, "calib": 1, "test": 2}
    split_of = dict(zip(patients["patient_id"], patients["split"].map(split_code)))
    concept_ids = tuple(registry.ids)
    column_of = {concept_id: pos for pos, concept_id in enumerate(concept_ids)}
    continuous = {
        concept.id for concept in registry.concepts if concept.value_type == "continuous"
    }
    level_lookup = {
        concept.id: {token: pos for pos, token in enumerate(concept.levels)}
        for concept in registry.concepts
        if concept.levels
    }
    n_rows = len(encounters)
    n_concepts = len(concept_ids)
    row_of = dict(zip(encounters["encounter_id"], range(n_rows)))
    values = np.full((n_rows, n_concepts), np.nan, dtype=np.float32)
    levels = np.full((n_rows, n_concepts), -1, dtype=np.int16)
    observed = np.zeros((n_rows, n_concepts), dtype=bool)
    observations = observations.loc[observations["status"] == "observed"].copy()
    observations["column"] = observations["concept"].map(column_of)
    observations["row"] = observations["encounter_id"].map(row_of)
    observations = observations.dropna(subset=["column", "row"])
    rows = observations["row"].to_numpy(dtype=np.int64)
    columns = observations["column"].to_numpy(dtype=np.int64)
    observed[rows, columns] = True
    numbers = observations["value_number"].to_numpy(dtype=np.float32)
    is_continuous = np.array([concept_id in continuous for concept_id in concept_ids])
    numeric = is_continuous[columns]
    finite = np.isfinite(numbers)
    values[rows[numeric & finite], columns[numeric & finite]] = numbers[numeric & finite]
    observed[rows[numeric & ~finite], columns[numeric & ~finite]] = False
    level_values = np.full(len(observations), -1, dtype=np.int16)
    token_array = observations["value_token"].to_numpy()
    for concept_id, mapping in level_lookup.items():
        positions = np.flatnonzero(columns == column_of[concept_id])
        if positions.size == 0:
            continue
        mapped = np.fromiter(
            (_level_token(token_array[pos], mapping) for pos in positions),
            dtype=np.int16,
            count=int(positions.size),
        )
        level_values[positions] = mapped
    categorical = ~is_continuous[columns]
    levels[rows[categorical], columns[categorical]] = level_values[categorical]
    unknown = categorical & (level_values < 0)
    observed[rows[unknown], columns[unknown]] = False
    splits = encounters["patient_id"].map(split_of).to_numpy(dtype=np.int8)
    return VisitStore(
        concept_ids=concept_ids,
        patient_ids=encounters["patient_id"].to_numpy(dtype="U32"),
        encounter_ids=encounters["encounter_id"].to_numpy(dtype="U48"),
        split=splits,
        time_days=encounters["time_days"].to_numpy(dtype=np.int32),
        values=values,
        levels=levels,
        observed=observed,
    )


def _cache_matches(recorded: str, fingerprint: str, cached_ids: tuple[str, ...], registry_ids: tuple[str, ...]) -> bool:
    return bool(recorded) and recorded == fingerprint and cached_ids == registry_ids


def concept_definitions(registry: ConceptRegistry) -> list[str]:
    return _concept_definition_lines(registry)


def dataset_fingerprint(root: Path, registry: ConceptRegistry) -> str:
    return _source_fingerprint(Path(root), registry)


def _concept_definition_lines(registry: ConceptRegistry) -> list[str]:
    lines = [f"schema:{CACHE_SCHEMA}"]
    for concept in registry.concepts:
        lines.append(
            "|".join(
                [
                    concept.id,
                    concept.value_type,
                    concept.canonical_unit or "",
                    concept.parser,
                    concept.resource,
                    ",".join(concept.levels),
                ]
            )
        )
    return lines


def _source_fingerprint(root: Path, registry: ConceptRegistry) -> str:
    import hashlib

    lines = _concept_definition_lines(registry)
    canonical = root / "canonical" / "hualiao"
    for name in ("patients.parquet", "encounters.parquet", "observations.parquet"):
        file = canonical / name
        stat = file.stat()
        lines.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
    splits = root / "splits" / "hualiao_patients.parquet"
    if splits.exists():
        stat = splits.stat()
        lines.append(f"splits:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


def _level_token(value: object, mapping: dict[str, int]) -> int:
    if value is None:
        return -1
    text = str(value).strip()
    if text in {"", "<NA>", "None", "nan", "NaN"}:
        return -1
    return mapping.get(text, -1)


def _write_cache(store: VisitStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        concept_ids=np.array(store.concept_ids),
        patient_ids=store.patient_ids,
        encounter_ids=store.encounter_ids,
        split=store.split,
        time_days=store.time_days,
        values=store.values,
        levels=store.levels,
        observed=store.observed,
    )
    temporary.replace(path)


def _read_cache(path: Path) -> VisitStore:
    payload = np.load(path, allow_pickle=False)
    return VisitStore(
        concept_ids=tuple(str(item) for item in payload["concept_ids"].tolist()),
        patient_ids=payload["patient_ids"],
        encounter_ids=payload["encounter_ids"],
        split=payload["split"],
        time_days=payload["time_days"],
        values=payload["values"],
        levels=payload["levels"],
        observed=payload["observed"],
    )
