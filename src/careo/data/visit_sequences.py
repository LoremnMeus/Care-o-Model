from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from careo.data.hualiao_store import VisitStore

SPLIT_CODE = {"train": 0, "calib": 1, "test": 2}


@dataclass(frozen=True)
class SequenceIndex:
    """同一患者按检查日排列的访视。同一天只保留观测更完整的一行。"""

    patient_ids: np.ndarray
    split: np.ndarray
    offsets: np.ndarray
    lengths: np.ndarray
    rows: np.ndarray
    days: np.ndarray
    dropped_same_day: int
    dropped_empty: int

    def ids_for(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == SPLIT_CODE[split])


def build_sequence_index(store: VisitStore, observed_counts: np.ndarray) -> SequenceIndex:
    counts = np.asarray(observed_counts)
    if counts.shape[0] != store.patient_ids.shape[0]:
        raise ValueError("观测计数和访视行数不一致")
    if store.patient_ids.size == 0:
        return _empty(store)
    order = np.lexsort((store.encounter_ids, store.time_days, store.patient_ids))
    patient = store.patient_ids[order]
    day = store.time_days[order]
    split = store.split[order]
    richness = counts[order].astype(np.int64, copy=False)
    day_change = np.ones(patient.shape[0], dtype=bool)
    day_change[1:] = (patient[1:] != patient[:-1]) | (day[1:] != day[:-1])
    group_starts = np.flatnonzero(day_change)
    group_ids = np.cumsum(day_change) - 1
    score = richness * (patient.shape[0] + 1) - np.arange(patient.shape[0])
    best = np.maximum.reduceat(score, group_starts)
    keep = score == best[group_ids]
    dropped_same_day = int(patient.shape[0] - keep.sum())
    keep &= richness > 0
    dropped_empty = int(patient.shape[0] - dropped_same_day - keep.sum())
    kept_patient = patient[keep]
    kept_day = day[keep]
    kept_split = split[keep]
    kept_rows = order[keep]
    if kept_patient.size == 0:
        return _empty(store, dropped_same_day, dropped_empty)
    patient_change = np.ones(kept_patient.shape[0], dtype=bool)
    patient_change[1:] = kept_patient[1:] != kept_patient[:-1]
    split_conflict = np.zeros(kept_patient.shape[0], dtype=bool)
    split_conflict[1:] = (kept_patient[1:] == kept_patient[:-1]) & (kept_split[1:] != kept_split[:-1])
    if bool(split_conflict.any()):
        raise ValueError("同一患者出现在多个数据划分")
    starts = np.flatnonzero(patient_change)
    lengths = np.diff(np.append(starts, kept_patient.shape[0]))
    chosen = lengths >= 2
    sequence_starts = starts[chosen]
    sequence_lengths = lengths[chosen]
    pieces_rows = []
    pieces_days = []
    for start, length in zip(sequence_starts, sequence_lengths, strict=True):
        piece_days = kept_day[start : start + length]
        if np.any(np.diff(piece_days) <= 0):
            raise ValueError("患者访视的检查日没有严格递增")
        pieces_rows.append(kept_rows[start : start + length])
        pieces_days.append(piece_days)
    if not pieces_rows:
        return _empty(store, dropped_same_day, dropped_empty)
    rows = np.concatenate(pieces_rows)
    days = np.concatenate(pieces_days)
    offsets = np.zeros(sequence_lengths.shape[0], dtype=np.int64)
    if sequence_lengths.shape[0] > 1:
        offsets[1:] = np.cumsum(sequence_lengths[:-1])
    return SequenceIndex(
        patient_ids=kept_patient[sequence_starts],
        split=kept_split[sequence_starts].astype(np.int8, copy=False),
        offsets=offsets,
        lengths=sequence_lengths.astype(np.int64, copy=False),
        rows=rows.astype(np.int64, copy=False),
        days=days.astype(np.int32, copy=False),
        dropped_same_day=dropped_same_day,
        dropped_empty=dropped_empty,
    )


def summarize_sequences(index: SequenceIndex) -> dict[str, int | dict]:
    gaps = [np.diff(index.days[start : start + length]) for start, length in zip(index.offsets, index.lengths, strict=True)]
    gap_values = np.concatenate(gaps) if gaps else np.zeros(0, dtype=np.int32)
    by_split = {}
    for name, code in SPLIT_CODE.items():
        chosen = index.split == code
        by_split[name] = {
            "patients": int(chosen.sum()),
            "transitions": int((index.lengths[chosen] - 1).sum()) if chosen.any() else 0,
        }
    return {
        "patients": int(index.lengths.shape[0]),
        "transitions": int((index.lengths - 1).sum()) if index.lengths.size else 0,
        "max_visits": int(index.lengths.max()) if index.lengths.size else 0,
        "median_gap_days": float(np.median(gap_values)) if gap_values.size else 0.0,
        "dropped_same_day": int(index.dropped_same_day),
        "dropped_empty": int(index.dropped_empty),
        "by_split": by_split,
    }


def adjacent_pairs(index: SequenceIndex, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    prev_rows = []
    next_rows = []
    gaps = []
    for sequence_id in index.ids_for(split):
        start = int(index.offsets[sequence_id])
        length = int(index.lengths[sequence_id])
        rows = index.rows[start : start + length]
        days = index.days[start : start + length]
        prev_rows.append(rows[:-1])
        next_rows.append(rows[1:])
        gaps.append(np.diff(days))
    if not prev_rows:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty.copy(), np.zeros(0, dtype=np.int32)
    return np.concatenate(prev_rows), np.concatenate(next_rows), np.concatenate(gaps)


def _empty(store: VisitStore, dropped_same_day: int = 0, dropped_empty: int = 0) -> SequenceIndex:
    return SequenceIndex(
        patient_ids=np.zeros(0, dtype=store.patient_ids.dtype),
        split=np.zeros(0, dtype=np.int8),
        offsets=np.zeros(0, dtype=np.int64),
        lengths=np.zeros(0, dtype=np.int64),
        rows=np.zeros(0, dtype=np.int64),
        days=np.zeros(0, dtype=np.int32),
        dropped_same_day=dropped_same_day,
        dropped_empty=dropped_empty,
    )
