from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from careo.data.concepts import ConceptRegistry, load_resource_profiles
from careo.data.hualiao_store import VisitStore
from careo.data.masked_batch import choose_task, mask_visit
from careo.data.preparation.normalizer import ConceptNormalizer
from careo.data.targets import TargetContract
from careo.data.tensorization import TensorSpec
from careo.schemas.observation import STATUSES

DEFAULT_NORMALIZATION = Path(__file__).resolve().parents[3] / "configs" / "data" / "normalization.yaml"


class VisitBatcher:
    """从访视矩阵采样可见证据和预测目标。不改矩阵里的原始数值。"""

    def __init__(
        self,
        store: VisitStore,
        normalizer: ConceptNormalizer,
        contract: TargetContract,
        registry: ConceptRegistry,
        spec: TensorSpec,
        profiles: dict | None = None,
    ) -> None:
        self.store = store
        self.normalizer = normalizer
        self.contract = contract
        self.ids = store.concept_ids
        self.levels = store.levels
        self.pinned = np.array([concept_id in contract.pinned for concept_id in self.ids])
        self.excluded = np.array(
            [concept_id not in contract.query_index for concept_id in self.ids]
        )
        self.targets = ~self.excluded & ~self.pinned
        self.continuous = np.array(
            [registry.get(concept_id).value_type == "continuous" for concept_id in self.ids]
        )
        self.unit = np.array(
            [
                spec.unit_index.get(registry.get(concept_id).canonical_unit or "", 0)
                for concept_id in self.ids
            ],
            dtype=np.int64,
        )
        self.provenance = np.array(
            [spec.provenance_index[registry.get(concept_id).provenance] for concept_id in self.ids],
            dtype=np.int64,
        )
        self.status = STATUSES.index("observed")
        self.bmi = contract.input_index["body_mass_index"]
        self.height = contract.input_index["height"]
        self.weight = contract.input_index["body_weight"]
        profiles = profiles if profiles is not None else load_resource_profiles()
        self.hidden_by_task = {
            name: np.array([registry.get(concept_id).resource in profile.hidden for concept_id in self.ids])
            for name, profile in profiles.items()
        }
        self.normalized = np.full_like(store.values, np.nan)
        for column, concept_id in enumerate(self.ids):
            if not self.continuous[column] or concept_id not in normalizer.transforms:
                continue
            raw = store.values[:, column]
            usable = np.isfinite(raw)
            kind = normalizer.transforms[concept_id]
            if kind == "log_zscore":
                usable &= raw > 0
            elif kind == "log1p_zscore":
                usable &= raw >= 0
            if usable.any():
                self.normalized[usable, column] = normalizer.transform_array(concept_id, raw[usable]).astype(
                    np.float32
                )
        observed = store.observed.copy()
        observed[:, self.continuous] &= np.isfinite(self.normalized[:, self.continuous])
        self.observed = observed
        self.eligible = {
            "random": (observed & self.targets).sum(axis=1) >= 1,
            "community_basic": (observed & self.targets & self.hidden_by_task["community_basic"]).sum(axis=1) >= 1,
            "community_plus_routine": (
                observed & self.targets & self.hidden_by_task["community_plus_routine"]
            ).sum(axis=1)
            >= 1,
        }

    def sample_batch(
        self,
        rows: np.ndarray,
        rng: np.random.Generator,
        *,
        task_weights: dict[str, float],
        queries: int,
        hide_ratio_min: float,
        hide_ratio_max: float,
        fixed_tasks: list[str] | None = None,
    ) -> dict[str, Tensor]:
        visible = np.zeros((len(rows), len(self.ids)), dtype=bool)
        hidden = np.zeros_like(visible)
        tasks: list[str] = []
        for index, row in enumerate(rows):
            task = fixed_tasks[index] if fixed_tasks is not None else self._task_for_row(int(row), rng, task_weights)
            tasks.append(task)
            seen, held = mask_visit(
                self.observed[int(row)],
                task=task,
                rng=rng,
                target_concepts=self.targets,
                pinned=self.pinned,
                excluded=self.excluded,
                hidden_by_task=self.hidden_by_task,
                bmi=self.bmi,
                height=self.height,
                weight=self.weight,
                hide_ratio_min=hide_ratio_min,
                hide_ratio_max=hide_ratio_max,
            )
            chosen = np.flatnonzero(held)
            if chosen.size > queries:
                keep = rng.choice(chosen, size=queries, replace=False)
                held[:] = False
                held[keep] = True
            visible[index] = seen
            hidden[index] = held
        return self._collate(rows, visible, hidden)

    def _task_for_row(self, row: int, rng: np.random.Generator, weights: dict[str, float]) -> str:
        for _ in range(4):
            task = choose_task(rng, weights)
            if self.eligible[task][row]:
                return task
        return "random"

    def _collate(self, rows: np.ndarray, visible: np.ndarray, hidden: np.ndarray) -> dict[str, Tensor]:
        width = max(1, int(visible.sum(axis=1).max()))
        queries = max(1, int(hidden.sum(axis=1).max()))
        batch = len(rows)
        token_concept = np.zeros((batch, width), dtype=np.int64)
        token_value = np.zeros((batch, width), dtype=np.float32)
        token_unit = np.zeros((batch, width), dtype=np.int64)
        token_status = np.zeros((batch, width), dtype=np.int64)
        token_provenance = np.zeros((batch, width), dtype=np.int64)
        token_mask = np.zeros((batch, width), dtype=bool)
        query_concept = np.zeros((batch, queries), dtype=np.int64)
        query_target = np.zeros((batch, queries), dtype=np.float32)
        query_raw = np.full((batch, queries), np.nan, dtype=np.float32)
        query_mask = np.zeros((batch, queries), dtype=bool)
        for index, row in enumerate(rows):
            seen = np.flatnonzero(visible[index])
            held = np.flatnonzero(hidden[index])
            token_concept[index, : seen.size] = seen
            token_value[index, : seen.size] = [self._model_value(int(row), int(column)) for column in seen]
            token_unit[index, : seen.size] = self.unit[seen]
            token_status[index, : seen.size] = self.status
            token_provenance[index, : seen.size] = self.provenance[seen]
            token_mask[index, : seen.size] = True
            query_concept[index, : held.size] = held
            query_target[index, : held.size] = [self._model_value(int(row), int(column)) for column in held]
            for slot, column in enumerate(held):
                if self.continuous[int(column)]:
                    query_raw[index, slot] = self.store.values[int(row), int(column)]
            query_mask[index, : held.size] = True
        mask = torch.tensor(token_mask)
        return {
            "token_concept": torch.tensor(token_concept),
            "token_value": torch.tensor(token_value),
            "token_unit": torch.tensor(token_unit),
            "token_time": torch.zeros(batch, width),
            "token_status": torch.tensor(token_status),
            "token_provenance": torch.tensor(token_provenance),
            "token_defined": mask.to(dtype=torch.float32),
            "token_mask": mask,
            "patient_visible": mask.clone(),
            "query_concept": torch.tensor(query_concept),
            "query_target": torch.tensor(query_target),
            "query_raw": torch.tensor(query_raw),
            "query_time": torch.zeros(batch, queries),
            "query_mask": torch.tensor(query_mask),
            "row_index": torch.tensor(np.asarray(rows, dtype=np.int64)),
        }

    def _model_value(self, row: int, column: int) -> float:
        if self.continuous[column]:
            return float(self.normalized[row, column])
        return float(self.levels[row, column])


def load_normalization_config(path: Path | None = None) -> dict:
    source = path if path is not None else DEFAULT_NORMALIZATION
    return yaml.safe_load(Path(source).read_text(encoding="utf-8"))


def move_batch(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device) for key, value in batch.items()}
