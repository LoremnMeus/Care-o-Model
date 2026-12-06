from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import yaml
from torch import Tensor

from careo.data.concepts import ConceptRegistry, load_resource_profiles
from careo.data.hualiao_store import VisitStore
from careo.data.masked_batch import TASKS, limit_hidden, mask_visit, mask_visits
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
        levels = np.where(self.levels >= 0, self.levels, 0).astype(np.float32)
        model_values = np.where(self.continuous, self.normalized, levels).astype(np.float32)
        self.model_values = np.where(self.observed, model_values, 0.0).astype(np.float32)
        self.concept_index = np.arange(len(self.ids), dtype=np.int64)
        self.resource = np.array([registry.get(concept_id).resource for concept_id in self.ids])
        self.layout = "fixed"
        self._resident = None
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
        layout: str | None = None,
        sampler: str = "vector",
    ) -> dict[str, Tensor]:
        rows = np.asarray(rows, dtype=np.int64)
        if sampler == "loop":
            return self._sample_loop(rows, rng, task_weights, queries, hide_ratio_min, hide_ratio_max, fixed_tasks)
        if sampler != "vector":
            raise ValueError(f"未知采样器: {sampler}")
        tasks = self._tasks(rows, rng, task_weights, fixed_tasks)
        visible, hidden = mask_visits(
            self.observed[rows],
            tasks,
            rng,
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
        hidden = limit_hidden(hidden, rng, queries)
        return self._collate(rows, visible, hidden, layout or self.layout)

    def paired_resource_batch(self, rows: np.ndarray) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """同一批访视、同一组扩展或专项目标。基础条件只给人口学和体格，常规条件再给常规检验。"""
        rows = np.asarray(rows, dtype=np.int64)
        observed = self.observed[rows]
        target = observed & self.targets & np.isin(self.resource, ["extended_lab", "specialty"])
        basic_visible = observed & np.isin(self.resource, ["demographics", "physical"])
        plus_visible = observed & np.isin(self.resource, ["demographics", "physical", "routine_lab"])
        basic_visible, _ = self._apply_bmi(observed, basic_visible)
        plus_visible, _ = self._apply_bmi(observed, plus_visible)
        basic_visible &= ~target
        plus_visible &= ~target
        return (
            self._collate(rows, basic_visible, target, self.layout),
            self._collate(rows, plus_visible, target, self.layout),
        )

    def _apply_bmi(self, observed: np.ndarray, visible: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        hidden = observed & ~visible
        from careo.data.masked_batch import constrain_visibility_batch

        return constrain_visibility_batch(
            observed,
            hidden & self.targets,
            pinned=self.pinned,
            excluded=self.excluded,
            bmi=self.bmi,
            height=self.height,
            weight=self.weight,
        )

    def _sample_loop(self, rows, rng, task_weights, queries, hide_ratio_min, hide_ratio_max, fixed_tasks):
        visible = np.zeros((len(rows), len(self.ids)), dtype=bool)
        hidden = np.zeros_like(visible)
        for index, row in enumerate(rows):
            task = fixed_tasks[index] if fixed_tasks is not None else str(self._tasks(rows[index : index + 1], rng, task_weights, None)[0])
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
            if queries > 0 and chosen.size > queries:
                keep = rng.choice(chosen, size=queries, replace=False)
                held = held.copy()
                held[:] = False
                held[keep] = True
            visible[index] = seen
            hidden[index] = held
        return self._collate_compact(rows, visible, hidden)

    def _tasks(
        self,
        rows: np.ndarray,
        rng: np.random.Generator,
        weights: dict[str, float],
        fixed_tasks: list[str] | None,
    ) -> np.ndarray:
        if fixed_tasks is not None:
            return np.array(fixed_tasks, dtype=object)
        names = np.array(TASKS)
        probs = np.array([weights[name] for name in names], dtype=np.float64)
        probs = probs / probs.sum()
        tasks = np.array([str(item) for item in rng.choice(names, size=len(rows), p=probs)], dtype=object)
        for _ in range(4):
            ok = np.array([self.eligible[str(task)][int(row)] for task, row in zip(tasks, rows)])
            if bool(ok.all()):
                break
            tasks[~ok] = [str(item) for item in rng.choice(names, size=int((~ok).sum()), p=probs)]
        fallback = np.array([self.eligible[str(task)][int(row)] for task, row in zip(tasks, rows)])
        tasks[~fallback] = "random"
        return tasks

    def _collate(
        self,
        rows: np.ndarray,
        visible: np.ndarray,
        hidden: np.ndarray,
        layout: str,
    ) -> dict[str, Tensor]:
        if layout == "compact":
            return self._collate_compact(rows, visible, hidden)
        if layout != "fixed":
            raise ValueError(f"未知张量布局: {layout}")
        if self._resident is not None:
            return self._collate_fixed_resident(rows, visible, hidden)
        return self._collate_fixed(rows, visible, hidden)

    def pin_matrices(self, device: torch.device) -> None:
        """把访视数值留在计算设备上。遮盖仍在 CPU 上生成，因为那一部分已经是毫秒级。"""
        self._resident = {
            "values": torch.as_tensor(self.model_values, device=device),
            "raw": torch.as_tensor(self.store.values, device=device),
            "unit": torch.as_tensor(self.unit, device=device),
            "provenance": torch.as_tensor(self.provenance, device=device),
            "concept": torch.as_tensor(self.concept_index, device=device),
            "continuous": torch.as_tensor(self.continuous, device=device),
        }

    def _collate_fixed(self, rows: np.ndarray, visible: np.ndarray, hidden: np.ndarray) -> dict[str, Tensor]:
        values = self.model_values[rows].copy()
        values[~visible] = 0.0
        concept = np.broadcast_to(self.concept_index, values.shape).copy()
        concept[~visible] = 0
        unit = np.broadcast_to(self.unit, values.shape).copy()
        unit[~visible] = 0
        provenance = np.broadcast_to(self.provenance, values.shape).copy()
        provenance[~visible] = 0
        status = np.zeros(values.shape, dtype=np.int64)
        status[visible] = self.status
        query_concept, query_target, query_raw, query_mask = self._query_columns(rows, hidden)
        mask = torch.tensor(visible)
        return {
            "token_concept": torch.tensor(concept),
            "token_value": torch.tensor(values),
            "token_unit": torch.tensor(unit),
            "token_time": torch.zeros(values.shape, dtype=torch.float32),
            "token_status": torch.tensor(status),
            "token_provenance": torch.tensor(provenance),
            "token_defined": mask.to(dtype=torch.float32),
            "token_mask": mask,
            "patient_visible": mask.clone(),
            "query_concept": torch.tensor(query_concept),
            "query_target": torch.tensor(query_target),
            "query_raw": torch.tensor(query_raw),
            "query_time": torch.zeros(query_target.shape, dtype=torch.float32),
            "query_mask": torch.tensor(query_mask),
            "row_index": torch.tensor(rows),
        }

    def _collate_fixed_resident(self, rows: np.ndarray, visible: np.ndarray, hidden: np.ndarray) -> dict[str, Tensor]:
        device = self._resident["values"].device
        row_index = torch.as_tensor(rows, device=device)
        seen = torch.as_tensor(visible, device=device)
        held = torch.as_tensor(hidden, device=device)
        source = self._resident["values"].index_select(0, row_index)
        values = source.masked_fill(~seen, 0)
        concept = self._resident["concept"].expand_as(values).clone().masked_fill(~seen, 0)
        unit = self._resident["unit"].expand_as(concept).clone().masked_fill(~seen, 0)
        provenance = self._resident["provenance"].expand_as(concept).clone().masked_fill(~seen, 0)
        status = torch.zeros(values.shape, dtype=torch.long, device=device)
        status = status.masked_fill(seen, self.status)
        width = max(1, int(held.sum(dim=1).max()))
        scores = torch.where(held, torch.arange(held.shape[1], device=device), torch.full_like(held, -1, dtype=torch.long))
        order = torch.argsort(-scores, dim=1)[:, :width]
        query_mask = torch.gather(held, 1, order)
        query_concept = torch.where(query_mask, order, torch.zeros_like(order))
        gathered = torch.gather(source, 1, order)
        query_target = torch.where(query_mask, gathered, torch.zeros_like(gathered))
        raw = torch.gather(self._resident["raw"].index_select(0, row_index), 1, order)
        continuous = self._resident["continuous"][order]
        query_raw = torch.where(query_mask & continuous, raw, torch.full_like(raw, float("nan")))
        return {
            "token_concept": concept,
            "token_value": values,
            "token_unit": unit,
            "token_time": torch.zeros(values.shape, device=device),
            "token_status": status,
            "token_provenance": provenance,
            "token_defined": seen.to(dtype=torch.float32),
            "token_mask": seen,
            "patient_visible": seen.clone(),
            "query_concept": query_concept,
            "query_target": query_target,
            "query_raw": query_raw,
            "query_time": torch.zeros(query_target.shape, device=device),
            "query_mask": query_mask,
            "row_index": row_index,
        }

    def _query_columns(
        self, rows: np.ndarray, hidden: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        width = max(1, int(hidden.sum(axis=1).max()))
        scores = np.where(hidden, np.arange(hidden.shape[1]), -1)
        order = np.argsort(-scores, axis=1)[:, :width]
        query_mask = np.take_along_axis(hidden, order, axis=1)
        query_concept = np.where(query_mask, order, 0)
        query_target = np.where(query_mask, np.take_along_axis(self.model_values[rows], order, axis=1), 0.0)
        raw = np.take_along_axis(self.store.values[rows], order, axis=1)
        continuous = self.continuous[order]
        query_raw = np.where(query_mask & continuous, raw, np.nan).astype(np.float32)
        return query_concept.astype(np.int64), query_target.astype(np.float32), query_raw, query_mask

    def _collate_compact(self, rows: np.ndarray, visible: np.ndarray, hidden: np.ndarray) -> dict[str, Tensor]:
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


MODEL_FIELDS = (
    "token_concept",
    "token_value",
    "token_unit",
    "token_time",
    "token_status",
    "token_provenance",
    "token_defined",
    "token_mask",
    "patient_visible",
    "query_concept",
    "query_target",
    "query_time",
    "query_mask",
)


def move_batch(
    batch: dict[str, Tensor],
    device: torch.device,
    *,
    metadata: bool = False,
) -> dict[str, Tensor]:
    chosen = batch if metadata else {key: batch[key] for key in MODEL_FIELDS if key in batch}
    non_blocking = device.type == "cuda"
    return {key: value.to(device, non_blocking=non_blocking) for key, value in chosen.items()}
