from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from careo.data.masked_batch import constrain_visibility_batch, limit_hidden
from careo.data.real_batch import VisitBatcher, move_batch
from careo.data.visit_sequences import SequenceIndex


class ForecastBatcher:
    """把患者访视窗整理成当前证据和未来查询。未来查询不会从输入里删掉，吸收发生在预测之后。"""

    def __init__(self, batcher: VisitBatcher, index: SequenceIndex) -> None:
        self.batcher = batcher
        self.index = index
        self.layout = batcher.layout

    def sample_windows(
        self,
        sequence_ids: np.ndarray,
        rng: np.random.Generator,
        *,
        max_visits: int,
        queries: int,
        future_queries: int,
        task_weights: dict[str, float],
        hide_ratio_min: float,
        hide_ratio_max: float,
        start: str = "random",
        with_mask: bool = True,
    ) -> dict[str, Tensor | list]:
        if start not in {"random", "beginning"}:
            raise ValueError(f"未知窗口起点: {start}")
        sequence_ids = np.asarray(sequence_ids, dtype=np.int64)
        batch = len(sequence_ids)
        steps = max(2, int(max_visits))
        rows = np.zeros((batch, steps), dtype=np.int64)
        active = np.zeros((batch, steps), dtype=bool)
        elapsed = np.zeros((batch, steps), dtype=np.float32)
        for index, sequence_id in enumerate(sequence_ids):
            offset = int(self.index.offsets[sequence_id])
            length = int(self.index.lengths[sequence_id])
            span = min(steps, length)
            origin = 0 if start == "beginning" or length <= steps else int(rng.integers(0, length - span + 1))
            visit_rows = self.index.rows[offset + origin : offset + origin + span]
            visit_days = self.index.days[offset + origin : offset + origin + span]
            rows[index, :span] = visit_rows
            active[index, :span] = True
            elapsed[index, 1:span] = np.diff(visit_days).astype(np.float32)
            if span < steps:
                rows[index, span:] = visit_rows[-1]
        full = []
        masked = []
        for step in range(steps):
            full.append(self._deactivate(self._full_batch(rows[:, step], rng, future_queries), active[:, step]))
            if with_mask:
                masked_batch = self.batcher.sample_batch(
                    rows[:, step],
                    rng,
                    task_weights=task_weights,
                    queries=queries,
                    hide_ratio_min=hide_ratio_min,
                    hide_ratio_max=hide_ratio_max,
                    layout=self.layout,
                )
                masked.append(self._deactivate(masked_batch, active[:, step]))
        return {
            "elapsed_days": torch.tensor(elapsed),
            "step_mask": torch.tensor(active),
            "rows": torch.tensor(rows),
            "full": full,
            "masked": masked,
        }

    def _full_batch(self, rows: np.ndarray, rng: np.random.Generator, future_queries: int) -> dict[str, Tensor]:
        observed = self.batcher.observed[rows]
        visible, _hidden = constrain_visibility_batch(
            observed,
            np.zeros_like(observed),
            pinned=self.batcher.pinned,
            excluded=self.batcher.excluded,
            bmi=self.batcher.bmi,
            height=self.batcher.height,
            weight=self.batcher.weight,
        )
        target = limit_hidden(observed & self.batcher.targets, rng, future_queries)
        return self.batcher._collate(rows, visible, target, self.layout)

    @staticmethod
    def _deactivate(batch: dict[str, Tensor], active: np.ndarray) -> dict[str, Tensor]:
        inactive = torch.tensor(~active)
        if bool(inactive.any()):
            batch["token_mask"][inactive] = False
            batch["patient_visible"][inactive] = False
            batch["token_defined"][inactive] = 0
            batch["token_value"][inactive] = 0
            batch["query_mask"][inactive] = False
        return batch


def move_window(window: dict, device: torch.device) -> dict:
    return {
        "elapsed_days": window["elapsed_days"].to(device),
        "step_mask": window["step_mask"].to(device),
        "full": [move_batch(step, device) for step in window["full"]],
        "masked": [move_batch(step, device) for step in window["masked"]],
    }
