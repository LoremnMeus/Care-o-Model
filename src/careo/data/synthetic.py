from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from careo.data.masking import split_visible
from careo.schemas.observation import STATUSES

UNASKED = STATUSES.index("unasked")
DENIED = STATUSES.index("denied")
OBSERVED = STATUSES.index("observed")
ABNORMAL = STATUSES.index("abnormal")


@dataclass
class PopulationDraw:
    factors: Tensor
    continuous: Tensor
    binary: Tensor
    ordinal: Tensor


class SyntheticClinic:
    """8 个不可见因素生成可观察变量。模型训练时看不到因素本身。"""

    def __init__(
        self,
        n_cont: int = 48,
        n_bin: int = 12,
        n_ord: int = 4,
        n_factors: int = 8,
        ordinal_classes: int = 4,
        seed: int = 0,
        noise: float = 0.25,
    ) -> None:
        self.n_cont = n_cont
        self.n_bin = n_bin
        self.n_ord = n_ord
        self.n_obs = n_cont + n_bin + n_ord
        self.n_factors = n_factors
        self.ordinal_classes = ordinal_classes
        self.noise = noise
        bootstrap = np.random.default_rng(seed)
        self.W = bootstrap.normal(0.0, 0.45, size=(self.n_obs, n_factors))
        self.bias = bootstrap.normal(0.0, 0.05, size=(self.n_obs,))
        if self.n_cont >= 2 and n_factors >= 1:
            self.W[0, :] = 0.0
            self.W[1, :] = 0.0
            self.W[0, 0] = 1.3
            self.W[1, 0] = 1.3
        self.edges = np.linspace(-1.0, 1.0, max(ordinal_classes - 1, 1))
        self.rng = np.random.default_rng(seed + 1)
        self.eval_seed = seed + 10_000

    def fork_eval(self) -> "SyntheticClinic":
        other = SyntheticClinic.__new__(SyntheticClinic)
        other.__dict__.update(self.__dict__)
        other.rng = np.random.default_rng(self.eval_seed)
        return other

    def draw(self, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        factors = self.rng.normal(size=(batch_size, self.n_factors))
        signal = factors @ self.W.T + self.bias
        continuous = signal[:, : self.n_cont] + self.rng.normal(
            0.0, self.noise, size=(batch_size, self.n_cont)
        )
        binary_logits = signal[:, self.n_cont : self.n_cont + self.n_bin]
        binary = (
            self.rng.random((batch_size, self.n_bin)) < 1.0 / (1.0 + np.exp(-binary_logits))
        ).astype(np.float32)
        ordinal_signal = signal[:, self.n_cont + self.n_bin :]
        if self.n_ord:
            ordinal = np.digitize(ordinal_signal, self.edges).astype(np.int64)
        else:
            ordinal = np.zeros((batch_size, 0), dtype=np.int64)
        return factors, continuous.astype(np.float32), binary, ordinal

    def sample_batch(
        self,
        batch_size: int,
        prefix_len: int = 6,
        heldout: int = 12,
        device: str | torch.device = "cpu",
        hide_ratio: float = 0.7,
        include_truth: bool = False,
    ) -> dict[str, Tensor]:
        factors, continuous, binary, ordinal = self.draw(batch_size)
        n_visible = max(1, int(round((1.0 - hide_ratio) * self.n_obs)))
        if self.n_obs >= 16:
            n_visible = max(n_visible, 8)
        remaining = self.n_obs - n_visible
        steps = min(prefix_len, max(1, remaining - 1))
        queries = min(heldout, remaining - steps)
        if queries < 1:
            queries = 1
            steps = min(steps, remaining - queries)
            n_visible = self.n_obs - steps - queries

        token_concept = np.zeros((batch_size, n_visible), dtype=np.int64)
        token_value = np.zeros((batch_size, n_visible), dtype=np.float32)
        token_status = np.full((batch_size, n_visible), OBSERVED, dtype=np.int64)
        token_keep = np.ones((batch_size, n_visible), dtype=np.float32)
        held_keep = np.ones((batch_size, queries), dtype=np.float32)
        seq_target = np.zeros((batch_size, steps), dtype=np.int64)
        held_target = np.zeros((batch_size, queries), dtype=np.int64)
        stage = np.zeros((batch_size, steps), dtype=np.int64)
        reason = np.zeros((batch_size, steps), dtype=np.int64)
        present = np.ones((batch_size, steps), dtype=np.float32)
        ret_value = np.zeros((batch_size, steps), dtype=np.float32)
        ret_status = np.full((batch_size, steps), OBSERVED, dtype=np.int64)
        aux = np.zeros((batch_size, 1), dtype=np.float32)
        resource = self.rng.integers(0, 2, size=(batch_size,), dtype=np.int64)

        cont_seq = np.zeros((batch_size, steps, self.n_cont), dtype=np.float32)
        cont_mask = np.zeros_like(cont_seq)
        bin_seq = np.zeros((batch_size, steps, self.n_bin), dtype=np.float32)
        bin_mask = np.zeros_like(bin_seq)
        ord_seq = np.zeros((batch_size, steps, self.n_ord), dtype=np.int64)
        ord_mask = np.zeros((batch_size, steps, self.n_ord), dtype=np.float32)
        held_cont = np.zeros((batch_size, queries, self.n_cont), dtype=np.float32)
        held_cont_mask = np.zeros_like(held_cont)
        held_bin = np.zeros((batch_size, queries, self.n_bin), dtype=np.float32)
        held_bin_mask = np.zeros_like(held_bin)
        held_ord = np.zeros((batch_size, queries, self.n_ord), dtype=np.int64)
        held_ord_mask = np.zeros((batch_size, queries, self.n_ord), dtype=np.float32)

        for index in range(batch_size):
            forced_ids = np.arange(2, min(10, self.n_obs)) if self.n_obs >= 16 else None
            visible_ids, hidden_ids = split_visible(
                self.n_obs, 1.0 - (n_visible / self.n_obs), self.rng, forced_ids
            )
            if len(visible_ids) > n_visible:
                extra = visible_ids[n_visible:]
                visible_ids = visible_ids[:n_visible]
                hidden_ids = np.concatenate([hidden_ids, extra])
            if len(visible_ids) < n_visible:
                need = n_visible - len(visible_ids)
                visible_ids = np.concatenate([visible_ids, hidden_ids[:need]])
                hidden_ids = hidden_ids[need:]
            self.rng.shuffle(hidden_ids)
            if len(hidden_ids) < steps + queries:
                raise RuntimeError("合成轨迹的隐藏变量不足以同时提供序列目标和平行查询。")
            sequence = hidden_ids[:steps]
            queries_ids = hidden_ids[steps : steps + queries]
            sparse_sibling = False
            if self.n_cont >= 2 and len(sequence) >= 2 and len(queries_ids) >= 1:
                if index % 2 == 0:
                    visible_ids, sequence, queries_ids = self._plant_visible_sibling(
                        visible_ids, sequence, queries_ids
                    )
                    sparse_sibling = True
                else:
                    visible_ids, sequence, queries_ids = self._plant_sequence_sibling(
                        visible_ids, sequence, queries_ids
                    )
            if sparse_sibling:
                token_keep[index, 1:] = 0.0
                held_keep[index, 1:] = 0.0
            token_concept[index] = visible_ids
            for slot, concept in enumerate(visible_ids):
                if token_keep[index, slot] == 0.0:
                    token_status[index, slot] = UNASKED
                    continue
                value, status = self._concept_observation(
                    concept, continuous[index], binary[index], ordinal[index]
                )
                token_value[index, slot] = value
                token_status[index, slot] = status
            visible_cont = [
                continuous[index, concept]
                for slot, concept in enumerate(visible_ids)
                if token_keep[index, slot] > 0.0 and concept < self.n_cont
            ]
            aux[index, 0] = float(np.mean(visible_cont) > 0.0) if visible_cont else 0.0
            seq_target[index] = sequence
            held_target[index] = queries_ids
            for step, concept in enumerate(sequence):
                value, status = self._concept_observation(
                    concept, continuous[index], binary[index], ordinal[index]
                )
                ret_value[index, step] = value
                ret_status[index, step] = status
                self._write_target(
                    concept,
                    continuous[index],
                    binary[index],
                    ordinal[index],
                    cont_seq[index, step],
                    cont_mask[index, step],
                    bin_seq[index, step],
                    bin_mask[index, step],
                    ord_seq[index, step],
                    ord_mask[index, step],
                )
                stage[index, step], reason[index, step] = self._clinical_label(
                    value, int(resource[index])
                )
                if self.rng.random() < 0.2:
                    present[index, step] = 0.0
            for slot, concept in enumerate(queries_ids):
                self._write_target(
                    concept,
                    continuous[index],
                    binary[index],
                    ordinal[index],
                    held_cont[index, slot],
                    held_cont_mask[index, slot],
                    held_bin[index, slot],
                    held_bin_mask[index, slot],
                    held_ord[index, slot],
                    held_ord_mask[index, slot],
                )

        batch = self._tensor_batch(
            device,
            (
            token_concept,
            token_value,
            token_status,
            seq_target,
            held_target,
            ret_value,
            ret_status,
            cont_seq,
            cont_mask,
            bin_seq,
            bin_mask,
            ord_seq,
            ord_mask,
            held_cont,
            held_cont_mask,
            held_bin,
            held_bin_mask,
            held_ord,
            held_ord_mask,
            stage,
            reason,
            present,
            resource,
            aux,
            ),
        )
        keep = torch.tensor(token_keep, device=device)
        batch["token_defined"] = keep
        batch["token_mask"] = keep.bool()
        batch["patient_visible"] = keep.bool()
        batch["held_supervision"] = torch.tensor(held_keep, device=device)
        if include_truth:
            batch["truth_cont"] = torch.tensor(continuous, device=device)
            batch["truth_binary"] = torch.tensor(binary, device=device)
            batch["truth_ordinal"] = torch.tensor(ordinal, device=device)
            batch["truth_factors"] = torch.tensor(factors, dtype=torch.float32, device=device)
        return batch

    def evidence_batch(
        self,
        concept: np.ndarray | None,
        value: np.ndarray | None,
        status: np.ndarray | None,
        device: str | torch.device = "cpu",
    ) -> dict[str, Tensor]:
        """构造只含初始证据的 batch，供事实更新和兄弟变量检验使用。"""
        if concept is None:
            batch_size = 1 if value is None else len(value)
            concept_t = torch.zeros(batch_size, 0, dtype=torch.long, device=device)
            value_t = torch.zeros(batch_size, 0, device=device)
            status_t = torch.zeros(batch_size, 0, dtype=torch.long, device=device)
        else:
            concept_t = torch.tensor(concept, dtype=torch.long, device=device)
            value_t = torch.tensor(value, dtype=torch.float32, device=device)
            status_t = torch.tensor(status, dtype=torch.long, device=device)
            if concept_t.ndim == 1:
                concept_t = concept_t.unsqueeze(0)
                value_t = value_t.unsqueeze(0)
                status_t = status_t.unsqueeze(0)
        batch_size, count = concept_t.shape
        return {
            "token_concept": concept_t,
            "token_value": value_t,
            "token_unit": torch.zeros_like(concept_t),
            "token_time": torch.zeros(batch_size, count, device=device),
            "token_status": status_t,
            "token_provenance": torch.zeros_like(concept_t),
            "token_defined": (status_t != UNASKED).to(dtype=torch.float32),
            "token_mask": torch.ones(batch_size, count, dtype=torch.bool, device=device),
            "patient_visible": torch.ones(batch_size, count, dtype=torch.bool, device=device),
        }

    def _plant_visible_sibling(
        self,
        visible: np.ndarray,
        sequence: np.ndarray,
        queries: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """初始证据包含变量 0，平行查询要求预测共享隐藏因素的变量 1。"""
        visible = visible.copy()
        sequence = sequence.copy()
        queries = queries.copy()
        visible[0] = 0
        queries[0] = 1
        return self._replace_reserved(visible, sequence, queries, {id(visible): {0}, id(queries): {0}})

    def _plant_sequence_sibling(
        self,
        visible: np.ndarray,
        sequence: np.ndarray,
        queries: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """先返回变量 0，再让下一步预测共享隐藏因素的变量 1。"""
        visible = visible.copy()
        sequence = sequence.copy()
        queries = queries.copy()
        sequence[0] = 0
        sequence[1] = 1
        return self._replace_reserved(visible, sequence, queries, {id(sequence): {0, 1}})

    def _replace_reserved(
        self,
        visible: np.ndarray,
        sequence: np.ndarray,
        queries: np.ndarray,
        protected: dict[int, set[int]],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        used = {0, 1}
        fillers = [item for item in range(self.n_obs) if item not in used]
        cursor = 0
        for array in (visible, sequence, queries):
            keep = protected.get(id(array), set())
            for slot in range(len(array)):
                if slot in keep:
                    continue
                if int(array[slot]) in used:
                    array[slot] = fillers[cursor]
                    cursor += 1
                used.add(int(array[slot]))
        return visible, sequence, queries

    def _concept_observation(
        self,
        concept: int,
        continuous: np.ndarray,
        binary: np.ndarray,
        ordinal: np.ndarray,
    ) -> tuple[float, int]:
        if concept < self.n_cont:
            value = float(continuous[concept])
            return value, ABNORMAL if abs(value) > 2.0 else OBSERVED
        if concept < self.n_cont + self.n_bin:
            value = float(binary[concept - self.n_cont])
            return value, OBSERVED if value >= 0.5 else DENIED
        grade = int(ordinal[concept - self.n_cont - self.n_bin])
        return grade / max(self.ordinal_classes - 1, 1), OBSERVED

    def _write_target(
        self,
        concept: int,
        continuous: np.ndarray,
        binary: np.ndarray,
        ordinal: np.ndarray,
        cont: np.ndarray,
        cont_mask: np.ndarray,
        binary_row: np.ndarray,
        binary_mask: np.ndarray,
        ordinal_row: np.ndarray,
        ordinal_mask: np.ndarray,
    ) -> None:
        if concept < self.n_cont:
            cont[concept] = continuous[concept]
            cont_mask[concept] = 1.0
            return
        if concept < self.n_cont + self.n_bin:
            index = concept - self.n_cont
            binary_row[index] = binary[index]
            binary_mask[index] = 1.0
            return
        index = concept - self.n_cont - self.n_bin
        ordinal_row[index] = ordinal[index]
        ordinal_mask[index] = 1.0

    @staticmethod
    def _clinical_label(value: float, resource: int) -> tuple[int, int]:
        if value > 0.5 and resource == 0:
            return 2, 1
        if value > 0.5 and resource == 1:
            return 1, 2
        if value < -0.25:
            return 3, 3
        return 0, 0

    def _tensor_batch(self, device, arrays: tuple) -> dict[str, Tensor]:
        (
            token_concept,
            token_value,
            token_status,
            seq_target,
            held_target,
            ret_value,
            ret_status,
            cont_seq,
            cont_mask,
            bin_seq,
            bin_mask,
            ord_seq,
            ord_mask,
            held_cont,
            held_cont_mask,
            held_bin,
            held_bin_mask,
            held_ord,
            held_ord_mask,
            stage,
            reason,
            present,
            resource,
            aux,
        ) = arrays
        batch_size, steps = seq_target.shape
        queries = held_target.shape[1]
        concept = torch.tensor(token_concept, device=device)
        action_type = self._action_type(torch.tensor(seq_target, device=device))
        held_type = self._action_type(torch.tensor(held_target, device=device))
        time = torch.arange(1, steps + 1, device=device, dtype=torch.float32) / 365.0
        time = time.view(1, steps).expand(batch_size, steps)
        held_time = torch.full((batch_size, queries), 1.0 / 365.0, device=device)
        stage_t = torch.tensor(stage, device=device)
        reason_t = torch.tensor(reason, device=device)
        present_t = torch.tensor(present, device=device)
        resource_t = torch.tensor(resource, device=device)
        return {
            "token_concept": concept,
            "token_value": torch.tensor(token_value, device=device),
            "token_unit": torch.zeros_like(concept),
            "token_time": torch.zeros(batch_size, concept.shape[1], device=device),
            "token_status": torch.tensor(token_status, device=device),
            "token_provenance": torch.zeros_like(concept),
            "token_defined": torch.ones(batch_size, concept.shape[1], device=device),
            "token_mask": torch.ones(batch_size, concept.shape[1], dtype=torch.bool, device=device),
            "patient_visible": torch.ones(
                batch_size, concept.shape[1], dtype=torch.bool, device=device
            ),
            "action_type": action_type,
            "action_target": torch.tensor(seq_target, device=device),
            "action_time": time,
            "cont": torch.tensor(cont_seq, device=device),
            "cont_mask": torch.tensor(cont_mask, device=device),
            "binary": torch.tensor(bin_seq, device=device),
            "binary_mask": torch.tensor(bin_mask, device=device),
            "ordinal": torch.tensor(ord_seq, device=device),
            "ordinal_mask": torch.tensor(ord_mask, device=device),
            "obs_supervision": torch.ones(batch_size, steps, device=device),
            "ret_concept": torch.tensor(seq_target, device=device),
            "ret_value": torch.tensor(ret_value, device=device),
            "ret_unit": torch.zeros(batch_size, steps, dtype=torch.long, device=device),
            "ret_time": time,
            "ret_status": torch.tensor(ret_status, device=device),
            "ret_provenance": torch.zeros(batch_size, steps, dtype=torch.long, device=device),
            "ret_defined": torch.ones(batch_size, steps, device=device),
            "held_action_type": held_type,
            "held_action_target": torch.tensor(held_target, device=device),
            "held_action_time": held_time,
            "held_cont": torch.tensor(held_cont, device=device),
            "held_cont_mask": torch.tensor(held_cont_mask, device=device),
            "held_binary": torch.tensor(held_bin, device=device),
            "held_binary_mask": torch.tensor(held_bin_mask, device=device),
            "held_ordinal": torch.tensor(held_ord, device=device),
            "held_ordinal_mask": torch.tensor(held_ord_mask, device=device),
            "held_supervision": torch.ones(batch_size, queries, device=device),
            "stage": stage_t,
            "transition": stage_t.clone(),
            "disposition": stage_t.clone(),
            "reason": reason_t,
            "stage_mask": present_t.clone(),
            "transition_mask": present_t.clone(),
            "disposition_mask": present_t.clone(),
            "reason_mask": present_t.clone(),
            "event_present": present_t,
            "resource": resource_t.view(batch_size, 1).expand(batch_size, steps).contiguous(),
            "aux_target": torch.tensor(aux, device=device),
            "aux_mask": torch.ones(batch_size, device=device),
        }

    def _action_type(self, target: Tensor) -> Tensor:
        action = torch.zeros_like(target)
        action = torch.where(target < self.n_cont, torch.ones_like(target), action)
        action = torch.where(
            target >= self.n_cont + self.n_bin, torch.full_like(target, 2), action
        )
        return action
