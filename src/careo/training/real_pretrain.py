from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.optim import AdamW

from careo.data.concepts import load_concepts
from careo.data.hualiao_store import assert_splits_disjoint, load_hualiao_store
from careo.data.preparation.normalizer import fit_normalizer
from careo.data.real_batch import VisitBatcher, load_normalization_config, move_batch
from careo.data.targets import TargetContract, build_target_contract
from careo.data.tensorization import TensorSpec
from careo.models.build import build_patient
from careo.models.heads.concept_observation import ConceptObservationHead
from careo.models.patient_world import PatientWorldModel


def prepare_real_data(data_root: str | Path, normalization_path: str | Path | None = None):
    registry = load_concepts()
    policy = load_normalization_config(Path(normalization_path) if normalization_path else None)
    contract = build_target_contract(
        registry,
        pinned=tuple(policy["pinned_visible"]),
        excluded=tuple(policy["excluded_targets"]),
        anthropometry=tuple(policy["anthropometry_group"]),
    )
    store = load_hualiao_store(Path(data_root), registry)
    assert_splits_disjoint(store)
    continuous = tuple(concept.id for concept in registry.concepts if concept.value_type == "continuous")
    normalizer = fit_normalizer(
        store.values,
        store.concept_ids,
        store.rows("train"),
        continuous,
        policy.get("transforms") or {},
        str(policy.get("default", "zscore")),
    )
    spec = TensorSpec.from_registry(registry)
    batcher = VisitBatcher(store, normalizer, contract, registry, spec)
    return {
        "registry": registry,
        "policy": policy,
        "contract": contract,
        "store": store,
        "normalizer": normalizer,
        "spec": spec,
        "batcher": batcher,
    }


def assert_model_capacity(model_cfg: dict[str, Any], spec: TensorSpec, contract: TargetContract) -> None:
    representation = model_cfg["representation"]
    if representation["num_concepts"] <= max(contract.input_index.values()):
        raise ValueError("num_concepts 小于医学概念数量")
    if representation["num_units"] <= max(spec.unit_index.values()):
        raise ValueError("num_units 小于单位数量")
    if representation["num_provenances"] <= max(spec.provenance_index.values()):
        raise ValueError("num_provenances 小于来源数量")
    if representation["num_statuses"] <= max(spec.status_index.values()):
        raise ValueError("num_statuses 小于状态数量")
    if model_cfg["backbone"].get("enabled", False):
        raise ValueError("本轮数值预训练不加载 Qwen")
    if model_cfg["observation"]["num_aux"] != 0 or model_cfg["loss"]["lambda_clinical"] != 0:
        raise ValueError("本轮不训练辅助临床分类")


def build_real_model(model_cfg: dict[str, Any], contract: TargetContract) -> PatientWorldModel:
    model = build_patient(model_cfg)
    attach_concept_head(model, contract, model_cfg)
    return model


def attach_concept_head(model: PatientWorldModel, contract: TargetContract, model_cfg: dict[str, Any]) -> ConceptObservationHead:
    representation = model_cfg["representation"]
    patient = model_cfg["patient_world"]
    ordinal_cuts = [
        contract.classes_of(concept_id) - 1
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "ordinal"
    ]
    categories = [
        contract.classes_of(concept_id)
        for concept_id in contract.target_ids
        if contract.family_of(concept_id) == "categorical"
    ]
    head = ConceptObservationHead(
        hidden_dim=patient["hidden_dim"],
        latent_dim=patient["latent_dim"],
        concept_dim=representation["evidence_dim"],
        num_concepts=representation["num_concepts"],
        max_ordinal_cuts=max(ordinal_cuts, default=1),
        max_categories=max(categories, default=2),
    )
    head.load_contract(contract.family, contract.n_classes, contract.input_index)
    model.concept_head = head
    return head


def concept_nll(model: PatientWorldModel, batch: dict[str, Tensor]) -> Tensor:
    """可见证据进入患者状态后，只对被遮住的医学概念计算分布损失。"""
    state = model.initial_state(batch)
    batch_size, queries = batch["query_concept"].shape
    expanded = state.expand_queries(queries)
    concept = batch["query_concept"].reshape(batch_size * queries)
    embedding = model.representation.numeric.concept(concept)
    return model.concept_head.nll(
        expanded.deterministic,
        expanded.stochastic,
        embedding,
        batch["query_time"].reshape(batch_size * queries),
        concept,
        batch["query_target"].reshape(batch_size * queries),
        batch["query_mask"].reshape(batch_size * queries),
    )


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def run_steps(
    model: PatientWorldModel,
    batches: list[dict[str, Tensor]],
    *,
    steps: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    device: torch.device,
) -> list[float]:
    """在固定批次上更新参数，用来确认真实访视的损失能够下降。"""
    model.train()
    parameters = trainable_parameters(model)
    optimizer = AdamW(parameters, lr=lr, weight_decay=weight_decay)
    history = []
    for step in range(steps):
        batch = move_batch(batches[step % len(batches)], device)
        optimizer.zero_grad(set_to_none=True)
        loss = concept_nll(model, batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, grad_clip)
        optimizer.step()
        history.append(float(loss.detach()))
    return history


def train_epoch(
    model: PatientWorldModel,
    batcher,
    rows: np.ndarray,
    rng: np.random.Generator,
    optimizer: AdamW,
    training: dict[str, Any],
    device: torch.device,
    epoch: int,
) -> float:
    model.train()
    parameters = trainable_parameters(model)
    order = rng.permutation(rows)
    batch_size = int(training["batch_size"])
    total = 0.0
    seen = 0
    for start in range(0, len(order), batch_size):
        chosen = order[start : start + batch_size]
        batch = move_batch(
            batcher.sample_batch(
                chosen,
                rng,
                task_weights=training["tasks"],
                queries=int(training["queries"]),
                hide_ratio_min=float(training["hide_ratio_min"]),
                hide_ratio_max=float(training["hide_ratio_max"]),
            ),
            device,
        )
        optimizer.zero_grad(set_to_none=True)
        loss = concept_nll(model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError("训练损失出现非有限值")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, float(training["grad_clip"]))
        optimizer.step()
        total += float(loss.detach()) * len(chosen)
        seen += len(chosen)
        step = start // batch_size
        if step % int(training["log_every"]) == 0:
            print(f"epoch {epoch} step {step} loss {float(loss.detach()):.4f}", flush=True)
    return total / max(seen, 1)
