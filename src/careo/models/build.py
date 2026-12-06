from __future__ import annotations

from typing import Any

import torch
from torch import nn

from careo.encoders.action import ActionEncoder, ResourceEncoder
from careo.encoders.event import EventEncoder
from careo.encoders.fusion import EvidenceFusion
from careo.encoders.numeric import NumericEncoder
from careo.encoders.qwen import QwenTextEncoder
from careo.models.clinical_world import ClinicalWorldModel
from careo.models.dual_world import DualWorldModel
from careo.models.heads.observation import ObservationHead
from careo.models.heads.transition import TransitionHead
from careo.models.patient_world import PatientWorldModel
from careo.models.representation import Representation
from careo.models.rssm import RSSM
from careo.models.unified_world import UnifiedWorldModel


def parameter_report(model: nn.Module) -> dict[str, int]:
    total = 0
    trainable = 0
    backbone = 0
    for name, parameter in model.named_parameters():
        count = parameter.numel()
        total += count
        if ".backbone." in name or name.endswith("backbone.weight") or ".backbone" in name:
            backbone += count
        elif parameter.requires_grad:
            trainable += count
    return {
        "total": total,
        "trainable": trainable,
        "backbone": backbone,
        "world": total - backbone,
    }


def backbone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        key: value
        for key, value in model.state_dict().items()
        if ".backbone." not in key
    }


def build_representation(model_cfg: dict[str, Any]) -> Representation:
    rep = model_cfg["representation"]
    backbone = model_cfg["backbone"]
    qwen = None
    if backbone.get("enabled", False):
        qwen = QwenTextEncoder(
            model_name=backbone["name"],
            output_dim=backbone.get("output_dim", rep["evidence_dim"]),
            freeze=backbone.get("freeze", True),
            dtype=backbone.get("dtype", "bfloat16"),
            local_dir=backbone.get("local_dir"),
            lora=backbone.get("lora", False),
        )
    numeric = NumericEncoder(
        rep["num_concepts"],
        rep["num_units"],
        rep["num_statuses"],
        rep["num_provenances"],
        rep["evidence_dim"],
    )
    fusion = EvidenceFusion(
        dim=rep["evidence_dim"],
        layers=rep["fusion_layers"],
        heads=rep["attention_heads"],
        ffn_dim=rep["ffn_dim"],
        dropout=rep["dropout"],
    )
    action = ActionEncoder(
        rep["num_action_types"],
        rep["num_concepts"],
        rep["action_dim"],
    )
    return Representation(numeric, fusion, action, qwen)


def build_patient(
    model_cfg: dict[str, Any], representation: Representation | None = None
) -> PatientWorldModel:
    rep = model_cfg["representation"]
    obs = model_cfg["observation"]
    patient = model_cfg["patient_world"]
    loss = model_cfg["loss"]
    if representation is None:
        representation = build_representation(model_cfg)
    rssm = RSSM(
        hidden_dim=patient["hidden_dim"],
        latent_dim=patient["latent_dim"],
        context_dim=patient["context_dim"],
        evidence_dim=rep["evidence_dim"],
    )
    head = ObservationHead(
        patient["hidden_dim"],
        obs["num_continuous"],
        obs["num_binary"],
        obs["num_ordinal"],
        obs["ordinal_classes"],
    )
    model = PatientWorldModel(
        representation,
        rssm,
        head,
        evidence_dim=rep["evidence_dim"],
        action_dim=rep["action_dim"],
        hidden_dim=patient["hidden_dim"],
        context_dim=patient["context_dim"],
        num_aux=obs["num_aux"],
        free_nats=patient["free_nats"],
        lambda_prediction=loss["lambda_prediction"],
        lambda_reconstruction=loss["lambda_reconstruction"],
        lambda_kl=loss["lambda_kl"],
        lambda_clinical=loss["lambda_clinical"],
        lambda_heldout=loss["lambda_heldout"],
    )
    if obs.get("head_type", "fixed") == "concept_conditioned":
        model.concept_head = _concept_head(model_cfg)
    elif obs.get("head_type", "fixed") != "fixed":
        raise ValueError(f"未知预测头: {obs.get('head_type')}")
    return model


def build_clinical(model_cfg: dict[str, Any]) -> ClinicalWorldModel:
    rep = model_cfg["representation"]
    patient = model_cfg["patient_world"]
    clinical = model_cfg["clinical_world"]
    rssm = RSSM(
        hidden_dim=clinical["hidden_dim"],
        latent_dim=clinical["latent_dim"],
        context_dim=clinical["context_dim"],
        evidence_dim=rep["evidence_dim"],
    )
    head = TransitionHead(
        clinical["hidden_dim"],
        rep["num_stages"],
        rep["num_transitions"],
        rep["num_dispositions"],
        rep["num_reasons"],
    )
    event = EventEncoder(
        rep["num_stages"],
        rep["num_transitions"],
        rep["num_dispositions"],
        rep["num_reasons"],
        rep["evidence_dim"],
    )
    resource = ResourceEncoder(rep["num_resources"], rep["resource_dim"])
    return ClinicalWorldModel(
        rssm,
        head,
        event,
        resource,
        evidence_dim=rep["evidence_dim"],
        hidden_dim=clinical["hidden_dim"],
        context_dim=clinical["context_dim"],
        patient_feature_dim=patient["hidden_dim"] + patient["latent_dim"],
        action_dim=rep["action_dim"],
        resource_dim=rep["resource_dim"],
        attention_heads=rep["attention_heads"],
        dropout=rep["dropout"],
        free_nats=clinical["free_nats"],
        detach_patient_state=model_cfg["coupling"]["detach_patient_state"],
    )


def build_dual(model_cfg: dict[str, Any]) -> DualWorldModel:
    _check_latent(model_cfg)
    patient = build_patient(model_cfg)
    clinical = build_clinical(model_cfg)
    return DualWorldModel(
        patient,
        clinical,
        num_samples=model_cfg["rollout"]["num_samples"],
    )


def build_unified(model_cfg: dict[str, Any]) -> UnifiedWorldModel:
    _check_latent(model_cfg)
    rep_cfg = model_cfg["representation"]
    patient = build_patient(model_cfg)
    head = TransitionHead(
        model_cfg["patient_world"]["hidden_dim"],
        rep_cfg["num_stages"],
        rep_cfg["num_transitions"],
        rep_cfg["num_dispositions"],
        rep_cfg["num_reasons"],
    )
    event = EventEncoder(
        rep_cfg["num_stages"],
        rep_cfg["num_transitions"],
        rep_cfg["num_dispositions"],
        rep_cfg["num_reasons"],
        rep_cfg["evidence_dim"],
    )
    return UnifiedWorldModel(patient, head, event, rep_cfg["evidence_dim"])


def _concept_head(model_cfg: dict[str, Any]):
    from careo.data.concepts import load_concepts
    from careo.data.real_batch import load_normalization_config
    from careo.data.targets import build_target_contract
    from careo.models.heads.concept_observation import build_concept_head

    policy = load_normalization_config()
    contract = build_target_contract(
        load_concepts(),
        pinned=tuple(policy["pinned_visible"]),
        excluded=tuple(policy["excluded_targets"]),
        anthropometry=tuple(policy["anthropometry_group"]),
    )
    return build_concept_head(contract, model_cfg)


def _check_latent(model_cfg: dict[str, Any]) -> None:
    for name in ("patient_world", "clinical_world"):
        if model_cfg[name]["latent_type"] != "gaussian":
            raise ValueError("V1 只实现连续高斯潜变量。")
        if model_cfg["patient_world"]["hidden_dim"] != model_cfg["clinical_world"]["hidden_dim"]:
            raise ValueError("V1 要求两个世界模型的确定性状态维度一致。")
        if model_cfg["patient_world"]["latent_dim"] != model_cfg["clinical_world"]["latent_dim"]:
            raise ValueError("V1 要求两个世界模型的随机状态维度一致。")
