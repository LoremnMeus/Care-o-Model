from __future__ import annotations

from pathlib import Path

import numpy as np
from torch import nn
from torch.optim import Optimizer

from careo.data.hualiao_store import concept_definitions
from careo.training.checkpoint import load_checkpoint, peek_checkpoint


def build_manifest(prepared: dict, model: nn.Module, model_cfg: dict) -> dict:
    return {
        "concept_ids": list(prepared["contract"].input_index),
        "normalizer": prepared["normalizer"].to_dict(),
        "posterior_draw": str(getattr(model, "posterior_draw", "sample")),
        "concept_definitions": concept_definitions(prepared["registry"]),
        "model_config": model_cfg,
        "data_fingerprint": prepared["fingerprint"],
    }


def assert_resume_contract(payload: dict, manifest: dict) -> None:
    extra = payload.get("extra") or {}
    if extra.get("concept_ids") != manifest["concept_ids"]:
        raise RuntimeError("概念索引与 checkpoint 不一致")
    if extra.get("normalizer") != manifest["normalizer"]:
        raise RuntimeError("归一化参数与 checkpoint 不一致")
    checks = (
        ("posterior_draw", "后验采样模式与 checkpoint 不一致"),
        ("concept_definitions", "概念定义与 checkpoint 不一致"),
        ("model_config", "模型配置与 checkpoint 不一致"),
        ("data_fingerprint", "数据版本与 checkpoint 不一致"),
    )
    for key, message in checks:
        if key in extra and extra[key] != manifest[key]:
            raise RuntimeError(message)


def restore_progress(payload: dict) -> tuple[list[float], list[float], list[float], float, int, int]:
    config = payload.get("config") or {}
    if "best_calib" not in config or "epoch_losses" not in config:
        raise RuntimeError("checkpoint 没有 best_calib 和 epoch_losses，不能安全续训")
    start_epoch = int(payload.get("step", 0)) + 1
    return (
        list(config["epoch_losses"]),
        list(config.get("calib_losses") or []),
        list(config.get("epoch_seconds") or []),
        float(config["best_calib"]),
        start_epoch,
        int(config.get("stall", 0)),
    )


def prepare_resume(
    path: str | Path,
    model: nn.Module,
    optimizer: Optimizer | None,
    manifest: dict,
    clinic_rng: np.random.Generator | None = None,
) -> dict:
    payload = peek_checkpoint(path)
    assert_resume_contract(payload, manifest)
    return load_checkpoint(path, model, optimizer, clinic_rng=clinic_rng, restore_rng=True, strict=True)


def load_initialized_weights(path: str | Path, model: nn.Module, manifest: dict) -> None:
    """只继承模型权重。采样模式、优化器和随机数按本次纵向训练重新开始。"""
    payload = peek_checkpoint(path)
    extra = payload.get("extra") or {}
    if "concept_ids" in extra and extra["concept_ids"] != manifest["concept_ids"]:
        raise RuntimeError("概念索引与初始化权重不一致")
    if "normalizer" in extra and extra["normalizer"] != manifest["normalizer"]:
        raise RuntimeError("归一化参数与初始化权重不一致")
    model.load_state_dict(payload["model"])
