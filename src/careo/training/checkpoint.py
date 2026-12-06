from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer

from careo.models.build import backbone_state_dict


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    step: int,
    config: dict[str, Any],
    patient_optimizer: Optimizer | None = None,
    clinical_optimizer: Optimizer | None = None,
    clinic_rng: np.random.Generator | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": backbone_state_dict(model),
        "step": step,
        "config": config,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
    }
    if patient_optimizer is not None:
        payload["patient_optimizer"] = patient_optimizer.state_dict()
    if clinical_optimizer is not None:
        payload["clinical_optimizer"] = clinical_optimizer.state_dict()
    if clinic_rng is not None:
        payload["clinic_rng"] = clinic_rng.bit_generator.state
    if extra:
        payload["extra"] = extra
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    torch.save(payload, file_path)


def peek_checkpoint(path: str | Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    patient_optimizer: Optimizer | None = None,
    clinical_optimizer: Optimizer | None = None,
    clinic_rng: np.random.Generator | None = None,
    restore_rng: bool = True,
    strict: bool = False,
) -> dict[str, Any]:
    payload = peek_checkpoint(path)
    if strict:
        model.load_state_dict(payload["model"])
    else:
        current = model.state_dict()
        current.update({key: value for key, value in payload["model"].items() if key in current})
        model.load_state_dict(current)
    if patient_optimizer is not None and "patient_optimizer" in payload:
        patient_optimizer.load_state_dict(payload["patient_optimizer"])
    if clinical_optimizer is not None and "clinical_optimizer" in payload:
        clinical_optimizer.load_state_dict(payload["clinical_optimizer"])
    if restore_rng and "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"])
    if restore_rng and "numpy_rng" in payload:
        np.random.set_state(payload["numpy_rng"])
    if clinic_rng is not None and "clinic_rng" in payload:
        clinic_rng.bit_generator.state = payload["clinic_rng"]
    if restore_rng and payload.get("cuda_rng") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload
