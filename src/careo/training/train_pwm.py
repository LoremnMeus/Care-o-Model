from __future__ import annotations

from typing import Any

import torch
from torch.optim import AdamW

from careo.data.synthetic import SyntheticClinic
from careo.models.dual_world import DualWorldModel


def _set_trainable(module: torch.nn.Module, enabled: bool) -> None:
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(enabled and ".backbone." not in name)


def train_patient(
    model: DualWorldModel,
    clinic: SyntheticClinic,
    training: dict[str, Any],
) -> list[dict[str, float]]:
    _set_trainable(model.patient_world, True)
    _set_trainable(model.clinical_world, False)
    model.patient_world.train()
    parameters = [parameter for parameter in model.patient_world.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=training["lr"], weight_decay=training["weight_decay"])
    history = []
    steps = int(training["patient_steps"])
    for step in range(steps):
        batch = clinic.sample_batch(
            int(training["batch_size"]),
            int(training["prefix_len"]),
            int(training["heldout_queries"]),
            training["device"],
        )
        optimizer.zero_grad(set_to_none=True)
        bundle = model.compute_patient_loss(batch)
        bundle.loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, training["grad_clip"])
        optimizer.step()
        history.append(bundle.as_floats())
        if step % int(training["log_every"]) == 0 or step + 1 == steps:
            print(f"patient step {step:04d} {history[-1]}")
    _set_trainable(model.patient_world, True)
    _set_trainable(model.clinical_world, True)
    training["_patient_optimizer"] = optimizer
    return history
