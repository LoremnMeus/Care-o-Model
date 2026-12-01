from __future__ import annotations

from typing import Any

import torch
from torch.optim import AdamW

from careo.data.synthetic import SyntheticClinic
from careo.models.dual_world import DualWorldModel
from careo.training.train_pwm import _set_trainable


def train_clinical(
    model: DualWorldModel,
    clinic: SyntheticClinic,
    training: dict[str, Any],
) -> list[dict[str, float]]:
    _set_trainable(model.patient_world, False)
    _set_trainable(model.clinical_world, True)
    model.patient_world.eval()
    model.clinical_world.train()
    parameters = [parameter for parameter in model.clinical_world.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=training["lr"], weight_decay=training["weight_decay"])
    history = []
    steps = int(training["clinical_steps"])
    for step in range(steps):
        batch = clinic.sample_batch(
            int(training["batch_size"]),
            int(training["prefix_len"]),
            int(training["heldout_queries"]),
            training["device"],
        )
        optimizer.zero_grad(set_to_none=True)
        bundle = model.compute_clinical_loss(batch)
        bundle.loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, training["grad_clip"])
        optimizer.step()
        history.append(bundle.as_floats())
        if step % int(training["log_every"]) == 0 or step + 1 == steps:
            print(f"clinical step {step:04d} {history[-1]}")
    _set_trainable(model.patient_world, True)
    _set_trainable(model.clinical_world, True)
    model.patient_world.train()
    training["_clinical_optimizer"] = optimizer
    return history
