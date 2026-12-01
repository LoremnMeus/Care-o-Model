from __future__ import annotations

from typing import Any

import torch
from torch.optim import AdamW

from careo.data.synthetic import SyntheticClinic
from careo.models.dual_world import DualWorldModel
from careo.training.train_pwm import _set_trainable


def train_joint(
    model: DualWorldModel,
    clinic: SyntheticClinic,
    training: dict[str, Any],
    steps: int,
) -> list[dict[str, float]]:
    """联合优化时仍默认切断患者状态梯度。只有配置关闭 detach 才允许临床损失改写 P-WM。"""
    _set_trainable(model.patient_world, True)
    _set_trainable(model.clinical_world, True)
    model.train()
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(parameters, lr=training["lr"], weight_decay=training["weight_decay"])
    history = []
    for step in range(steps):
        batch = clinic.sample_batch(
            int(training["batch_size"]),
            int(training["prefix_len"]),
            int(training["heldout_queries"]),
            training["device"],
        )
        optimizer.zero_grad(set_to_none=True)
        bundle = model.compute_loss(batch)
        bundle.loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, training["grad_clip"])
        optimizer.step()
        history.append(bundle.as_floats())
    return history
