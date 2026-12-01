from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    """缺失监督的位置乘零。mask 全为 0 时损失为 0，对参数的梯度也为 0。"""
    weight = mask.to(dtype=values.dtype)
    while weight.ndim < values.ndim:
        weight = weight.unsqueeze(-1)
    return (values * weight).sum() / weight.sum().clamp(min=1.0)


def gaussian_nll(mean: Tensor, log_std: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if mean.numel() == 0:
        return mean.sum()
    log_std = log_std.clamp(-5.0, 2.0)
    inv_var = torch.exp(-2.0 * log_std)
    nll = 0.5 * (
        math.log(2.0 * math.pi) + 2.0 * log_std + (target - mean).square() * inv_var
    )
    return masked_mean(nll, mask)


def bernoulli_nll(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if logits.numel() == 0:
        return logits.sum()
    nll = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    return masked_mean(nll, mask)


def ordinal_nll(logits: Tensor, target: Tensor, mask: Tensor, n_classes: int) -> Tensor:
    """累积 link：第 k 个 logit 表示 P(y > k)。"""
    if logits.numel() == 0:
        return logits.sum()
    levels = torch.arange(n_classes - 1, device=logits.device)
    binary_target = (target.unsqueeze(-1) > levels).to(dtype=logits.dtype)
    nll = F.binary_cross_entropy_with_logits(logits, binary_target, reduction="none").sum(-1)
    return masked_mean(nll, mask)


def categorical_nll(logits: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    if logits.numel() == 0:
        return logits.sum()
    nll = F.cross_entropy(logits, target.long(), reduction="none")
    return masked_mean(nll, mask)


def kl_normal(posterior: torch.distributions.Distribution, prior: torch.distributions.Distribution) -> Tensor:
    return torch.distributions.kl_divergence(posterior, prior).sum(-1)


class LossBundle:
    def __init__(self, loss: Tensor, parts: dict[str, Tensor | float]) -> None:
        self.loss = loss
        self.parts = parts

    def as_floats(self) -> dict[str, float]:
        output: dict[str, float] = {"loss": float(self.loss.detach())}
        for key, value in self.parts.items():
            if torch.is_tensor(value):
                if value.numel() == 1:
                    output[key] = float(value.detach())
            else:
                output[key] = float(value)
        return output
