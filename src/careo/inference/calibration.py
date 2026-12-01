from __future__ import annotations

import torch
from torch import Tensor

from careo.training.losses import gaussian_nll


def gaussian_calibration(mean: Tensor, log_std: Tensor, target: Tensor, mask: Tensor) -> dict[str, float]:
    nll = gaussian_nll(mean, log_std, target, mask)
    std = log_std.clamp(-5.0, 2.0).exp()
    z = (target - mean) / std
    weight = mask.to(dtype=z.dtype)
    while weight.ndim < z.ndim:
        weight = weight.unsqueeze(-1)
    z_square = (z.square() * weight).sum() / weight.sum().clamp(min=1.0)
    return {"nll": float(nll.detach()), "z_square": float(z_square.detach())}
