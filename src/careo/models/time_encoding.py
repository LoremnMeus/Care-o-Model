from __future__ import annotations

import math

import torch
from torch import Tensor

YEAR_DAYS = math.log1p(365.0)


def elapsed_units(days: Tensor) -> Tensor:
    """把相邻访视的真实间隔写成以一年为 1 的尺度。同一访视是 0。"""
    values = days.to(dtype=torch.float32)
    return torch.log1p(values.clamp(min=0)) / YEAR_DAYS
