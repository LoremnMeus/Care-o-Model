from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    type: str
    target: str
    time_horizon: float = 0.0
