from __future__ import annotations

from torch import Tensor

from careo.inference.state_manager import StateManager
from careo.models.dual_world import RolloutResult


def rollout_from_state(
    manager: StateManager,
    action: dict[str, Tensor],
    resources: Tensor,
    horizon: Tensor | float | None = None,
    num_samples: int | None = None,
) -> RolloutResult:
    return manager.simulate(action, resources, horizon, num_samples)
