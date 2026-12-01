from __future__ import annotations

from torch import Tensor

from careo.models.dual_world import DualWorldModel, RolloutResult
from careo.models.latent_state import DualWorldState


class StateManager:
    """持久状态只在事实更新后替换。模拟分支返回新张量，不写回 self.state。"""

    def __init__(self, model: DualWorldModel) -> None:
        self.model = model
        self.state: DualWorldState | None = None

    def reset(self, batch: dict[str, Tensor]) -> DualWorldState:
        self.state = self.model.initial_state(batch)
        return self.state

    def simulate(
        self,
        action: dict[str, Tensor],
        resources: Tensor,
        horizon: Tensor | float | None = None,
        num_samples: int | None = None,
    ) -> RolloutResult:
        if self.state is None:
            raise RuntimeError("调用 simulate 前需要 reset。")
        return self.model.rollout(self.state, action, resources, horizon, num_samples)

    def commit(
        self,
        action: dict[str, Tensor],
        observation: dict[str, Tensor],
        clinical_event: dict[str, Tensor],
        resources: Tensor,
        elapsed_time: Tensor,
    ) -> DualWorldState:
        if self.state is None:
            raise RuntimeError("调用 commit 前需要 reset。")
        self.state = self.model.factual_step(
            self.state, action, observation, clinical_event, resources, elapsed_time
        )
        return self.state
