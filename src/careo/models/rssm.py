from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.distributions import Normal

from careo.models.latent_state import LatentState


def diagonal_gaussian(params: Tensor) -> Normal:
    mean, raw_log_std = params.chunk(2, dim=-1)
    log_std = raw_log_std.clamp(-5.0, 2.0)
    return Normal(mean, log_std.exp())


class RSSM(nn.Module):
    """连续高斯循环状态空间模型。P-WM 与 C-WM 各实例化一次，参数不共享。"""

    def __init__(
        self,
        hidden_dim: int = 512,
        latent_dim: int = 128,
        context_dim: int = 128,
        evidence_dim: int = 512,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.context_dim = context_dim
        self.evidence_dim = evidence_dim
        self.recurrent = nn.GRUCell(latent_dim + context_dim, hidden_dim)
        self.prior_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self.action_to_evidence = nn.Linear(context_dim, evidence_dim)
        self.posterior_net = nn.Sequential(
            nn.Linear(hidden_dim + evidence_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim * 2),
        )
        self._zero_output(self.prior_net[-1])
        self._zero_output(self.posterior_net[-1])

    @staticmethod
    def _zero_output(layer: nn.Linear) -> None:
        nn.init.zeros_(layer.weight)
        nn.init.zeros_(layer.bias)

    def initial_stochastic(self, batch: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.zeros(batch, self.latent_dim, device=device, dtype=dtype)

    def transition_hidden(self, state: LatentState, context: Tensor) -> Tensor:
        with torch.autocast(device_type=state.deterministic.device.type, enabled=False):
            recurrent_input = torch.cat([state.stochastic.float(), context.float()], dim=-1)
            return self.recurrent(recurrent_input, state.deterministic.float())

    def prior(self, state: LatentState, context: Tensor) -> tuple[Tensor, Normal]:
        deterministic = self.transition_hidden(state, context)
        with torch.autocast(device_type=deterministic.device.type, enabled=False):
            return deterministic, diagonal_gaussian(self.prior_net(deterministic.float()))

    def posterior(self, deterministic: Tensor, evidence: Tensor, context: Tensor) -> Normal:
        with torch.autocast(device_type=deterministic.device.type, enabled=False):
            mixed = evidence.float() + self.action_to_evidence(context.float())
            params = self.posterior_net(torch.cat([deterministic.float(), mixed], dim=-1))
        return diagonal_gaussian(params)
