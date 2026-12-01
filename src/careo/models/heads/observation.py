from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from careo.training.losses import bernoulli_nll, gaussian_nll, ordinal_nll


@dataclass
class ObservationDistribution:
    cont_mean: Tensor
    cont_logstd: Tensor
    bin_logits: Tensor | None
    ord_logits: Tensor | None
    n_cont: int
    n_bin: int
    n_ord: int
    n_ord_classes: int

    def nll(
        self,
        cont: Tensor,
        cont_mask: Tensor,
        binary: Tensor,
        binary_mask: Tensor,
        ordinal: Tensor,
        ordinal_mask: Tensor,
    ) -> Tensor:
        total = gaussian_nll(self.cont_mean, self.cont_logstd, cont, cont_mask)
        if self.n_bin and self.bin_logits is not None:
            total = total + bernoulli_nll(self.bin_logits, binary, binary_mask)
        if self.n_ord and self.ord_logits is not None:
            total = total + ordinal_nll(
                self.ord_logits, ordinal, ordinal_mask, self.n_ord_classes
            )
        return total

    def sample_target_values(self, target: Tensor, num_samples: int) -> Tensor:
        """按动作目标抽取该观察的数值。布局是连续、二分类、有序变量依次排列。"""
        batch = target.shape[0]
        device = target.device
        values = torch.zeros(num_samples, batch, device=device)
        if self.n_cont:
            std = self.cont_logstd.clamp(-5.0, 2.0).exp()
            sampled = torch.normal(
                self.cont_mean.unsqueeze(0).expand(num_samples, -1, -1),
                std.unsqueeze(0).expand(num_samples, -1, -1),
            )
            index = target.clamp(0, self.n_cont - 1)
            gathered = sampled.gather(
                2, index.view(1, batch, 1).expand(num_samples, batch, 1)
            ).squeeze(-1)
            values = torch.where((target < self.n_cont).view(1, batch), gathered, values)
        if self.n_bin and self.bin_logits is not None:
            probabilities = torch.sigmoid(self.bin_logits)
            sampled = torch.bernoulli(
                probabilities.unsqueeze(0).expand(num_samples, -1, -1)
            )
            index = (target - self.n_cont).clamp(0, self.n_bin - 1)
            gathered = sampled.gather(
                2, index.view(1, batch, 1).expand(num_samples, batch, 1)
            ).squeeze(-1)
            selected = (target >= self.n_cont) & (target < self.n_cont + self.n_bin)
            values = torch.where(selected.view(1, batch), gathered, values)
        if self.n_ord and self.ord_logits is not None:
            classes = _sample_ordinal(self.ord_logits, num_samples)
            index = (target - self.n_cont - self.n_bin).clamp(0, self.n_ord - 1)
            gathered = classes.gather(
                2, index.view(1, batch, 1).expand(num_samples, batch, 1)
            ).squeeze(-1)
            selected = target >= self.n_cont + self.n_bin
            values = torch.where(selected.view(1, batch), gathered, values)
        return values


class ObservationHead(nn.Module):
    def __init__(
        self,
        in_dim: int,
        n_cont: int,
        n_bin: int,
        n_ord: int,
        n_ord_classes: int = 4,
    ) -> None:
        super().__init__()
        self.n_cont = n_cont
        self.n_bin = n_bin
        self.n_ord = n_ord
        self.n_ord_classes = n_ord_classes
        self.cont_mean = nn.Linear(in_dim, n_cont) if n_cont else None
        self.cont_logstd = nn.Linear(in_dim, n_cont) if n_cont else None
        self.bin_logits = nn.Linear(in_dim, n_bin) if n_bin else None
        self.ord_logits = (
            nn.Linear(in_dim, n_ord * (n_ord_classes - 1)) if n_ord else None
        )
        if self.cont_mean is not None and self.cont_logstd is not None:
            nn.init.xavier_uniform_(self.cont_mean.weight, gain=0.1)
            nn.init.zeros_(self.cont_mean.bias)
            nn.init.zeros_(self.cont_logstd.weight)
            nn.init.zeros_(self.cont_logstd.bias)

    def forward(self, features: Tensor) -> ObservationDistribution:
        batch = features.shape[0]
        if self.cont_mean is None or self.cont_logstd is None:
            cont_mean = features.new_zeros(batch, 0)
            cont_logstd = features.new_zeros(batch, 0)
        else:
            cont_mean = self.cont_mean(features)
            cont_logstd = self.cont_logstd(features)
        binary = None if self.bin_logits is None else self.bin_logits(features)
        ordinal = None
        if self.ord_logits is not None:
            ordinal = self.ord_logits(features).view(
                batch, self.n_ord, self.n_ord_classes - 1
            )
        return ObservationDistribution(
            cont_mean=cont_mean,
            cont_logstd=cont_logstd,
            bin_logits=binary,
            ord_logits=ordinal,
            n_cont=self.n_cont,
            n_bin=self.n_bin,
            n_ord=self.n_ord,
            n_ord_classes=self.n_ord_classes,
        )


def _sample_ordinal(logits: Tensor, num_samples: int) -> Tensor:
    greater = torch.cummin(torch.sigmoid(logits), dim=-1).values
    parts = [1.0 - greater[..., :1], greater[..., :-1] - greater[..., 1:], greater[..., -1:]]
    probabilities = torch.cat(parts, dim=-1).clamp(min=1e-6)
    probabilities = probabilities / probabilities.sum(dim=-1, keepdim=True)
    batch, variables, classes = probabilities.shape
    flat = probabilities.reshape(batch * variables, classes)
    cumulative = flat.cumsum(-1).unsqueeze(0).expand(num_samples, -1, -1)
    uniform = torch.rand(num_samples, batch * variables, 1, device=logits.device)
    sampled = (uniform > cumulative).sum(dim=-1).clamp(max=classes - 1)
    return sampled.reshape(num_samples, batch, variables).float()
