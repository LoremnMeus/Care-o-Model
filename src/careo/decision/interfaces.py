from __future__ import annotations

from torch import nn


class DispositionEvaluator(nn.Module):
    def evaluate(self, clinical_state, patient_state, action) -> None:
        raise NotImplementedError("处置适宜性属于独立的临床评价，不在 V1 世界模型中训练。")


class FeasibilityResolver(nn.Module):
    def resolve(self, action, resources) -> None:
        raise NotImplementedError("资源可行性解析留到临床决策阶段。")
