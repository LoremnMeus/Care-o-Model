from __future__ import annotations

from torch import Tensor, nn

from careo.encoders.action import ActionEncoder
from careo.encoders.fusion import EvidenceFusion
from careo.encoders.numeric import NumericEncoder
from careo.encoders.qwen import QwenTextEncoder


class Representation(nn.Module):
    """文本、数值和动作的共享表示。临床查询向量不属于这里，避免被 P-WM 冻结带死。"""

    def __init__(
        self,
        numeric: NumericEncoder,
        fusion: EvidenceFusion,
        action: ActionEncoder,
        qwen: QwenTextEncoder | None = None,
    ) -> None:
        super().__init__()
        self.numeric = numeric
        self.fusion = fusion
        self.action = action
        self.qwen = qwen

    def train(self, mode: bool = True) -> "Representation":
        super().train(mode)
        if self.qwen is not None:
            self.qwen.train(mode)
        return self

    def encode_tokens(self, batch: dict[str, Tensor]) -> Tensor:
        return self.numeric(
            batch["token_concept"],
            batch["token_value"],
            batch["token_unit"],
            batch["token_time"],
            batch["token_status"],
            batch["token_provenance"],
            batch["token_defined"],
        )

    def encode_return(self, batch: dict[str, Tensor], step: int) -> Tensor:
        return self._encode_flat(
            batch["ret_concept"][:, step],
            batch["ret_value"][:, step],
            batch["ret_unit"][:, step],
            batch["ret_time"][:, step],
            batch["ret_status"][:, step],
            batch["ret_provenance"][:, step],
            batch["ret_defined"][:, step],
        )

    def encode_flat_observation(
        self,
        concept: Tensor,
        value: Tensor,
        unit: Tensor,
        time_delta: Tensor,
        status: Tensor,
        provenance: Tensor,
        defined: Tensor,
    ) -> Tensor:
        return self._encode_flat(concept, value, unit, time_delta, status, provenance, defined)

    def _encode_flat(
        self,
        concept: Tensor,
        value: Tensor,
        unit: Tensor,
        time_delta: Tensor,
        status: Tensor,
        provenance: Tensor,
        defined: Tensor,
    ) -> Tensor:
        return self.numeric(concept, value, unit, time_delta, status, provenance, defined)

    def encode_text(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if self.qwen is None:
            raise RuntimeError("当前模型没有启用 Qwen 文本骨干。")
        return self.qwen(input_ids, attention_mask)
