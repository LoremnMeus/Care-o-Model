from __future__ import annotations

from torch import Tensor, nn


class VisionEncoder(nn.Module):
    """V1 只接收已有影像模型产出的结构化发现，不编码原始图像。"""

    def __init__(self, finding_dim: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(finding_dim),
            nn.Linear(finding_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, findings: Tensor) -> Tensor:
        if findings.dim() == 4:
            raise ValueError("V1 VisionEncoder 接收预先抽取的发现向量，不接收图像张量。")
        return self.proj(findings)
