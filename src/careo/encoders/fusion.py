from __future__ import annotations

import torch
from torch import Tensor, nn


class EvidenceFusion(nn.Module):
    """把 evidence tokens 融合成患者查询和临床查询可以分别读取的序列。

    患者通路的 self-attention 看不到 patient_visible=False 的 token，因此后续诊断、
    转诊决定不会先混进可见证据的表示里。临床通路可以看到当前时点允许的全部 token。
    """

    def __init__(
        self,
        dim: int = 512,
        layers: int = 4,
        heads: int = 8,
        ffn_dim: int = 2048,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layer_kwargs = dict(
            d_model=dim,
            nhead=heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        try:
            encoder_layer = nn.TransformerEncoderLayer(
                enable_nested_tensor=False,
                **layer_kwargs,
            )
        except TypeError:
            encoder_layer = nn.TransformerEncoderLayer(**layer_kwargs)
        try:
            self.encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=layers, enable_nested_tensor=False
            )
        except TypeError:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.null = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.normal_(self.null, std=0.02)

    def encode(
        self,
        tokens: Tensor,
        token_mask: Tensor,
        patient_visible: Tensor,
        which: str = "both",
    ) -> dict[str, tuple[Tensor, Tensor]]:
        batch, _, _ = tokens.shape
        tokens = torch.cat([self.null.expand(batch, -1, -1), tokens], dim=1)
        ones = torch.ones(batch, 1, dtype=torch.bool, device=tokens.device)
        token_mask = torch.cat([ones, token_mask.bool()], dim=1)
        patient_visible = torch.cat([ones, patient_visible.bool()], dim=1)
        outputs: dict[str, tuple[Tensor, Tensor]] = {}
        if which in ("patient", "both"):
            keep = token_mask & patient_visible
            outputs["patient"] = (self._run(tokens, keep), keep)
        if which in ("clinical", "both"):
            outputs["clinical"] = (self._run(tokens, token_mask), token_mask)
        if which not in ("patient", "clinical", "both"):
            raise ValueError(f"未知融合范围: {which}")
        return outputs

    def pool(self, query: Tensor, fused: Tensor, keep: Tensor) -> Tensor:
        batch = fused.shape[0]
        attended, _ = self.attn(
            query.expand(batch, -1, -1),
            fused,
            fused,
            key_padding_mask=~keep,
            need_weights=False,
        )
        return attended.squeeze(1)

    def _run(self, tokens: Tensor, keep: Tensor) -> Tensor:
        return self.encoder(tokens, src_key_padding_mask=~keep)
