from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from careo.config import resolve_path

_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class QwenTextEncoder(nn.Module):
    """用 Qwen2.5 的隐藏层做语义特征提取，不加载 LM Head，也不做自回归生成。"""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B",
        output_dim: int = 512,
        freeze: bool = True,
        dtype: str | torch.dtype = "bfloat16",
        local_dir: str | None = None,
        lora: bool = False,
    ) -> None:
        super().__init__()
        from transformers import AutoModel

        source = model_name
        if local_dir is not None:
            local_path = resolve_path(local_dir)
            if local_path.exists():
                source = str(local_path)
        torch_dtype = _DTYPES[dtype] if isinstance(dtype, str) else dtype
        load_kwargs = {"dtype": torch_dtype, "low_cpu_mem_usage": True}
        if local_dir is not None and Path(source).exists():
            load_kwargs["local_files_only"] = True
        try:
            backbone = AutoModel.from_pretrained(source, **load_kwargs)
        except TypeError:
            load_kwargs["torch_dtype"] = load_kwargs.pop("dtype")
            backbone = AutoModel.from_pretrained(source, **load_kwargs)
        self.backbone = backbone
        self.freeze_backbone = freeze
        self.backbone.requires_grad_(not freeze)
        if freeze:
            self.backbone.eval()
        hidden_size = int(self.backbone.config.hidden_size)
        self.projection = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, output_dim),
            nn.LayerNorm(output_dim),
        )
        if lora:
            self.attach_lora()

    def train(self, mode: bool = True) -> "QwenTextEncoder":
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def attach_lora(self, rank: int = 8, alpha: int = 16) -> None:
        from peft import LoraConfig, TaskType, get_peft_model

        config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=["q_proj", "v_proj"],
            task_type=TaskType.FEATURE_EXTRACTION,
            bias="none",
        )
        self.backbone = get_peft_model(self.backbone, config)
        self.freeze_backbone = False

    def forward(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        pooled = self.backbone_hidden(input_ids, attention_mask)
        return self.project_hidden(pooled)

    def backbone_hidden(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if self.freeze_backbone:
            with torch.no_grad():
                hidden = self._hidden_states(input_ids, attention_mask)
        else:
            hidden = self._hidden_states(input_ids, attention_mask)
        return self._last_token(hidden, attention_mask)

    def project_hidden(self, pooled: Tensor) -> Tensor:
        return self.projection(pooled.float())

    def _hidden_states(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        output = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return output.last_hidden_state

    @staticmethod
    def _last_token(hidden: Tensor, attention_mask: Tensor) -> Tensor:
        lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_index = torch.arange(hidden.shape[0], device=hidden.device)
        return hidden[batch_index, lengths]
