from __future__ import annotations

from dataclasses import dataclass

# 这些状态不能互相替代，也不能统一编码成数值 0。
STATUSES: tuple[str, ...] = (
    "unasked",
    "denied",
    "not_performed",
    "normal",
    "pending",
    "observed",
    "abnormal",
)


@dataclass(frozen=True)
class Observation:
    concept: str
    value: float | bool | str | None
    status: str
    unit: str | None = None
    time_delta: float = 0.0
    provenance: str = "unknown"
    modality: str = "numeric"

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"未知观察状态: {self.status}")
