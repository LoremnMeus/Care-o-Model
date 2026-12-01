from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ClinicalEvent:
    process_stage: str | None = None
    transition: str | None = None
    disposition: str | None = None
    reason: str | None = None

    @property
    def present(self) -> bool:
        return any(
            value is not None
            for value in (
                self.process_stage,
                self.transition,
                self.disposition,
                self.reason,
            )
        )
