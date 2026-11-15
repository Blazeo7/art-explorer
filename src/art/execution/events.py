from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Optional


@dataclass(frozen=True)
class Event:
    """Algorithm-independent description of a single transition."""

    type: str | Enum
    input_index: int
    category_id: Optional[int] = None
    data: dict[str, Any] = field(default_factory=dict)
    step: int = 0

    @property
    def type_name(self) -> str:
        return self.type.value if isinstance(self.type, Enum) else str(self.type)

    def with_step(self, step: int) -> "Event":
        return replace(self, step=step)

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type_name,
            "input_index": self.input_index,
            "category_id": self.category_id,
            "data": dict(self.data),
            "step": self.step,
        }
