from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional

from art.execution.events import Event


class ExecutionStatus(str, Enum):
    IDLE = "IDLE"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    COMPLETED = "COMPLETED"


@dataclass
class ExecutionState:
    status: ExecutionStatus = ExecutionStatus.IDLE
    input_index: int = -1
    phase: Optional[str] = None
    algorithm_state: Any = None
    last_event: Optional[Event] = None
    step_number: int = 0
