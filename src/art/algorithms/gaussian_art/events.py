from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from art.execution.events import Event


class GaussianARTEventType(str, Enum):
    CHOICE_CALCULATED = "CHOICE_CALCULATED"
    CATEGORY_SELECTED = "CATEGORY_SELECTED"
    VIGILANCE_TESTED = "VIGILANCE_TESTED"
    CATEGORY_REJECTED = "CATEGORY_REJECTED"
    RESONANCE = "RESONANCE"
    WEIGHTS_UPDATED = "WEIGHTS_UPDATED"
    CATEGORY_CREATED = "CATEGORY_CREATED"


def _event(
    event_type: GaussianARTEventType,
    input_index: int,
    category_id: Optional[int],
    data: Dict[str, Any],
) -> Event:
    return Event(type=event_type, input_index=input_index, category_id=category_id, data=data)


def choice_calculated(input_index: int, choices: Dict[int, float]) -> Event:
    return _event(GaussianARTEventType.CHOICE_CALCULATED, input_index, None, {"choices": dict(choices)})


def category_selected(input_index: int, category_id: int, choice_value: float) -> Event:
    return _event(GaussianARTEventType.CATEGORY_SELECTED, input_index, category_id, {"choice_value": choice_value})


def vigilance_tested(
    input_index: int, category_id: int, match_value: float, vigilance: float, passed: bool
) -> Event:
    return _event(
        GaussianARTEventType.VIGILANCE_TESTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "passed": passed},
    )


def category_rejected(
    input_index: int, category_id: int, match_value: float, vigilance: float, remaining: List[int]
) -> Event:
    return _event(
        GaussianARTEventType.CATEGORY_REJECTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "remaining_candidates": list(remaining)},
    )


def resonance(input_index: int, category_id: int, match_value: float) -> Event:
    return _event(GaussianARTEventType.RESONANCE, input_index, category_id, {"match_value": match_value})


def weights_updated(
    input_index: int,
    category_id: int,
    old_mean: List[float],
    old_std: List[float],
    new_mean: List[float],
    new_std: List[float],
    count: int,
) -> Event:
    return _event(
        GaussianARTEventType.WEIGHTS_UPDATED,
        input_index,
        category_id,
        {
            "old_mean": list(old_mean),
            "old_std": list(old_std),
            "new_mean": list(new_mean),
            "new_std": list(new_std),
            "count": count,
        },
    )


def category_created(input_index: int, category_id: int, mean: List[float], std: List[float]) -> Event:
    return _event(
        GaussianARTEventType.CATEGORY_CREATED,
        input_index,
        category_id,
        {"mean": list(mean), "std": list(std), "count": 1},
    )
