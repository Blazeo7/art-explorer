from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from art.execution.events import Event


class HypersphereARTEventType(str, Enum):
    CHOICE_CALCULATED = "CHOICE_CALCULATED"
    CATEGORY_SELECTED = "CATEGORY_SELECTED"
    VIGILANCE_TESTED = "VIGILANCE_TESTED"
    CATEGORY_REJECTED = "CATEGORY_REJECTED"
    RESONANCE = "RESONANCE"
    WEIGHTS_UPDATED = "WEIGHTS_UPDATED"
    CATEGORY_CREATED = "CATEGORY_CREATED"


def _event(
    event_type: HypersphereARTEventType,
    input_index: int,
    category_id: Optional[int],
    data: Dict[str, Any],
) -> Event:
    return Event(type=event_type, input_index=input_index, category_id=category_id, data=data)


def choice_calculated(input_index: int, choices: Dict[int, float]) -> Event:
    return _event(HypersphereARTEventType.CHOICE_CALCULATED, input_index, None, {"choices": dict(choices)})


def category_selected(input_index: int, category_id: int, choice_value: float) -> Event:
    return _event(HypersphereARTEventType.CATEGORY_SELECTED, input_index, category_id, {"choice_value": choice_value})


def vigilance_tested(
    input_index: int, category_id: int, match_value: float, vigilance: float, passed: bool
) -> Event:
    return _event(
        HypersphereARTEventType.VIGILANCE_TESTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "passed": passed},
    )


def category_rejected(
    input_index: int, category_id: int, match_value: float, vigilance: float, remaining: List[int]
) -> Event:
    return _event(
        HypersphereARTEventType.CATEGORY_REJECTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "remaining_candidates": list(remaining)},
    )


def resonance(input_index: int, category_id: int, match_value: float) -> Event:
    return _event(HypersphereARTEventType.RESONANCE, input_index, category_id, {"match_value": match_value})


def weights_updated(
    input_index: int,
    category_id: int,
    old_center: List[float],
    old_radius: float,
    new_center: List[float],
    new_radius: float,
    beta: float,
) -> Event:
    return _event(
        HypersphereARTEventType.WEIGHTS_UPDATED,
        input_index,
        category_id,
        {
            "old_center": list(old_center),
            "old_radius": old_radius,
            "new_center": list(new_center),
            "new_radius": new_radius,
            "beta": beta,
        },
    )


def category_created(input_index: int, category_id: int, center: List[float]) -> Event:
    return _event(
        HypersphereARTEventType.CATEGORY_CREATED,
        input_index,
        category_id,
        {"center": list(center), "radius": 0.0},
    )
