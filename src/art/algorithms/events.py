"""Events emitted by the choice / vigilance / reset search (every SearchART variant).

The event types and the keys of the shared payloads are the same for every
variant. WEIGHTS_UPDATED and CATEGORY_CREATED carry variant-specific payloads
(weights, centre/radius, mean/std...), built by the variant's hooks.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from art.execution.events import Event


class SearchEventType(str, Enum):
    CHOICE_CALCULATED = "CHOICE_CALCULATED"
    CATEGORY_SELECTED = "CATEGORY_SELECTED"
    VIGILANCE_TESTED = "VIGILANCE_TESTED"
    CATEGORY_REJECTED = "CATEGORY_REJECTED"
    RESONANCE = "RESONANCE"
    WEIGHTS_UPDATED = "WEIGHTS_UPDATED"
    CATEGORY_CREATED = "CATEGORY_CREATED"


def _event(event_type: SearchEventType, input_index: int, category_id: Optional[int], data: Dict[str, Any]) -> Event:
    return Event(type=event_type, input_index=input_index, category_id=category_id, data=data)


def choice_calculated(input_index: int, choices: Dict[int, float]) -> Event:
    return _event(SearchEventType.CHOICE_CALCULATED, input_index, None, {"choices": dict(choices)})


def category_selected(input_index: int, category_id: int, choice_value: float) -> Event:
    return _event(SearchEventType.CATEGORY_SELECTED, input_index, category_id, {"choice_value": choice_value})


def vigilance_tested(
    input_index: int, category_id: int, match_value: float, vigilance: float, passed: bool, **extra: Any
) -> Event:
    return _event(
        SearchEventType.VIGILANCE_TESTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "passed": passed, **extra},
    )


def category_rejected(
    input_index: int, category_id: int, match_value: float, vigilance: float, remaining: List[int]
) -> Event:
    return _event(
        SearchEventType.CATEGORY_REJECTED,
        input_index,
        category_id,
        {"match_value": match_value, "vigilance": vigilance, "remaining_candidates": list(remaining)},
    )


def resonance(input_index: int, category_id: int, match_value: float) -> Event:
    return _event(SearchEventType.RESONANCE, input_index, category_id, {"match_value": match_value})


def weights_updated(input_index: int, category_id: int, data: Dict[str, Any]) -> Event:
    """`data` is the variant's description of the change (see SearchART._learn)."""
    return _event(SearchEventType.WEIGHTS_UPDATED, input_index, category_id, dict(data))


def category_created(input_index: int, category_id: int, data: Dict[str, Any]) -> Event:
    """`data` is the variant's description of the new category (see SearchART._creation_data)."""
    return _event(SearchEventType.CATEGORY_CREATED, input_index, category_id, dict(data))
