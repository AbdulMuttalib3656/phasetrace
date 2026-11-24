"""Rule-based abnormal-event detection over a trajectory."""

from __future__ import annotations

from .schemas import TrajectoryEvent

RULE_VERSION = "1.0.0"

# Event types that are abnormal on their own.
DIRECT_ABNORMAL_TYPES = {
    "tool_error",
    "test_failure",
    "invalid_action",
    "verification_failure",
    "unexpected_environment",
}
ABNORMAL_TYPES = DIRECT_ABNORMAL_TYPES | {"repeated_unsuccessful_action"}
REPEAT_WINDOW = 3


def abnormal_type(events: list[TrajectoryEvent], index: int) -> str | None:
    """Return the abnormal rule matched by ``events[index]`` (or ``None``)."""
    event = events[index]
    if event.event_type in DIRECT_ABNORMAL_TYPES:
        return event.event_type
    window = events[max(0, index - REPEAT_WINDOW + 1) : index + 1]
    if len(window) == REPEAT_WINDOW and all(e.success is False for e in window):
        return "repeated_unsuccessful_action"
    return None


def detect_abnormal(events: list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    """Return every event that matches an abnormal-event rule, in order."""
    return [e for i, e in enumerate(events) if abnormal_type(events, i) is not None]
