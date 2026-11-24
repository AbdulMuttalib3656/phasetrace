from __future__ import annotations
from .schemas import TrajectoryEvent
RULE_VERSION="1.0.0"
ABNORMAL_TYPES={"tool_error","test_failure","invalid_action","repeated_unsuccessful_action","verification_failure","unexpected_environment"}

def detect_abnormal(events:list[TrajectoryEvent]) -> list[TrajectoryEvent]:
    out=[]; recent=[]
    for e in events:
        abnormal=False; typ=""
        if e.event_type in {"tool_error","test_failure","invalid_action","verification_failure","unexpected_environment"}: abnormal=True; typ=e.event_type
        recent.append(e)
        if len(recent)>=3 and all(x.success is False for x in recent[-3:]): abnormal=True; typ="repeated_unsuccessful_action"
        if abnormal: out.append(e)
    return out
