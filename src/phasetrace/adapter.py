"""External agent adapter: any agent can stream canonical events to PHASETRACE.

The adapter is observational. It never executes code for the external agent; it
records events, runs the same runtime reliability assessment as built-in
missions when an abnormal event arrives, and returns a recommended intervention.
Completion reports are stored as client-reported evidence, never as an
independent evaluation.
"""

from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict, Field

from .abnormal import DIRECT_ABNORMAL_TYPES
from .missions import POLICIES, MissionConflict, MissionError, NotFound
from .reliability import assess, record
from .schemas import Phase, TrajectoryEvent

TERMINAL = {"completed", "failed", "stopped"}
COMPLETION_STATUSES = {"completed", "failed", "stopped", "paused", "awaiting_user"}


class AdapterEventPayload(BaseModel):
    model_config = ConfigDict(extra="ignore")

    step_index: int = Field(ge=0)
    phase: Phase
    event_type: str = Field(min_length=1, max_length=64)
    agent_action: str | None = Field(default=None, max_length=500)
    tool_name: str | None = Field(default=None, max_length=200)
    success: bool | None = None
    error_code: str | None = Field(default=None, max_length=200)
    observation: str | None = Field(default=None, max_length=12000)
    execution_latency_ms: float | None = Field(default=None, ge=0)


def create_session(store, task_id: str, metadata: dict) -> dict:
    policy = str(metadata.get("policy", "CONTINUE")).upper()
    if policy not in POLICIES:
        raise MissionError("invalid adapter intervention policy")
    threshold = float(metadata.get("confidence_threshold", 0.65))
    if not 0 <= threshold <= 1:
        raise MissionError("confidence_threshold must be between 0 and 1")
    session_id = str(uuid.uuid4())
    store.create_mission(session_id, task_id, "connected", "adapter", policy, metadata)
    return {"session_id": session_id, "status": "connected", "policy": policy}


def _session(store, session_id: str) -> dict:
    row = store.mission(session_id)
    if row is None or row["mode"] != "adapter":
        raise NotFound("adapter session not found")
    return row


def add_event(store, session_id: str, payload: AdapterEventPayload) -> dict:
    row = _session(store, session_id)
    if row["status"] in TERMINAL:
        raise MissionConflict(
            f"Adapter session {session_id} is in terminal state '{row['status']}'"
        )
    event = TrajectoryEvent(mission_id=session_id, task_id=row["task_id"], **payload.model_dump())
    store.add_event(event)
    abnormal = event.event_type in DIRECT_ABNORMAL_TYPES or event.success is False
    response = {"accepted": True, "step_index": event.step_index, "abnormal": abnormal}
    if not abnormal:
        return response

    events = store.events(session_id)
    abnormal_step = min(
        (
            e.step_index
            for e in events
            if e.event_type in DIRECT_ABNORMAL_TYPES or e.success is False
        ),
        default=event.step_index,
    )
    config = store.mission_config(session_id)
    assessment = assess(
        events,
        mission_id=session_id,
        task_id=row["task_id"],
        abnormal_step=abnormal_step,
        prediction_step=event.step_index,
        threshold=float(config.get("confidence_threshold", 0.65)),
    )
    record(store, session_id, assessment, event.timestamp)
    recommendation = row["policy"] if assessment.predicted_outcome == "escalation" else "CONTINUE"
    store.add_intervention(
        session_id,
        recommendation,
        "recommended",
        f"runtime_prediction={assessment.predicted_outcome} "
        f"probability={assessment.escalation_risk:.4f}",
    )
    response.update(
        {
            "prediction": assessment.result,
            "evidence": assessment.evidence["signals"],
            "intervention_recommendation": recommendation,
        }
    )
    return response


def complete_session(store, session_id: str, execution_status: str, evidence: dict) -> dict:
    _session(store, session_id)
    status = execution_status.strip().lower()
    if status not in COMPLETION_STATUSES:
        raise ValueError(
            "execution_status must be one of: " + ", ".join(sorted(COMPLETION_STATUSES))
        )
    if not store.query(
        "SELECT id FROM trajectory_events WHERE mission_id=? LIMIT 1", (session_id,)
    ):
        raise MissionError("cannot finalize an adapter session without recorded trajectory events")
    config = store.mission_config(session_id)
    config["external_completion_evidence"] = evidence
    config["external_execution_status"] = status
    store.update_mission(session_id, status=status, config=config)
    return {
        "session_id": session_id,
        "status": status,
        "evaluation": "not_provided_by_adapter",
        "note": "External completion evidence is recorded as client-reported metadata, not as an "
        "independent PHASETRACE evaluator result.",
    }
