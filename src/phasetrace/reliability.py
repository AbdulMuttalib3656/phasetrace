"""Runtime reliability assessment shared by built-in missions and the external adapter.

An assessment is made at a *prediction step* after an abnormal event. It only
uses trajectory events at or before that step, so no future information can leak
into the prediction.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from .config import settings
from .features import extract_features, phase_baseline
from .models import runtime_predict
from .schemas import Episode, TrajectoryEvent

EVIDENCE_SIGNALS = (
    "recent_error_rate",
    "recent_success_rate",
    "repeated_tool_rate",
    "post_event_error_trend",
    "post_event_success_trend",
    "post_event_repair_attempts",
    "phase",
)


@dataclass(frozen=True)
class Assessment:
    result: dict
    features: dict
    evidence: dict
    prediction_step: int

    @property
    def escalation_risk(self) -> float:
        return float(self.result["probability_escalation"])

    @property
    def predicted_outcome(self) -> str:
        return self.result["predicted_outcome"]


def assess(
    events: list[TrajectoryEvent],
    *,
    mission_id: str,
    task_id: str,
    abnormal_step: int,
    prediction_step: int,
    threshold: float,
) -> Assessment | None:
    visible = [e for e in events if e.step_index <= prediction_step]
    if not visible:
        return None
    anchor = max(visible, key=lambda e: (e.step_index, e.timestamp))
    episode = Episode(
        episode_id=str(uuid.uuid4()),
        mission_id=mission_id,
        task_id=task_id,
        abnormal_step=abnormal_step,
        prediction_step=prediction_step,
        abnormal_event_timestamp=next(
            (e.timestamp for e in visible if e.step_index == abnormal_step), None
        ),
        prediction_timestamp=anchor.timestamp,
        phase=anchor.phase,
        target="unresolved",
        horizon_steps=settings.recovery_horizon_steps,
        observation_steps=max(0, prediction_step - abnormal_step),
        mission_max_steps=settings.max_steps,
    )
    baseline = [
        e for e in visible if e.step_index < abnormal_step and e.execution_latency_ms is not None
    ]
    features = extract_features(
        visible,
        episode,
        baseline_events=baseline,
        baseline_meta=phase_baseline(
            baseline, episode.phase, episode.prediction_timestamp, episode.prediction_step
        ),
    )
    result = runtime_predict(features, threshold)
    evidence = {
        "abnormal_event_step": abnormal_step,
        "prediction_step": prediction_step,
        "signals": {name: features.get(name) for name in EVIDENCE_SIGNALS},
        "prediction_scope": f"events_at_or_before_step_{prediction_step}",
        "future_events_excluded": True,
        "predictor_type": result.get("predictor_type", "heuristic"),
        "model_id": result["model_id"],
    }
    return Assessment(result, features, evidence, prediction_step)


def record(store, mission_id: str, assessment: Assessment, prediction_timestamp) -> str:
    """Persist an assessment as a runtime prediction."""
    return store.add_runtime_prediction(
        mission_id,
        assessment.prediction_step,
        assessment.result,
        prediction_timestamp=prediction_timestamp,
        horizon_steps=settings.recovery_horizon_steps,
        features=assessment.features,
        evidence=assessment.evidence,
    )
