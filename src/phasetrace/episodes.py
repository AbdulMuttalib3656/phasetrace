from __future__ import annotations

import uuid

from .evaluator import recovery_criterion_within_horizon
from .schemas import Episode, EvaluationResult, TaskSpec, TrajectoryEvent

ABNORMAL_TYPES = {
    "tool_error",
    "test_failure",
    "invalid_action",
    "repeated_unsuccessful_action",
    "verification_failure",
    "unexpected_environment",
}
TARGET_DEFINITION_VERSION = "3.1.0"


def _restored_within_horizon(
    events: list[TrajectoryEvent], abnormal: TrajectoryEvent, end_step: int, task: TaskSpec | None
) -> bool:
    return recovery_criterion_within_horizon(events, abnormal.step_index, end_step, task)


def _horizon_completed(
    events: list[TrajectoryEvent], abnormal: TrajectoryEvent, horizon: int
) -> bool:
    return (
        max((e.step_index for e in events), default=abnormal.step_index)
        >= abnormal.step_index + horizon
    )


def classify_target(
    events: list[TrajectoryEvent],
    evaluation: EvaluationResult,
    abnormal: TrajectoryEvent,
    horizon: int,
    task: TaskSpec | None = None,
) -> tuple[str, str]:
    end_step = abnormal.step_index + horizon
    restored = _restored_within_horizon(events, abnormal, end_step, task)
    if restored and evaluation.success:
        return "recovery", "confirmed"
    # Escalation is only assigned when the horizon has actually elapsed and the independent
    # evaluator confirms that the required task condition was not ultimately restored.
    if _horizon_completed(events, abnormal, horizon) and not restored and not evaluation.success:
        return "escalation", "confirmed"
    # A timeout/failure that ends before the horizon is right-censored rather than silently
    # converted to escalation.
    return "unresolved", "censored"


def build_episodes(
    events: list[TrajectoryEvent],
    evaluation: EvaluationResult,
    horizon: int = 12,
    prediction_offsets=(1, 3, 5),
    task: TaskSpec | None = None,
    data_provenance="MOCK",
    dataset_version="1.0.0",
    mission_max_steps: int = 40,
) -> list[Episode]:
    abnormal = next(
        (e for e in sorted(events, key=lambda x: x.step_index) if e.event_type in ABNORMAL_TYPES),
        None,
    )
    if abnormal is None:
        return []
    later = [e for e in events if e.step_index > abnormal.step_index]
    episodes = []
    for offset in prediction_offsets:
        candidates = [e for e in later if e.step_index >= abnormal.step_index + offset]
        if not candidates:
            continue
        pred = candidates[0]
        if pred.step_index - abnormal.step_index > horizon:
            continue
        target, status = classify_target(events, evaluation, abnormal, horizon, task)
        episodes.append(
            Episode(
                episode_id=str(uuid.uuid4()),
                mission_id=abnormal.mission_id,
                task_id=abnormal.task_id,
                abnormal_step=abnormal.step_index,
                prediction_step=pred.step_index,
                abnormal_event_timestamp=abnormal.timestamp,
                prediction_timestamp=pred.timestamp,
                observation_window_start=abnormal.timestamp,
                observation_window_end=pred.timestamp,
                phase=pred.phase,
                target=target,
                horizon_steps=horizon,
                observation_steps=pred.step_index - abnormal.step_index,
                target_status=status,
                target_confidence=status,
                target_evaluation_id=evaluation.evaluation_id,
                target_definition_version=TARGET_DEFINITION_VERSION,
                feature_version="2.3.0",
                dataset_version=dataset_version,
                data_provenance=data_provenance,
                mission_max_steps=mission_max_steps,
            )
        )
    return episodes


def build_episode(events, evaluation, horizon=12, task=None, **kwargs):
    eps = build_episodes(events, evaluation, horizon, (1,), task=task, **kwargs)
    return eps[0] if eps else None
