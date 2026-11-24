from datetime import UTC, datetime, timedelta

from phasetrace.episodes import build_episode
from phasetrace.schemas import EvaluationResult, TaskSpec, TrajectoryEvent


def task():
    return TaskSpec(
        task_id="t",
        task_family="coding",
        difficulty="easy",
        description="x",
        allowed_tools=["run_tests"],
        success_criteria=["tests pass"],
        evaluation_method="pytest",
    )


def event(i, typ, ok, base):
    return TrajectoryEvent(
        mission_id="m",
        task_id="t",
        step_index=i,
        phase="EXECUTION",
        event_type=typ,
        success=ok,
        timestamp=base + timedelta(seconds=i),
        tool_name="run_tests",
    )


def test_success_within_horizon_is_recovery():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        event(0, "tool_call", True, base),
        event(1, "tool_error", False, base),
        event(2, "test_run", True, base),
        event(3, "test_run", True, base),
    ]
    evaluation = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="success", success=True
    )
    ep = build_episode(events, evaluation, horizon=3, task=task(), data_provenance="REAL_GROQ")
    assert ep.target == "recovery" and ep.target_status == "confirmed"


def test_failure_before_horizon_is_unresolved_not_escalation():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        event(0, "tool_call", True, base),
        event(1, "tool_error", False, base),
        event(2, "tool_call", False, base),
    ]
    evaluation = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="failure", success=False
    )
    ep = build_episode(events, evaluation, horizon=3, task=task(), data_provenance="REAL_GROQ")
    assert ep.target == "unresolved" and ep.target_status == "censored"


def test_failed_trajectory_after_horizon_is_escalation():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [event(0, "tool_call", True, base), event(1, "tool_error", False, base)] + [
        event(i, "tool_call", False, base) for i in range(2, 5)
    ]
    evaluation = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="failure", success=False
    )
    ep = build_episode(events, evaluation, horizon=3, task=task(), data_provenance="REAL_GROQ")
    assert ep.target == "escalation" and ep.target_status == "confirmed"


def test_eventual_success_without_horizon_restoration_is_unresolved():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [event(0, "tool_call", True, base), event(1, "tool_error", False, base)] + [
        event(i, "tool_call", False, base) for i in range(2, 4)
    ]
    evaluation = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="success", success=True
    )
    ep = build_episode(events, evaluation, horizon=3, task=task(), data_provenance="REAL_GROQ")
    assert ep.target == "unresolved" and ep.target_status == "censored"


def test_horizon_recovery_requires_independent_final_success():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        event(0, "tool_call", True, base),
        event(1, "tool_error", False, base),
        event(2, "test_run", True, base),
        event(3, "test_run", True, base),
    ]
    evaluation = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="failure", success=False
    )
    ep = build_episode(events, evaluation, horizon=3, task=task(), data_provenance="REAL_GROQ")
    assert ep.target == "unresolved" and ep.target_status == "censored"
