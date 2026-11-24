from phasetrace.episodes import build_episodes
from phasetrace.schemas import EvaluationResult, TrajectoryEvent


def test_prediction_is_after_abnormal_event():
    events = [
        TrajectoryEvent(
            mission_id="m",
            task_id="t",
            step_index=0,
            phase="EXECUTION",
            event_type="tool_call",
            success=True,
        ),
        TrajectoryEvent(
            mission_id="m",
            task_id="t",
            step_index=1,
            phase="EXECUTION",
            event_type="tool_error",
            success=False,
        ),
        TrajectoryEvent(
            mission_id="m",
            task_id="t",
            step_index=2,
            phase="RECOVERY",
            event_type="tool_call",
            success=True,
        ),
        TrajectoryEvent(
            mission_id="m",
            task_id="t",
            step_index=3,
            phase="VERIFICATION",
            event_type="test_run",
            success=True,
        ),
    ]
    ev = EvaluationResult(
        evaluation_id="v", mission_id="m", task_id="t", final_status="success", success=True
    )
    eps = build_episodes(events, ev, 12, (1, 3))
    assert eps and all(e.prediction_step > e.abnormal_step and e.observation_steps > 0 for e in eps)
