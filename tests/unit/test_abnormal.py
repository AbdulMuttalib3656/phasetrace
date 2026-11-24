from phasetrace.abnormal import detect_abnormal
from phasetrace.schemas import TrajectoryEvent


def test_abnormal_detection():
    es = [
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
    ]
    assert len(detect_abnormal(es)) == 1
