from datetime import UTC, datetime, timedelta

from phasetrace.features import extract_features
from phasetrace.schemas import Episode, TrajectoryEvent


def e(i, phase="EXECUTION", ok=True):
    return TrajectoryEvent(
        mission_id="m",
        task_id="t",
        step_index=i,
        phase=phase,
        event_type="tool_call",
        tool_name="read_file",
        success=ok,
        timestamp=datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=i),
    )


def ep(step, max_steps=40, phase="EXECUTION"):
    return Episode(
        episode_id="e",
        mission_id="m",
        task_id="t",
        abnormal_step=1,
        prediction_step=step,
        phase=phase,
        target="recovery",
        horizon_steps=3,
        mission_max_steps=max_steps,
    )


def test_features_are_timestamp_bounded():
    es = [e(i) for i in range(5)]
    f = extract_features(es, ep(2))
    assert f["recent_tool_calls"] == 3


def test_position_fraction_uses_predeclared_mission_limit():
    es = [e(i) for i in range(11)]
    a = extract_features(es, ep(5, max_steps=20))
    b = extract_features(es, ep(10, max_steps=20))
    assert a["position_fraction"] == 0.25 and b["position_fraction"] == 0.5


def test_phase_duration_since_latest_visible_phase_entry():
    es = [
        e(0, "PLANNING"),
        e(1, "EXECUTION"),
        e(2, "EXECUTION"),
        e(3, "VERIFICATION"),
        e(4, "EXECUTION"),
        e(5, "EXECUTION"),
    ]
    f = extract_features(es, ep(5, phase="EXECUTION"))
    assert f["phase_time_steps"] == 1


def test_phase_duration_is_future_invariant():
    prefix = [e(0, "PLANNING"), e(1, "EXECUTION"), e(2, "EXECUTION"), e(3, "VERIFICATION")]
    future = [e(4, "RECOVERY"), e(5, "COMPLETION")]
    a = extract_features(prefix, ep(3, phase="VERIFICATION"))
    b = extract_features(prefix + future, ep(3, phase="VERIFICATION"))
    assert a == b
