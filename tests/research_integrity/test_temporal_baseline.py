from datetime import UTC, datetime, timedelta

from phasetrace.features import extract_features, phase_baseline
from phasetrace.leakage import audit_features
from phasetrace.schemas import Episode, TrajectoryEvent


def ev(step, latency, ts, mission="m", phase="EXECUTION", success=True):
    return TrajectoryEvent(
        mission_id=mission,
        task_id="t",
        step_index=step,
        phase=phase,
        event_type="tool_call",
        execution_latency_ms=latency,
        timestamp=ts,
        success=success,
    )


def test_future_training_observation_is_never_added_to_a_pre_abnormal_baseline():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    episode = Episode(
        episode_id="e",
        mission_id="m",
        task_id="t",
        abnormal_step=1,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=3),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    historical = [ev(0, 10, base)]
    abnormal = ev(1, 20, base + timedelta(seconds=1), success=False)
    abnormal.event_type = "tool_error"
    future = [ev(4, 999, base + timedelta(seconds=4))]
    a = extract_features(historical + [abnormal], episode, baseline_events=historical)
    b = extract_features(historical + [abnormal] + future, episode, baseline_events=historical)
    assert a["phase_latency_z"] == b["phase_latency_z"]
    assert a["phase_latency_deviation"] == b["phase_latency_deviation"]


def test_prediction_features_are_future_invariant():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    episode = Episode(
        episode_id="e",
        mission_id="m",
        task_id="t",
        abnormal_step=1,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=3),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    prefix = [
        ev(0, 10, base),
        ev(1, 20, base + timedelta(seconds=1), success=False),
        ev(2, 30, base + timedelta(seconds=2)),
        ev(3, 40, base + timedelta(seconds=3)),
    ]
    future_a = [ev(4, 50, base + timedelta(seconds=4)), ev(5, 60, base + timedelta(seconds=5))]
    future_b = [
        ev(4, 5000, base + timedelta(seconds=4), success=False),
        ev(5, 6000, base + timedelta(seconds=5), success=False),
    ]
    fa = extract_features(prefix + future_a, episode)
    fb = extract_features(prefix + future_b, episode)
    assert fa == fb


def test_phase_baseline_is_not_bounded_by_independent_run_wall_clock():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        ev(0, 10, base),
        ev(1, 20, base + timedelta(seconds=1)),
        ev(3, 999, base + timedelta(seconds=3)),
    ]
    meta = phase_baseline(events, "EXECUTION", base + timedelta(seconds=1), 1)
    assert meta["n"] == 3
    assert meta["max_timestamp"] is None
    assert meta["baseline_boundary"] == "source_run_T0_exclusive"


def test_future_baseline_metadata_is_rejected(store):
    store.add_features(
        "e",
        "2.1.0",
        {"phase_latency_z": 1.0},
        {
            "availability_step": 3,
            "max_source_step": 3,
            "target_derived": False,
            "controller_proximal": False,
            "baseline_split": "train",
            "baseline_max_timestamp": "2026-01-01T00:00:05+00:00",
            "prediction_timestamp": "2026-01-01T00:00:03+00:00",
        },
    )
    assert any("baseline timestamp" in x["reason"] for x in audit_features(store))


def test_test_split_observations_are_not_eligible_baseline_sources():
    from phasetrace.experiments import _baseline_events_for_prediction

    base = datetime(2026, 1, 1, tzinfo=UTC)
    ep = Episode(
        episode_id="e",
        mission_id="test",
        task_id="t",
        abnormal_step=1,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=3),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    train_row = {"events": [ev(1, 10, base, mission="train")], "episode": ep}
    test_row = {"events": [ev(1, 999, base, mission="test")], "episode": ep}
    baseline = _baseline_events_for_prediction([train_row, test_row], [0], ep)
    assert all(x.mission_id == "train" for x in baseline)


def test_evaluator_outcome_does_not_enter_prediction_features():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    ep = Episode(
        episode_id="e",
        mission_id="m",
        task_id="t",
        abnormal_step=1,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=3),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    events = [
        ev(0, 10, base),
        ev(1, 20, base + timedelta(seconds=1), success=False),
        ev(2, 30, base + timedelta(seconds=2)),
        ev(3, 40, base + timedelta(seconds=3)),
    ]
    from phasetrace.features import extract_features

    assert extract_features(events, ep) == extract_features(events, ep)


def test_phase_baseline_uses_source_run_boundary_not_cross_run_wall_clock():
    base = datetime(2026, 1, 1, tzinfo=UTC)
    events = [
        ev(0, 10, base, mission="train"),
        ev(1, 20, base + timedelta(seconds=10), mission="train"),
    ]
    meta = phase_baseline(events, "EXECUTION", base + timedelta(seconds=1), 1)
    assert meta["n"] == 2 and meta["max_timestamp"] is None


def test_training_baseline_excludes_source_run_post_abnormal_events():
    from phasetrace.experiments import _baseline_events_for_prediction

    base = datetime(2026, 1, 1, tzinfo=UTC)
    target = Episode(
        episode_id="target",
        mission_id="test",
        task_id="t",
        abnormal_step=1,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=10),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    source_events = [
        ev(0, 10, base, mission="train"),
        TrajectoryEvent(
            mission_id="train",
            task_id="t",
            step_index=1,
            phase="EXECUTION",
            event_type="tool_error",
            execution_latency_ms=999,
            timestamp=base + timedelta(seconds=1),
            success=False,
        ),
        ev(2, 9999, base + timedelta(seconds=2), mission="train"),
    ]
    row = {"events": source_events, "episode": target}
    baseline = _baseline_events_for_prediction([row], [0], target)
    assert [e.step_index for e in baseline] == [0]


def test_training_baseline_accepts_valid_run_with_later_wall_clock_timestamp():
    from phasetrace.experiments import _baseline_events_for_prediction

    base = datetime(2026, 1, 1, tzinfo=UTC)
    target = Episode(
        episode_id="target",
        mission_id="target",
        task_id="t",
        abnormal_step=2,
        prediction_step=3,
        prediction_timestamp=base + timedelta(seconds=10),
        phase="EXECUTION",
        target="recovery",
        horizon_steps=12,
    )
    source = [
        ev(0, 10, base + timedelta(days=365), mission="train"),
        ev(1, 20, base + timedelta(days=365, seconds=1), mission="train"),
        TrajectoryEvent(
            mission_id="train",
            task_id="t",
            step_index=2,
            phase="EXECUTION",
            event_type="tool_error",
            execution_latency_ms=999,
            timestamp=base + timedelta(days=365, seconds=2),
            success=False,
        ),
    ]
    row = {"events": source, "episode": target}
    baseline = _baseline_events_for_prediction([row], [0], target)
    assert [e.step_index for e in baseline] == [0, 1]
    assert all(e.mission_id == "train" for e in baseline)
