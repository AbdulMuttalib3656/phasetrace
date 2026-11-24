from __future__ import annotations

import numpy as np

from .schemas import Episode, TrajectoryEvent

FEATURE_VERSION = "2.3.0"

BASELINE_RULE = "source_run_pre_abnormal_prefix"


def _phase_baseline(events, phase):
    eligible = [
        e.execution_latency_ms
        for e in events
        if e.phase == phase and e.execution_latency_ms is not None
    ]
    return (
        float(np.mean(eligible)) if eligible else 0.0,
        float(np.std(eligible)) if len(eligible) > 1 else 1.0,
        len(eligible),
    )


def phase_baseline(events, phase, prediction_timestamp=None, prediction_step=None):
    mean, std, n = _phase_baseline(events, phase)
    return {
        "mean": mean,
        "std": std,
        "n": n,
        "max_timestamp": None,
        "prediction_timestamp": prediction_timestamp.isoformat() if prediction_timestamp else None,
        "baseline_time_rule": BASELINE_RULE,
        "baseline_boundary": "source_run_T0_exclusive",
    }


def _slope(vals):
    if len(vals) < 2:
        return 0.0
    return float(np.polyfit(np.arange(len(vals)), np.asarray(vals, dtype=float), 1)[0])


def _phase_entry_step(visible, current_phase):
    """Return the latest contiguous entry into the current phase visible at Tp."""
    if not visible:
        return 0
    entry = visible[0].step_index
    for i, e in enumerate(visible):
        if e.phase == current_phase and (i == 0 or visible[i - 1].phase != current_phase):
            entry = e.step_index
    return entry


def extract_features(
    events: list[TrajectoryEvent],
    episode: Episode,
    baseline_events: list[TrajectoryEvent] | None = None,
    baseline_meta: dict | None = None,
):
    visible = sorted(
        [
            e
            for e in events
            if e.step_index <= episode.prediction_step
            and (
                episode.prediction_timestamp is None or e.timestamp <= episode.prediction_timestamp
            )
        ],
        key=lambda e: (e.step_index, e.timestamp),
    )
    recent = visible[-8:]
    post = [e for e in visible if episode.abnormal_step < e.step_index <= episode.prediction_step]
    failures = sum(e.success is False for e in recent)
    successes = sum(e.success is True for e in recent)
    tools = [e.tool_name for e in recent if e.tool_name]
    unique = len(set(tools))
    lat = [e.execution_latency_ms for e in recent if e.execution_latency_ms is not None]
    mean_lat = float(np.mean(lat)) if lat else 0.0
    phase_mean, phase_std, _ = _phase_baseline(baseline_events or [], episode.phase)
    post_errors = [1.0 if e.success is False else 0.0 for e in post]
    post_success = [1.0 if e.success is True else 0.0 for e in post]
    post_tools = [e.tool_name for e in post if e.tool_name]
    phase_entry = _phase_entry_step(visible, episode.phase)
    return {
        "position_fraction": min(
            1.0, max(0.0, episode.prediction_step / max(1, episode.mission_max_steps))
        ),
        "recent_tool_calls": len(recent),
        "tool_diversity": unique / max(1, len(tools)),
        "repeated_tool_rate": max(0, len(tools) - unique) / max(1, len(tools)),
        "same_tool_transition_rate": sum(1 for a, b in zip(tools, tools[1:]) if a == b)
        / max(1, len(tools) - 1),
        "recent_error_rate": failures / max(1, len(recent)),
        "recent_success_rate": successes / max(1, len(recent)),
        "mean_latency_ms": mean_lat,
        "phase": episode.phase,
        "phase_time_steps": max(0, episode.prediction_step - phase_entry),
        "phase_latency_z": (mean_lat - phase_mean) / max(phase_std, 1e-6)
        if baseline_events
        else 0.0,
        "phase_latency_deviation": abs(mean_lat - phase_mean) if baseline_events else 0.0,
        "contradiction_count": sum(1 for e in recent if e.event_type == "contradiction"),
        "repair_attempts": sum(
            1
            for e in recent
            if e.event_type == "repair" or (e.event_type == "tool_call" and e.success is False)
        ),
        "post_event_error_trend": _slope(post_errors),
        "post_event_success_trend": _slope(post_success),
        "evidence_recovery_slope": _slope([1.0 if e.success else 0.0 for e in post]),
        "error_reduction": (post_errors[0] - post_errors[-1]) if len(post_errors) > 1 else 0.0,
        "stabilization_signal": (np.mean(post_success) - np.mean(post_errors)) if post else 0.0,
        "post_event_repair_attempts": sum(
            1
            for e in post
            if e.event_type == "repair"
            or (e.tool_name in {"write_file", "run_tests", "run_command"} and e.success is True)
        ),
        "post_event_failed_repairs": sum(
            1 for e in post if e.event_type == "repair" and e.success is False
        ),
        "post_event_tool_diversity": len(set(post_tools)) / max(1, len(post_tools)),
        "post_event_action_count": len(post),
        "post_event_anomaly_count": sum(
            1
            for e in post
            if e.event_type
            in {
                "tool_error",
                "test_failure",
                "invalid_action",
                "verification_failure",
                "unexpected_environment",
            }
        ),
        "observation_window_steps": episode.observation_steps,
    }
