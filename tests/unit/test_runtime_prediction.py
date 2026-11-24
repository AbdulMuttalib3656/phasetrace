from phasetrace.models import RUNTIME_MODEL_VERSION, runtime_predict


def test_runtime_prediction_is_feature_driven():
    calm = {
        "recent_error_rate": 0.0,
        "recent_success_rate": 1.0,
        "repeated_tool_rate": 0.0,
        "same_tool_transition_rate": 0.0,
        "phase_time_steps": 1,
        "post_event_error_trend": 0.0,
        "post_event_success_trend": 0.5,
        "stabilization_signal": 1.0,
        "post_event_anomaly_count": 0,
        "post_event_repair_attempts": 1,
    }
    degraded = {
        **calm,
        "recent_error_rate": 1.0,
        "recent_success_rate": 0.0,
        "repeated_tool_rate": 1.0,
        "post_event_error_trend": 1.0,
        "post_event_success_trend": 0.0,
        "stabilization_signal": -1.0,
        "post_event_anomaly_count": 2,
        "post_event_repair_attempts": 0,
    }
    a = runtime_predict(calm)
    b = runtime_predict(degraded)
    assert a["model_id"] == RUNTIME_MODEL_VERSION
    assert a["probability_escalation"] != b["probability_escalation"]
    assert 0 < a["probability_escalation"] < 1
    assert 0 < b["probability_escalation"] < 1


def test_runtime_prediction_does_not_accept_outcome_as_an_input():
    base = {"recent_error_rate": 0.5, "recent_success_rate": 0.5}
    a = runtime_predict(base)
    b = runtime_predict({**base, "eventual_outcome": "recovery", "evaluator_success": True})
    assert a == b
