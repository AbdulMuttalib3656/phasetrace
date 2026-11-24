from phasetrace.ablation import ABLATION_STATUS, ABLATIONS, transform_rows


def base_row():
    return {
        "values": {
            "phase": "EXECUTION",
            "phase_time_steps": 4,
            "phase_latency_z": 2,
            "phase_latency_deviation": 3,
            "recent_error_rate": 0.8,
            "post_event_error_trend": 0.2,
            "stabilization_signal": -0.5,
            "recent_success_rate": 0.1,
            "repeated_tool_rate": 0.3,
        },
        "target": "recovery",
        "group": "g",
    }


def test_required_ablations_are_genuine():
    assert "A5_controller_independent" not in ABLATIONS
    assert ABLATION_STATUS["A5_controller_independent"] == "NOT_APPLICABLE_NO_CONTROLLER_FEATURES"
    assert set(ABLATIONS) == {
        "A1_no_lifecycle",
        "A2_phase_identity_only",
        "A3_no_phase_relative",
        "A4_no_recovery_dynamics",
        "A6_phase_permutation",
        "A7_temporal_shuffle",
    }


def test_a1_removes_lifecycle():
    out = transform_rows([base_row()], "A1_no_lifecycle")[0]["values"]
    assert out["phase"] == "" and out["phase_time_steps"] == 0


def test_a2_keeps_phase_identity_only():
    out = transform_rows([base_row()], "A2_phase_identity_only")[0]["values"]
    assert (
        out["phase"] == "EXECUTION" and out["phase_time_steps"] == 0 and out["phase_latency_z"] == 0
    )


def test_a3_removes_phase_relative_only():
    out = transform_rows([base_row()], "A3_no_phase_relative")[0]["values"]
    assert (
        out["phase"] == "EXECUTION" and out["phase_time_steps"] == 4 and out["phase_latency_z"] == 0
    )


def test_a4_removes_post_event_dynamics():
    out = transform_rows([base_row()], "A4_no_recovery_dynamics")[0]["values"]
    assert out["post_event_error_trend"] == 0 and out["stabilization_signal"] == 0


def test_a6_transforms_lifecycle_block_without_removing_behavior():
    rows = [
        base_row(),
        {
            **base_row(),
            "values": {
                **base_row()["values"],
                "recent_error_rate": 0.2,
                "phase_time_steps": 9,
                "phase_latency_z": -1,
            },
        },
    ]
    out = transform_rows(rows, "A6_phase_permutation", 42)
    assert (
        out[0]["values"]["recent_error_rate"] == 0.8
        and out[1]["values"]["recent_error_rate"] == 0.2
    )
    assert [r["values"]["phase_time_steps"] for r in out] != [4, 9] or [
        r["values"]["phase_latency_z"] for r in out
    ] != [2, -1]


def test_a7_temporal_shuffle_preserves_values_as_a_multiset():
    rows = [base_row() for _ in range(4)]
    before = sorted(r["values"]["recent_error_rate"] for r in rows)
    out = transform_rows(rows, "A7_temporal_shuffle")
    after = sorted(r["values"]["recent_error_rate"] for r in out)
    assert before == after
