import os

from fastapi.testclient import TestClient

from phasetrace.api import app

client = TestClient(app)


def test_adapter_roundtrip():
    s = client.post(
        "/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-001", "metadata": {"source": "test"}}
    )
    assert s.status_code == 200
    sid = s.json()["session_id"]
    e = client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 1,
                "phase": "EXECUTION",
                "event_type": "tool_call",
                "tool_name": "external_tool",
                "success": True,
            },
        },
    )
    assert e.status_code == 200
    c = client.post(
        f"/api/v1/adapter/sessions/{sid}/complete",
        json={
            "execution_status": "completed",
            "evidence": {"exit_reason": "agent reported done", "last_step": 1},
        },
    )
    assert c.status_code == 200 and c.json()["status"] == "completed"
    assert c.json()["evaluation"] == "not_provided_by_adapter"
    assert client.get(f"/api/v1/missions/{sid}").status_code == 200


def test_adapter_rejects_invalid_event():
    s = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-002"})
    sid = s.json()["session_id"]
    r = client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {"step_index": "not-an-int", "phase": "BAD", "event_type": "x"},
        },
    )
    assert r.status_code == 422


def test_adapter_abnormal_event_produces_prediction():
    sid = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-003"}).json()[
        "session_id"
    ]
    r = client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 3,
                "phase": "RECOVERY",
                "event_type": "test_failure",
                "success": False,
            },
        },
    )
    assert r.status_code == 200
    d = client.get("/api/v1/missions/" + sid).json()
    assert (
        d["runtime_predictions"]
        and d["runtime_predictions"][0]["predicted_outcome"] == "escalation"
    )


def test_adapter_completion_requires_explicit_report():
    sid = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-004"}).json()[
        "session_id"
    ]
    assert client.post(f"/api/v1/adapter/sessions/{sid}/complete").status_code == 422
    assert (
        client.post(
            f"/api/v1/adapter/sessions/{sid}/complete",
            json={"execution_status": "completed", "evidence": {"reason": "done"}},
        ).status_code
        == 400
    )


def test_adapter_completion_does_not_accept_arbitrary_status_or_claim_evaluation():
    sid = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-005"}).json()[
        "session_id"
    ]
    client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 0,
                "phase": "EXECUTION",
                "event_type": "external_action",
                "success": True,
            },
        },
    )
    assert (
        client.post(
            f"/api/v1/adapter/sessions/{sid}/complete",
            json={"execution_status": "success", "evidence": {"done": True}},
        ).status_code
        == 422
    )
    r = client.post(
        f"/api/v1/adapter/sessions/{sid}/complete",
        json={"execution_status": "completed", "evidence": {"done": True}},
    )
    assert r.status_code == 200 and r.json()["evaluation"] == "not_provided_by_adapter"


def test_adapter_rejects_events_after_terminal_state():
    sid = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-006"}).json()[
        "session_id"
    ]
    client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 0,
                "phase": "EXECUTION",
                "event_type": "tool_call",
                "success": True,
            },
        },
    )
    client.post(
        f"/api/v1/adapter/sessions/{sid}/complete",
        json={"execution_status": "completed", "evidence": {"done": True}},
    )
    r = client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 1,
                "phase": "EXECUTION",
                "event_type": "tool_call",
                "success": True,
            },
        },
    )
    assert r.status_code == 409


def test_adapter_auth_enforced_when_configured():
    os.environ["PHASETRACE_API_KEY"] = "test-token-xyz"
    try:
        # Without token -> 401
        r_unauth = client.post("/api/v1/adapter/sessions", json={"task_id": "EXTERNAL-AUTH"})
        assert r_unauth.status_code == 401
        # With Bearer token -> 200
        r_auth = client.post(
            "/api/v1/adapter/sessions",
            json={"task_id": "EXTERNAL-AUTH"},
            headers={"Authorization": "Bearer test-token-xyz"},
        )
        assert r_auth.status_code == 200
    finally:
        os.environ.pop("PHASETRACE_API_KEY", None)
