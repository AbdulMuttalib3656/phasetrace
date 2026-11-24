import time

import pytest
from fastapi.testclient import TestClient

from phasetrace.api import RateLimiter, app

client = TestClient(app)


def run_demo(task="PYFIX-001", policy="CHANGE_STRATEGY", until=("completed", "failed", "stopped")):
    mission = client.post(
        "/api/v1/missions", json={"task_id": task, "mode": "demo", "policy": policy}
    ).json()["mission"]
    client.post(f"/api/v1/missions/{mission['mission_id']}/start")
    deadline = time.time() + 30
    while time.time() < deadline:
        detail = client.get(f"/api/v1/missions/{mission['mission_id']}").json()
        if detail["mission"]["status"] in until:
            return detail
        time.sleep(0.1)
    raise AssertionError(f"mission did not reach {until}")


def test_api_key_protects_every_data_endpoint(monkeypatch):
    monkeypatch.setenv("PHASETRACE_API_KEY", "s3cret")
    assert client.get("/api/v1/missions").status_code == 401
    assert client.get("/api/v1/tasks").status_code == 401
    assert client.get("/runs").status_code == 401
    assert client.get("/api/v1/missions", headers={"X-API-Key": "wrong"}).status_code == 401
    assert (
        client.get("/api/v1/missions", headers={"Authorization": "Bearer s3cret"}).status_code
        == 200
    )
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["auth_required"] is True
    assert client.get("/").status_code == 200


def test_rate_limiter_rejects_bursts():
    limiter = RateLimiter(per_minute=2)

    class Req:
        client = type("C", (), {"host": "1.2.3.4"})()

    limiter(Req())
    limiter(Req())
    with pytest.raises(Exception) as exc:
        limiter(Req())
    assert getattr(exc.value, "status_code", None) == 429


def test_security_headers_present():
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


def test_demo_mission_records_full_evidence_chain():
    detail = run_demo()
    assert detail["mission"]["status"] == "completed"
    events = detail["events"]
    steps = [e["step_index"] for e in events]
    assert steps == sorted(steps) and len(steps) == len(set(steps)), "step indices must be unique"
    failure = next(e for e in events if e["event_type"] == "test_failure")
    recommendation = next(e for e in events if e["event_type"] == "intervention_recommendation")
    assert recommendation["step_index"] == failure["step_index"] + 1
    prediction = detail["runtime_predictions"][0]
    assert prediction["step_index"] == recommendation["step_index"]
    evaluation = detail["evaluations"][0]
    assert evaluation["success"] == 1 and evaluation["tests_passed"] >= 1
    assert detail["episodes"] and all(e["data_provenance"] == "DEMO" for e in detail["episodes"])
    assert detail["task"]["task_id"] == "PYFIX-001"


def test_every_task_with_reference_repair_completes_in_demo_mode():
    tasks = [t["task_id"] for t in client.get("/api/v1/tasks").json()]
    for task in tasks:
        detail = run_demo(task, policy="CONTINUE")
        assert detail["mission"]["status"] == "completed", (task, detail["config"].get("error"))
        assert any(e["event_type"] == "test_failure" for e in detail["events"]), task


def test_stop_policy_still_runs_independent_evaluation():
    detail = run_demo("CONFIG-001", policy="STOP", until=("stopped",))
    assert detail["evaluations"] and detail["evaluations"][0]["success"] == 0


def test_terminal_missions_reject_restart_and_intervention():
    detail = run_demo()
    mid = detail["mission"]["mission_id"]
    assert client.post(f"/api/v1/missions/{mid}/start").status_code == 409
    response = client.post(f"/api/v1/missions/{mid}/intervene", json={"action": "CONTINUE"})
    assert response.status_code == 409


def test_operator_can_stop_a_mission_awaiting_user():
    detail = run_demo("API-001", policy="ASK_USER", until=("awaiting_user",))
    mid = detail["mission"]["mission_id"]
    assert client.post(f"/api/v1/missions/{mid}/stop").status_code == 200
    deadline = time.time() + 15
    while time.time() < deadline:
        status = client.get(f"/api/v1/missions/{mid}").json()["mission"]["status"]
        if status == "stopped":
            break
        time.sleep(0.1)
    assert status == "stopped"


def test_export_and_delete_mission():
    mid = run_demo()["mission"]["mission_id"]
    export = client.get(f"/api/v1/missions/{mid}/export")
    assert export.status_code == 200
    assert "attachment" in export.headers["content-disposition"]
    assert export.json()["mission"]["mission_id"] == mid
    assert client.delete(f"/api/v1/missions/{mid}").status_code == 204
    assert client.get(f"/api/v1/missions/{mid}").status_code == 404
    assert client.delete(f"/api/v1/missions/{mid}").status_code == 404


def test_mission_list_supports_pagination_and_filter():
    run_demo()
    page = client.get("/api/v1/missions?limit=1").json()
    assert len(page) == 1
    completed = client.get("/api/v1/missions?status=completed").json()
    assert completed and all(m["status"] == "completed" for m in completed)


def test_live_mode_is_refused_without_provider_configuration():
    response = client.post("/api/v1/missions", json={"task_id": "PYFIX-001", "mode": "live"})
    assert response.status_code == 400
    assert "Live mode unavailable" in response.json()["detail"]
    assert client.get("/health").json()["live"]["available"] is False


def test_invalid_mode_and_policy_rejected():
    assert (
        client.post("/api/v1/missions", json={"task_id": "PYFIX-001", "mode": "x"}).status_code
        == 400
    )
    assert (
        client.post("/api/v1/missions", json={"task_id": "PYFIX-001", "policy": "NOPE"}).status_code
        == 400
    )


def test_research_status_reports_sufficiency_gates():
    data = client.get("/api/v1/research/status").json()
    assert data["sufficiency"]["eligible"] is False
    assert data["requirements"]["task_groups"] >= 1
    assert data["latest_experiment"] is None


def test_reliability_summary_includes_agreement():
    run_demo()
    summary = client.get("/api/v1/reliability/summary").json()
    assert summary["evaluated"] >= 1
    assert "labelled" in summary["prediction_agreement"]


def test_adapter_recommends_continue_when_recovery_predicted():
    sid = client.post("/api/v1/adapter/sessions", json={"metadata": {"policy": "STOP"}}).json()[
        "session_id"
    ]
    for step in range(4):
        client.post(
            "/api/v1/adapter/events",
            json={
                "session_id": sid,
                "event": {
                    "step_index": step,
                    "phase": "EXECUTION",
                    "event_type": "tool_call",
                    "success": True,
                },
            },
        )
    reply = client.post(
        "/api/v1/adapter/events",
        json={
            "session_id": sid,
            "event": {
                "step_index": 4,
                "phase": "VERIFICATION",
                "event_type": "test_failure",
                "success": False,
            },
        },
    ).json()
    expected = "STOP" if reply["prediction"]["predicted_outcome"] == "escalation" else "CONTINUE"
    assert reply["intervention_recommendation"] == expected
