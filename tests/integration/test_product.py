import time

from fastapi.testclient import TestClient

from phasetrace.api import app

client = TestClient(app)


def wait_done(mid, timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        d = client.get("/api/v1/missions/" + mid).json()
        if d["mission"]["status"] in {"completed", "failed", "stopped", "awaiting_user"}:
            return d
        time.sleep(0.1)
    return d


def test_product_demo_end_to_end():
    r = client.post(
        "/api/v1/missions",
        json={"task_id": "PYFIX-001", "mode": "demo", "policy": "CHANGE_STRATEGY"},
    )
    assert r.status_code == 200
    mid = r.json()["mission"]["mission_id"]
    assert client.post(f"/api/v1/missions/{mid}/start").status_code == 200
    d = wait_done(mid)
    assert d["mission"]["status"] == "completed"
    assert any(e["event_type"] == "test_failure" for e in d["events"])
    assert d["evaluations"] and d["evaluations"][0]["success"] == 1
    assert d["predictions"]
    assert d["interventions"]


def test_product_policy_ask_user_is_visible():
    mid = client.post(
        "/api/v1/missions", json={"task_id": "PYFIX-001", "mode": "demo", "policy": "ASK_USER"}
    ).json()["mission"]["mission_id"]
    client.post(f"/api/v1/missions/{mid}/start")
    d = wait_done(mid)
    assert d["mission"]["status"] == "awaiting_user"
    assert (
        client.post(
            f"/api/v1/missions/{mid}/intervene", json={"action": "ASK_USER", "approved": True}
        ).status_code
        == 200
    )


def test_product_endpoints_are_real():
    assert client.get("/api/v1/tasks").status_code == 200
    assert client.get("/api/v1/reliability/summary").status_code == 200


def test_free_form_mission_description_matches_task():
    r = client.post(
        "/api/v1/missions",
        json={
            "mission_text": "Fix failing test in name normalization utility",
            "mode": "demo",
            "policy": "CHANGE_STRATEGY",
        },
    )
    assert r.status_code == 200
    m = r.json()["mission"]
    assert m["task_id"] == "PYFIX-001"


def test_stop_policy_stops_mission():
    mid = client.post(
        "/api/v1/missions", json={"task_id": "CONFIG-001", "mode": "demo", "policy": "STOP"}
    ).json()["mission"]["mission_id"]
    client.post(f"/api/v1/missions/{mid}/start")
    d = wait_done(mid)
    assert d["mission"]["status"] == "stopped"


def test_unsupported_mission_description_fails_truthfully():
    r = client.post(
        "/api/v1/missions",
        json={"mission_text": "Arbitrary cooking recipe execution", "mode": "demo"},
    )
    assert r.status_code == 400
    assert "supported" in r.json()["detail"].lower()
