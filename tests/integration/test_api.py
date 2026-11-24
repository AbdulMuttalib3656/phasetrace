from fastapi.testclient import TestClient

from phasetrace.api import app


def test_health_endpoint():
    r = TestClient(app).get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_unknown_run_404():
    assert TestClient(app).get("/runs/not-found").status_code == 404


def test_health_does_not_expose_database_path():
    payload = TestClient(app).get("/health").json()
    assert "database" not in payload
