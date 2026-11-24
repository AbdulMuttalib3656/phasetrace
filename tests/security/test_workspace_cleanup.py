import time

from fastapi.testclient import TestClient

from phasetrace.api import app
from phasetrace.config import settings


def test_mission_workspace_is_removed_after_completion():
    client = TestClient(app)
    before = set(settings.workspace_dir.glob("*")) if settings.workspace_dir.exists() else set()
    mission = client.post(
        "/api/v1/missions", json={"task_id": "PYFIX-001", "mode": "demo", "policy": "CONTINUE"}
    ).json()["mission"]
    client.post(f"/api/v1/missions/{mission['mission_id']}/start")
    deadline = time.time() + 30
    while time.time() < deadline:
        status = client.get(f"/api/v1/missions/{mission['mission_id']}").json()["mission"]["status"]
        if status in {"completed", "failed"}:
            break
        time.sleep(0.1)
    assert status == "completed"
    after = set(settings.workspace_dir.glob("*"))
    assert after <= before, "mission workspace must be cleaned up after a terminal state"
