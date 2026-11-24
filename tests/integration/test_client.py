import httpx
import pytest
from fastapi.testclient import TestClient

from phasetrace.api import app
from phasetrace.client import PhaseTraceClient, PhaseTraceError


@pytest.fixture
def client():
    test_client = TestClient(app)
    sdk = PhaseTraceClient("http://testserver")
    sdk._http = test_client  # route SDK calls through the in-process ASGI app
    return sdk


def test_sdk_session_roundtrip(client):
    session = client.start_session("SDK-TASK", policy="ASK_USER")
    assert session.policy == "ASK_USER"
    session.event(step_index=0, phase="EXECUTION", event_type="tool_call", success=True)
    reply = session.event(
        step_index=1, phase="VERIFICATION", event_type="test_failure", success=False
    )
    assert reply["abnormal"] and 0 < reply["prediction"]["probability_escalation"] < 1
    done = session.complete("completed", evidence={"tests": "ok"})
    assert done["evaluation"] == "not_provided_by_adapter"
    assert session.detail()["mission"]["status"] == "completed"


def test_sdk_raises_typed_errors(client):
    session = client.start_session("SDK-TASK-2")
    with pytest.raises(PhaseTraceError) as exc:
        session.complete("completed", evidence={"x": 1})
    assert exc.value.status_code == 400
    with pytest.raises(ValueError):
        session.event(step_index=0, phase="NOT-A-PHASE", event_type="x")


def test_sdk_sends_api_key():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json={"status": "ok"})

    PhaseTraceClient("http://x", api_key="k1", transport=httpx.MockTransport(handler)).health()
    assert seen["auth"] == "Bearer k1"
