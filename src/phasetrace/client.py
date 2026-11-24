"""Minimal Python client for the PHASETRACE external-agent adapter.

Example::

    from phasetrace.client import PhaseTraceClient

    client = PhaseTraceClient("http://localhost:8000", api_key="...")
    session = client.start_session("MY-TASK", policy="ASK_USER")
    reply = session.event(step_index=0, phase="EXECUTION", event_type="tool_call", success=True)
    session.complete("completed", evidence={"tests": "12 passed"})
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

PHASES = ("PLANNING", "EXECUTION", "VERIFICATION", "RECOVERY", "COMPLETION")


class PhaseTraceError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class PhaseTraceClient:
    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> PhaseTraceClient:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs) -> dict:
        response = self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except ValueError:
                detail = response.text
            raise PhaseTraceError(response.status_code, str(detail))
        return response.json() if response.content else {}

    def health(self) -> dict:
        return self._request("GET", "/health")

    def start_session(
        self,
        task_id: str,
        *,
        policy: str = "CONTINUE",
        confidence_threshold: float = 0.65,
        **metadata,
    ) -> Session:
        metadata.update({"policy": policy, "confidence_threshold": confidence_threshold})
        data = self._request(
            "POST", "/api/v1/adapter/sessions", json={"task_id": task_id, "metadata": metadata}
        )
        return Session(self, data["session_id"], data["policy"])

    def mission(self, mission_id: str) -> dict:
        return self._request("GET", f"/api/v1/missions/{mission_id}")


@dataclass
class Session:
    client: PhaseTraceClient
    session_id: str
    policy: str

    def event(
        self,
        *,
        step_index: int,
        phase: str,
        event_type: str,
        success: bool | None = None,
        tool_name: str | None = None,
        agent_action: str | None = None,
        error_code: str | None = None,
        observation: str | None = None,
        execution_latency_ms: float | None = None,
    ) -> dict:
        """Record one event. Abnormal events return ``prediction`` and an intervention."""
        if phase not in PHASES:
            raise ValueError(f"phase must be one of {PHASES}")
        event = {
            "step_index": step_index,
            "phase": phase,
            "event_type": event_type,
            "success": success,
            "tool_name": tool_name,
            "agent_action": agent_action,
            "error_code": error_code,
            "observation": observation,
            "execution_latency_ms": execution_latency_ms,
        }
        payload = {
            "session_id": self.session_id,
            "event": {k: v for k, v in event.items() if v is not None},
        }
        return self.client._request("POST", "/api/v1/adapter/events", json=payload)

    def complete(self, execution_status: str, evidence: dict) -> dict:
        return self.client._request(
            "POST",
            f"/api/v1/adapter/sessions/{self.session_id}/complete",
            json={"execution_status": execution_status, "evidence": evidence},
        )

    def detail(self) -> dict:
        return self.client.mission(self.session_id)
