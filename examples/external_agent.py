"""Connect your own agent to PHASETRACE through the adapter.

This toy agent runs a real test suite in a temporary project, reports every step to
PHASETRACE, and follows the recommended intervention when an abnormal event occurs.

    uvicorn phasetrace.api:app            # in one terminal
    python examples/external_agent.py     # in another

Set PHASETRACE_URL / PHASETRACE_API_KEY if the server is remote or protected.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from phasetrace.client import PhaseTraceClient

BUGGY = "def add(a, b):\n    return a - b\n"
FIXED = "def add(a, b):\n    return a + b\n"
TESTS = "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"


def run_tests(project: Path) -> tuple[bool, str, float]:
    started = time.perf_counter()
    cp = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    return (
        cp.returncode == 0,
        cp.stdout.strip().splitlines()[-1],
        (time.perf_counter() - started) * 1000,
    )


def main() -> None:
    client = PhaseTraceClient(
        os.getenv("PHASETRACE_URL", "http://localhost:8000"), os.getenv("PHASETRACE_API_KEY")
    )
    session = client.start_session("EXAMPLE-CALC", policy="CHANGE_STRATEGY", agent="example-agent")
    print("session", session.session_id)

    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        (project / "calc.py").write_text(BUGGY)
        (project / "test_calc.py").write_text(TESTS)
        session.event(step_index=0, phase="PLANNING", event_type="agent_start", success=True)

        ok, summary, ms = run_tests(project)
        reply = session.event(
            step_index=1,
            phase="VERIFICATION",
            event_type="test_run" if ok else "test_failure",
            tool_name="pytest",
            success=ok,
            observation=summary,
            execution_latency_ms=ms,
        )
        if reply["abnormal"]:
            risk = reply["prediction"]["probability_escalation"]
            print(f"abnormal event: risk={risk:.0%} -> {reply['intervention_recommendation']}")

        (project / "calc.py").write_text(FIXED)
        session.event(
            step_index=2, phase="RECOVERY", event_type="tool_call", tool_name="edit", success=True
        )
        ok, summary, ms = run_tests(project)
        session.event(
            step_index=3,
            phase="VERIFICATION",
            event_type="test_run" if ok else "test_failure",
            tool_name="pytest",
            success=ok,
            observation=summary,
            execution_latency_ms=ms,
        )

    result = session.complete("completed" if ok else "failed", evidence={"final_tests": summary})
    print("completed:", result["status"], "-", result["note"])


if __name__ == "__main__":
    main()
