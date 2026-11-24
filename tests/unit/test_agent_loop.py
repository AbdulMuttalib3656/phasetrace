import json
import shutil

import httpx
import pytest

from phasetrace.agent import AgentHooks, AgentRunner, StopMission, parse_decision
from phasetrace.benchmark import load_tasks
from phasetrace.config import ROOT
from phasetrace.providers import (
    GroqProvider,
    LLMProvider,
    ProviderError,
    ReferenceProvider,
    tool_definitions,
)


class Scripted(LLMProvider):
    def __init__(self, decisions):
        self.decisions, self.prompts = list(decisions), []

    def complete(self, system, user):
        self.prompts.append(user)
        return json.dumps(
            self.decisions.pop(0) if self.decisions else {"tool": "finish", "arguments": {}}
        )


def task(task_id="PYFIX-001"):
    return next(t for t in load_tasks() if t.task_id == task_id)


def workspace(tmp_path, task_id="PYFIX-001"):
    shutil.copytree(ROOT / "benchmark/tasks/fixtures" / task_id, tmp_path, dirs_exist_ok=True)
    return tmp_path


def test_parse_decision_extracts_first_object():
    assert parse_decision('thinking... {"tool": "run_tests"} trailing {"x": 1}') == {
        "tool": "run_tests"
    }
    with pytest.raises(ValueError):
        parse_decision("no json here")


def test_runner_stops_after_verified_success(tmp_path, store):
    provider = ReferenceProvider("PYFIX-001")
    _, events = AgentRunner(provider, store, workspace(tmp_path), max_steps=20).run(task())
    assert events[-1].event_type == "test_run" and events[-1].success
    assert len(events) <= 7


def test_finish_action_ends_run(tmp_path, store):
    provider = Scripted([{"tool": "finish", "arguments": {"summary": "nothing to do"}}])
    _, events = AgentRunner(provider, store, workspace(tmp_path), max_steps=5).run(task())
    assert [e.event_type for e in events] == ["agent_start", "agent_finish"]


def test_prompt_history_is_bounded(tmp_path, store):
    provider = Scripted([{"tool": "list_files", "arguments": {}}] * 30)
    runner = AgentRunner(provider, store, workspace(tmp_path), max_steps=30, history_steps=4)
    runner.run(task())
    assert max(len(p) for p in provider.prompts) < 12_000
    assert provider.prompts[-1].count("[step ") == 4


def test_disallowed_tool_is_recorded_as_tool_error(tmp_path, store):
    provider = Scripted([{"tool": "run_command", "arguments": {"command": "python -V"}}])
    _, events = AgentRunner(provider, store, workspace(tmp_path), max_steps=1).run(task())
    assert events[-1].event_type == "tool_error" and "not allowed" in events[-1].observation


def test_hooks_receive_abnormal_events_and_can_stop(tmp_path, store):
    class StopOnFailure(AgentHooks):
        seen = []

        def on_abnormal(self, runner, event):
            self.seen.append(event.event_type)
            raise StopMission()

    hooks = StopOnFailure()
    runner = AgentRunner(ReferenceProvider("PYFIX-001"), store, workspace(tmp_path), max_steps=10)
    with pytest.raises(StopMission):
        runner.run(task(), hooks=hooks)
    assert hooks.seen == ["test_failure"]
    run = store.query("SELECT status FROM benchmark_runs WHERE mission_id=?", (runner.mission_id,))
    assert run[0]["status"] == "stopped"


def test_tool_definitions_follow_task_permissions():
    names = {t["function"]["name"] for t in tool_definitions(["read_file", "run_tests"])}
    assert names == {"read_file", "run_tests", "finish"}


_REAL_CLIENT = httpx.Client


def _groq_with(responses):
    calls = iter(responses)

    def handler(request):
        status, body = next(calls)
        return httpx.Response(status, json=body)

    provider = GroqProvider(api_key="test-key", model="test-model", retries=3)

    def client_factory(*args, **kwargs):
        return _REAL_CLIENT(transport=httpx.MockTransport(handler), **kwargs)

    return provider, client_factory


def test_groq_tool_call_is_parsed(monkeypatch):
    message = {
        "content": "Run the tests first.",
        "tool_calls": [{"function": {"name": "run_tests", "arguments": "{}"}}],
    }
    provider, factory = _groq_with([(200, {"choices": [{"message": message}]})])
    monkeypatch.setattr(httpx, "Client", factory)
    decision = provider.decide("system", "user", tool_definitions(["run_tests"]))
    assert decision == {
        "action": "run_tests",
        "tool": "run_tests",
        "arguments": {},
        "rationale": "Run the tests first.",
    }


def test_groq_resamples_malformed_call_then_fails_fast_on_config_error(monkeypatch):
    bad_call = (400, {"error": {"code": "tool_use_failed", "message": "bad"}})
    good = (
        200,
        {
            "choices": [
                {"message": {"tool_calls": [{"function": {"name": "finish", "arguments": "{}"}}]}}
            ]
        },
    )
    provider, factory = _groq_with([bad_call, good])
    monkeypatch.setattr(httpx, "Client", factory)
    assert provider.decide("s", "u", [])["tool"] == "finish"

    provider, factory = _groq_with(
        [(404, {"error": {"code": "model_not_found", "message": "gone"}})]
    )
    monkeypatch.setattr(httpx, "Client", factory)
    with pytest.raises(ProviderError, match="404"):
        provider.decide("s", "u", [])
