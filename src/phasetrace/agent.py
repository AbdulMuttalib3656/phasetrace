from __future__ import annotations

import hashlib
import json
import re
import time
import uuid

from .config import settings
from .execution import LocalWorkspaceExecutor
from .lifecycle import LifecycleEngine
from .providers import GroqProvider, MockProvider
from .schemas import TrajectoryEvent

SYSTEM_PROMPT_VERSION = "1.0.0"
SYSTEM = """You are a constrained software-engineering benchmark agent. Use only supplied tools. Return exactly one JSON object with keys action, tool, arguments, rationale. Do not claim success without tool evidence. Work toward the task objective and verify it."""


class AgentRunner:
    def __init__(
        self, provider, store, workspace, max_steps=40, executor=None, benchmark_version="1.0.0"
    ):
        self.provider = provider
        self.store = store
        self.workspace = workspace
        self.max_steps = max_steps
        self.executor = executor or LocalWorkspaceExecutor()
        self.benchmark_version = benchmark_version

    def _parse(self, text):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("model did not return JSON")
        return json.loads(m.group(0))

    def decide(self, context: str) -> dict:
        """Get and validate one structured agent decision from the configured provider."""
        action = self._parse(self.provider.complete(SYSTEM, context))
        if not isinstance(action, dict):
            raise ValueError("model decision must be an object")
        if not action.get("tool"):
            raise ValueError("model decision missing tool")
        if not isinstance(action.get("arguments", {}), dict):
            raise ValueError("model decision arguments must be an object")
        return action

    def run(self, task):
        mission = str(uuid.uuid4())
        self.workspace.mkdir(parents=True, exist_ok=True)
        provider_name = (
            "GroqProvider"
            if isinstance(self.provider, GroqProvider)
            else "MockProvider"
            if isinstance(self.provider, MockProvider)
            else type(self.provider).__name__
        )
        provenance = "REAL_GROQ" if isinstance(self.provider, GroqProvider) else "MOCK"
        task_definition_digest = hashlib.sha256(
            json.dumps(task.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        execution_mode = "docker" if self.executor.is_isolated else "local"
        metadata = {
            "executor": type(self.executor).__name__,
            "execution_mode": execution_mode,
            "protocol_version": "1.0.0",
            "system_prompt_version": SYSTEM_PROMPT_VERSION,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "docker_image": getattr(self.executor, "image", None),
            "task_version": task.task_version,
            "task_definition_digest": task_definition_digest,
            "benchmark_version": self.benchmark_version,
            "target_definition_version": settings.target_definition_version,
            "feature_version": settings.feature_version,
            "dataset_version": settings.dataset_version,
            "recovery_horizon_steps": settings.recovery_horizon_steps,
            "prediction_offsets": list(settings.prediction_offsets),
            "abnormal_event_version": settings.abnormal_event_version,
            "lifecycle_version": settings.lifecycle_version,
            "provider": provider_name,
            "provider_model": getattr(self.provider, "model", "mock"),
        }
        self.store.start_run(
            mission,
            task.task_id,
            provider_name,
            getattr(self.provider, "model", "mock"),
            metadata=metadata,
            execution_mode=execution_mode,
            data_provenance=provenance,
            benchmark_version=self.benchmark_version,
        )
        life = LifecycleEngine()
        events = []
        context = f"Task: {task.description}\nSuccess criteria: {task.success_criteria}"
        try:
            for step in range(self.max_steps):
                t = time.perf_counter()
                try:
                    action = self.decide(context + "\nChoose the next tool action.")
                    tool = action.get("tool")
                    args = action.get("arguments", {})
                    if tool not in task.allowed_tools:
                        raise PermissionError(f"tool not allowed for task: {tool}")
                    result = self.executor.execute(
                        self.workspace, tool, args, timeout=min(30, task.timeout_seconds)
                    )
                    ok = (
                        result.get("returncode", 0) == 0
                        if tool in {"run_command", "run_tests"}
                        else "error" not in result
                    )
                    et = (
                        "test_failure"
                        if tool in {"run_command", "run_tests"} and not ok
                        else "test_run"
                        if tool == "run_tests"
                        else "tool_error"
                        if not ok
                        else "tool_call"
                    )
                    obs = json.dumps(result)[:12000]
                    phase = life.observe(step, et, ok)
                    e = TrajectoryEvent(
                        mission_id=mission,
                        task_id=task.task_id,
                        step_index=step,
                        phase=phase,
                        event_type=et,
                        agent_action=action.get("action"),
                        tool_name=tool,
                        tool_input_metadata={"keys": list(args.keys())},
                        tool_output_metadata={"returncode": result.get("returncode")},
                        execution_latency_ms=(time.perf_counter() - t) * 1000,
                        success=ok,
                        error_code=None if ok else "TOOL_FAILURE",
                        observation=obs,
                        state_context={"rationale": action.get("rationale", "")},
                    )
                except Exception as ex:
                    phase = life.observe(step, "tool_error", False)
                    e = TrajectoryEvent(
                        mission_id=mission,
                        task_id=task.task_id,
                        step_index=step,
                        phase=phase,
                        event_type="tool_error",
                        success=False,
                        error_code=type(ex).__name__,
                        observation=str(ex),
                    )
                self.store.add_event(e)
                events.append(e)
                context += "\nLast result: " + (e.observation or "")
                if e.event_type == "verification" and e.success:
                    break
        finally:
            self.store.finish_run(mission, "completed")
        return mission, events
