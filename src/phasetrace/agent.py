"""The agent loop: decide -> act in the sandbox -> observe -> (assess / intervene).

``AgentRunner`` is shared by benchmark collection, DEMO reference runs and LIVE
Groq missions. The only difference between them is the decision provider and the
optional ``AgentHooks`` that let the mission controller pause, stop or redirect
the agent when PHASETRACE detects abnormal behaviour.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

from .abnormal import DIRECT_ABNORMAL_TYPES
from .config import settings
from .execution import LocalWorkspaceExecutor, WorkspaceExecutor
from .lifecycle import LifecycleEngine
from .providers import (
    GroqProvider,
    LLMProvider,
    MockProvider,
    ProviderError,
    ReferenceProvider,
    tool_definitions,
)
from .schemas import Phase, TaskSpec, TrajectoryEvent

SYSTEM_PROMPT_VERSION = "2.0.0"
SYSTEM = """You are a careful software-engineering agent working inside an isolated task workspace.

Each turn, take exactly one action by calling one tool. Providers without native tool calling
reply with one JSON object: {"action": "...", "tool": "...", "arguments": {...}, "rationale": "..."}

Tools:
- list_files      arguments: {}
- read_file       arguments: {"path": "<relative path>"}
- write_file      arguments: {"path": "<relative path>", "content": "<complete new file content>"}
- run_tests       arguments: {}
- run_command     arguments: {"command": "<single command, no shell operators>"} (only if allowed)
- finish          arguments: {"summary": "<what was done>"}

Rules: only use the allowed tools listed in the task. write_file replaces the whole file.
Never claim success without evidence; run the tests after every change. Do not edit test files
to make them pass. Call finish only after the tests pass."""

PROMPT_RESULT_CHARS_RECENT = 4000
PROMPT_RESULT_CHARS_OLDER = 600
SUCCESS_TOOLS = {"run_tests", "run_command"}


class StopMission(Exception):
    """Raised by hooks to end a mission immediately (STOP policy or user stop)."""


class AgentHooks:
    """Extension points used by the mission controller. Defaults do nothing."""

    def before_step(self, runner: AgentRunner) -> str | None:
        """Called before each decision; may raise StopMission or return guidance."""
        return None

    def on_abnormal(self, runner: AgentRunner, event: TrajectoryEvent) -> str | None:
        """Called when an abnormal event is observed; may raise StopMission or return guidance."""
        return None


def provenance_for(provider: LLMProvider) -> tuple[str, str]:
    """Return (provider_name, data_provenance) for a decision provider."""
    if isinstance(provider, GroqProvider):
        return "GroqProvider", "REAL_GROQ"
    if isinstance(provider, ReferenceProvider):
        return "ReferenceProvider", "DEMO"
    if isinstance(provider, MockProvider):
        return "MockProvider", "MOCK"
    return type(provider).__name__, "MOCK"


def parse_decision(text: str) -> dict:
    """Extract the first JSON object from model output."""
    decoder = json.JSONDecoder()
    for start, char in enumerate(text):
        if char != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise ValueError("model did not return a JSON object")


class AgentRunner:
    def __init__(
        self,
        provider: LLMProvider,
        store,
        workspace: Path,
        max_steps: int = 40,
        executor: WorkspaceExecutor | None = None,
        benchmark_version: str = "1.0.0",
        history_steps: int | None = None,
    ):
        self.provider = provider
        self.store = store
        self.workspace = workspace
        self.max_steps = max_steps
        self.executor = executor or LocalWorkspaceExecutor()
        self.benchmark_version = benchmark_version
        self.history_steps = history_steps or settings.agent_history_steps
        self.mission_id = ""
        self.task: TaskSpec | None = None
        self.events: list[TrajectoryEvent] = []
        self.guidance: list[str] = []
        self.lifecycle = LifecycleEngine()
        self._step = 0
        self._history: list[dict] = []

    # ------------------------------------------------------------------ decisions
    def decide(self, context: str) -> dict:
        """Get and validate one structured decision from the provider."""
        if hasattr(self.provider, "decide") and self.task is not None:
            tools = tool_definitions(self.task.allowed_tools)
            action = self.provider.decide(SYSTEM, context, tools)
        else:
            action = parse_decision(self.provider.complete(SYSTEM, context))
        if not action.get("tool"):
            raise ValueError("model decision missing tool")
        if not isinstance(action.get("arguments", {}), dict):
            raise ValueError("model decision arguments must be an object")
        return action

    def build_prompt(self) -> str:
        task = self.task
        lines = [
            f"Task ({task.task_id}): {task.description}",
            "Success criteria: " + "; ".join(task.success_criteria),
            "Allowed tools: " + ", ".join([*task.allowed_tools, "finish"]),
        ]
        if self.guidance:
            lines.append("Guidance from the PHASETRACE reliability controller / operator:")
            lines.extend(f"- {g}" for g in self.guidance[-5:])
        recent = self._history[-self.history_steps :]
        if recent:
            lines.append(f"Most recent {len(recent)} step(s):")
            for i, item in enumerate(recent):
                limit = (
                    PROMPT_RESULT_CHARS_RECENT
                    if i >= len(recent) - 2
                    else PROMPT_RESULT_CHARS_OLDER
                )
                result = item["result"]
                if len(result) > limit:
                    result = result[:limit] + " ...[truncated]"
                lines.append(
                    f"[step {item['step']}] tool={item['tool']} args={item['args']} "
                    f"ok={item['ok']}\n{result}"
                )
        else:
            lines.append("No actions taken yet.")
        lines.append("Choose the next action. Reply with one JSON object only.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ events
    def emit(self, event_type: str, *, phase: Phase | None = None, **fields) -> TrajectoryEvent:
        """Record one trajectory event at the next step index."""
        step = self._step
        if phase is None:
            phase = self.lifecycle.observe(step, event_type, fields.get("success"))
        else:
            self.lifecycle.enter(phase, step)
        event = TrajectoryEvent(
            mission_id=self.mission_id,
            task_id=self.task.task_id,
            step_index=step,
            phase=phase,
            event_type=event_type,
            **fields,
        )
        self.store.add_event(event)
        self.events.append(event)
        self._step += 1
        return event

    def _act(self, action: dict) -> TrajectoryEvent:
        task = self.task
        tool, args = action.get("tool"), action.get("arguments") or {}
        started = time.perf_counter()
        if tool not in task.allowed_tools:
            raise PermissionError(f"tool not allowed for task: {tool}")
        result = self.executor.execute(
            self.workspace, tool, args, timeout=min(60, task.timeout_seconds)
        )
        if tool in SUCCESS_TOOLS:
            ok = result.get("returncode", 1) == 0
        else:
            ok = "error" not in result and result.get("returncode", 0) == 0
        if tool in SUCCESS_TOOLS and not ok:
            event_type = "test_failure"
        elif tool == "run_tests":
            event_type = "test_run"
        else:
            event_type = "tool_call" if ok else "tool_error"
        observation = json.dumps(result)[:12000]
        self._history.append(
            {
                "step": self._step,
                "tool": tool,
                "args": _summarise_args(args),
                "ok": ok,
                "result": observation,
            }
        )
        return self.emit(
            event_type,
            agent_action=action.get("action"),
            tool_name=tool,
            tool_input_metadata={"keys": sorted(args.keys())},
            tool_output_metadata={"returncode": result.get("returncode")},
            execution_latency_ms=(time.perf_counter() - started) * 1000,
            success=ok,
            error_code=None if ok else "TOOL_FAILURE",
            observation=observation,
            state_context={"rationale": str(action.get("rationale", ""))[:500]},
        )

    # ------------------------------------------------------------------ main loop
    def run(
        self,
        task: TaskSpec,
        *,
        mission_id: str | None = None,
        hooks: AgentHooks | None = None,
        metadata: dict | None = None,
    ) -> tuple[str, list[TrajectoryEvent]]:
        """Run the agent until verified success, ``finish``, stop, or ``max_steps``.

        Returns ``(mission_id, events)``. Raises ``StopMission`` if a hook stopped the run.
        """
        hooks = hooks or AgentHooks()
        self.task = task
        self.mission_id = mission_id or str(uuid.uuid4())
        self.workspace.mkdir(parents=True, exist_ok=True)
        self._start_run(metadata or {})
        status = "completed"
        try:
            self.emit("agent_start", phase="PLANNING", observation=task.description)
            for _ in range(self.max_steps):
                guidance = hooks.before_step(self)
                if guidance:
                    self.guidance.append(guidance)
                try:
                    action = self.decide(self.build_prompt())
                    if action.get("tool") == "finish":
                        summary = str((action.get("arguments") or {}).get("summary", ""))[:2000]
                        self.emit("agent_finish", agent_action="finish", observation=summary)
                        break
                    event = self._act(action)
                except (StopMission, ProviderError):
                    raise  # control flow / infrastructure failure, not agent behaviour
                except Exception as ex:
                    event = self.emit(
                        "tool_error",
                        success=False,
                        error_code=type(ex).__name__,
                        observation=str(ex)[:2000],
                    )
                    self._history.append(
                        {
                            "step": event.step_index,
                            "tool": "?",
                            "args": "",
                            "ok": False,
                            "result": str(ex)[:500],
                        }
                    )
                if event.event_type in DIRECT_ABNORMAL_TYPES:
                    guidance = hooks.on_abnormal(self, event)
                    if guidance:
                        self.guidance.append(guidance)
                elif event.event_type == "test_run" and event.success:
                    break  # task verified by the visible tests
        except StopMission:
            status = "stopped"
            raise
        except Exception:
            status = "failed"
            raise
        finally:
            self.store.finish_run(self.mission_id, status)
        return self.mission_id, self.events

    def _start_run(self, extra: dict) -> None:
        task = self.task
        provider_name, provenance = provenance_for(self.provider)
        digest = hashlib.sha256(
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
            "task_definition_digest": digest,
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
            **extra,
        }
        self.store.start_run(
            self.mission_id,
            task.task_id,
            provider_name,
            getattr(self.provider, "model", "mock"),
            metadata=metadata,
            execution_mode=execution_mode,
            data_provenance=provenance,
            benchmark_version=self.benchmark_version,
        )


def _summarise_args(args: dict) -> str:
    """Compact, prompt-safe rendering of tool arguments (file contents are elided)."""
    shown = {}
    for key, value in args.items():
        text = str(value)
        shown[key] = text if len(text) <= 120 else f"<{len(text)} chars>"
    return json.dumps(shown)
