"""Decision providers for the agent loop.

* ``GroqProvider`` - a real LLM (Groq OpenAI-compatible API).
* ``ReferenceProvider`` - a deterministic reference agent used for DEMO runs. It
  executes a real tool sequence against a fresh workspace (inspect, run the
  failing tests, apply the task's reference repair, verify) so the full
  PHASETRACE pipeline can be demonstrated without an API key. Its data is always
  labelled DEMO and is excluded from research datasets.
* ``MockProvider`` - a trivial provider for tests and smoke checks.
"""

from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod

import httpx

from .config import settings
from .reference import reference_repairs

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce a decision."""


class LLMProvider(ABC):
    model: str = "unknown"

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """Return the raw text of the next decision."""


TOOL_SCHEMAS = {
    "list_files": ("List the files in the task workspace.", {}),
    "read_file": (
        "Read a workspace file.",
        {"path": {"type": "string", "description": "Relative path inside the workspace."}},
    ),
    "write_file": (
        "Replace a workspace file with the complete new content.",
        {
            "path": {"type": "string", "description": "Relative path inside the workspace."},
            "content": {"type": "string", "description": "Complete new file content."},
        },
    ),
    "run_tests": ("Run the visible pytest suite in the workspace.", {}),
    "run_command": (
        "Run a single command (no shell operators) in the workspace.",
        {"command": {"type": "string"}},
    ),
    "finish": (
        "Declare the task complete. Only call after the tests pass.",
        {"summary": {"type": "string", "description": "What was changed and verified."}},
    ),
}


def tool_definitions(allowed: list[str]) -> list[dict]:
    """OpenAI-compatible function definitions for the task's allowed tools plus ``finish``."""
    names = [n for n in TOOL_SCHEMAS if n in allowed or n == "finish"]
    return [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": TOOL_SCHEMAS[name][0],
                "parameters": {
                    "type": "object",
                    "properties": TOOL_SCHEMAS[name][1],
                    "required": list(TOOL_SCHEMAS[name][1]),
                },
            },
        }
        for name in names
    ]


class GroqProvider(LLMProvider):
    """Groq chat completions using native function calling (one tool call per turn)."""

    def __init__(
        self, api_key: str | None = None, model: str | None = None, retries: int | None = None
    ):
        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.groq_model
        self.retries = retries if retries is not None else max(1, settings.provider_retries)
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is required for real Groq execution")
        if not self.model:
            raise RuntimeError("GROQ_MODEL is required")

    def _post(self, payload: dict) -> dict:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        last_error = "unknown error"
        for attempt in range(self.retries):
            try:
                with httpx.Client(timeout=settings.timeout_seconds) as client:
                    response = client.post(GROQ_URL, headers=headers, json=payload)
            except httpx.HTTPError as exc:
                last_error = type(exc).__name__
                time.sleep(min(2**attempt, 20))
                continue
            if response.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {response.status_code}"
                time.sleep(_retry_delay(response, attempt))
                continue
            code = _error_code(response)
            if response.status_code == 400 and code in {"tool_use_failed", "json_validate_failed"}:
                # The model produced a malformed call; sampling again usually succeeds.
                last_error = f"model produced an invalid call ({code})"
                continue
            if response.status_code >= 400:
                raise ProviderError(
                    f"Groq request rejected: HTTP {response.status_code} {_error_message(response)}"
                )
            return response.json().get("choices", [{}])[0].get("message", {})
        raise ProviderError(f"Groq provider failed after {self.retries} attempts: {last_error}")

    def decide(self, system: str, user: str, tools: list[dict]) -> dict:
        """Return a decision ``{action, tool, arguments, rationale}`` via function calling."""
        message = self._post(
            {
                "model": self.model,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens,
                "tools": tools,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        )
        calls = message.get("tool_calls") or []
        if not calls:
            raise ValueError("model did not call a tool")
        function = calls[0].get("function", {})
        try:
            arguments = json.loads(function.get("arguments") or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError("model returned malformed tool arguments") from exc
        rationale = (message.get("content") or message.get("reasoning") or "").strip()
        return {
            "action": function.get("name"),
            "tool": function.get("name"),
            "arguments": arguments if isinstance(arguments, dict) else {},
            "rationale": rationale[:500],
        }

    def complete(self, system: str, user: str) -> str:
        message = self._post(
            {
                "model": self.model,
                "temperature": settings.temperature,
                "max_tokens": settings.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ProviderError("Groq returned an empty completion")
        return content


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    header = response.headers.get("retry-after")
    try:
        return min(float(header), 30.0) if header else min(2**attempt, 20)
    except ValueError:
        return min(2**attempt, 20)


def _error_code(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("code", ""))
    except ValueError:
        return ""


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("error", {}).get("message", ""))[:300]
    except ValueError:
        return ""


class MockProvider(LLMProvider):
    model = "mock"

    def complete(self, system: str, user: str) -> str:
        return json.dumps(
            {
                "action": "inspect",
                "tool": "list_files",
                "arguments": {},
                "rationale": "synthetic testing action",
            }
        )


class ReferenceProvider(LLMProvider):
    """Deterministic reference agent: inspect -> verify (fails) -> repair -> verify -> finish."""

    model = "reference"

    def __init__(self, task_id: str):
        repairs = reference_repairs(task_id)
        if not repairs:
            raise ValueError(f"no reference repair is defined for task {task_id}")
        first = repairs[0][0]
        self._plan = [
            ("inspect", "list_files", {}, "Survey the workspace before acting."),
            ("inspect", "read_file", {"path": first}, f"Read {first} to understand the defect."),
            ("verify", "run_tests", {}, "Establish the failing baseline."),
            *[
                ("repair", "write_file", {"path": path, "content": content}, f"Repair {path}.")
                for path, content in repairs
            ],
            ("verify", "run_tests", {}, "Verify the repair against the visible tests."),
            ("finish", "finish", {"summary": "Visible tests pass after repair."}, "Task complete."),
        ]
        self._index = 0

    def complete(self, system: str, user: str) -> str:
        action, tool, arguments, rationale = self._plan[min(self._index, len(self._plan) - 1)]
        self._index += 1
        return json.dumps(
            {"action": action, "tool": tool, "arguments": arguments, "rationale": rationale}
        )


def get_provider(name: str | None = None) -> LLMProvider:
    return GroqProvider() if (name or settings.provider).lower() == "groq" else MockProvider()
