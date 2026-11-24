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


class GroqProvider(LLMProvider):
    def __init__(self, api_key: str | None = None, model: str | None = None, retries: int = 4):
        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.groq_model
        self.retries = retries
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is required for real Groq execution")
        if not self.model:
            raise RuntimeError("GROQ_MODEL is required")

    def complete(self, system: str, user: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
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
            if response.status_code >= 400:
                raise ProviderError(
                    f"Groq request rejected: HTTP {response.status_code} {_error_message(response)}"
                )
            content = response.json().get("choices", [{}])[0].get("message", {}).get("content")
            if not isinstance(content, str) or not content.strip():
                last_error = "empty completion"
                continue
            return content
        raise ProviderError(f"Groq provider failed after {self.retries} attempts: {last_error}")


def _retry_delay(response: httpx.Response, attempt: int) -> float:
    header = response.headers.get("retry-after")
    try:
        return min(float(header), 30.0) if header else min(2**attempt, 20)
    except ValueError:
        return min(2**attempt, 20)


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
