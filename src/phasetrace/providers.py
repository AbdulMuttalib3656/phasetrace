from __future__ import annotations

import json
import time
from abc import ABC, abstractmethod

import httpx

from .config import settings


class LLMProvider(ABC):
    @abstractmethod
    def complete(self, system: str, user: str) -> str: ...


class GroqProvider(LLMProvider):
    def __init__(self, api_key=None, model=None):
        self.api_key = api_key or settings.groq_api_key
        self.model = model or settings.groq_model
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is required for real Groq execution")
        if not self.model:
            raise RuntimeError("GROQ_MODEL is required")

    def complete(self, system, user):
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self.model,
            "temperature": settings.temperature,
            "max_tokens": settings.max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        last = None
        for attempt in range(3):
            try:
                with httpx.Client(timeout=settings.timeout_seconds) as client:
                    r = client.post(
                        "https://api.groq.com/openai/v1/chat/completions",
                        headers=headers,
                        json=payload,
                    )
                if r.status_code in {429, 500, 502, 503, 504}:
                    raise httpx.HTTPStatusError(
                        "retryable provider status", request=r.request, response=r
                    )
                r.raise_for_status()
                data = r.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content")
                if not isinstance(content, str) or not content.strip():
                    raise RuntimeError("Groq returned malformed/empty completion")
                return content
            except Exception as ex:
                last = ex
                if attempt < 2:
                    time.sleep(2**attempt)
        raise RuntimeError(f"Groq provider failed after retries: {type(last).__name__}") from last


class MockProvider(LLMProvider):
    model = "mock"

    def complete(self, system, user):
        return json.dumps(
            {
                "action": "inspect",
                "tool": "list_files",
                "arguments": {},
                "rationale": "synthetic testing action",
            }
        )


def get_provider(name=None):
    return GroqProvider() if (name or settings.provider).lower() == "groq" else MockProvider()
