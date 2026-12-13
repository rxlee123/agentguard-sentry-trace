"""LLM providers for AgentGuard.

Two implementations, one interface:

* :class:`MockProvider` - a fully offline, deterministic "model" so the whole
  agent (including failure modes) runs with zero credentials. Token counts are
  derived from the transcript, so cost regressions are reproducible.
* :class:`OpenAICompatibleProvider` - a real client for OpenAI or any
  OpenAI-compatible endpoint (``OPENAI_API_KEY`` + optional ``OPENAI_BASE_URL``).
  Used to produce the live Sentry traces for the challenge submission.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional

from .tracing import estimate_tokens

# USD per 1M tokens. Mock rates mirror gpt-4o-mini so the numbers stay realistic.
PRICING: dict[str, dict[str, float]] = {
    "mock-mini": {"input_per_mtok": 0.15, "output_per_mtok": 0.60},
    "gpt-4o-mini": {"input_per_mtok": 0.15, "output_per_mtok": 0.60},
    "gpt-4o": {"input_per_mtok": 2.50, "output_per_mtok": 10.00},
}

DEFAULT_MODEL = "mock-mini"


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Deterministic USD cost for a token count pair."""
    rates = PRICING.get(model, PRICING[DEFAULT_MODEL])
    return round(
        input_tokens / 1_000_000 * rates["input_per_mtok"]
        + output_tokens / 1_000_000 * rates["output_per_mtok"],
        8,
    )


@dataclass
class ChatResult:
    text: str
    input_tokens: int
    output_tokens: int
    provider: str
    model: str
    response_id: str = ""
    tool_call: Optional[dict[str, Any]] = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class MockProvider:
    """Deterministic rule-based provider.

    It behaves like a small model that always replies with a JSON decision:
    ``{"action": "call_tool", "tool": ..., "arguments": {...}}`` or
    ``{"action": "finish", "summary": ...}``. Because the token count of the
    *whole* transcript is billed on every turn, the buggy transcript-growth
    failure mode in :mod:`agentguard.agent` shows up in real span attributes.
    """

    name = "mock"

    def __init__(self, model: str = DEFAULT_MODEL, latency_ms: float = 8.0) -> None:
        self.model = model
        self.latency_ms = latency_ms

    def _decide(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        system = messages[0]["content"] if messages else ""
        last = messages[-1]["content"] if len(messages) > 1 else ""
        tool_names = [t for t in system.split("tools:")[-1].split(",") if t] if "tools:" in system else []
        # Which tool was requested in the last message?
        for name in tool_names:
            if f"audit {name}" in last:
                return {"action": "call_tool", "tool": name, "arguments": {"tool": name}}
        if "summarise" in last or len(messages) == 1:
            if tool_names:
                return {
                    "action": "call_tool",
                    "tool": tool_names[0],
                    "arguments": {"tool": tool_names[0]},
                }
        return {"action": "finish", "summary": "audit complete"}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[str]] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> ChatResult:
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        input_tokens = estimate_tokens(prompt_text)
        decision = self._decide(messages)
        text = json.dumps(decision, sort_keys=True)
        output_tokens = max(1, estimate_tokens(text))
        digest = hashlib.sha256(text.encode()).hexdigest()[:16]
        return ChatResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=self.name,
            model=self.model,
            response_id=f"resp_{digest}",
            tool_call=decision if decision.get("action") == "call_tool" else None,
        )


class MissingCredentialsError(RuntimeError):
    """Raised when the live provider is used without an API key."""


class OpenAICompatibleProvider:
    """Minimal OpenAI-compatible chat-completions client (no SDK dependency)."""

    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise MissingCredentialsError(
                "OPENAI_API_KEY is required for the live provider; use MockProvider offline."
            )
        self.model = model
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> dict[str, Any]:
        """Pure function so the request shape can be unit-tested offline."""
        return {
            "model": self.model,
            "messages": [{"role": m.get("role", "user"), "content": m.get("content", "")} for m in messages],
            "temperature": temperature,
            "max_tokens": max_output_tokens,
        }

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Optional[list[str]] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 256,
    ) -> ChatResult:
        payload = json.dumps(
            self.build_payload(messages, temperature=temperature, max_output_tokens=max_output_tokens)
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:  # pragma: no cover - network path
            raise RuntimeError(f"LLM HTTP {exc.code}: {exc.reason}") from exc

        choice = (data.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage = data.get("usage") or {}
        try:
            decision = json.loads(text)
        except (ValueError, TypeError):
            decision = None
        return ChatResult(
            text=text,
            input_tokens=int(usage.get("prompt_tokens") or estimate_tokens(str(messages))),
            output_tokens=int(usage.get("completion_tokens") or estimate_tokens(text)),
            provider=self.name,
            model=data.get("model", self.model),
            response_id=data.get("id", ""),
            tool_call=decision if isinstance(decision, dict) and decision.get("action") == "call_tool" else None,
            raw=data,
        )


def default_provider(offline: bool = True) -> Any:
    """Pick the live provider when a key exists, otherwise the deterministic mock."""
    if not offline and os.environ.get("OPENAI_API_KEY"):
        return OpenAICompatibleProvider()
    return MockProvider()
