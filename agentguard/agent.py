"""The AgentGuard audit agent.

One run = one ``gen_ai.invoke_agent`` span containing ``gen_ai.chat`` spans
(model calls, with token usage) and ``gen_ai.execute_tool`` spans (tool calls).

Two modes, on purpose:

``buggy``  reproduces three real-world failure modes observed in agent code:

  1. **retry storm** - a non-retryable :class:`SchemaDriftError` is retried with
     backoff, burning latency and error events,
  2. **token bloat** - the whole transcript (plus a duplicated system prompt) is
     replayed on every turn, so input tokens grow with the square of the turn
     count,
  3. **tool loop** - drifted tools are re-queued, so the same tool is audited
     twice inside one run.

``fixed``  applies the three matching fixes: error classification
(retryable vs. not), transcript windowing/compaction, and queue de-duplication
plus schema repair.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import sentry_sdk

from . import tracing
from .provider import DEFAULT_MODEL, MockProvider, cost_usd
from .tools import SchemaDriftError, TOOL_REGISTRY, check_schema_drift, list_tools, read_prompt

FIXTURE = Path(__file__).with_name("fixtures") / "support_copilot_manifest.json"

MAX_ATTEMPTS = 5  # buggy retry storm: 1 attempt + 4 retries
RETRY_BACKOFF_S = 0.01
TRANSCRIPT_WINDOW = 3  # fixed mode: system prompt + last 2 turns
LOOP_CAP = 2  # buggy mode: same tool may be audited twice


@dataclass
class RunResult:
    mode: str
    model: str
    conversation_id: str
    metrics: dict[str, Any]
    findings: list[str] = field(default_factory=list)
    drift: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model": self.model,
            "conversation_id": self.conversation_id,
            "metrics": self.metrics,
            "findings": self.findings,
            "drift": self.drift,
        }


def load_manifest(path: Optional[str | Path] = None) -> dict[str, Any]:
    with open(path or FIXTURE, encoding="utf-8") as fh:
        return json.load(fh)


def build_system_prompt(manifest: dict[str, Any]) -> str:
    names = ",".join(list_tools(manifest))
    return (
        f"You are AgentGuard auditing {manifest.get('name', 'an agent')}. "
        f"tools:{names} . "
        f"Prompt under audit: {read_prompt(manifest, 'audit')}"
    )


def trim_messages(messages: list[dict[str, Any]], window: int = TRANSCRIPT_WINDOW) -> list[dict[str, Any]]:
    """Keep the system prompt plus only the most recent turns (fixed mode)."""
    if not messages:
        return []
    if messages[0].get("role") == "system":
        return [messages[0]] + messages[1:][-(window - 1) :]
    return messages[-window:]


def _compact_tool_result(name: str, payload: Any) -> str:
    """Fixed mode: tool results enter the transcript as a compact summary."""
    if isinstance(payload, dict):
        if payload.get("has_drift"):
            return (
                f"{name}: drift missing={payload.get('missing')} "
                f"type_mismatch={[m['key'] for m in payload.get('type_mismatch', [])]} "
                f"repaired={len(payload.get('repaired', []))}"
            )
        return f"{name}: ok"
    return f"{name}: {str(payload)[:80]}"


def run_agent(
    manifest: Optional[dict[str, Any]] = None,
    *,
    mode: str = "fixed",
    provider: Any = None,
    model: Optional[str] = None,
    conversation_id: Optional[str] = None,
    agent_name: str = "AgentGuard",
    sleeper: Callable[[float], None] = time.sleep,
) -> RunResult:
    """Run one audit. Emits a full Sentry Agent Tracing span tree."""
    if mode not in ("buggy", "fixed"):
        raise ValueError(f"mode must be 'buggy' or 'fixed', got {mode!r}")

    manifest = manifest if manifest is not None else load_manifest()
    provider = provider or MockProvider()
    model = model or getattr(provider, "model", DEFAULT_MODEL)
    conversation_id = conversation_id or f"audit-{uuid.uuid4().hex[:12]}"

    metrics: dict[str, Any] = {
        "turns": 0,
        "llm_calls": 0,
        "tool_calls": 0,
        "retries": 0,
        "errors": 0,
        "loop_aborts": 0,
        "repairs": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "latency_ms": 0.0,
        "tool_audits": {},
    }
    findings: list[str] = []
    drift_reports: dict[str, dict[str, Any]] = {}

    system_prompt = build_system_prompt(manifest)
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    queue = list_tools(manifest)
    seen: dict[str, int] = {}

    started = time.perf_counter()
    with tracing.agent_span(
        f"{agent_name}.audit",
        agent_name=agent_name,
        conversation_id=conversation_id,
        model=model,
        attributes={tracing.SPANDATA.GEN_AI_SYSTEM: manifest.get("name", "unknown")},
    ) as root:
        while queue:
            tool_name = queue.pop(0)
            seen[tool_name] = seen.get(tool_name, 0) + 1
            if seen[tool_name] > 1:
                metrics["loop_aborts"] += 1
                findings.append(
                    f"tool_loop:{tool_name} audited {seen[tool_name]}x in one run"
                )
                if mode == "fixed":
                    continue  # fix 3: never re-audit a tool inside one run

            # ---- model call (gen_ai.chat) ----
            messages.append({"role": "user", "content": f"audit {tool_name}"})
            request_messages = messages if mode == "buggy" else trim_messages(messages)
            with tracing.chat_span(
                model=model,
                provider=getattr(provider, "name", "mock"),
                messages=request_messages,
            ) as chat:
                result = provider.chat(request_messages, tools=list_tools(manifest))
                tracing.record_usage(
                    chat, input_tokens=result.input_tokens, output_tokens=result.output_tokens
                )
                tracing.record_response(chat, text=result.text, response_id=result.response_id)
            metrics["llm_calls"] += 1
            metrics["turns"] += 1
            metrics["input_tokens"] += result.input_tokens
            metrics["output_tokens"] += result.output_tokens
            messages.append({"role": "assistant", "content": result.text})

            # ---- tool call (gen_ai.execute_tool) ----
            attempts = 0
            payload: Any = None

            def _call(strict: bool, attempt_no: int, repair: bool) -> Any:
                metrics["tool_calls"] += 1
                with tracing.tool_span(
                    tool_name="check_schema_drift",
                    arguments={"tool": tool_name, "strict": strict},
                    description=TOOL_REGISTRY["check_schema_drift"].description,
                    attributes={
                        "agentguard.target_tool": tool_name,
                        "agentguard.attempt": attempt_no,
                    },
                ) as span:
                    try:
                        out = check_schema_drift(
                            manifest, tool_name, strict=strict, apply_repair=repair
                        )
                        tracing.record_tool_result(span, result=out)
                        return out
                    except SchemaDriftError as exc:
                        metrics["errors"] += 1
                        span.set_attribute(
                            tracing.SPANDATA.GEN_AI_TOOL_CALL_RESULT, {"error": str(exc)}
                        )
                        sentry_sdk.capture_exception(exc)
                        raise

            if mode == "buggy":
                for attempts in range(1, MAX_ATTEMPTS + 1):
                    try:
                        payload = _call(True, attempts, False)
                        break
                    except SchemaDriftError:
                        metrics["retries"] += 1
                        findings.append(
                            f"retry_storm:{tool_name} attempt {attempts} on non-retryable schema drift"
                        )
                        sleeper(RETRY_BACKOFF_S * attempts)
                if payload is None:
                    # late fallback to non-strict mode - should have been first
                    payload = _call(False, MAX_ATTEMPTS + 1, False)
                    attempts = MAX_ATTEMPTS + 1
                    findings.append(f"fallback_after_retries:{tool_name}")
            else:
                payload = _call(False, 1, True)
                attempts = 1

            if payload is None:  # pragma: no cover - defensive
                findings.append(f"audit_failed:{tool_name} after {attempts} attempts")
                continue

            drift_reports[tool_name] = payload
            metrics["tool_audits"][tool_name] = attempts
            if payload.get("has_drift"):
                metrics["repairs"] += len(payload.get("repaired", []))
                findings.append(
                    f"schema_drift:{tool_name} missing={payload.get('missing')} "
                    f"type_mismatch={[m['key'] for m in payload.get('type_mismatch', [])]}"
                )
                if mode == "buggy" and seen.get(tool_name, 0) < LOOP_CAP:
                    queue.append(tool_name)  # fix 3 removes this re-queue

            # ---- transcript bookkeeping (the token-bloat failure mode) ----
            if mode == "buggy":
                # replay the full tool payload and duplicate the system prompt
                messages.append({"role": "tool", "content": json.dumps(payload, sort_keys=True)})
                messages.append({"role": "user", "content": system_prompt})
            else:
                messages.append({"role": "tool", "content": _compact_tool_result(tool_name, payload)})

        metrics["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        metrics["total_tokens"] = metrics["input_tokens"] + metrics["output_tokens"]
        metrics["cost_usd"] = cost_usd(model, metrics["input_tokens"], metrics["output_tokens"])

        root.set_attribute(tracing.SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, metrics["input_tokens"])
        root.set_attribute(tracing.SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, metrics["output_tokens"])
        root.set_attribute(tracing.SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, metrics["total_tokens"])
        root.set_attribute("agentguard.mode", mode)
        root.set_attribute("agentguard.tool_calls", metrics["tool_calls"])
        root.set_attribute("agentguard.retries", metrics["retries"])
        root.set_attribute("agentguard.errors", metrics["errors"])

    metrics["turns"] = metrics["llm_calls"]
    return RunResult(
        mode=mode,
        model=model,
        conversation_id=conversation_id,
        metrics=metrics,
        findings=findings,
        drift=drift_reports,
    )


def compare(buggy: RunResult, fixed: RunResult) -> dict[str, Any]:
    """Before/after delta that the demo, the JSON artifact and the post all use."""

    def _delta(key: str, digits: int = 2) -> dict[str, Any]:
        before = float(buggy.metrics.get(key, 0))
        after = float(fixed.metrics.get(key, 0))
        change = before - after
        pct = round((change / before * 100), 1) if before else 0.0
        return {
            "before": round(before, digits),
            "after": round(after, digits),
            "delta": round(change, digits),
            "reduction_pct": pct,
        }

    return {
        "model": buggy.model,
        "input_tokens": _delta("input_tokens", 0),
        "output_tokens": _delta("output_tokens", 0),
        "total_tokens": _delta("total_tokens", 0),
        "cost_usd": _delta("cost_usd", 6),
        "latency_ms": _delta("latency_ms"),
        "retries": _delta("retries", 0),
        "errors": _delta("errors", 0),
        "tool_calls": _delta("tool_calls", 0),
        "loop_aborts": _delta("loop_aborts", 0),
        "before_findings": list(buggy.findings),
        "after_findings": list(fixed.findings),
    }
