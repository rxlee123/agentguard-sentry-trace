"""Sentry Agent Tracing bootstrap and span helpers for AgentGuard.

Every span emitted here follows Sentry's Agent Tracing spec
(https://docs.sentry.io/ -> AI Agent Monitoring):

* ``gen_ai.invoke_agent``  - the root span for one agent run
* ``gen_ai.chat``          - one LLM/model call (token usage on the span)
* ``gen_ai.execute_tool``  - one tool/function call

Attribute names come from :class:`sentry_sdk.traces.SPANDATA` so we never
hand-roll a string that the Sentry UI does not understand.
"""

from __future__ import annotations

import contextlib
import os
from typing import Any, Iterator, Optional

import sentry_sdk
from sentry_sdk.consts import OP
from sentry_sdk.traces import SPANDATA, start_span

__all__ = [
    "init_sentry",
    "agent_span",
    "chat_span",
    "tool_span",
    "estimate_tokens",
    "AGENT_OP",
    "CHAT_OP",
    "TOOL_OP",
]

AGENT_OP = OP.GEN_AI_INVOKE_AGENT
CHAT_OP = OP.GEN_AI_CHAT
TOOL_OP = OP.GEN_AI_EXECUTE_TOOL


def init_sentry(
    dsn: Optional[str] = None,
    *,
    traces_sample_rate: float = 1.0,
    environment: Optional[str] = None,
    transport: Any = None,
    release: Optional[str] = None,
    debug: bool = False,
) -> bool:
    """Initialise the Sentry SDK for agent tracing.

    Returns ``True`` when a DSN was found and the SDK is active, ``False`` when
    the project runs fully offline (spans then become no-ops, which keeps the
    demo and the test-suite runnable without any credentials).
    """
    dsn = dsn or os.environ.get("SENTRY_DSN")
    if not dsn:
        return False

    kwargs: dict[str, Any] = {
        "dsn": dsn,
        "traces_sample_rate": traces_sample_rate,
        "environment": environment or os.environ.get("AGENTGUARD_ENV", "development"),
        "debug": debug,
    }
    try:
        from sentry_sdk.consts import DEFAULT_OPTIONS

        if "data_collection" in DEFAULT_OPTIONS:
            kwargs["data_collection"] = {"user_info": False}
        elif "send_default_pii" in DEFAULT_OPTIONS:
            kwargs["send_default_pii"] = False
    except Exception:
        pass
    if transport is not None:
        kwargs["transport"] = transport
    if release or os.environ.get("SENTRY_RELEASE"):
        kwargs["release"] = release or os.environ["SENTRY_RELEASE"]

    sentry_sdk.init(**kwargs)
    return True


@contextlib.contextmanager
def agent_span(
    name: str,
    *,
    agent_name: str,
    conversation_id: str,
    model: Optional[str] = None,
    attributes: Optional[dict[str, Any]] = None,
) -> Iterator[Any]:
    """Root ``gen_ai.invoke_agent`` span for a single agent run."""
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: AGENT_OP,
        SPANDATA.GEN_AI_AGENT_NAME: agent_name,
        SPANDATA.GEN_AI_OPERATION_NAME: "invoke_agent",
        SPANDATA.GEN_AI_CONVERSATION_ID: conversation_id,
    }
    if model:
        attrs[SPANDATA.GEN_AI_REQUEST_MODEL] = model
    if attributes:
        attrs.update(attributes)
    # In sentry-sdk 3.1.0, start_transaction is no longer exposed. A top-level
    # start_span creates a segment, and SDK transport serializes spans in a
    # `span` envelope item (not a `transaction` event).
    sentry_sdk.get_current_scope().set_conversation_id(conversation_id)
    with start_span(name=name, attributes=attrs) as span:
        yield span


@contextlib.contextmanager
def chat_span(
    *,
    model: str,
    provider: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    attributes: Optional[dict[str, Any]] = None,
) -> Iterator[Any]:
    """One ``gen_ai.chat`` span carrying the request model and the transcript."""
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: CHAT_OP,
        SPANDATA.GEN_AI_OPERATION_NAME: "chat",
        SPANDATA.GEN_AI_REQUEST_MODEL: model,
        SPANDATA.GEN_AI_PROVIDER_NAME: provider,
        SPANDATA.GEN_AI_REQUEST_TEMPERATURE: temperature,
        SPANDATA.GEN_AI_REQUEST_MESSAGES: _messages_for_span(messages),
    }
    if attributes:
        attrs.update(attributes)
    conversation_id = sentry_sdk.get_current_scope().get_conversation_id()
    if conversation_id:
        attrs[SPANDATA.GEN_AI_CONVERSATION_ID] = conversation_id
    with start_span(name=f"chat {model}", attributes=attrs) as span:
        yield span


@contextlib.contextmanager
def tool_span(
    *,
    tool_name: str,
    arguments: dict[str, Any],
    description: str = "",
    attributes: Optional[dict[str, Any]] = None,
) -> Iterator[Any]:
    """One ``gen_ai.execute_tool`` span for a tool/function call."""
    attrs: dict[str, Any] = {
        SPANDATA.SENTRY_OP: TOOL_OP,
        SPANDATA.GEN_AI_OPERATION_NAME: "execute_tool",
        SPANDATA.GEN_AI_TOOL_NAME: tool_name,
        SPANDATA.GEN_AI_TOOL_CALL_ARGUMENTS: arguments,
    }
    if description:
        attrs[SPANDATA.GEN_AI_TOOL_DESCRIPTION] = description
    if attributes:
        attrs.update(attributes)
    conversation_id = sentry_sdk.get_current_scope().get_conversation_id()
    if conversation_id:
        attrs[SPANDATA.GEN_AI_CONVERSATION_ID] = conversation_id
    with start_span(name=f"tool {tool_name}", attributes=attrs) as span:
        yield span


def record_usage(span: Any, *, input_tokens: int, output_tokens: int) -> None:
    """Attach token usage to a chat span (this is what the Models dashboard sums)."""
    span.set_attribute(SPANDATA.GEN_AI_USAGE_INPUT_TOKENS, int(input_tokens))
    span.set_attribute(SPANDATA.GEN_AI_USAGE_OUTPUT_TOKENS, int(output_tokens))
    span.set_attribute(
        SPANDATA.GEN_AI_USAGE_TOTAL_TOKENS, int(input_tokens) + int(output_tokens)
    )


def record_response(span: Any, *, text: str, response_id: str) -> None:
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_TEXT, text[:2000])
    span.set_attribute(SPANDATA.GEN_AI_RESPONSE_ID, response_id)


def record_tool_result(span: Any, *, result: Any) -> None:
    span.set_attribute(SPANDATA.GEN_AI_TOOL_CALL_RESULT, result)


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate (4 chars ~ 1 token) for the mock LLM."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def _messages_for_span(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sentry expects role/content pairs; trim so spans stay small."""
    out = []
    for msg in messages[-6:]:
        out.append({"role": msg.get("role", "user"), "content": str(msg.get("content", ""))[:1000]})
    return out
