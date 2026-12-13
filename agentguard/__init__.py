"""AgentGuard - a Sentry Agent Tracing audit agent for MCP / LLM agent repos."""

from .agent import RunResult, compare, load_manifest, run_agent, trim_messages
from .provider import (
    DEFAULT_MODEL,
    ChatResult,
    MissingCredentialsError,
    MockProvider,
    OpenAICompatibleProvider,
    cost_usd,
)
from .report import build_report, render_html, write_reports
from .tracing import init_sentry
from .tools import SchemaDriftError, check_schema_drift, list_tools, read_prompt

__version__ = "0.1.0"

__all__ = [
    "RunResult",
    "compare",
    "load_manifest",
    "run_agent",
    "trim_messages",
    "DEFAULT_MODEL",
    "ChatResult",
    "MissingCredentialsError",
    "MockProvider",
    "OpenAICompatibleProvider",
    "cost_usd",
    "build_report",
    "render_html",
    "write_reports",
    "init_sentry",
    "SchemaDriftError",
    "check_schema_drift",
    "list_tools",
    "read_prompt",
    "__version__",
]
