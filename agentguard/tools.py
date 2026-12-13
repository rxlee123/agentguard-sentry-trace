"""The tools AgentGuard calls while auditing an MCP/agent repository.

Everything is pure and local: the audit target is a manifest (JSON) describing
the agent under test - its tool schemas, its prompts and a recorded run log.
That keeps the demo deterministic while still exercising real tool-call spans.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .provider import cost_usd


class SchemaDriftError(RuntimeError):
    """Raised when an observed tool call does not match the declared schema."""

    def __init__(self, tool_name: str, drift: dict[str, Any]) -> None:
        self.tool_name = tool_name
        self.drift = drift
        super().__init__(
            f"schema drift in tool {tool_name}: missing={drift.get('missing')} "
            f"type_mismatch={drift.get('type_mismatch')}"
        )


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    func: Callable[..., Any]


def list_tools(manifest: dict[str, Any]) -> list[str]:
    """Return the tool names declared by the agent under audit."""
    return [t["name"] for t in manifest.get("tools", [])]


def get_tool(manifest: dict[str, Any], name: str) -> dict[str, Any]:
    for tool in manifest.get("tools", []):
        if tool["name"] == name:
            return tool
    raise KeyError(f"unknown tool: {name}")


def read_prompt(manifest: dict[str, Any], name: str) -> str:
    prompts = manifest.get("prompts", {})
    if name not in prompts:
        raise KeyError(f"unknown prompt: {name}")
    return prompts[name]


def fetch_run_log(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    return list(manifest.get("run_log", []))


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "input_tokens": int(input_tokens),
        "output_tokens": int(output_tokens),
        "usd": cost_usd(model, int(input_tokens), int(output_tokens)),
    }


_JSON_TYPES: dict[str, tuple[type, ...]] = {
    "string": (str,),
    "integer": (int,),
    "number": (int, float),
    "boolean": (bool,),
    "object": (dict,),
    "array": (list,),
    "any": (object,),
}


def check_schema_drift(
    manifest: dict[str, Any],
    tool_name: str,
    *,
    strict: bool = True,
    apply_repair: bool = False,
) -> dict[str, Any]:
    """Compare declared schema vs. observed call arguments for one tool.

    ``strict=True`` (the pre-fix behaviour) raises :class:`SchemaDriftError` as
    soon as drift is seen, which is what triggers the retry storm.
    ``strict=False`` returns a machine-readable report, and ``apply_repair=True``
    additionally coerces the observed arguments so the audit can continue.
    """
    tool = get_tool(manifest, tool_name)
    schema = tool.get("schema", {})
    required = list(schema.get("required", []))
    props = schema.get("properties", {})

    observed = [c for c in fetch_run_log(manifest) if c.get("tool") == tool_name]
    drift: dict[str, Any] = {
        "tool": tool_name,
        "observed_calls": len(observed),
        "missing": [],
        "type_mismatch": [],
        "unexpected": [],
        "repaired": [],
    }

    for call in observed:
        args = call.get("arguments", {})
        for key in required:
            if key not in args:
                if key not in drift["missing"]:
                    drift["missing"].append(key)
            else:
                expected = props.get(key, {}).get("type", "any")
                allowed = _JSON_TYPES.get(expected, (object,))
                if not isinstance(args[key], allowed):
                    entry = {"key": key, "expected": expected, "got": type(args[key]).__name__}
                    if entry not in drift["type_mismatch"]:
                        drift["type_mismatch"].append(entry)
        for key in args:
            if props and key not in props and key not in drift["unexpected"]:
                drift["unexpected"].append(key)

    drift["has_drift"] = bool(drift["missing"] or drift["type_mismatch"] or drift["unexpected"])

    if drift["has_drift"] and strict:
        raise SchemaDriftError(tool_name, drift)

    if drift["has_drift"] and apply_repair:
        for key in drift["missing"]:
            drift["repaired"].append({"key": key, "fix": "inject default", "value": _default_for(props.get(key, {}))})
        for entry in drift["type_mismatch"]:
            drift["repaired"].append({"key": entry["key"], "fix": "coerce", "to": entry["expected"]})

    return drift


def _default_for(prop: dict[str, Any]) -> Any:
    if "default" in prop:
        return prop["default"]
    return {
        "string": "",
        "integer": 0,
        "number": 0.0,
        "boolean": False,
        "object": {},
        "array": [],
    }.get(prop.get("type", "string"), None)


TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec("list_tools", "list the agent's declared tools", list_tools),
    ToolSpec("read_prompt", "read a stored system prompt", read_prompt),
    ToolSpec("check_schema_drift", "compare declared vs observed tool arguments", check_schema_drift),
    ToolSpec("estimate_cost", "estimate USD cost from token counts", estimate_cost),
)

TOOL_REGISTRY: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}
