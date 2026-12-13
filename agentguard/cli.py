"""AgentGuard CLI: run the buggy/fixed audit and write trace reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .agent import compare, load_manifest, run_agent
from .provider import DEFAULT_MODEL, MockProvider, OpenAICompatibleProvider
from .report import build_report, write_reports
from .tracing import init_sentry


def _provider(offline: bool, model: str):
    return MockProvider(model=model) if offline else OpenAICompatibleProvider(model=model)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="agentguard", description="Trace an agent audit with Sentry")
    p.add_argument("--manifest", default=None, help="path to the agent manifest under audit")
    p.add_argument("--out", default="reports", help="output directory for reports")
    p.add_argument("--model", default=DEFAULT_MODEL, help="model id used for pricing/tracing")
    p.add_argument(
        "--offline",
        action="store_true",
        help="force the deterministic mock provider (no API key needed)",
    )
    p.add_argument("--json", action="store_true", help="print the before/after JSON to stdout")
    p.add_argument("--quiet", action="store_true", help="only print the summary lines")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    manifest = load_manifest(args.manifest)

    active = init_sentry()
    if not args.quiet:
        print(
            f"[agentguard] sentry={'on (SENTRY_DSN set)' if active else 'offline (no SENTRY_DSN)'} "
            f"mode={'mock' if args.offline else 'live-if-key'} model={args.model}"
        )

    provider = _provider(True, args.model)
    buggy = run_agent(manifest, mode="buggy", provider=provider)
    fixed = run_agent(manifest, mode="fixed", provider=provider)

    report = build_report(manifest.get("name", "unknown"), buggy, fixed)
    paths = write_reports(report, args.out)
    ba = report["before_after"]

    print("\nAgentGuard audit: before / after")
    for key in ("input_tokens", "output_tokens", "cost_usd", "latency_ms", "retries", "tool_calls"):
        row = ba[key]
        print(
            f"  {key:<14} buggy={row['before']:>10}  fixed={row['after']:>10}  "
            f"delta={row['delta']:>10}  ({row['reduction_pct']}% lower)"
        )
    print("\nFindings (buggy):")
    for item in ba["before_findings"][:8]:
        print(f"  - {item}")
    print(f"\nReports: {paths['json']}  |  {paths['html']}")
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
