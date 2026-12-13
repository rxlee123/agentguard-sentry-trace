#!/usr/bin/env python3
"""Run both AgentGuard workflows with Sentry remote tracing enabled.

Usage: SENTRY_DSN='https://public@example.ingest.sentry.io/123' python scripts/run_live_sentry.py
This does not fabricate or verify remote receipt; check the project UI.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentguard.agent import compare, load_manifest, run_agent  # noqa: E402
from agentguard.provider import MockProvider  # noqa: E402
from agentguard.report import build_report, write_reports  # noqa: E402
from agentguard.tracing import init_sentry  # noqa: E402


def main() -> int:
    if not os.environ.get("SENTRY_DSN"):
        print("SENTRY_DSN is required; obtain it from your own Sentry project.", file=sys.stderr)
        return 2
    if not init_sentry():
        print("Sentry SDK initialization failed.", file=sys.stderr)
        return 1
    manifest = load_manifest(None)
    provider = MockProvider()
    buggy = run_agent(manifest, mode="buggy", provider=provider)
    fixed = run_agent(manifest, mode="fixed", provider=provider)
    report = build_report(manifest.get("name", "unknown"), buggy, fixed)
    paths = write_reports(report, ROOT / "reports")
    import sentry_sdk
    sentry_sdk.flush(timeout=10)
    print("Executed buggy and fixed deterministic workflows with Sentry SDK enabled.")
    print("Verify trace receipt in your Sentry project; mock workflow data is not real model output.")
    print(f"Local reports: {paths['json']} | {paths['html']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
