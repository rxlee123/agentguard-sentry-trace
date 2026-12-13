"""Deterministic offline report writer: JSON artifact + HTML trace report."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .agent import RunResult, compare

TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>AgentGuard trace report</title>
<style>
 body {{ font: 15px/1.5 -apple-system, Segoe UI, Roboto, sans-serif; margin: 32px auto; max-width: 880px; color: #1a1a1a; }}
 h1 {{ font-size: 22px; margin-bottom: 4px; }}
 .sub {{ color: #666; margin-top: 0; }}
 table {{ border-collapse: collapse; width: 100%; margin: 18px 0; }}
 th, td {{ border-bottom: 1px solid #e5e5e5; padding: 6px 8px; text-align: left; }}
 th {{ background: #fafafa; font-weight: 600; }}
 td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
 .good {{ color: #0a7d32; font-weight: 600; }}
 .bad {{ color: #b3261e; font-weight: 600; }}
 code {{ background: #f4f4f5; padding: 1px 4px; border-radius: 3px; }}
 ul {{ padding-left: 20px; }}
 .waterfall-row {{ display: grid; grid-template-columns: 80px 1fr; gap: 12px; align-items: center; margin: 8px 0; }}
 .waterfall-track {{ position: relative; height: 24px; background: #f1f5f9; border-radius: 4px; }}
 .waterfall-bar {{ height: 100%; min-width: 4px; background: #d97706; border-radius: 4px; }}
 .waterfall-bar.fixed {{ background: #16845b; }}
</style>
</head>
<body>
<h1>AgentGuard trace report</h1>
<p class="sub">Audit of <code>{target}</code> &middot; model <code>{model}</code> &middot; conversation <code>{conversation}</code></p>
<h2>Before vs. after</h2>
<table>
<tr><th>Metric</th><th>buggy</th><th>fixed</th><th>delta</th><th>reduction</th></tr>
{rows}
</table>
<h2>Trace waterfall</h2>
<p>Relative end-to-end timeline (bar width scaled to each run's measured latency).</p>
<div class="waterfall-row"><strong>Before</strong><div class="waterfall-track"><div class="waterfall-bar" style="width:{before_width}%"></div></div></div>
<div class="waterfall-row"><strong>After</strong><div class="waterfall-track"><div class="waterfall-bar fixed" style="width:{after_width}%"></div></div></div>
<h2>What the traces showed (buggy run)</h2>
<ul>{before_findings}</ul>
<h2>Fixed run</h2>
<ul>{after_findings}</ul>
<h2>Per-tool audits</h2>
<table>
<tr><th>tool</th><th>attempts (buggy)</th><th>attempts (fixed)</th><th>drift</th><th>repaired</th></tr>
{tool_rows}
</table>
</body>
</html>
"""


def _rows(before_after: dict[str, Any]) -> str:
    out = []
    for key in ("input_tokens", "output_tokens", "total_tokens", "cost_usd", "latency_ms", "retries", "tool_calls"):
        row = before_after[key]
        cls = "good" if row["reduction_pct"] > 0 else ""
        out.append(
            f'<tr><td>{key}</td><td class="num bad">{row["before"]}</td>'
            f'<td class="num">{row["after"]}</td><td class="num">{row["delta"]}</td>'
            f'<td class="num {cls}">{row["reduction_pct"]}%</td></tr>'
        )
    return "\n".join(out)


def _findings(items: list[str]) -> str:
    if not items:
        return "<li>none</li>"
    return "".join(f"<li>{html.escape(item)}</li>" for item in items)


def build_report(target: str, buggy: RunResult, fixed: RunResult) -> dict[str, Any]:
    before_after = compare(buggy, fixed)
    return {
        "target": target,
        "before_after": before_after,
        "buggy": buggy.to_dict(),
        "fixed": fixed.to_dict(),
    }


def render_html(report: dict[str, Any]) -> str:
    buggy = report["buggy"]
    fixed = report["fixed"]
    tool_rows = []
    names = sorted(set(buggy["metrics"]["tool_audits"]) | set(fixed["metrics"]["tool_audits"]))
    for name in names:
        drift = fixed["drift"].get(name) or buggy["drift"].get(name) or {}
        tool_rows.append(
            f"<tr><td>{html.escape(name)}</td>"
            f'<td class="num">{buggy["metrics"]["tool_audits"].get(name, 0)}</td>'
            f'<td class="num">{fixed["metrics"]["tool_audits"].get(name, 0)}</td>'
            f'<td>{"yes" if drift.get("has_drift") else "no"}</td>'
            f'<td class="num">{len(drift.get("repaired", []))}</td></tr>'
        )
    return TEMPLATE.format(
        target=html.escape(report["target"]),
        model=html.escape(buggy["model"]),
        conversation=html.escape(buggy["conversation_id"]),
        rows=_rows(report["before_after"]),
        before_width=max(1, min(100, round(float(buggy["metrics"]["latency_ms"]) / max(float(buggy["metrics"]["latency_ms"]), float(fixed["metrics"]["latency_ms"]), 1) * 100))),
        after_width=max(1, min(100, round(float(fixed["metrics"]["latency_ms"]) / max(float(buggy["metrics"]["latency_ms"]), float(fixed["metrics"]["latency_ms"]), 1) * 100))),
        before_findings=_findings(report["before_after"]["before_findings"]),
        after_findings=_findings(report["before_after"]["after_findings"]),
        tool_rows="\n".join(tool_rows),
    )


def write_reports(report: dict[str, Any], out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "before-after.json"
    html_path = out / "trace-report.html"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    html_path.write_text(render_html(report), encoding="utf-8")
    return {"json": json_path, "html": html_path}
