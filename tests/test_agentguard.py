"""End-to-end deterministic contract tests; capture SDK events without network."""
import json
import os
from pathlib import Path

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

from agentguard.agent import compare, load_manifest, run_agent
from agentguard.cli import main
from agentguard.provider import MockProvider
from agentguard.report import build_report, write_reports
from agentguard.tracing import init_sentry


class CaptureTransport(Transport):
    def __init__(self, options=None):
        super().__init__(options)
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope)

    def flush(self, timeout=None, callback=None):
        if callback:
            try:
                callback(0, timeout)
            except TypeError:
                callback()


def setup_capture():
    sentry_sdk.flush(timeout=1)
    sentry_sdk.init(dsn="http://public@example.invalid/1", traces_sample_rate=1.0,
                    transport=CaptureTransport)
    return sentry_sdk.get_client().transport


def events(transport):
    output = []
    for envelope in transport.envelopes:
        for item in envelope.items:
            if item.type == "event":
                output.append(item.get_event())
            elif item.type == "span":
                payload = json.loads(item.get_bytes())
                normalized = []
                for span in payload.get("items", []):
                    attrs = span.get("attributes", {})
                    data = {key: value.get("value") for key, value in attrs.items()}
                    normalized.append({**span, "op": data.get("sentry.op"), "data": data})
                output.append({"spans": normalized})
    return output


@pytest.fixture(autouse=True)
def close_client():
    yield
    sentry_sdk.flush(timeout=2)
    sentry_sdk.get_client().close()


def run_pair():
    transport = setup_capture()
    manifest = load_manifest()
    before = run_agent(manifest, mode="buggy", provider=MockProvider(), conversation_id="before")
    after = run_agent(manifest, mode="fixed", provider=MockProvider(), conversation_id="after")
    sentry_sdk.flush(timeout=5)
    return transport, before, after


def test_offline_without_dsn_is_disabled(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    assert init_sentry() is False


def test_sentry_dsn_enables_sdk():
    transport = setup_capture()
    assert transport is not None


def test_agent_run_metadata():
    _, before, _ = run_pair()
    assert before.mode == "buggy" and before.conversation_id == "before"


def test_fixed_run_metadata():
    _, _, after = run_pair()
    assert after.mode == "fixed" and after.conversation_id == "after"


def test_bug_reproduces_retry_storm():
    _, before, _ = run_pair()
    assert before.metrics["retries"] > 0 and before.metrics["errors"] > 0


def test_fixed_eliminates_retries():
    _, _, after = run_pair()
    assert after.metrics["retries"] == 0


def test_fixed_repairs_schema_drift():
    _, _, after = run_pair()
    assert after.metrics["repairs"] > 0


def test_fixed_deduplicates_tool_queue():
    _, _, after = run_pair()
    assert after.metrics["loop_aborts"] == 0


def test_before_after_delta_positive_tokens():
    _, before, after = run_pair()
    delta = compare(before, after)
    assert delta["total_tokens"]["before"] > delta["total_tokens"]["after"]


def test_before_after_delta_less_tool_calls():
    _, before, after = run_pair()
    assert compare(before, after)["tool_calls"]["before"] > compare(before, after)["tool_calls"]["after"]


def test_cost_is_nonnegative():
    _, before, after = run_pair()
    assert before.metrics["cost_usd"] >= 0 and after.metrics["cost_usd"] >= 0


def test_latency_is_measured():
    _, before, after = run_pair()
    assert before.metrics["latency_ms"] >= 0 and after.metrics["latency_ms"] >= 0


def test_input_and_output_usage_recorded():
    _, _, after = run_pair()
    assert after.metrics["input_tokens"] > 0 and after.metrics["output_tokens"] > 0


def test_total_token_arithmetic():
    _, _, after = run_pair()
    assert after.metrics["total_tokens"] == after.metrics["input_tokens"] + after.metrics["output_tokens"]


def test_tool_audits_reported():
    _, _, after = run_pair()
    assert after.metrics["tool_audits"]


def test_sentry_envelopes_captured():
    transport, _, _ = run_pair()
    assert transport.envelopes


def test_transactions_exported():
    transport, _, _ = run_pair()
    assert events(transport)


def test_agent_span_operation_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    assert any(s.get("op") == "gen_ai.invoke_agent" for s in spans)


def test_chat_span_operation_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    assert any(s.get("op") == "gen_ai.chat" for s in spans)


def test_tool_span_operation_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    assert any(s.get("op") == "gen_ai.execute_tool" for s in spans)


def test_chat_token_attributes_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    chat = next(s for s in spans if s.get("op") == "gen_ai.chat")
    assert chat["data"]["gen_ai.usage.input_tokens"] > 0
    assert chat["data"]["gen_ai.usage.output_tokens"] > 0


def test_tool_name_attribute_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    tool = next(s for s in spans if s.get("op") == "gen_ai.execute_tool")
    assert tool["data"]["gen_ai.tool.name"] == "check_schema_drift"


def test_model_attribute_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    assert any(s.get("data", {}).get("gen_ai.request.model") for s in spans)


def test_agent_name_attribute_exported():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    root = next(s for s in spans if s.get("op") == "gen_ai.invoke_agent")
    assert root["data"]["gen_ai.agent.name"] == "AgentGuard"


def test_error_event_captured():
    transport, before, _ = run_pair()
    assert before.metrics["errors"] > 0
    captured = [i for e in transport.envelopes for i in e.items if i.type == "event"]
    assert any(i.get_event().get("exception") for i in captured)


def test_conversation_ids_present():
    transport, _, _ = run_pair()
    spans = [s for e in events(transport) for s in e.get("spans", [])]
    assert any(s.get("data", {}).get("gen_ai.conversation.id") for s in spans)


def test_report_json_and_html_written(tmp_path):
    _, before, after = run_pair()
    paths = write_reports(build_report("fixture", before, after), tmp_path)
    assert Path(paths["json"]).is_file() and Path(paths["html"]).is_file()
    assert json.loads(Path(paths["json"]).read_text())["before_after"]


def test_html_has_waterfall_rows(tmp_path):
    _, before, after = run_pair()
    paths = write_reports(build_report("fixture", before, after), tmp_path)
    report_html = Path(paths["html"]).read_text().lower()
    assert "per-tool audits" in report_html
    assert "trace waterfall" in report_html and "waterfall-bar" in report_html


def test_cli_offline_creates_artifacts(tmp_path, capsys):
    assert main(["--offline", "--out", str(tmp_path), "--quiet"]) == 0
    assert "AgentGuard audit" in capsys.readouterr().out
    assert list(tmp_path.glob("*.json")) and list(tmp_path.glob("*.html"))


def test_manifest_has_tools_and_prompts():
    manifest = load_manifest()
    assert manifest["tools"] and manifest.get("prompts")


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        run_agent(mode="unknown", provider=MockProvider())


def test_metrics_are_json_serializable():
    _, before, after = run_pair()
    json.dumps(compare(before, after))
