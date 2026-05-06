import json
from pathlib import Path

from hermes_cli.evidence_records import build_action_evidence_record, emit_action_evidence, validate_record


def _read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_evidence_record_redacts_secrets_and_is_not_training_eligible(tmp_path, monkeypatch):
    sink = tmp_path / "evidence.jsonl"
    monkeypatch.setenv("HERMES_EVIDENCE_RECORDS_PATH", str(sink))

    out = emit_action_evidence(
        action_name="terminal",
        action_args={"command": "curl -H 'Authorization: Bearer abcdefghijklmnop'", "api_key": "sk-abc123456789000000"},
        result='{"success": true, "token": "ghp_abcdefghijklmnopqrstuvwxyz"}',
        duration_ms=12,
        session_id="session-1",
        task_id="task-1",
        tool_call_id="call-1",
        source="test",
    )

    assert out == sink
    records = _read_jsonl(sink)
    assert len(records) == 1
    record = records[0]
    assert validate_record(record) == []
    dumped = json.dumps(record, ensure_ascii=False)
    assert "sk-abc" not in dumped
    assert "ghp_" not in dumped
    assert "[REDACTED]" in dumped
    assert record["training_eligible"] is False
    assert record["content"]["action_name"] == "terminal"
    assert record["content"]["status"] == "ok"


def test_evidence_record_detects_error_status():
    record = build_action_evidence_record(
        action_name="read_file",
        action_args={"path": "/tmp/nope"},
        result=json.dumps({"error": "not found"}),
        source="test",
    )
    assert validate_record(record) == []
    assert record["content"]["status"] == "error"


def test_model_tools_direct_dispatch_emits_evidence(tmp_path, monkeypatch):
    sink = tmp_path / "dispatch.jsonl"
    monkeypatch.setenv("HERMES_EVIDENCE_RECORDS_PATH", str(sink))

    import model_tools

    def fake_dispatch(name, args, **kwargs):
        return json.dumps({"success": True, "name": name, "args": args})

    monkeypatch.setattr(model_tools.registry, "dispatch", fake_dispatch)
    monkeypatch.setattr(model_tools, "coerce_tool_args", lambda name, args: args)

    result = model_tools.handle_function_call(
        "fake_tool",
        {"value": "x"},
        task_id="task-2",
        tool_call_id="call-2",
        session_id="session-2",
    )

    assert json.loads(result)["success"] is True
    records = _read_jsonl(sink)
    assert len(records) == 1
    record = records[0]
    assert validate_record(record) == []
    assert record["content"]["action_name"] == "fake_tool"
    assert record["metadata"]["session_id"] == "session-2"
    assert record["metadata"]["tool_call_id"] == "call-2"
    assert record["source"] == "hermes.model_tools"


def test_run_agent_action_emitter_writes_evidence(tmp_path, monkeypatch):
    sink = tmp_path / "run_agent.jsonl"
    monkeypatch.setenv("HERMES_EVIDENCE_RECORDS_PATH", str(sink))

    from run_agent import AIAgent

    agent = object.__new__(AIAgent)
    agent.session_id = "session-run-agent"
    agent._emit_action_evidence_record(
        function_name="todo",
        function_args={"todos": []},
        function_result=json.dumps({"todos": []}),
        tool_duration=0.123,
        effective_task_id="task-run-agent",
        tool_call_id="call-run-agent",
        is_error=False,
        source="test.run_agent",
    )

    records = _read_jsonl(sink)
    assert len(records) == 1
    record = records[0]
    assert validate_record(record) == []
    assert record["source"] == "test.run_agent"
    assert record["metadata"]["session_id"] == "session-run-agent"
    assert record["content"]["duration_ms"] == 123


def test_model_tools_skip_pre_tool_hook_does_not_double_emit(tmp_path, monkeypatch):
    sink = tmp_path / "dispatch.jsonl"
    monkeypatch.setenv("HERMES_EVIDENCE_RECORDS_PATH", str(sink))

    import model_tools

    monkeypatch.setattr(model_tools.registry, "dispatch", lambda name, args, **kwargs: "ok")
    monkeypatch.setattr(model_tools, "coerce_tool_args", lambda name, args: args)

    result = model_tools.handle_function_call(
        "fake_tool",
        {},
        task_id="task-3",
        tool_call_id="call-3",
        session_id="session-3",
        skip_pre_tool_call_hook=True,
    )

    assert result == "ok"
    assert not sink.exists()
