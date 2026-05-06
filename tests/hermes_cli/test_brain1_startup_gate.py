import types

import pytest

from hermes_cli.brain1_startup_gate import run_brain1_startup_gate


class _FakeTool:
    def __init__(self, name):
        self.name = name


class _FakeBlock:
    def __init__(self, text):
        self.text = text


class _FakeResponse:
    def __init__(self, text="ok", is_error=False):
        self.content = [_FakeBlock(text)]
        self.isError = is_error


class _FakeSession:
    def __init__(self, calls):
        self.calls = calls

    async def call_tool(self, name, arguments=None):
        self.calls.append((name, arguments or {}))
        return _FakeResponse("ok")


class _FakeServer:
    def __init__(self, calls, tools=None):
        self._tools = [_FakeTool(name) for name in (tools or ["brain_stats", "search_brain", "capture_memory"])]
        self.session = _FakeSession(calls)
        self.shutdown_called = False

    async def shutdown(self):
        self.shutdown_called = True


def _install_common_mocks(monkeypatch, tmp_path, calls, tools=None, config=None):
    import hermes_cli.brain1_startup_gate as gate

    fake_config_module = types.SimpleNamespace(get_hermes_home=lambda: tmp_path)
    fake_mcp_config_module = types.SimpleNamespace(
        _get_mcp_servers=lambda: config if config is not None else {"open_brain": {"url": "http://127.0.0.1:8743/mcp", "enabled": True}}
    )
    fake_mcp_tool_module = types.SimpleNamespace(_MCP_AVAILABLE=True)
    monkeypatch.setitem(__import__("sys").modules, "hermes_cli.config", fake_config_module)
    monkeypatch.setitem(__import__("sys").modules, "hermes_cli.mcp_config", fake_mcp_config_module)
    monkeypatch.setitem(__import__("sys").modules, "tools.mcp_tool", fake_mcp_tool_module)
    monkeypatch.setattr(gate, "_mcp_available", lambda: True)
    monkeypatch.setattr(gate, "_ensure_mcp_loop", lambda: None, raising=False)
    monkeypatch.setattr(gate, "_stop_mcp_loop", lambda: None, raising=False)

    async def fake_connect(name, cfg):
        return _FakeServer(calls, tools=tools)

    def fake_run(coro, timeout=90):
        import asyncio
        return asyncio.run(coro)

    fake_runtime_module = types.SimpleNamespace(
        _connect_server=fake_connect,
        _ensure_mcp_loop=lambda: None,
        _run_on_mcp_loop=fake_run,
        _stop_mcp_loop=lambda: None,
    )
    monkeypatch.setitem(__import__("sys").modules, "tools.mcp_tool", fake_runtime_module)


def test_brain1_startup_gate_calls_required_tools(monkeypatch, tmp_path):
    calls = []
    _install_common_mocks(monkeypatch, tmp_path, calls)

    result = run_brain1_startup_gate()

    assert result.ok is True
    assert result.required_tools_present is True
    assert result.brain_stats_ok is True
    assert result.search_ok is True
    assert result.capture_ok is True
    assert [name for name, _args in calls] == ["brain_stats", "search_brain", "capture_memory"]
    capture_args = calls[-1][1]
    assert capture_args["memory_type"] == "startup_preflight"
    assert "no secrets included" in capture_args["content"]
    assert (tmp_path / "brain1_startup_gate.json").exists()


def test_brain1_startup_gate_fails_when_required_tool_missing(monkeypatch, tmp_path):
    calls = []
    _install_common_mocks(monkeypatch, tmp_path, calls, tools=["brain_stats", "search_brain"])

    result = run_brain1_startup_gate()

    assert result.ok is False
    assert "missing required tools" in result.error
    assert calls == []
    assert (tmp_path / "brain1_startup_gate.json").exists()


def test_brain1_startup_gate_not_configured_is_noop(monkeypatch, tmp_path):
    calls = []
    _install_common_mocks(monkeypatch, tmp_path, calls, config={})

    result = run_brain1_startup_gate()

    assert result.ok is True
    assert result.transport == "not-configured"
    assert calls == []
