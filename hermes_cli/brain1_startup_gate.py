"""Brain1/open-brain hard startup gate for Hermes agent sessions.

This module is intentionally small and side-effect scoped.  It verifies that the
configured ``open_brain`` MCP server is actually usable before an agent session
starts, so Hermes does not pretend it has durable memory when Brain1 is down.

The gate performs the same checks Alex requested for Studio1 reliability:

1. MCP connection/tool discovery (equivalent to ``hermes mcp test open_brain``).
2. ``brain_stats`` tool call.
3. ``search_brain`` tool call.
4. ``capture_memory`` test call.

It never reads secret-bearing files.  It only uses already-loaded Hermes config
and the MCP transport configured there.
"""
from __future__ import annotations

import asyncio
import json
import os
import socket
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Brain1StartupGateError(RuntimeError):
    """Raised when Brain1 is configured but fails the hard startup gate."""


@dataclass
class Brain1StartupGateResult:
    ok: bool
    checked_at_utc: str
    server_name: str
    transport: str
    tool_count: int = 0
    required_tools_present: bool = False
    brain_stats_ok: bool = False
    search_ok: bool = False
    capture_ok: bool = False
    elapsed_ms: int = 0
    error: str | None = None
    receipt_path: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _safe_transport_label(config: dict[str, Any]) -> str:
    if config.get("url"):
        return str(config.get("url"))
    if config.get("command"):
        # Do not include args/env: they may contain paths or interpolated values.
        return f"stdio:{config.get('command')}"
    return "unknown"


def _receipt_path() -> Path:
    from hermes_cli.config import get_hermes_home

    return get_hermes_home() / "brain1_startup_gate.json"


def _write_receipt(result: Brain1StartupGateResult) -> Brain1StartupGateResult:
    path = _receipt_path()
    result.receipt_path = str(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(result), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception:
        # Receipt write failure should be surfaced inside the gate result, but
        # should not mask the original connectivity result.
        if result.ok:
            result.ok = False
            result.error = "Brain1 startup gate passed but receipt write failed"
    return result


def _extract_text_tool_result(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if text:
            parts.append(str(text))
    return "\n".join(parts)


async def _call_required_tool(server: Any, tool_name: str, arguments: dict[str, Any]) -> str:
    response = await server.session.call_tool(tool_name, arguments=arguments)
    if getattr(response, "isError", False):
        text = _extract_text_tool_result(response) or "MCP tool returned an error"
        raise Brain1StartupGateError(f"{tool_name} failed: {text[:500]}")
    text = _extract_text_tool_result(response)
    structured = getattr(response, "structuredContent", None)
    if structured is not None and not text:
        text = json.dumps(structured, ensure_ascii=False)
    if text is None:
        text = ""
    return text


def _mcp_available() -> bool:
    try:
        from tools import mcp_tool  # noqa: F401
        return bool(getattr(mcp_tool, "_MCP_AVAILABLE", False))
    except Exception:
        return False


def run_brain1_startup_gate(*, server_name: str = "open_brain", exit_on_failure: bool = False) -> Brain1StartupGateResult:
    """Run the hard Brain1 startup gate.

    If ``open_brain`` is not configured, this returns ``ok=True`` because the
    gate is configuration-scoped for general Hermes users.  On Alex's Studio1
    profile, ``open_brain`` is configured and therefore becomes mandatory.
    """

    started = time.monotonic()
    checked_at = _utc_now()

    # Emergency escape hatch for repair sessions.  It is intentionally env-only
    # and leaves a receipt; normal sessions should not set it.
    if os.environ.get("HERMES_SKIP_BRAIN1_STARTUP_GATE") == "1":
        result = Brain1StartupGateResult(
            ok=True,
            checked_at_utc=checked_at,
            server_name=server_name,
            transport="skipped-by-env",
            elapsed_ms=0,
            error="Skipped by HERMES_SKIP_BRAIN1_STARTUP_GATE=1",
        )
        return _write_receipt(result)

    try:
        from hermes_cli.mcp_config import _get_mcp_servers
        from tools.mcp_tool import _connect_server, _ensure_mcp_loop, _run_on_mcp_loop, _stop_mcp_loop
    except Exception as exc:
        result = Brain1StartupGateResult(
            ok=False,
            checked_at_utc=checked_at,
            server_name=server_name,
            transport="import-failed",
            elapsed_ms=int((time.monotonic() - started) * 1000),
            error=f"Brain1 startup gate import failed: {type(exc).__name__}: {exc}",
        )
        result = _write_receipt(result)
        if exit_on_failure:
            _print_failure_and_exit(result)
        return result

    servers = _get_mcp_servers()
    cfg = servers.get(server_name)
    if not cfg:
        result = Brain1StartupGateResult(
            ok=True,
            checked_at_utc=checked_at,
            server_name=server_name,
            transport="not-configured",
            elapsed_ms=int((time.monotonic() - started) * 1000),
        )
        return _write_receipt(result)

    enabled = cfg.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() in {"true", "1", "yes", "on"}
    if not enabled:
        result = Brain1StartupGateResult(
            ok=False,
            checked_at_utc=checked_at,
            server_name=server_name,
            transport=_safe_transport_label(cfg),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            error="Brain1 MCP server is configured but disabled",
        )
        result = _write_receipt(result)
        if exit_on_failure:
            _print_failure_and_exit(result)
        return result

    if not _mcp_available():
        result = Brain1StartupGateResult(
            ok=False,
            checked_at_utc=checked_at,
            server_name=server_name,
            transport=_safe_transport_label(cfg),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            error="MCP SDK unavailable; cannot verify Brain1 durable memory",
        )
        result = _write_receipt(result)
        if exit_on_failure:
            _print_failure_and_exit(result)
        return result

    required = {"brain_stats", "search_brain", "capture_memory"}
    result = Brain1StartupGateResult(
        ok=False,
        checked_at_utc=checked_at,
        server_name=server_name,
        transport=_safe_transport_label(cfg),
    )

    async def _run_gate() -> None:
        connect_timeout = float(cfg.get("connect_timeout", 30))
        server = await asyncio.wait_for(_connect_server(server_name, cfg), timeout=connect_timeout)
        try:
            tool_names = {getattr(t, "name", "") for t in getattr(server, "_tools", [])}
            result.tool_count = len(tool_names)
            missing = sorted(required - tool_names)
            if missing:
                raise Brain1StartupGateError(f"open_brain missing required tools: {', '.join(missing)}")
            result.required_tools_present = True

            stats_text = await _call_required_tool(server, "brain_stats", {})
            if not stats_text.strip():
                raise Brain1StartupGateError("brain_stats returned empty result")
            result.brain_stats_ok = True

            search_text = await _call_required_tool(
                server,
                "search_brain",
                {"query": "Hermes Brain1 startup preflight", "n_results": 1},
            )
            # Empty search results are acceptable; a successful tool response is
            # enough to prove query path and storage layer are alive.
            if search_text is None:
                raise Brain1StartupGateError("search_brain returned no result object")
            result.search_ok = True

            host = socket.gethostname()
            capture_text = await _call_required_tool(
                server,
                "capture_memory",
                {
                    "content": (
                        "Hermes Brain1 startup preflight capture test succeeded. "
                        f"host={host}; checked_at_utc={checked_at}; no secrets included."
                    ),
                    "target": "memory",
                    "memory_type": "startup_preflight",
                    "project": "hermes-agent",
                    "tags": "brain1,startup_gate,preflight",
                    "importance": 1,
                    "confidence": 5,
                },
            )
            if capture_text is None:
                raise Brain1StartupGateError("capture_memory returned no result object")
            result.capture_ok = True
            result.ok = True
        finally:
            await server.shutdown()

    try:
        _ensure_mcp_loop()
        _run_on_mcp_loop(_run_gate(), timeout=90)
    except BaseException as exc:
        result.ok = False
        result.error = f"Brain1 startup gate failed: {type(exc).__name__}: {exc}"
    finally:
        try:
            _stop_mcp_loop()
        except Exception:
            pass

    result.elapsed_ms = int((time.monotonic() - started) * 1000)
    result = _write_receipt(result)
    if exit_on_failure and not result.ok:
        _print_failure_and_exit(result)
    return result


def _print_failure_and_exit(result: Brain1StartupGateResult) -> None:
    print("", file=sys.stderr)
    print("Brain1 hard startup gate failed.", file=sys.stderr)
    print("Hermes will not start an agent session that pretends durable memory is available.", file=sys.stderr)
    print(f"Server: {result.server_name}", file=sys.stderr)
    print(f"Transport: {result.transport}", file=sys.stderr)
    if result.error:
        print(f"Error: {result.error}", file=sys.stderr)
    if result.receipt_path:
        print(f"Receipt: {result.receipt_path}", file=sys.stderr)
    print("", file=sys.stderr)
    raise SystemExit(86)


__all__ = ["Brain1StartupGateError", "Brain1StartupGateResult", "run_brain1_startup_gate"]
