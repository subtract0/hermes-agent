"""Fail-open ProductionRetrieverV1 integration for Hermes inbound turns.

This module is intentionally optional and feature-flagged.  Import failures,
retriever failures, and malformed packets must never block the inbound path.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

_FLAG = "HERMES_PRODUCTION_RETRIEVER_ENABLED"
_TRACEVAULT_ROOT = Path(os.getenv("TRACEVAULT_ROOT", "/Users/am/Code/tracevault"))
_DEFAULT_TELEMETRY = Path(os.getenv("HERMES_PRODUCTION_RETRIEVER_TELEMETRY_PATH", str(Path.home() / ".hermes" / "production_retriever_v1_telemetry.jsonl")))
_RETRIEVER: Any | None = None
_LAST_PACKET: dict[str, Any] | None = None
_LAST_ERROR: str | None = None


def enabled() -> bool:
    return os.getenv(_FLAG) == "1"


def reset_for_tests() -> None:
    global _RETRIEVER, _LAST_PACKET, _LAST_ERROR
    _RETRIEVER = None
    _LAST_PACKET = None
    _LAST_ERROR = None


def get_last_packet() -> dict[str, Any] | None:
    return _LAST_PACKET


def get_last_error() -> str | None:
    return _LAST_ERROR


def _ensure_tracevault_import_path() -> None:
    root = str(_TRACEVAULT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _get_retriever() -> Any:
    global _RETRIEVER
    if _RETRIEVER is None:
        _ensure_tracevault_import_path()
        from scripts.production_retriever_v1 import ProductionRetrieverV1

        _RETRIEVER = ProductionRetrieverV1(telemetry_path=_DEFAULT_TELEMETRY, use_brain1=True)
    return _RETRIEVER


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content, ensure_ascii=False, default=str)
    except Exception:
        return str(content)


def build_recent_context(messages: Iterable[dict[str, Any]] | None, max_chars: int = 4000) -> str:
    if not messages:
        return ""
    chunks: list[str] = []
    for msg in list(messages)[-8:]:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "unknown")
        if role == "system":
            continue
        text = _message_text(msg).strip()
        if text:
            chunks.append(f"{role}: {text}")
    joined = "\n".join(chunks)
    return joined[-max_chars:]


def format_packet_for_prompt(packet: dict[str, Any]) -> str:
    evidence = packet.get("available_evidence") or []
    lines = [
        "<CONTEXT_PACKET_JSON>",
        json.dumps(packet, ensure_ascii=False, sort_keys=True, default=str)[:6000],
        "</CONTEXT_PACKET_JSON>",
        "Use the context packet as bounded operational evidence. Do not claim missing context when the packet or current thread supplies it. If evidence is weak, state uncertainty and continue safely.",
    ]
    if evidence:
        ids = [str(e.get("evidence_id")) for e in evidence[:6] if isinstance(e, dict) and e.get("evidence_id")]
        if ids:
            lines.append("Selected evidence IDs: " + ", ".join(ids))
    return "\n".join(lines)


def build_system_addendum(user_message: str, recent_context: str = "", user_intent: str | None = None) -> str:
    global _LAST_PACKET, _LAST_ERROR
    _LAST_PACKET = None
    _LAST_ERROR = None
    if not enabled():
        return ""
    try:
        packet = _get_retriever().retrieve(
            prompt=user_message,
            recent_context=recent_context,
            user_intent=user_intent or "",
            top_k=6,
        )
        _LAST_PACKET = packet
        return format_packet_for_prompt(packet)
    except Exception as exc:  # fail-open by design
        _LAST_ERROR = repr(exc)
        logger.warning("production_retriever_v1 failed open: %s", exc)
        return ""


def apply_to_system_prompt(system_prompt: str, user_message: str, conversation_messages: Iterable[dict[str, Any]] | None = None, user_intent: str | None = None) -> str:
    addendum = build_system_addendum(user_message, build_recent_context(conversation_messages), user_intent=user_intent)
    if not addendum:
        return system_prompt
    return (system_prompt or "") + "\n\n" + addendum


def integration_metadata() -> dict[str, Any]:
    return {
        "env_var": _FLAG,
        "enabled": enabled(),
        "tracevault_root": str(_TRACEVAULT_ROOT),
        "telemetry_path": str(_DEFAULT_TELEMETRY),
    }
