"""Local evidence_record_v1 emission for Hermes/Pi actions.

The sink is append-only JSONL and intentionally fail-open: evidence capture must
never block the user action it describes.  Records are designed for TraceVault
retrieval/indexing, not for secrets or raw transcript archival.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

SCHEMA_VERSION = "evidence_record_v1"
DEFAULT_RELATIVE_SINK = Path(".hermes") / "evidence_records_v1.jsonl"
MAX_TEXT_CHARS = 4000
MAX_RESULT_CHARS = 4000

_SECRET_PATTERNS = [
    re.compile(r"(?i)authorization\s*:\s*bearer\s+[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password|passwd|bearer|authorization|credential)\s*[:=]\s*(?:bearer\s+)?[^\s,;\"']+"),
    re.compile(r"sk-[A-Za-z0-9]{12,}"),
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
]

_SENSITIVE_KEYS = {
    "api_key", "apikey", "key", "token", "secret", "password", "passwd",
    "authorization", "auth", "credential", "credentials", "bearer",
    "access_token", "refresh_token", "private_key",
}

_LOCK = threading.Lock()


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sink_path() -> Path:
    configured = os.getenv("HERMES_EVIDENCE_RECORDS_PATH")
    if configured:
        return Path(configured).expanduser()
    return Path.home() / DEFAULT_RELATIVE_SINK


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower().replace("-", "_")
    return lowered in _SENSITIVE_KEYS or any(part in lowered for part in ("token", "secret", "password", "credential"))


def redact(value: Any) -> Any:
    """Return a JSON-safe, secret-redacted, bounded copy of *value*."""
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            key = str(k)
            out[key] = "[REDACTED]" if _is_sensitive_key(key) else redact(v)
        return out
    if isinstance(value, (list, tuple, set)):
        return [redact(v) for v in list(value)[:100]]
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        text = value
        for pattern in _SECRET_PATTERNS:
            text = pattern.sub(lambda m: m.group(0).split(":", 1)[0] + ": [REDACTED]" if ":" in m.group(0) else "[REDACTED]", text)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + f"...[truncated {len(text) - MAX_TEXT_CHARS} chars]"
        return text
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact(str(value))


def _result_summary(result: Any) -> dict[str, Any]:
    text = result if isinstance(result, str) else json.dumps(redact(result), ensure_ascii=False, sort_keys=True, default=str)
    redacted = redact(text)
    if not isinstance(redacted, str):
        redacted = str(redacted)
    digest = hashlib.sha256(redacted.encode("utf-8", errors="replace")).hexdigest()
    return {
        "sha256": digest,
        "chars": len(redacted),
        "preview": redacted[:MAX_RESULT_CHARS],
    }


def _detect_success(result: Any, explicit_error: bool | None = None) -> bool:
    if explicit_error is not None:
        return not explicit_error
    if isinstance(result, str):
        try:
            parsed = json.loads(result)
        except Exception:
            parsed = None
        if isinstance(parsed, Mapping):
            if parsed.get("error"):
                return False
            if parsed.get("success") is False:
                return False
        lowered = result[:500].lower()
        if lowered.startswith("error executing") or "traceback" in lowered:
            return False
    return True


def build_action_evidence_record(
    *,
    action_name: str,
    action_args: Mapping[str, Any] | None = None,
    result: Any = None,
    duration_ms: int | None = None,
    session_id: str | None = None,
    task_id: str | None = None,
    tool_call_id: str | None = None,
    source: str = "hermes",
    status: str | None = None,
    error: bool | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    safe_args = redact(dict(action_args or {}))
    safe_result = _result_summary(result)
    success = _detect_success(result, error)
    status_value = status or ("ok" if success else "error")
    created = utc_now()
    basis = json.dumps({
        "created_at_utc": created,
        "source": source,
        "action_name": action_name,
        "tool_call_id": tool_call_id,
        "task_id": task_id,
        "result_sha256": safe_result["sha256"],
    }, sort_keys=True, ensure_ascii=False)
    record_id = "evr1_" + hashlib.sha256((basis + str(uuid.uuid4())).encode()).hexdigest()[:24]
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": record_id,
        "created_at_utc": created,
        "producer": "hermes-agent",
        "source": source,
        "evidence_type": "action_receipt",
        "summary": f"{source} action {action_name} completed with status={status_value}",
        "content": {
            "action_name": action_name,
            "action_args": safe_args,
            "result": safe_result,
            "status": status_value,
            "duration_ms": duration_ms,
        },
        "metadata": {
            "host": socket.gethostname(),
            "pid": os.getpid(),
            "session_id": session_id or "",
            "task_id": task_id or "",
            "tool_call_id": tool_call_id or "",
            **redact(dict(extra or {})),
        },
        "training_eligible": False,
        "eligibility_reason": "operator action evidence/receipt only; not training data",
    }


def append_evidence_record(record: Mapping[str, Any], path: Path | None = None) -> Path:
    sink = path or _sink_path()
    sink.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False, sort_keys=True, default=str)
    with _LOCK:
        with sink.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return sink


def emit_action_evidence(**kwargs: Any) -> Path | None:
    """Build and append an action evidence record.  Fail-open on all errors."""
    if os.getenv("HERMES_EVIDENCE_RECORDS_DISABLED", "").lower() in {"1", "true", "yes"}:
        return None
    try:
        record = build_action_evidence_record(**kwargs)
        return append_evidence_record(record)
    except Exception:
        return None


def validate_record(record: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    required = ["schema_version", "record_id", "created_at_utc", "producer", "evidence_type", "summary", "content", "metadata", "training_eligible", "eligibility_reason"]
    for key in required:
        if key not in record:
            errors.append(f"missing:{key}")
    if record.get("schema_version") != SCHEMA_VERSION:
        errors.append("bad_schema_version")
    if record.get("training_eligible") is not False:
        errors.append("training_eligible_not_false")
    content = record.get("content")
    if not isinstance(content, Mapping):
        errors.append("content_not_object")
    else:
        for key in ["action_name", "action_args", "result", "status"]:
            if key not in content:
                errors.append(f"content_missing:{key}")
    return errors
