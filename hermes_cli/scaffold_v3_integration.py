"""Default-off Phase A scaffold v3 system-prompt prepend integration.

This module intentionally implements only Stage 1 from TraceVault's
HERMES_INTEGRATION_KIT.md: prepend scaffold v3 to the existing system prompt
behind an explicit feature flag. It does not import or call corpus_rag.py and
therefore has no Brain1 request-time dependency.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_SCAFFOLD_V3_PATH = Path(
    "/Users/am/scripts/benchmarks/fleet_self_improver/"
    "runs/agentic_phaseA6_scaffold_v3_20260503T060948Z/scaffold_v3.txt"
)

_TRUE_VALUES = {"1", "true", "yes", "on", "enabled"}


def scaffold_v3_enabled() -> bool:
    """Return True only when the explicit Stage 1 feature flag is enabled.

    `SCAFFOLD_V3_ENABLED` is the documented flag from the integration request.
    `HERMES_SCAFFOLD_V3_ENABLED` is accepted as a namespaced alias for Hermes
    deployments. Both default to false/disabled.
    """
    raw = (
        os.getenv("SCAFFOLD_V3_ENABLED")
        or os.getenv("HERMES_SCAFFOLD_V3_ENABLED")
        or ""
    )
    return raw.strip().lower() in _TRUE_VALUES


def scaffold_v3_path() -> Path:
    """Resolve the scaffold file path, with an env override for smoke tests."""
    raw = (
        os.getenv("SCAFFOLD_V3_PATH")
        or os.getenv("HERMES_SCAFFOLD_V3_PATH")
        or ""
    ).strip()
    return Path(raw).expanduser() if raw else DEFAULT_SCAFFOLD_V3_PATH


@lru_cache(maxsize=8)
def _load_scaffold_text(path_str: str) -> str:
    path = Path(path_str).expanduser()
    text = path.read_text(encoding="utf-8")
    return text.strip()


def clear_scaffold_v3_cache() -> None:
    """Clear cached scaffold text; used by tests and config reload smokes."""
    _load_scaffold_text.cache_clear()


def apply_scaffold_v3_to_system_prompt(system_prompt: str) -> str:
    """Prepend scaffold v3 when enabled; otherwise return prompt unchanged.

    Fail-open behavior is intentional: if the flag is off, this is a pure
    identity function. If the flag is on but the scaffold cannot be read, Hermes
    logs a warning and keeps the original prompt rather than blocking the turn.
    """
    if not scaffold_v3_enabled():
        return system_prompt

    original_prompt = system_prompt or ""
    try:
        scaffold = _load_scaffold_text(str(scaffold_v3_path()))
    except Exception as exc:
        logger.warning("scaffold v3 integration failed open: %s", exc)
        return original_prompt

    if not scaffold:
        logger.warning("scaffold v3 integration failed open: scaffold file is empty")
        return original_prompt

    if original_prompt.strip():
        return scaffold + "\n\n" + original_prompt
    return scaffold
