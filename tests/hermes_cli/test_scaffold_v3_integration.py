from pathlib import Path

from hermes_cli.scaffold_v3_integration import (
    apply_scaffold_v3_to_system_prompt,
    clear_scaffold_v3_cache,
    scaffold_v3_enabled,
)


def test_scaffold_flag_defaults_off_identity(monkeypatch):
    monkeypatch.delenv("SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.delenv("HERMES_SCAFFOLD_V3_ENABLED", raising=False)
    clear_scaffold_v3_cache()

    original = "BASE SYSTEM PROMPT"

    assert scaffold_v3_enabled() is False
    assert apply_scaffold_v3_to_system_prompt(original) == original


def test_scaffold_flag_on_prepends_text(monkeypatch, tmp_path):
    scaffold_path = tmp_path / "scaffold_v3.txt"
    scaffold_path.write_text("SCAFFOLD V3\n", encoding="utf-8")
    monkeypatch.setenv("SCAFFOLD_V3_ENABLED", "1")
    monkeypatch.setenv("SCAFFOLD_V3_PATH", str(scaffold_path))
    clear_scaffold_v3_cache()

    result = apply_scaffold_v3_to_system_prompt("BASE SYSTEM PROMPT")

    assert result == "SCAFFOLD V3\n\nBASE SYSTEM PROMPT"


def test_scaffold_flag_on_with_empty_base_returns_scaffold(monkeypatch, tmp_path):
    scaffold_path = tmp_path / "scaffold_v3.txt"
    scaffold_path.write_text("SCAFFOLD V3\n", encoding="utf-8")
    monkeypatch.setenv("SCAFFOLD_V3_ENABLED", "true")
    monkeypatch.setenv("SCAFFOLD_V3_PATH", str(scaffold_path))
    clear_scaffold_v3_cache()

    assert apply_scaffold_v3_to_system_prompt("") == "SCAFFOLD V3"


def test_scaffold_flag_on_missing_file_fails_open(monkeypatch, tmp_path):
    missing_path = tmp_path / "missing.txt"
    monkeypatch.setenv("SCAFFOLD_V3_ENABLED", "on")
    monkeypatch.setenv("SCAFFOLD_V3_PATH", str(missing_path))
    clear_scaffold_v3_cache()

    original = "BASE SYSTEM PROMPT"

    assert apply_scaffold_v3_to_system_prompt(original) == original


def test_namespaced_flag_alias(monkeypatch, tmp_path):
    scaffold_path = tmp_path / "scaffold_v3.txt"
    scaffold_path.write_text("SCAFFOLD V3", encoding="utf-8")
    monkeypatch.delenv("SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.setenv("HERMES_SCAFFOLD_V3_ENABLED", "yes")
    monkeypatch.setenv("HERMES_SCAFFOLD_V3_PATH", str(scaffold_path))
    clear_scaffold_v3_cache()

    assert scaffold_v3_enabled() is True
    assert apply_scaffold_v3_to_system_prompt("BASE") == "SCAFFOLD V3\n\nBASE"
