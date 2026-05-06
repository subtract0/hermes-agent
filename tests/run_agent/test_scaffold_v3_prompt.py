from hermes_cli.scaffold_v3_integration import clear_scaffold_v3_cache
from run_agent import AIAgent


def _agent_prompt() -> str:
    """Build the prompt without constructing an LLM client/provider."""
    agent = AIAgent.__new__(AIAgent)
    agent.skip_context_files = True
    agent.load_soul_identity = False
    agent.valid_tool_names = []
    agent._tool_use_enforcement = False
    agent.model = "scaffold-smoke-model"
    agent.provider = "smoke"
    agent._memory_store = None
    agent._memory_enabled = False
    agent._user_profile_enabled = False
    agent._memory_manager = None
    agent.pass_session_id = False
    agent.session_id = None
    agent.platform = None
    return agent._build_system_prompt()


def test_aiagent_scaffold_flag_off_leaves_prompt_unchanged(monkeypatch):
    monkeypatch.delenv("SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.delenv("HERMES_SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.delenv("SCAFFOLD_V3_PATH", raising=False)
    monkeypatch.delenv("HERMES_SCAFFOLD_V3_PATH", raising=False)
    clear_scaffold_v3_cache()

    first = _agent_prompt()
    second = _agent_prompt()

    assert first == second


def test_aiagent_scaffold_flag_on_prepends_existing_prompt(monkeypatch, tmp_path):
    monkeypatch.delenv("HERMES_SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.delenv("HERMES_SCAFFOLD_V3_PATH", raising=False)
    monkeypatch.delenv("SCAFFOLD_V3_ENABLED", raising=False)
    monkeypatch.delenv("SCAFFOLD_V3_PATH", raising=False)
    clear_scaffold_v3_cache()
    baseline = _agent_prompt()

    scaffold_path = tmp_path / "scaffold_v3.txt"
    scaffold_path.write_text("STAGE 1 SCAFFOLD", encoding="utf-8")
    monkeypatch.setenv("SCAFFOLD_V3_ENABLED", "1")
    monkeypatch.setenv("SCAFFOLD_V3_PATH", str(scaffold_path))
    clear_scaffold_v3_cache()

    enabled = _agent_prompt()

    assert enabled == "STAGE 1 SCAFFOLD\n\n" + baseline
