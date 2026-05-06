import os

from hermes_cli import production_retriever_integration as pri


class FakeRetriever:
    def __init__(self, raises=False):
        self.raises = raises
        self.calls = []

    def retrieve(self, **kwargs):
        self.calls.append(kwargs)
        if self.raises:
            raise RuntimeError("boom")
        return {
            "schema_version": "context_packet_v1",
            "task_intent": "answer_or_execute",
            "known_state": ["known receipt"],
            "needed_action": "answer directly",
            "available_evidence": [{"evidence_id": "ev_test", "text": "known receipt"}],
            "forbidden_claims": ["generic acknowledgement"],
            "tool_receipts": ["ev_test"],
            "uncertainty": {"no_useful_evidence": False, "brain1_unavailable": False},
            "family_tag": "generic_ack_instead_execution",
        }


def test_flag_off_retriever_not_called(monkeypatch):
    fake = FakeRetriever()
    monkeypatch.delenv("HERMES_PRODUCTION_RETRIEVER_ENABLED", raising=False)
    pri.reset_for_tests()
    monkeypatch.setattr(pri, "_RETRIEVER", fake)
    out = pri.apply_to_system_prompt("SYSTEM", "hello", [{"role": "user", "content": "hello"}])
    assert out == "SYSTEM"
    assert fake.calls == []
    assert pri.get_last_packet() is None


def test_flag_on_retriever_called_and_packet_prepended(monkeypatch):
    fake = FakeRetriever()
    monkeypatch.setenv("HERMES_PRODUCTION_RETRIEVER_ENABLED", "1")
    pri.reset_for_tests()
    monkeypatch.setattr(pri, "_RETRIEVER", fake)
    out = pri.apply_to_system_prompt("SYSTEM", "I approve", [{"role": "user", "content": "prior"}])
    assert out.startswith("SYSTEM\n\n<CONTEXT_PACKET_JSON>")
    assert "ev_test" in out
    assert fake.calls
    assert fake.calls[0]["prompt"] == "I approve"
    assert "prior" in fake.calls[0]["recent_context"]
    assert pri.get_last_packet()["available_evidence"][0]["evidence_id"] == "ev_test"


def test_retriever_raises_inbound_path_still_works(monkeypatch):
    fake = FakeRetriever(raises=True)
    monkeypatch.setenv("HERMES_PRODUCTION_RETRIEVER_ENABLED", "1")
    pri.reset_for_tests()
    monkeypatch.setattr(pri, "_RETRIEVER", fake)
    out = pri.apply_to_system_prompt("SYSTEM", "What's the status?", [])
    assert out == "SYSTEM"
    assert fake.calls
    assert pri.get_last_packet() is None
    assert "RuntimeError" in pri.get_last_error()
