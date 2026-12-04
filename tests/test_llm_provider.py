import pytest

from src.agent.mode import (
    llm_configured,
    llm_model,
    llm_provider,
    should_use_offline_mode,
)


def test_default_provider_is_anthropic_and_needs_a_key(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert llm_provider() == "anthropic"
    assert llm_model() == "claude-sonnet-5"
    assert llm_configured() is False


def test_ollama_provider_runs_agent_without_anthropic_key(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("FRAUDSCOPE_MODE", "auto")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    assert llm_model() == "qwen2.5:7b"
    assert llm_configured() is True
    assert should_use_offline_mode() is False


def test_llm_model_variable_overrides_default(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_MODEL", "llama3.1:8b")

    assert llm_model() == "llama3.1:8b"


def test_unknown_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")

    with pytest.raises(ValueError):
        llm_provider()


def test_build_chat_model_uses_chat_ollama(monkeypatch):
    pytest.importorskip("langchain_ollama")
    from src.agent.graph import build_chat_model

    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    chat = build_chat_model()  # construction only: no network call

    assert type(chat).__name__ == "ChatOllama"
    assert chat.model == "qwen2.5:7b"
    assert chat.temperature == 0


def test_langfuse_mask_hides_the_free_text_summary():
    import pytest

    pytest.importorskip("langfuse")
    from src.eval.langfuse_setup import MASK, mask_free_text

    prompt = "Claim C-1\n\nSummary: Mr Dupont, 06 12 34 56 78\n\nStructured claim data: {'age': 35}"
    masked = mask_free_text(prompt)
    assert "Dupont" not in masked and MASK in masked and "'age': 35" in masked

    tool_args = {"claim_id": "C-1", "claim_summary": "Mr Dupont", "score": {"fraud_probability": 0.7}}
    assert mask_free_text(tool_args) == {"claim_id": "C-1", "claim_summary": MASK,
                                         "score": {"fraud_probability": 0.7}}
    assert mask_free_text([prompt])[0] == masked
