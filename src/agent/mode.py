"""
Investigation mode and LLM provider selection, with no heavy dependency.

Kept apart from `graph.py` so that the offline demo (Streamlit, API) can start
without installing LangChain, LangGraph, MLflow or Langfuse.

Providers (`LLM_PROVIDER` variable):
- `anthropic` (default): Claude, with `ANTHROPIC_API_KEY`;
- `ollama`: local LLM served by Ollama, with no key and no cost, e.g. `qwen2.5:7b`.
"""

import os

PROVIDERS = {"anthropic", "ollama"}
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5", "ollama": "qwen2.5:7b"}


def llm_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError("LLM_PROVIDER must be anthropic or ollama.")
    return provider


def llm_model(provider: str | None = None) -> str:
    provider = provider or llm_provider()
    return os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]


def llm_configured() -> bool:
    """True when the agent has an LLM: an Anthropic key, or Ollama chosen explicitly."""
    return llm_provider() == "ollama" or bool(os.getenv("ANTHROPIC_API_KEY"))


def should_use_offline_mode(offline: bool | None = None) -> bool:
    if offline is not None:
        return offline

    mode = os.getenv("FRAUDSCOPE_MODE", "auto").strip().lower()
    if mode not in {"auto", "offline", "online"}:
        raise ValueError("FRAUDSCOPE_MODE must be auto, offline or online.")
    return mode == "offline" or (mode == "auto" and not llm_configured())
