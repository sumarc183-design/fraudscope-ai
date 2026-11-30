"""
Choix du mode d'investigation et du fournisseur LLM, sans dépendance lourde.

Séparé de `graph.py` pour que la démo offline (Streamlit, API) puisse démarrer
sans installer LangChain, LangGraph, MLflow ni Langfuse.

Fournisseurs (variable `LLM_PROVIDER`) :
- `anthropic` (défaut) : Claude, avec `ANTHROPIC_API_KEY` ;
- `ollama` : LLM local servi par Ollama, sans clé ni coût, par ex. `qwen2.5:7b`.
"""

import os

PROVIDERS = {"anthropic", "ollama"}
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5", "ollama": "qwen2.5:7b"}


def llm_provider() -> str:
    provider = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError("LLM_PROVIDER doit valoir anthropic ou ollama.")
    return provider


def llm_model(provider: str | None = None) -> str:
    provider = provider or llm_provider()
    return os.getenv("LLM_MODEL") or DEFAULT_MODELS[provider]


def llm_configured() -> bool:
    """Vrai si l'agent dispose d'un LLM : clé Anthropic, ou Ollama choisi explicitement."""
    return llm_provider() == "ollama" or bool(os.getenv("ANTHROPIC_API_KEY"))


def should_use_offline_mode(offline: bool | None = None) -> bool:
    if offline is not None:
        return offline

    mode = os.getenv("FRAUDSCOPE_MODE", "auto").strip().lower()
    if mode not in {"auto", "offline", "online"}:
        raise ValueError("FRAUDSCOPE_MODE doit valoir auto, offline ou online.")
    return mode == "offline" or (mode == "auto" and not llm_configured())
