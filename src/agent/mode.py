"""
Choix du mode d'investigation, sans dépendance lourde.

Séparé de `graph.py` pour que la démo offline (Streamlit, API) puisse démarrer
sans installer LangChain, LangGraph, MLflow ni Langfuse.
"""

import os


def should_use_offline_mode(offline: bool | None = None) -> bool:
    if offline is not None:
        return offline

    mode = os.getenv("FRAUDSCOPE_MODE", "auto").strip().lower()
    if mode not in {"auto", "offline", "online"}:
        raise ValueError("FRAUDSCOPE_MODE doit valoir auto, offline ou online.")
    return mode == "offline" or (mode == "auto" and not os.getenv("ANTHROPIC_API_KEY"))
