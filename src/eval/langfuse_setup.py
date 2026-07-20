"""
Configuration du tracing Langfuse pour observer chaque exécution de l'agent :
latence par étape, coût/tokens des appels LLM, et lien vers les traces
individuelles pour le debug.

Usage : importer `langfuse_handler` et le passer en callback lors de l'appel
au graphe LangGraph (`app.invoke(..., config={"callbacks": [langfuse_handler]})`).
"""

import os

from dotenv import load_dotenv
from langfuse.callback import CallbackHandler

load_dotenv()

langfuse_handler = CallbackHandler(
    public_key=os.getenv("LANGFUSE_PUBLIC_KEY"),
    secret_key=os.getenv("LANGFUSE_SECRET_KEY"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
)


def get_callback_config() -> dict:
    """Config prête à l'emploi pour app.invoke(state, config=get_callback_config())."""
    return {"callbacks": [langfuse_handler]}
