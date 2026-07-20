"""
Configuration du tracing Langfuse pour observer chaque exécution de l'agent :
latence par étape, coût/tokens des appels LLM, et lien vers les traces
individuelles pour le debug.

Le SDK Langfuse v4 a changé son intégration LangChain par rapport aux
versions précédentes (le CallbackHandler se trouve maintenant dans
langfuse.langchain, et lit les credentials directement depuis les
variables d'environnement LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY /
LANGFUSE_HOST plutôt que de les recevoir en argument du constructeur).

Usage : passer `get_callback_config()` en tant que `config` lors de
l'appel au graphe LangGraph, puis appeler `flush_langfuse()` en fin de
script pour s'assurer que les traces sont bien envoyées avant la fin du
process (le SDK v4 envoie les traces en arrière-plan par batch).
"""

import os

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

# Le client Langfuse global lit automatiquement LANGFUSE_PUBLIC_KEY,
# LANGFUSE_SECRET_KEY et LANGFUSE_HOST depuis l'environnement.
langfuse_handler = CallbackHandler()


def get_callback_config() -> dict:
    """Config prête à l'emploi pour app.invoke(state, config=get_callback_config())."""
    return {"callbacks": [langfuse_handler]}


def flush_langfuse() -> None:
    """
    À appeler en fin de script (ou d'endpoint API) pour forcer l'envoi
    immédiat des traces en attente, plutôt que d'attendre le prochain
    batch automatique du SDK.
    """
    get_client().flush()


def is_langfuse_configured() -> bool:
    """Utile pour désactiver le tracing proprement si aucune clé n'est fournie."""
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
