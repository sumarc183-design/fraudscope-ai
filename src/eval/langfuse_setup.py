"""
Langfuse tracing setup to observe every agent run: latency per step,
cost/tokens of LLM calls, and a link to individual traces for debugging.

The Langfuse v4 SDK changed its LangChain integration compared with previous
versions (the CallbackHandler now lives in langfuse.langchain and reads the
credentials directly from the LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY /
LANGFUSE_HOST environment variables instead of constructor arguments).

Usage: pass `get_callback_config()` as `config` when invoking the LangGraph
graph, then call `flush_langfuse()` at the end of the script to make sure
the traces are sent before the process ends (the v4 SDK sends traces in
background batches).
"""

import os

from dotenv import load_dotenv
from langfuse import get_client
from langfuse.langchain import CallbackHandler

load_dotenv()


def get_callback_config() -> dict:
    """Ready-to-use config for app.invoke(state, config=get_callback_config())."""
    if not is_langfuse_configured():
        return {}
    # Built here (not at module level) so that the Langfuse client is never
    # initialised before checking that the credentials exist.
    return {"callbacks": [CallbackHandler()]}


def flush_langfuse() -> None:
    """
    Call at the end of a script (or API endpoint) to force the pending
    traces to be sent immediately, instead of waiting for the SDK's next
    automatic batch.
    """
    get_client().flush()


def is_langfuse_configured() -> bool:
    """Used to switch tracing off cleanly when no key is provided."""
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))
