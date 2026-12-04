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

The free-text claim summary is masked before anything is sent to Langfuse,
unless LANGFUSE_KEEP_FREE_TEXT=1: it is the one field where a user could type
real personal data. The structured claim fields stay visible, as they are
needed to debug the scoring.
"""

import os
import re

from dotenv import load_dotenv
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

load_dotenv()

MASK = "[free text masked]"
_SUMMARY_IN_PROMPT = re.compile(r"(Summary: ).*?(\n\nStructured claim data)", re.DOTALL)
_client = None


def mask_free_text(data=None, **_kwargs):
    """Langfuse mask: replaces the claim summary wherever it appears (the
    agent's first message and the `claim_summary` argument of the report
    tool), recursively in dicts and lists."""
    if isinstance(data, str):
        return _SUMMARY_IN_PROMPT.sub(rf"\g<1>{MASK}\g<2>", data)
    if isinstance(data, dict):
        return {k: MASK if k == "claim_summary" else mask_free_text(v) for k, v in data.items()}
    if isinstance(data, list | tuple):
        return type(data)(mask_free_text(v) for v in data)
    return data


def get_callback_config() -> dict:
    """Ready-to-use config for app.invoke(state, config=get_callback_config())."""
    global _client
    if not is_langfuse_configured():
        return {}
    # Built here (not at module level) so that the Langfuse client is never
    # initialised before checking that the credentials exist. The first client
    # created becomes the one the CallbackHandler uses.
    if _client is None:
        keep = os.getenv("LANGFUSE_KEEP_FREE_TEXT") == "1"
        _client = Langfuse(mask=None if keep else mask_free_text)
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
