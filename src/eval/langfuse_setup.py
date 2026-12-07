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

No free text is sent to Langfuse unless LANGFUSE_KEEP_FREE_TEXT=1: the claim
summary is the one field where a user could type real personal data, and the
LLM can repeat it anywhere (answer, tool arguments, error message). The mask is
therefore an allow-list: only known keys, the numbers under them and a few
known labels (tool names, roles, risk levels) are kept; errors are reduced to
their type. Steps, durations, token counts, scores and drivers stay visible.
"""

import json
import os

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langfuse import Langfuse, get_client
from langfuse.langchain import CallbackHandler

from src.api.schemas import ClaimData

load_dotenv()

MASK = "[free text masked]"
MASKED_KEY = "[key masked]"

_SCORE_KEYS = {
    "fraud_probability", "risk_level", "decision_threshold", "model_version",
    "investigation_recommended", "top_factors", "feature", "contribution",
}
_MESSAGE_KEYS = {
    "messages", "role", "type", "name", "content", "tool_calls", "args", "status",
    "usage_metadata", "input_tokens", "output_tokens", "total_tokens",
}
_TOOL_KEYS = {"claim_id", "claim_data", "claim_summary", "score", "regulation_context", "query"}
_KNOWN_KEYS = _SCORE_KEYS | _MESSAGE_KEYS | _TOOL_KEYS | set(ClaimData.model_fields)
_KNOWN_LABELS = set(ClaimData.model_fields) | {
    "score_claim", "search_regulation", "generate_investigation_report",
    "system", "human", "user", "ai", "assistant", "tool", "tool_call",
    "success", "error", "low", "medium", "high",
}
_client = None


def mask_free_text(data=None, **_kwargs):
    """Langfuse mask, as an allow-list: whatever is not a known key, a number
    under a known key or a known label is replaced, at any depth."""
    return _mask(data, known_key=False)


def _mask(data, known_key: bool):
    if data is None or isinstance(data, bool):
        return data
    if isinstance(data, int | float):
        return data if known_key else MASK
    if isinstance(data, str):
        if data in _KNOWN_LABELS:
            return data
        if data.startswith("{"):  # tool results travel as JSON text
            try:
                return _mask(json.loads(data), known_key=False)
            except ValueError:
                pass
        return MASK
    if isinstance(data, dict):
        masked = {}
        for key, value in data.items():
            known = isinstance(key, str) and key in _KNOWN_KEYS
            masked[key if known else f"{MASKED_KEY} {len(masked)}"] = _mask(value, known)
        return masked
    if isinstance(data, list | tuple):
        return [_mask(value, known_key) for value in data]
    if hasattr(data, "model_dump"):  # LangChain messages and other pydantic objects
        return _mask(data.model_dump(), known_key=False)
    return MASK


class PrivateCallbackHandler(CallbackHandler):
    """The SDK mask does not cover error messages, sent as a status: only the
    type of the error is kept."""

    def _get_error_level_and_status_message(self, error):
        level, _message = super()._get_error_level_and_status_message(error)
        return level, type(error).__name__

    def on_tool_end(self, output, **kwargs):
        if isinstance(output, ToolMessage) and output.status == "error":
            output = output.model_copy(update={"content": MASK})
        return super().on_tool_end(output, **kwargs)


def get_callback_config() -> dict:
    """Ready-to-use config for app.invoke(state, config=get_callback_config())."""
    global _client
    if not is_langfuse_configured():
        return {}
    # Built here (not at module level) so that the Langfuse client is never
    # initialised before checking that the credentials exist. The first client
    # created becomes the one the CallbackHandler uses.
    keep = os.getenv("LANGFUSE_KEEP_FREE_TEXT") == "1"
    if _client is None:
        _client = Langfuse(mask=None if keep else mask_free_text)
    handler = CallbackHandler if keep else PrivateCallbackHandler
    return {"callbacks": [handler(public_key=os.environ["LANGFUSE_PUBLIC_KEY"])]}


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
