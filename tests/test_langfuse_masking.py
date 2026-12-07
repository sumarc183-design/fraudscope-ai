"""What Langfuse would really receive: every exported span, searched for a canary."""

from typing import Annotated, TypedDict

import pytest

pytest.importorskip("langfuse")
pytest.importorskip("langgraph")

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langfuse import Langfuse
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from src.eval import langfuse_setup

CANARY = "CANARY-Dupont-0612345678"


class State(TypedDict):
    messages: Annotated[list, add_messages]


@tool
def score_claim(claim_data: dict) -> dict:
    """Score a claim."""
    if claim_data.get("fail"):
        raise RuntimeError(f"bad value {CANARY}")
    return {"fraud_probability": 0.93, "risk_level": "high", "note": CANARY}


def _run_and_export(monkeypatch, *, fail: bool = False) -> str:
    """Runs a small agent whose every step repeats the canary; returns the export."""
    exporter = InMemorySpanExporter()
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", f"pk-test-{fail}-{id(exporter)}")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    monkeypatch.setattr(langfuse_setup, "_client", None)

    def offline_client(**kwargs):
        return Langfuse(span_exporter=exporter, tracer_provider=TracerProvider(), **kwargs)

    monkeypatch.setattr(langfuse_setup, "Langfuse", offline_client)
    args = {"claim_data": {"frame_price": 320.0, "comment": CANARY, CANARY: 1, "fail": fail}}
    model = GenericFakeChatModel(messages=iter([
        AIMessage(content=f"Let me score {CANARY}",
                  tool_calls=[{"name": "score_claim", "args": args, "id": "1"}]),
        AIMessage(content=f"The claim of {CANARY} is unusual."),
    ]))
    graph = StateGraph(State)
    graph.add_node("agent", lambda state: {"messages": [model.invoke(state["messages"])]})
    graph.add_node("tools", ToolNode([score_claim], handle_tool_errors=False))
    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    message = HumanMessage(content=f"Claim C-1\n\nSummary: {CANARY}\n\nStructured claim data: {{}}")
    config = langfuse_setup.get_callback_config()
    if fail:
        with pytest.raises(RuntimeError):
            graph.compile().invoke({"messages": [message]}, config=config)
    else:
        graph.compile().invoke({"messages": [message]}, config=config)
    langfuse_setup._client.flush()
    spans = exporter.get_finished_spans()
    assert len(spans) >= 3  # otherwise the search below would prove nothing
    return "\n".join(span.to_json() for span in spans)


def test_no_free_text_leaves_in_inputs_outputs_or_metadata(monkeypatch):
    monkeypatch.delenv("LANGFUSE_KEEP_FREE_TEXT", raising=False)
    exported = _run_and_export(monkeypatch)
    assert CANARY not in exported
    assert "score_claim" in exported and "0.93" in exported  # still useful to debug


def test_no_free_text_leaves_in_errors(monkeypatch):
    monkeypatch.delenv("LANGFUSE_KEEP_FREE_TEXT", raising=False)
    exported = _run_and_export(monkeypatch, fail=True)
    assert CANARY not in exported
    assert "RuntimeError" in exported


def test_free_text_is_kept_only_on_request(monkeypatch):
    monkeypatch.setenv("LANGFUSE_KEEP_FREE_TEXT", "1")
    assert CANARY in _run_and_export(monkeypatch)
