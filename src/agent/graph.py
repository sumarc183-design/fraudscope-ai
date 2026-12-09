"""
Fraud investigation agent, orchestrated with LangGraph.

Unlike a deterministic pipeline that would call the tools in a fixed order,
here the LLM decides, through function calling, which tools to call and in
which order (typically: score_claim -> search_regulation if the score is
suspicious -> generate_investigation_report), then writes the final summary
in natural language from the results it obtained.

This is what sets a GenAI agent apart from a scripted pipeline: the reasoning
(which tools to call, in which order, with which arguments) is delegated to
the model, not hard-coded.
"""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.mode import (  # should_use_offline_mode: re-exported for the API and the tests
    llm_model,
    llm_provider,
    should_use_offline_mode,
)
from src.agent.report import SummaryReview, assemble_report, review_summary
from src.agent.tools import AGENT_TOOLS, compute_facts
from src.eval.langfuse_setup import (
    flush_langfuse,
    get_callback_config,
    is_langfuse_configured,
)

SYSTEM_PROMPT = """You are a health insurance fraud investigation assistant, \
specialised in optical reimbursements (glasses and contact lenses).

For each submitted claim, you must:
1. Compute the claim's fraud score with the score_claim tool
2. If score_claim recommends an investigation (cost-based threshold) or if the score \
exceeds 40%, search the regulatory knowledge base (search_regulation tool) for the rules \
that justify a closer review of this type of claim. The regulatory documents are written \
in French: always phrase search_regulation queries in French
3. Produce a clear summary report with the generate_investigation_report tool, then \
end with a short commentary in professional English (at most 4 sentences): what the \
main score drivers (top_factors) are and which regulatory rule applies to each, citing the \
file name of the guide (for example 01_seuils_prix.md)

The pipeline itself writes the score, the threshold, the risk level and the decision. In \
your commentary, do not write any figure, do not state a level of risk and do not say \
whether the claim should be investigated, reviewed, paid or refused: such sentences are \
left out of the report. Never conclude that fraud is proven. Only mention signals that are \
among the score drivers and guides returned by the tools: otherwise the whole commentary \
is withheld."""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_chat_model():
    """Chat model selected by LLM_PROVIDER: Claude (default) or a local LLM through Ollama."""
    provider = llm_provider()
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=llm_model(provider),
            temperature=0,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=llm_model(provider), temperature=0)


def build_answer_checker():
    """Same LLM as the agent, held to the JSON format of the answer check."""
    from src.rag.answer_check import SCHEMA

    llm = build_chat_model()
    return llm.bind(format=SCHEMA) if llm_provider() == "ollama" else llm


def build_llm():
    return build_chat_model().bind_tools(AGENT_TOOLS)


def agent_node(state: AgentState) -> AgentState:
    llm = build_llm()
    response = llm.invoke(state["messages"])
    return {"messages": [response]}


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", ToolNode(AGENT_TOOLS))

    graph.set_entry_point("agent")
    # tools_condition routes to "tools" when the last message contains
    # tool_calls, otherwise to END -> loops until the LLM considers it has
    # enough information to answer without calling another tool
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


def run_investigation(
    claim_id: str,
    claim_data: dict,
    claim_summary: str,
    offline: bool | None = None,
) -> str:
    if should_use_offline_mode(offline):
        from src.agent.offline import run_offline_investigation

        return run_offline_investigation(claim_id, claim_data, claim_summary)

    # Facts first, computed by code: a missing model or search service is a 503,
    # and the report never depends on the LLM for the score or the sources.
    facts = compute_facts(claim_data)

    app = build_graph()
    initial_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Claim {claim_id}\n\n"
            f"Summary: {claim_summary}\n\n"
            f"Structured claim data: {claim_data}"
        )),
    ]

    try:
        # get_callback_config() returns {} when no Langfuse key is configured,
        # instead of failing on missing credentials.
        result = app.invoke({"messages": initial_messages}, config=get_callback_config())
    except Exception as exc:  # noqa: BLE001 — LLM down or tool loop failure: report without summary
        problems = [f"the LLM agent failed ({type(exc).__name__}); the facts above do not depend on it"]
        return assemble_report(claim_id, claim_summary, facts, SummaryReview("", 0, problems))
    finally:
        if is_langfuse_configured():
            flush_langfuse()

    messages = result["messages"]
    facts.tools_called = list(dict.fromkeys(m.name for m in messages if isinstance(m, ToolMessage)))
    review = review_summary(message_text(messages[-1]), facts)
    if "score_claim" not in facts.tools_called:
        review.problems.append("the agent never called score_claim")
    return assemble_report(claim_id, claim_summary, facts, review)


def message_text(message) -> str:
    """Text of a chat message, whether its content is a string or a list of blocks."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
