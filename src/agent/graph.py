"""
Agent d'investigation de fraude, orchestré avec LangGraph.

Flux : réception du dossier -> appel du tool de scoring -> si score
suspect, recherche RAG sur la réglementation pertinente -> génération
du rapport final. Chaque étape est tracée via Langfuse (cf. eval/langfuse_setup.py).
"""

import os
from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langgraph.graph import END, StateGraph

from src.agent.tools import AGENT_TOOLS


class AgentState(TypedDict):
    claim_id: str
    claim_data: dict
    claim_summary: str
    score: dict
    regulation_context: str
    report: str


def build_llm():
    return ChatAnthropic(
        model=os.getenv("LLM_MODEL", "claude-sonnet-4-6"),
        temperature=0,
    ).bind_tools(AGENT_TOOLS)


def score_node(state: AgentState) -> AgentState:
    from src.agent.tools import score_claim
    state["score"] = score_claim.invoke({"claim_data": state["claim_data"]})
    return state


def retrieve_node(state: AgentState) -> AgentState:
    from src.agent.tools import search_regulation
    if state["score"]["fraud_probability"] > 0.4:
        query = f"règles de vérification fraude dossier: {state['claim_summary']}"
        state["regulation_context"] = search_regulation.invoke({"query": query})
    else:
        state["regulation_context"] = "N/A — score sous le seuil de vérification approfondie."
    return state


def report_node(state: AgentState) -> AgentState:
    from src.agent.tools import generate_investigation_report
    state["report"] = generate_investigation_report.invoke({
        "claim_id": state["claim_id"],
        "score": state["score"],
        "regulation_context": state["regulation_context"],
        "claim_summary": state["claim_summary"],
    })
    return state


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("score", score_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("score")
    graph.add_edge("score", "retrieve")
    graph.add_edge("retrieve", "report")
    graph.add_edge("report", END)

    return graph.compile()


def run_investigation(claim_id: str, claim_data: dict, claim_summary: str) -> str:
    app = build_graph()
    result = app.invoke({
        "claim_id": claim_id,
        "claim_data": claim_data,
        "claim_summary": claim_summary,
    })
    return result["report"]
