"""
Agent d'investigation de fraude, orchestré avec LangGraph.

Contrairement à un pipeline déterministe qui appellerait les tools dans un
ordre fixe, ici c'est le LLM qui décide, via function calling, quels tools
appeler et dans quel ordre (typiquement : score_claim -> search_regulation
si le score est suspect -> generate_investigation_report), puis rédige la
synthèse finale en langage naturel à partir des résultats obtenus.

C'est le point central qui distingue un agent GenAI d'un simple pipeline
scripté : le raisonnement (quels tools appeler, dans quel ordre, avec
quels arguments) est délégué au modèle, pas câblé en dur dans le code.
"""

import os
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.agent.mode import (  # should_use_offline_mode : réexporté pour l'API et les tests
    llm_model,
    llm_provider,
    should_use_offline_mode,
)
from src.agent.tools import AGENT_TOOLS
from src.eval.langfuse_setup import (
    flush_langfuse,
    get_callback_config,
    is_langfuse_configured,
)

SYSTEM_PROMPT = """Tu es un assistant d'investigation de fraude en assurance santé, \
spécialisé sur les remboursements optiques (lunettes et lentilles).

Pour chaque dossier de sinistre soumis, tu dois :
1. Calculer le score de fraude du dossier avec l'outil score_claim
2. Si score_claim recommande une enquête (seuil calibré sur les coûts) ou si le score \
dépasse 40%, rechercher dans la base réglementaire (outil search_regulation) les règles \
pertinentes qui justifient une vérification approfondie de ce type de dossier
3. Produire un rapport de synthèse clair avec l'outil generate_investigation_report, \
puis reformuler ce rapport en langage naturel professionnel, en citant explicitement \
les facteurs principaux du score (top_factors) et les règles réglementaires applicables

Reste factuel : ne conclus jamais à une fraude avérée, seulement à un niveau de \
risque nécessitant ou non une investigation humaine complémentaire."""


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_chat_model():
    """Modèle de chat selon LLM_PROVIDER : Claude (défaut) ou un LLM local via Ollama."""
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
    # tools_condition route vers "tools" si le dernier message contient des
    # tool_calls, sinon vers END -> boucle jusqu'à ce que le LLM juge avoir
    # assez d'informations pour répondre sans appeler de nouvel outil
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

    app = build_graph()
    initial_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Dossier {claim_id}\n\n"
            f"Résumé: {claim_summary}\n\n"
            f"Données structurées du dossier: {claim_data}"
        )),
    ]

    # get_callback_config() renvoie {} si aucune clé Langfuse n'est
    # configurée, plutôt que de planter sur des credentials manquants.
    result = app.invoke({"messages": initial_messages}, config=get_callback_config())

    if is_langfuse_configured():
        flush_langfuse()

    # le dernier message du LLM (après la dernière boucle d'appel d'outils)
    # contient la synthèse finale en langage naturel
    return result["messages"][-1].content
