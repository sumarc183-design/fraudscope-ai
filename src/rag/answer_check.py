"""
Checks that the retrieved passages answer the question, not only that they are
on the same topic.

The LLM of the agent reads the question and the passages, and must copy the
sentence that answers. The code then looks for that sentence in the passages: a
"yes" without a real quote counts as a "no".
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from src.rag.retriever import RetrievedChunk, tokenize

ANSWERED = "answered"
NOT_ANSWERED = "not_answered"
UNCHECKED = "unchecked"  # LLM down or unreadable answer

MIN_QUOTE_LENGTH = 10  # characters, once normalised

PROMPT = """Voici des extraits de guides de contrôle, puis une question.

{context}

Question : {question}

Les extraits contiennent-ils l'information précise demandée par la question ? \
Parler du même sujet ne suffit pas. Si oui, copie mot pour mot la phrase qui répond. \
Réponds en JSON : {{"quote": "phrase copiée, ou vide", "answered": true ou false}}"""

SCHEMA = {
    "type": "object",
    "properties": {"quote": {"type": "string"}, "answered": {"type": "boolean"}},
    "required": ["quote", "answered"],
}


@dataclass
class AnswerCheck:
    status: str
    quote: str = ""
    source: str | None = None


def _normalise(text: str) -> str:
    return " ".join(tokenize(text))


def read_verdict(text: str, chunks: list[RetrievedChunk]) -> AnswerCheck:
    """Verdict of the LLM, kept only if its quote is really in a passage."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        verdict = None
    if not isinstance(verdict, dict) or not isinstance(verdict.get("answered"), bool):
        return AnswerCheck(UNCHECKED)
    quote = verdict.get("quote")
    if not verdict["answered"] or not isinstance(quote, str):
        return AnswerCheck(NOT_ANSWERED)
    wanted = _normalise(quote)
    if len(wanted) > MIN_QUOTE_LENGTH:
        for chunk in chunks:
            if wanted in _normalise(chunk.text):
                return AnswerCheck(ANSWERED, quote.strip(), chunk.source)
    return AnswerCheck(NOT_ANSWERED)


def check_answer(question: str, chunks: list[RetrievedChunk], llm) -> AnswerCheck:
    """`llm` is a LangChain chat model. A failure gives UNCHECKED, never a refusal."""
    context = "\n\n---\n\n".join(c.text for c in chunks)
    try:
        content = llm.invoke(PROMPT.format(context=context, question=question)).content
    except Exception:  # noqa: BLE001 — LLM down: the caller says that nothing was checked
        return AnswerCheck(UNCHECKED)
    if not isinstance(content, str):
        content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return read_verdict(content, chunks)
