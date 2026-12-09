"""
Measures the answer check of the agent's regulatory search (src/rag/answer_check.py).

The LLM and the prompt were chosen on the development questions: the calibration
set and the first 12 near-scope questions. The 40 questions of
docs/rag_answerability_dataset.jsonl (20 answered by the guides, 20 on the same
topics that are not) were written before any trial and are only used with
--final, like the 44 evaluation questions.

Needs a local Ollama (LLM_PROVIDER=ollama) or an Anthropic key. The index is
rebuilt in memory, so no Qdrant server is needed.

Run: python -m src.eval.answer_check_eval [--final]
Writes reports/rag_answer_check.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.agent.graph import build_answer_checker
from src.agent.mode import llm_model, llm_provider
from src.eval.calibrate_abstention import CALIBRATION, EVALUATION, NEAR_SCOPE, load
from src.rag.answer_check import ANSWERED, UNCHECKED, check_answer
from src.rag.retriever import (
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    HybridRetriever,
    tokenize,
)

ROOT = Path(__file__).parent.parent.parent
FRESH = ROOT / "docs" / "rag_answerability_dataset.jsonl"
OUTPUT = ROOT / "reports" / "rag_answer_check.json"
DEVELOPMENT_SETS = {"calibration": CALIBRATION, "near_scope": NEAR_SCOPE}
FINAL_SETS = {"evaluation": EVALUATION, "fresh": FRESH}


def in_memory_retriever() -> HybridRetriever:
    """The retriever of the agent, on an index built from the current guides."""
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    from src.rag.ingest import chunk_documents, load_documents

    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.top_k = 5
    retriever.model = SentenceTransformer(EMBEDDING_MODEL)
    retriever.bm25_chunks = chunk_documents(load_documents())
    retriever.bm25 = BM25Okapi([tokenize(c["text"]) for c in retriever.bm25_chunks])
    vectors = retriever.model.encode([c["text"] for c in retriever.bm25_chunks])
    retriever.client = QdrantClient(":memory:")
    retriever.client.create_collection(
        COLLECTION_NAME, vectors_config=VectorParams(size=vectors.shape[1], distance=Distance.COSINE))
    retriever.client.upsert(COLLECTION_NAME, points=[
        PointStruct(id=i, vector=v.tolist(), payload={"text": c["text"], "source": c["source"]})
        for i, (v, c) in enumerate(zip(vectors, retriever.bm25_chunks))])
    return retriever


def measure(rows: list[dict], retriever, llm) -> list[dict]:
    out = []
    for row in rows:
        outcome = retriever.search(row["question"])
        start = time.perf_counter()
        check = check_answer(row["question"], outcome.chunks, llm) if outcome.chunks else None
        out.append({
            "question": row["question"],
            "answerable": not row.get("out_of_scope", False),
            "expected_sources": row["expected_sources"],
            "on_topic": bool(outcome.chunks),
            "check": check.status if check else None,
            "quote": check.quote if check else "",
            "quote_source": check.source if check else None,
            "check_seconds": round(time.perf_counter() - start, 1) if check else None,
        })
    return out


def summary(rows: list[dict]) -> dict:
    """Topic threshold alone, then with the answer check. An unchecked question
    keeps its passages, as in the agent."""
    def passed(row):
        return row["on_topic"] and row["check"] in (ANSWERED, UNCHECKED)

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    quoted = [r for r in yes if r["check"] == ANSWERED]
    return {
        "answerable_answered": {"topic_only": f"{sum(r['on_topic'] for r in yes)}/{len(yes)}",
                                "with_check": f"{sum(passed(r) for r in yes)}/{len(yes)}"},
        "unanswerable_refused": {"topic_only": f"{sum(not r['on_topic'] for r in no)}/{len(no)}",
                                 "with_check": f"{sum(not passed(r) for r in no)}/{len(no)}"},
        "quote_from_expected_guide":
            f"{sum(r['quote_source'] in r['expected_sources'] for r in quoted)}/{len(quoted)}",
        "unchecked": sum(r["check"] == UNCHECKED for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--final", action="store_true", help="also measure the held-out questions")
    args = parser.parse_args()

    retriever, llm = in_memory_retriever(), build_answer_checker()
    sets = DEVELOPMENT_SETS | (FINAL_SETS if args.final else {})
    result = {"llm": f"{llm_provider()}/{llm_model()}", "summary": {}, "questions": {}}
    for name, path in sets.items():
        rows = measure(load(path), retriever, llm)
        result["questions"][name] = rows
        result["summary"][name] = summary(rows)
        print(name, json.dumps(result["summary"][name]), flush=True)
    seconds = sorted(r["check_seconds"] for rows in result["questions"].values()
                     for r in rows if r["check_seconds"] is not None)
    result["median_check_seconds"] = seconds[len(seconds) // 2]
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
