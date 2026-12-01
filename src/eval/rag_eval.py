"""
Evaluates RAG quality with an in-house LLM-as-judge approach, replacing RAGAS.

Why not RAGAS: at the time of writing, RAGAS (0.4.x) hard-imports modules that
the latest langchain-community removed
(`langchain_community.chat_models.vertexai`), and forcing its installation
requires downgrading langchain-core to a 0.x version incompatible with
LangGraph 1.x / langchain-anthropic 1.x used by the rest of the project
(agent, tools). Rather than weakening the whole environment for a single
evaluation dependency, this module re-implements the two most useful RAGAS
metrics with the same LLM the agent already uses — no new dependency, no
conflict.

Metrics computed for each question of the evaluation set:
- faithfulness: is the generated answer grounded in the retrieved context,
  without inventing a rule or a figure absent from the context?
- answer_relevancy: does the answer actually address the question?
- answer_correctness: does the answer match the expected answer?
- Precision@K, Recall@K, NDCG@K: are the expected sources retrieved?

Requires an annotated question set (docs/eval_dataset.jsonl), in the format:
{"question": ..., "ground_truth": ..., "expected_sources": [...]}
The questions and expected answers are in French, like the regulatory corpus.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.rag.retriever import HybridRetriever, LexicalRetriever

load_dotenv()

EVAL_DATASET_PATH = Path(__file__).parent.parent.parent / "docs" / "eval_dataset.jsonl"
PROJECT_ROOT = Path(__file__).parent.parent.parent
EVAL_RESULTS_PATH = Path(os.getenv("RAG_EVAL_RESULTS_PATH", PROJECT_ROOT / "reports" / "rag_eval_results.json"))
FALLBACK_EVAL_RESULTS_PATH = PROJECT_ROOT / "data" / "rag_eval_results.json"


class FaithfulnessJudgment(BaseModel):
    score: float = Field(description="Score from 0 (invents facts) to 1 (fully grounded in the context)")
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Claims in the answer that are NOT supported by the given context",
    )


class RelevancyJudgment(BaseModel):
    score: float = Field(description="Score from 0 (off-topic) to 1 (answers the question precisely)")
    reasoning: str = Field(description="Short justification of the score")


class CorrectnessJudgment(BaseModel):
    score: float = Field(description="Score from 0 (incorrect) to 1 (equivalent to the expected answer)")
    reasoning: str = Field(description="Short justification of the score")


def _build_judge_llm():
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=os.getenv("LLM_MODEL", "claude-sonnet-5"), temperature=0)


def retrieval_metrics(retrieved_sources: list[str], expected_sources: list[str], k: int) -> dict:
    unique_sources = list(dict.fromkeys(retrieved_sources))
    top_sources = unique_sources[:k]
    expected = set(expected_sources)
    if not expected:
        return {f"precision_at_{k}": None, f"recall_at_{k}": None, f"ndcg_at_{k}": None}

    hits = [1 if source in expected else 0 for source in top_sources]
    precision = sum(hits) / k if k else 0
    recall = len(set(top_sources).intersection(expected)) / len(expected)
    dcg = sum(hit / np.log2(rank + 1) for rank, hit in enumerate(hits, start=1))
    ideal_hits = [1] * min(len(expected), k)
    idcg = sum(hit / np.log2(rank + 1) for rank, hit in enumerate(ideal_hits, start=1))
    ndcg = dcg / idcg if idcg else 0

    return {
        f"precision_at_{k}": round(float(precision), 4),
        f"recall_at_{k}": round(float(recall), 4),
        f"ndcg_at_{k}": round(float(ndcg), 4),
    }


def judge_faithfulness(question: str, context: str, answer: str) -> FaithfulnessJudgment:
    llm = _build_judge_llm().with_structured_output(FaithfulnessJudgment)
    prompt = (
        "You are a strict evaluator of RAG systems. Decide whether the ANSWER "
        "below relies only on the given CONTEXT, without inventing a rule, a "
        "threshold or a figure absent from the context. The texts may be in French.\n\n"
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\nANSWER:\n{answer}"
    )
    return llm.invoke(prompt)


def judge_relevancy(question: str, answer: str) -> RelevancyJudgment:
    llm = _build_judge_llm().with_structured_output(RelevancyJudgment)
    prompt = (
        "You are a strict evaluator of RAG systems. Decide whether the ANSWER "
        "below actually addresses the QUESTION (relevance), regardless of its "
        "factual accuracy. The texts may be in French.\n\n"
        f"QUESTION:\n{question}\n\nANSWER:\n{answer}"
    )
    return llm.invoke(prompt)


def judge_correctness(question: str, ground_truth: str, answer: str) -> CorrectnessJudgment:
    llm = _build_judge_llm().with_structured_output(CorrectnessJudgment)
    prompt = (
        "You are a strict evaluator of RAG systems. Compare the ANSWER with the "
        "EXPECTED ANSWER for the QUESTION. Give a score of 1 if the answer is "
        "semantically equivalent, even when phrased differently; give a low score "
        "if it omits an important element or states something contradictory. "
        "The texts may be in French.\n\n"
        f"QUESTION:\n{question}\n\nEXPECTED ANSWER:\n{ground_truth}\n\nANSWER:\n{answer}"
    )
    return llm.invoke(prompt)


def generate_answer(question: str, context: str) -> str:
    """Generates an answer to evaluate, from the context retrieved by the RAG."""
    llm = _build_judge_llm()
    prompt = (
        "Answer the question strictly from the given regulatory context, in the "
        "language of the question (French). If the context does not allow an "
        "answer, say so.\n\n"
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}"
    )
    return llm.invoke(prompt).content


def load_eval_dataset() -> list[dict]:
    if not EVAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Create an annotated evaluation set in {EVAL_DATASET_PATH} "
            f"(see the docstring for the expected format)."
        )
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_retriever(lexical_only: bool = False, top_k: int = 5):
    if lexical_only:
        return LexicalRetriever(top_k=top_k)
    return HybridRetriever(top_k=top_k)


def write_results(results: list[dict]) -> None:
    for path in (EVAL_RESULTS_PATH, FALLBACK_EVAL_RESULTS_PATH):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"Detailed results written to {path}")
            return
        except PermissionError:
            continue

    print(
        f"Warning: unable to write the results to {EVAL_RESULTS_PATH} "
        f"or {FALLBACK_EVAL_RESULTS_PATH}. The metrics remain available in the console output."
    )


def mean_with_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict:
    """Mean and 95% bootstrap (percentile) CI over the questions."""
    import numpy as np

    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [data[rng.integers(0, len(data), len(data))].mean() for _ in range(n_boot)]
    return {
        "mean": round(float(data.mean()), 3),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 3),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 3),
        "n": len(data),
    }


def top_relevance_scores(retriever, question: str) -> dict:
    """Relevance of the best passage: BM25 score (+ overlap) and dense cosine similarity."""
    from src.rag.retriever import _rank_bm25

    best = _rank_bm25(question, retriever.bm25, retriever.bm25_chunks, 1)
    scores = {"top_lexical_score": round(best[0].score, 3) if best else 0.0}
    if hasattr(retriever, "dense_search"):
        dense = retriever.dense_search(question)
        scores["top_dense_similarity"] = round(float(dense[0].score), 4) if dense else 0.0
    return scores


def out_of_scope_diagnostics(results: list[dict]) -> dict:
    """Can the retriever return nothing, and do the best scores separate the two groups?

    Diagnostic only: no threshold is chosen on this set, which is also used for measurement.
    """
    from sklearn.metrics import roc_auc_score

    out = [r for r in results if r["out_of_scope"]]
    diagnostics = {
        "n_out_of_scope": len(out),
        "refusal_rate": round(sum(not r["retrieved_sources"] for r in out) / len(out), 3) if out else None,
    }
    labels = [0 if r["out_of_scope"] else 1 for r in results]
    for key in ("top_lexical_score", "top_dense_similarity"):
        if out and all(key in r for r in results):
            diagnostics[f"separation_auc_{key}"] = round(float(roc_auc_score(labels, [r[key] for r in results])), 3)
            diagnostics[f"max_{key}_out_of_scope"] = max(r[key] for r in out)
            diagnostics[f"min_{key}_in_scope"] = min(r[key] for r in results if not r["out_of_scope"])
    return diagnostics


def run_evaluation(retrieval_only: bool = False, lexical_only: bool = False, top_k: int = 5) -> list[dict]:
    retriever = build_retriever(lexical_only=lexical_only, top_k=top_k)
    examples = load_eval_dataset()

    results = []
    for ex in examples:
        question = ex["question"]
        chunks = retriever.retrieve(question)
        context = retriever.format_context(chunks)
        if retrieval_only:
            out_of_scope = bool(ex.get("out_of_scope", False))
            row = {
                "question": question,
                "out_of_scope": out_of_scope,
                "expected_sources": ex.get("expected_sources", []),
                "retrieved_sources": list(dict.fromkeys([chunk.source for chunk in chunks])),
                "evaluation_mode": "retrieval_only_lexical" if lexical_only else "retrieval_only_hybrid",
                **top_relevance_scores(retriever, question),
            }
            if not out_of_scope:
                row.update(retrieval_metrics(
                    retrieved_sources=[chunk.source for chunk in chunks],
                    expected_sources=ex.get("expected_sources", []),
                    k=retriever.top_k,
                ))
            results.append(row)
            continue
        source_metrics = retrieval_metrics(
            retrieved_sources=[chunk.source for chunk in chunks],
            expected_sources=ex.get("expected_sources", []),
            k=retriever.top_k,
        )

        answer = generate_answer(question, context)
        faithfulness = judge_faithfulness(question, context, answer)
        relevancy = judge_relevancy(question, answer)
        correctness = judge_correctness(question, ex["ground_truth"], answer)

        results.append({
            "question": question,
            "answer": answer,
            "faithfulness_score": faithfulness.score,
            "unsupported_claims": faithfulness.unsupported_claims,
            "relevancy_score": relevancy.score,
            "correctness_score": correctness.score,
            "correctness_reasoning": correctness.reasoning,
            **source_metrics,
        })

        print(f"\n[{question[:60]}...]")
        print(
            f"  faithfulness={faithfulness.score:.2f} | "
            f"relevancy={relevancy.score:.2f} | correctness={correctness.score:.2f}"
        )
        print(
            f"  precision@{retriever.top_k}={source_metrics[f'precision_at_{retriever.top_k}']} | "
            f"recall@{retriever.top_k}={source_metrics[f'recall_at_{retriever.top_k}']} | "
            f"ndcg@{retriever.top_k}={source_metrics[f'ndcg_at_{retriever.top_k}']}"
        )
        if faithfulness.unsupported_claims:
            print(f"  ⚠ unsupported claims: {faithfulness.unsupported_claims}")

    if retrieval_only:
        in_scope = [r for r in results if not r["out_of_scope"]]
        k = retriever.top_k
        summary = {
            name: mean_with_ci([r[f"{name}_at_{k}"] for r in in_scope])
            for name in ("precision", "recall", "ndcg")
        }
        # With 6 documents, recall@5 is almost always 1: the rank of the first passage tells more.
        summary["hit_at_1"] = mean_with_ci([
            float(bool(r["retrieved_sources"]) and r["retrieved_sources"][0] in r["expected_sources"])
            for r in in_scope
        ])
        k_names = {"hit_at_1": "hit@1"}
        diagnostics = out_of_scope_diagnostics(results)
        print(f"\n=== Retrieval-only: {len(in_scope)} in-scope questions (95% bootstrap CI) ===")
        for name, stats in summary.items():
            label = k_names.get(name, f"{name}@{k}")
            print(f"{label}: {stats['mean']:.3f} [{stats['ci95_low']:.3f}; {stats['ci95_high']:.3f}]")
        print(f"=== Out of scope: {diagnostics['n_out_of_scope']} questions ===")
        for key, value in diagnostics.items():
            print(f"{key}: {value}")
        write_results({"summary_in_scope": summary, "out_of_scope_diagnostics": diagnostics,
                       "questions": results})
        return results

    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / len(results)
    avg_relevancy = sum(r["relevancy_score"] for r in results) / len(results)
    avg_correctness = sum(r["correctness_score"] for r in results) / len(results)
    print(f"\n=== Averages over {len(results)} questions ===")
    print(f"Mean faithfulness: {avg_faithfulness:.3f}")
    print(f"Mean relevancy: {avg_relevancy:.3f}")
    print(f"Mean correctness: {avg_correctness:.3f}")

    write_results(results)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluates the FraudScope AI RAG.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Computes only Precision@K, Recall@K and NDCG@K, without calling an LLM.",
    )
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Uses BM25 only, without Qdrant or an embedding model.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of unique sources to evaluate.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        retrieval_only=args.retrieval_only,
        lexical_only=args.lexical_only,
        top_k=args.top_k,
    )
