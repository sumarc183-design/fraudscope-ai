"""
Évalue la qualité du RAG avec une approche LLM-as-judge maison, en
remplacement de RAGAS.

Pourquoi pas RAGAS : au moment de l'écriture, RAGAS (0.4.x) importe en dur
des modules que la dernière version de langchain-community a supprimés
(`langchain_community.chat_models.vertexai`), et le forcer à s'installer
oblige à downgrader langchain-core à une version 0.x incompatible avec
LangGraph 1.x / langchain-anthropic 1.x utilisés par le reste du projet
(agent, tools). Plutôt que de fragiliser tout l'environnement pour une
seule dépendance d'évaluation, ce module réimplémente les deux métriques
RAGAS les plus utiles ici avec le même LLM que celui déjà utilisé par
l'agent — pas de nouvelle dépendance, pas de conflit.

Métriques calculées, par question du jeu d'évaluation :
- faithfulness : la réponse générée est-elle fondée sur le contexte
  récupéré, sans invention de règle ou de chiffre absent du contexte ?
- answer_relevancy : la réponse répond-elle réellement à la question posée ?
- answer_correctness : la réponse correspond-elle à la réponse attendue ?
- Precision@K, Recall@K, NDCG@K : les sources attendues sont-elles retrouvées ?

Nécessite un jeu de questions annotées (docs/eval_dataset.jsonl), au
format : {"question": ..., "ground_truth": ..., "expected_sources": [...]}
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
    score: float = Field(description="Score de 0 (invente des faits) à 1 (entièrement fondé sur le contexte)")
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Affirmations de la réponse qui ne sont PAS soutenues par le contexte fourni",
    )


class RelevancyJudgment(BaseModel):
    score: float = Field(description="Score de 0 (hors-sujet) à 1 (répond précisément à la question)")
    reasoning: str = Field(description="Justification courte du score")


class CorrectnessJudgment(BaseModel):
    score: float = Field(description="Score de 0 (incorrect) à 1 (équivalent à la réponse attendue)")
    reasoning: str = Field(description="Justification courte du score")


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
        "Tu es un évaluateur strict de systèmes RAG. Détermine si la RÉPONSE "
        "ci-dessous s'appuie uniquement sur le CONTEXTE fourni, sans inventer "
        "de règle, de seuil ou de chiffre absent du contexte.\n\n"
        f"QUESTION:\n{question}\n\nCONTEXTE:\n{context}\n\nRÉPONSE:\n{answer}"
    )
    return llm.invoke(prompt)


def judge_relevancy(question: str, answer: str) -> RelevancyJudgment:
    llm = _build_judge_llm().with_structured_output(RelevancyJudgment)
    prompt = (
        "Tu es un évaluateur strict de systèmes RAG. Détermine si la RÉPONSE "
        "ci-dessous répond réellement à la QUESTION posée (pertinence), "
        "indépendamment de son exactitude factuelle.\n\n"
        f"QUESTION:\n{question}\n\nRÉPONSE:\n{answer}"
    )
    return llm.invoke(prompt)


def judge_correctness(question: str, ground_truth: str, answer: str) -> CorrectnessJudgment:
    llm = _build_judge_llm().with_structured_output(CorrectnessJudgment)
    prompt = (
        "Tu es un évaluateur strict de systèmes RAG. Compare la RÉPONSE "
        "à la RÉPONSE ATTENDUE pour la QUESTION posée. Donne un score de "
        "1 si la réponse est sémantiquement équivalente, même formulée "
        "différemment ; donne un score bas si elle omet un élément important "
        "ou affirme quelque chose de contradictoire.\n\n"
        f"QUESTION:\n{question}\n\nRÉPONSE ATTENDUE:\n{ground_truth}\n\nRÉPONSE:\n{answer}"
    )
    return llm.invoke(prompt)


def generate_answer(question: str, context: str) -> str:
    """Génère une réponse à évaluer, à partir du contexte récupéré par le RAG."""
    llm = _build_judge_llm()
    prompt = (
        "Réponds à la question en te basant strictement sur le contexte "
        "réglementaire fourni. Si le contexte ne permet pas de répondre, dis-le.\n\n"
        f"QUESTION:\n{question}\n\nCONTEXTE:\n{context}"
    )
    return llm.invoke(prompt).content


def load_eval_dataset() -> list[dict]:
    if not EVAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Créer un jeu d'évaluation annoté dans {EVAL_DATASET_PATH} "
            f"(voir docstring pour le format attendu)."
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
            print(f"Résultats détaillés écrits dans {path}")
            return
        except PermissionError:
            continue

    print(
        f"Attention: impossible d'écrire les résultats dans {EVAL_RESULTS_PATH} "
        f"ou {FALLBACK_EVAL_RESULTS_PATH}. Les métriques restent disponibles dans la sortie console."
    )


def mean_with_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> dict:
    """Moyenne et IC 95 % bootstrap (percentile) sur les questions."""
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
    """Pertinence du meilleur passage : score BM25 (+ recouvrement) et similarité cosinus dense."""
    from src.rag.retriever import _rank_bm25

    best = _rank_bm25(question, retriever.bm25, retriever.bm25_chunks, 1)
    scores = {"top_lexical_score": round(best[0].score, 3) if best else 0.0}
    if hasattr(retriever, "dense_search"):
        dense = retriever.dense_search(question)
        scores["top_dense_similarity"] = round(float(dense[0].score), 4) if dense else 0.0
    return scores


def out_of_scope_diagnostics(results: list[dict]) -> dict:
    """Le retriever sait-il ne rien renvoyer, et les meilleurs scores séparent-ils les deux groupes ?

    Diagnostic seulement : aucun seuil n'est choisi sur ce jeu, qui sert aussi à mesurer.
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
            print(f"  ⚠ affirmations non soutenues: {faithfulness.unsupported_claims}")

    if retrieval_only:
        in_scope = [r for r in results if not r["out_of_scope"]]
        k = retriever.top_k
        summary = {
            name: mean_with_ci([r[f"{name}_at_{k}"] for r in in_scope])
            for name in ("precision", "recall", "ndcg")
        }
        # Avec 6 documents, recall@5 est presque toujours 1 : le rang du premier passage informe plus.
        summary["hit_at_1"] = mean_with_ci([
            float(bool(r["retrieved_sources"]) and r["retrieved_sources"][0] in r["expected_sources"])
            for r in in_scope
        ])
        k_names = {"hit_at_1": "hit@1"}
        diagnostics = out_of_scope_diagnostics(results)
        print(f"\n=== Retrieval-only : {len(in_scope)} questions dans le périmètre (IC 95 % bootstrap) ===")
        for name, stats in summary.items():
            label = k_names.get(name, f"{name}@{k}")
            print(f"{label} : {stats['mean']:.3f} [{stats['ci95_low']:.3f} ; {stats['ci95_high']:.3f}]")
        print(f"=== Hors périmètre : {diagnostics['n_out_of_scope']} questions ===")
        for key, value in diagnostics.items():
            print(f"{key} : {value}")
        write_results({"summary_in_scope": summary, "out_of_scope_diagnostics": diagnostics,
                       "questions": results})
        return results

    avg_faithfulness = sum(r["faithfulness_score"] for r in results) / len(results)
    avg_relevancy = sum(r["relevancy_score"] for r in results) / len(results)
    avg_correctness = sum(r["correctness_score"] for r in results) / len(results)
    print(f"\n=== Moyennes sur {len(results)} questions ===")
    print(f"Faithfulness moyenne: {avg_faithfulness:.3f}")
    print(f"Relevancy moyenne: {avg_relevancy:.3f}")
    print(f"Correctness moyenne: {avg_correctness:.3f}")

    write_results(results)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Évalue le RAG FraudScope AI.")
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Calcule uniquement Precision@K, Recall@K et NDCG@K, sans appeler de LLM.",
    )
    parser.add_argument(
        "--lexical-only",
        action="store_true",
        help="Utilise BM25 uniquement, sans Qdrant ni modèle d'embeddings.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Nombre de sources uniques à évaluer.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        retrieval_only=args.retrieval_only,
        lexical_only=args.lexical_only,
        top_k=args.top_k,
    )
