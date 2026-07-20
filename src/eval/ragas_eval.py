"""
Évalue la qualité du RAG avec RAGAS : faithfulness (le rapport généré
s'appuie-t-il réellement sur le contexte récupéré, sans hallucination ?)
et answer_relevancy (la réponse est-elle pertinente par rapport à la
question posée).

Nécessite un petit jeu de questions annotées (docs/eval_dataset.jsonl),
au format : {"question": ..., "ground_truth": ..., "contexts": [...]}
"""

import json
from pathlib import Path

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from src.rag.retriever import HybridRetriever

EVAL_DATASET_PATH = Path(__file__).parent.parent.parent / "docs" / "eval_dataset.jsonl"


def load_eval_dataset() -> list[dict]:
    if not EVAL_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Créer un jeu d'évaluation annoté dans {EVAL_DATASET_PATH} "
            f"(voir docstring pour le format attendu)."
        )
    with open(EVAL_DATASET_PATH, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def run_evaluation():
    retriever = HybridRetriever()
    examples = load_eval_dataset()

    records = []
    for ex in examples:
        chunks = retriever.retrieve(ex["question"])
        records.append({
            "question": ex["question"],
            "answer": ex.get("answer", ""),  # à remplir avec la sortie réelle de l'agent
            "contexts": [c.text for c in chunks],
            "ground_truth": ex["ground_truth"],
        })

    dataset = Dataset.from_list(records)
    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision],
    )
    print(results)
    return results


if __name__ == "__main__":
    run_evaluation()
