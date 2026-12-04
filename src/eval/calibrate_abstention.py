"""
Calibrates the "insufficient source" thresholds of the regulatory search.

The thresholds are chosen on a calibration set written for this purpose
(docs/rag_calibration_dataset.jsonl: 22 questions answered by the corpus, 12
that are not) and then measured on the evaluation set
(docs/eval_dataset.jsonl: 34 + 10 questions), which plays no part in the
choice. Two scores are calibrated:

- lexical: best BM25 + term-overlap score (offline mode, whole documents);
- dense: best cosine similarity between the question and a chunk (agent
  mode, MiniLM embeddings, the same similarity Qdrant returns).

Writes reports/rag_abstention.json. Run: python -m src.eval.calibrate_abstention
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.rag.retriever import EMBEDDING_MODEL, LexicalRetriever, _rank_bm25

ROOT = Path(__file__).parent.parent.parent
CALIBRATION = ROOT / "docs" / "rag_calibration_dataset.jsonl"
EVALUATION = ROOT / "docs" / "eval_dataset.jsonl"
OUTPUT = ROOT / "reports" / "rag_abstention.json"


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def choose_threshold(scores: np.ndarray, answerable: np.ndarray) -> tuple[float, float]:
    """Threshold maximising the balanced accuracy (answer if score >= threshold),
    placed halfway between the two closest scores of the best interval."""
    values = np.unique(scores)
    best, best_ba = [], -1.0
    for value in values:
        accept = scores >= value
        ba = (accept[answerable].mean() + (~accept[~answerable]).mean()) / 2
        if ba > best_ba + 1e-12:
            best, best_ba = [value], ba
        elif abs(ba - best_ba) <= 1e-12:
            best.append(value)
    high = max(best)
    lower = values[values < high]
    low = lower.max() if len(lower) else high
    return float((low + high) / 2), float(best_ba)


def measure(rows: list[dict], lexical: LexicalRetriever, model, chunk_vectors, chunks) -> list[dict]:
    questions = [r["question"] for r in rows]
    query_vectors = model.encode(questions, normalize_embeddings=True)
    out = []
    for row, qv in zip(rows, query_vectors):
        top = _rank_bm25(row["question"], lexical.bm25, lexical.bm25_chunks, 1)
        sims = chunk_vectors @ qv
        best = int(np.argmax(sims))
        out.append({
            "question": row["question"],
            "answerable": not row.get("out_of_scope", False),
            "top_lexical_score": round(top[0].score, 3) if top else 0.0,
            "top_dense_similarity": round(float(sims[best]), 4),
            "top_dense_source": chunks[best]["source"],
        })
    return out


def rates(rows: list[dict], key: str, threshold: float) -> dict:
    answerable = [r for r in rows if r["answerable"]]
    other = [r for r in rows if not r["answerable"]]
    return {
        "answered_in_scope": f"{sum(r[key] >= threshold for r in answerable)}/{len(answerable)}",
        "refused_out_of_scope": f"{sum(r[key] < threshold for r in other)}/{len(other)}",
    }


def main() -> None:
    from sentence_transformers import SentenceTransformer

    from src.rag.ingest import chunk_documents, load_documents

    lexical = LexicalRetriever(top_k=1)
    model = SentenceTransformer(EMBEDDING_MODEL)
    chunks = chunk_documents(load_documents())
    chunk_vectors = model.encode([c["text"] for c in chunks], normalize_embeddings=True)

    calibration = measure(load(CALIBRATION), lexical, model, chunk_vectors, chunks)
    evaluation = measure(load(EVALUATION), lexical, model, chunk_vectors, chunks)

    result = {"calibration_set": str(CALIBRATION.relative_to(ROOT)),
              "evaluation_set": str(EVALUATION.relative_to(ROOT))}
    for key, name in (("top_lexical_score", "lexical"), ("top_dense_similarity", "dense")):
        scores = np.array([r[key] for r in calibration])
        answerable = np.array([r["answerable"] for r in calibration])
        threshold, ba = choose_threshold(scores, answerable)
        result[name] = {
            "threshold": round(threshold, 4),
            "calibration_balanced_accuracy": round(ba, 3),
            "calibration": rates(calibration, key, threshold),
            "evaluation": rates(evaluation, key, threshold),
        }
    result["calibration_questions"] = calibration
    result["evaluation_questions"] = evaluation

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k in ("lexical", "dense")}, indent=2))


if __name__ == "__main__":
    main()
