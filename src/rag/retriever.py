"""
Hybrid retrieval (dense through Qdrant + sparse through BM25) over the
regulatory corpus, useful for technical/legal vocabulary where dense
retrieval alone can miss exact term matches.
"""

import json
import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from rank_bm25 import BM25Okapi

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingual (French corpus), lightweight, no GPU
DOMAINS_PATH = Path(__file__).parent.parent.parent / "docs" / "reglementation" / "domains.json"
QDRANT_LOCAL_PATH = Path(__file__).parent.parent.parent / "data" / "qdrant_local"

# "Insufficient source" thresholds, chosen on docs/rag_calibration_dataset.jsonl
# and measured on docs/eval_dataset.jsonl (python -m src.eval.calibrate_abstention,
# reports/rag_abstention.json). Below them, the search reports that no passage is
# close enough instead of returning the least bad one.
LEXICAL_MIN_SCORE = 10.95  # offline mode: best BM25 + term-overlap score
DENSE_MIN_SIMILARITY = 0.52  # agent mode: best cosine similarity of a chunk

SOURCES_FOUND = "sources_found"
INSUFFICIENT_SOURCE = "insufficient_source"


@lru_cache(maxsize=1)
def _domains() -> dict[str, str]:
    return json.loads(DOMAINS_PATH.read_text(encoding="utf-8"))


def document_domain(source: str) -> str | None:
    """Care domain declared for a corpus document in domains.json.

    The corpus holds optical guides and two guides from other domains
    (dental, hospital stays), kept on purpose as distractors: an optical
    investigation must only cite optical rules. A document with no declared
    domain has none: it is refused at load time (see load_documents) and never
    returned by a search restricted to a domain.
    """
    return _domains().get(source)


def get_qdrant_client(url: str | None = None):
    # falls back to local (file) mode when no Qdrant server is reachable.
    from qdrant_client import QdrantClient

    url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    try:
        client = QdrantClient(url=url, timeout=2)
        client.get_collections()
        return client
    except Exception as exc:  # noqa: BLE001 — deliberate fallback whatever the network/gRPC error type
        print(f"Qdrant serveur injoignable ({url}) [{exc}], bascule en mode local : {QDRANT_LOCAL_PATH}")
        return QdrantClient(path=str(QDRANT_LOCAL_PATH))


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


@dataclass
class RetrievalOutcome:
    """Search result with an explicit status, so that "nothing relevant" is a
    result in itself rather than an empty or a weak list."""

    chunks: list[RetrievedChunk]
    status: str
    best_score: float
    threshold: float


def tokenize(text: str) -> list[str]:
    """Tokenises the text for BM25, ignoring accents and case."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.findall(r"\w+", normalized, flags=re.UNICODE)


def _rank_bm25(
    query: str,
    bm25: BM25Okapi | None,
    chunks: list[dict],
    top_k: int,
    domain: str | None = None,
) -> list[RetrievedChunk]:
    if bm25 is None:
        return []

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)
    lexical_scores = []
    for idx, chunk in enumerate(chunks):
        if domain is not None and document_domain(chunk["source"]) != domain:
            lexical_scores.append(0.0)
            continue
        overlap = len(query_token_set.intersection(tokenize(chunk["text"])))
        lexical_scores.append(float(scores[idx]) + overlap)

    ranked_indices = sorted(
        range(len(lexical_scores)),
        key=lambda idx: lexical_scores[idx],
        reverse=True,
    )
    results = []
    for idx in ranked_indices[:top_k]:
        score = lexical_scores[idx]
        if score <= 0:
            continue
        chunk = chunks[idx]
        results.append(
            RetrievedChunk(text=chunk["text"], source=chunk["source"], score=score)
        )
    return results


class HybridRetriever:
    def __init__(self, qdrant_url: str | None = None, top_k: int = 5):
        from sentence_transformers import SentenceTransformer

        from src.rag.ingest import chunk_documents, load_documents

        self.client = get_qdrant_client(qdrant_url)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.top_k = top_k
        self.bm25_chunks = chunk_documents(load_documents())
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.bm25_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def dense_search(self, query: str, domain: str | None = None) -> list[RetrievedChunk]:
        query_vector = self.model.encode(query).tolist()
        # .search() is deprecated since qdrant-client 1.10+ in favour of .query_points();
        # a wider pool when filtering by domain, then cut back to top_k
        response = self.client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector,
            limit=self.top_k if domain is None else self.top_k * 4,
        )
        chunks = [
            RetrievedChunk(text=r.payload["text"], source=r.payload["source"], score=r.score)
            for r in response.points
            if domain is None or document_domain(r.payload["source"]) == domain
        ]
        return chunks[: self.top_k]

    def bm25_search(self, query: str, domain: str | None = None) -> list[RetrievedChunk]:
        return _rank_bm25(query, self.bm25, self.bm25_chunks, self.top_k, domain)

    def reciprocal_rank_fusion(
        self,
        dense_chunks: list[RetrievedChunk],
        bm25_chunks: list[RetrievedChunk],
        k: int = 60,
    ) -> list[RetrievedChunk]:
        fused: dict[tuple[str, str], RetrievedChunk] = {}
        scores: dict[tuple[str, str], float] = {}

        for result_set in (dense_chunks, bm25_chunks):
            for rank, chunk in enumerate(result_set, start=1):
                key = (chunk.source, chunk.text)
                fused.setdefault(key, chunk)
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [
            RetrievedChunk(
                text=fused[key].text,
                source=fused[key].source,
                score=score,
            )
            for key, score in ranked[: self.top_k]
        ]

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """
        Retrieval hybride : recherche dense Qdrant + recherche lexicale BM25,
        fused with Reciprocal Rank Fusion.
        """
        dense_chunks = self.dense_search(query)
        bm25_chunks = self.bm25_search(query)
        return self.reciprocal_rank_fusion(dense_chunks, bm25_chunks)

    def search(self, query: str, domain: str | None = None) -> RetrievalOutcome:
        """Hybrid search restricted to `domain`, with an explicit status: when
        the best dense similarity is under DENSE_MIN_SIMILARITY, no source is
        returned and the status says the corpus has nothing close enough."""
        dense_chunks = self.dense_search(query, domain)
        best = max((c.score for c in dense_chunks), default=0.0)
        if best < DENSE_MIN_SIMILARITY:
            return RetrievalOutcome([], INSUFFICIENT_SOURCE, best, DENSE_MIN_SIMILARITY)
        fused = self.reciprocal_rank_fusion(dense_chunks, self.bm25_search(query, domain))
        return RetrievalOutcome(fused, SOURCES_FOUND, best, DENSE_MIN_SIMILARITY)

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source: {c.source}]\n{c.text}" for c in chunks
        )


class LexicalRetriever:
    """Local BM25 retriever, with no LLM, Qdrant or embedding model."""

    def __init__(self, top_k: int = 5):
        from src.rag.ingest import load_documents

        self.top_k = top_k
        self.bm25_chunks = load_documents()
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.bm25_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def retrieve(self, query: str, domain: str | None = None) -> list[RetrievedChunk]:
        return _rank_bm25(query, self.bm25, self.bm25_chunks, self.top_k, domain)

    def search(self, query: str, domain: str | None = None,
               min_score: float = LEXICAL_MIN_SCORE) -> RetrievalOutcome:
        """BM25 search restricted to `domain`, with an explicit status (see
        LEXICAL_MIN_SCORE)."""
        chunks = self.retrieve(query, domain)
        best = chunks[0].score if chunks else 0.0
        if best < min_score:
            return RetrievalOutcome([], INSUFFICIENT_SOURCE, best, min_score)
        return RetrievalOutcome(chunks, SOURCES_FOUND, best, min_score)

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source: {chunk.source}]\n{chunk.text}" for chunk in chunks
        )
