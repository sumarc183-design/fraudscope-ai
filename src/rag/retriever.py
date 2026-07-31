"""
Retrieval hybride (dense via Qdrant + sparse via BM25) sur le corpus
réglementaire, utile pour le vocabulaire technique/juridique où le seul
retrieval dense peut manquer des correspondances exactes de termes.
"""

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from rank_bm25 import BM25Okapi

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingue (corpus FR), léger, sans GPU
QDRANT_LOCAL_PATH = Path(__file__).parent.parent.parent / "data" / "qdrant_local"


def get_qdrant_client(url: str | None = None):
    # bascule en mode local (fichier) si aucun serveur Qdrant n'est joignable.
    from qdrant_client import QdrantClient

    url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    try:
        client = QdrantClient(url=url, timeout=2)
        client.get_collections()
        return client
    except Exception as exc:  # noqa: BLE001 — fallback volontaire quel que soit le type d'erreur réseau/gRPC
        print(f"Qdrant serveur injoignable ({url}) [{exc}], bascule en mode local : {QDRANT_LOCAL_PATH}")
        return QdrantClient(path=str(QDRANT_LOCAL_PATH))


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


def tokenize(text: str) -> list[str]:
    """Tokenise le texte pour BM25 sans distinguer les accents ni la casse."""
    normalized = unicodedata.normalize("NFKD", text.casefold())
    normalized = "".join(char for char in normalized if not unicodedata.combining(char))
    return re.findall(r"\w+", normalized, flags=re.UNICODE)


def _rank_bm25(
    query: str,
    bm25: BM25Okapi | None,
    chunks: list[dict],
    top_k: int,
) -> list[RetrievedChunk]:
    if bm25 is None:
        return []

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)
    query_token_set = set(query_tokens)
    lexical_scores = []
    for idx, chunk in enumerate(chunks):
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

    def dense_search(self, query: str) -> list[RetrievedChunk]:
        query_vector = self.model.encode(query).tolist()
        # .search() est déprécié depuis qdrant-client 1.10+ au profit de .query_points()
        response = self.client.query_points(
            collection_name=COLLECTION_NAME, query=query_vector, limit=self.top_k,
        )
        return [
            RetrievedChunk(text=r.payload["text"], source=r.payload["source"], score=r.score)
            for r in response.points
        ]

    def bm25_search(self, query: str) -> list[RetrievedChunk]:
        return _rank_bm25(query, self.bm25, self.bm25_chunks, self.top_k)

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
        fusionnées par Reciprocal Rank Fusion.
        """
        dense_chunks = self.dense_search(query)
        bm25_chunks = self.bm25_search(query)
        return self.reciprocal_rank_fusion(dense_chunks, bm25_chunks)

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source: {c.source}]\n{c.text}" for c in chunks
        )


class LexicalRetriever:
    """Retriever BM25 local, sans LLM, Qdrant ni modèle d'embeddings."""

    def __init__(self, top_k: int = 5):
        from src.rag.ingest import load_documents

        self.top_k = top_k
        self.bm25_chunks = load_documents()
        tokenized_corpus = [tokenize(chunk["text"]) for chunk in self.bm25_chunks]
        self.bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        return _rank_bm25(query, self.bm25, self.bm25_chunks, self.top_k)

    @staticmethod
    def format_context(chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source: {chunk.source}]\n{chunk.text}" for chunk in chunks
        )
