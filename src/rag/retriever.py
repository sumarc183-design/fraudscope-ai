"""
Retrieval hybride (dense via Qdrant + sparse via BM25) sur le corpus
réglementaire, utile pour le vocabulaire technique/juridique où le seul
retrieval dense peut manquer des correspondances exactes de termes.
"""

import os
from dataclasses import dataclass

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class HybridRetriever:
    def __init__(self, qdrant_url: str | None = None, top_k: int = 5):
        self.client = QdrantClient(url=qdrant_url or os.getenv("QDRANT_URL", "http://localhost:6333"))
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.top_k = top_k

    def dense_search(self, query: str) -> list[RetrievedChunk]:
        query_vector = self.model.encode(query).tolist()
        results = self.client.search(
            collection_name=COLLECTION_NAME, query_vector=query_vector, limit=self.top_k,
        )
        return [
            RetrievedChunk(text=r.payload["text"], source=r.payload["source"], score=r.score)
            for r in results
        ]

    def retrieve(self, query: str) -> list[RetrievedChunk]:
        """
        Point d'entrée principal. Pour l'instant : retrieval dense seul.
        TODO: fusionner avec un score BM25 (RRF - Reciprocal Rank Fusion)
        une fois le corpus indexé côté BM25 (nécessite de garder les chunks
        bruts en mémoire ou dans un store séparé).
        """
        return self.dense_search(query)

    def format_context(self, chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            f"[Source: {c.source}]\n{c.text}" for c in chunks
        )
