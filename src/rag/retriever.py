"""
Retrieval hybride (dense via Qdrant + sparse via BM25) sur le corpus
réglementaire, utile pour le vocabulaire technique/juridique où le seul
retrieval dense peut manquer des correspondances exactes de termes.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingue (corpus FR), léger, sans GPU
QDRANT_LOCAL_PATH = Path(__file__).parent.parent.parent / "data" / "qdrant_local"


def get_qdrant_client(url: str | None = None) -> QdrantClient:
    # bascule en mode local (fichier) si aucun serveur Qdrant n'est joignable.
    url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    try:
        client = QdrantClient(url=url, timeout=2)
        client.get_collections()
        return client
    except Exception:
        print(f"Qdrant serveur injoignable ({url}), bascule en mode local : {QDRANT_LOCAL_PATH}")
        return QdrantClient(path=str(QDRANT_LOCAL_PATH))


@dataclass
class RetrievedChunk:
    text: str
    source: str
    score: float


class HybridRetriever:
    def __init__(self, qdrant_url: str | None = None, top_k: int = 5):
        self.client = get_qdrant_client(qdrant_url)
        self.model = SentenceTransformer(EMBEDDING_MODEL)
        self.top_k = top_k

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
