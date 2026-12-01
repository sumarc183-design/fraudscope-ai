"""
Ingests a corpus of regulatory documents (policy terms, fraud business
guides, reference texts) into Qdrant for the RAG.

The starting corpus (docs/reglementation/*.md, written in French) can be
extended with real documents or generic summaries — no confidential company
document must ever be added to a public repository.
"""

import os
import uuid
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

CORPUS_DIR = Path(__file__).parent.parent.parent / "docs" / "reglementation"
QDRANT_LOCAL_PATH = Path(__file__).parent.parent.parent / "data" / "qdrant_local"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # multilingual (French corpus), lightweight, no GPU


def get_qdrant_client():
    # falls back to local (file) mode when no Qdrant server is reachable.
    from qdrant_client import QdrantClient

    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    try:
        client = QdrantClient(url=url, timeout=2)
        client.get_collections()
        return client
    except Exception as exc:  # noqa: BLE001 — deliberate fallback whatever the network/gRPC error type
        print(f"Qdrant server unreachable ({url}) [{exc}], switching to local mode: {QDRANT_LOCAL_PATH}")
        return QdrantClient(path=str(QDRANT_LOCAL_PATH))


def load_documents() -> list[dict]:
    docs = []
    for path in CORPUS_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs


def chunk_documents(docs: list[dict]) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = []
    for doc in docs:
        for chunk_text in splitter.split_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": chunk_text})
    return chunks


def main():
    from qdrant_client.models import Distance, PointStruct, VectorParams
    from sentence_transformers import SentenceTransformer

    client = get_qdrant_client()
    model = SentenceTransformer(EMBEDDING_MODEL)

    docs = load_documents()
    if not docs:
        print(f"No document found in {CORPUS_DIR}. "
              f"Add .md files before running the ingestion.")
        return

    chunks = chunk_documents(docs)
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)

    # recreate_collection is deprecated since qdrant-client 1.10+
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload={"text": chunk["text"], "source": chunk["source"]},
        )
        for chunk, emb in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"{len(points)} chunks ingested into the '{COLLECTION_NAME}' collection")


if __name__ == "__main__":
    main()
