"""
Ingère un corpus de documents réglementaires (conditions générales, guides
métier fraude, textes de référence) dans Qdrant pour le RAG.

Le corpus de départ (docs/reglementation/*.md) est à compléter avec des
documents réels ou des synthèses génériques — aucun document confidentiel
d'entreprise ne doit être versé dans un repo public.
"""

import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

load_dotenv()

CORPUS_DIR = Path(__file__).parent.parent.parent / "docs" / "reglementation"
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "fraud_reglementation")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # léger, tourne en local sans GPU


def load_documents() -> list[dict]:
    docs = []
    for path in CORPUS_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs


def chunk_documents(docs: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=80)
    chunks = []
    for doc in docs:
        for chunk_text in splitter.split_text(doc["text"]):
            chunks.append({"source": doc["source"], "text": chunk_text})
    return chunks


def main():
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    model = SentenceTransformer(EMBEDDING_MODEL)

    docs = load_documents()
    if not docs:
        print(f"Aucun document trouvé dans {CORPUS_DIR}. "
              f"Ajoute des fichiers .md avant de lancer l'ingestion.")
        return

    chunks = chunk_documents(docs)
    embeddings = model.encode([c["text"] for c in chunks], show_progress_bar=True)

    client.recreate_collection(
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
    print(f"{len(points)} chunks ingérés dans la collection '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
