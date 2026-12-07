"""
Ingests a corpus of regulatory documents (policy terms, fraud business
guides, reference texts) into Qdrant for the RAG.

The starting corpus (docs/reglementation/*.md, written in French) can be
extended with real documents or generic summaries — no confidential company
document must ever be added to a public repository.
"""

import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from src.rag.retriever import DOMAINS_PATH, document_domain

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
    """Corpus documents; each one must have a care domain in domains.json."""
    docs = []
    for path in sorted(CORPUS_DIR.glob("*.md")):
        if document_domain(path.name) is None:
            raise ValueError(f"{path.name} has no care domain: declare it in {DOMAINS_PATH.name}")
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


def publish_collection(client, alias: str, size: int, points: list) -> str:
    """Builds a new collection next to the current one, checks it, then
    switches the alias that the retriever queries.

    The collection in use is never deleted before the new one is complete: an
    interrupted ingestion leaves the previous index serving. Returns the name
    of the new collection.

    First migration: an old index may be a real collection that carries the
    alias name. Qdrant cannot rename it, so it is copied first; if the alias
    cannot be created once it is gone, the alias is pointed at the copy.
    """
    from qdrant_client.models import (
        CreateAlias,
        CreateAliasOperation,
        DeleteAlias,
        DeleteAliasOperation,
        Distance,
        VectorParams,
    )

    new_name = f"{alias}_{time.strftime('%Y%m%d%H%M%S')}_{uuid.uuid4().hex[:6]}"
    client.create_collection(collection_name=new_name,
                             vectors_config=VectorParams(size=size, distance=Distance.COSINE))
    client.upsert(collection_name=new_name, points=points)
    stored = client.count(collection_name=new_name, exact=True).count
    if stored != len(points):
        client.delete_collection(new_name)
        raise RuntimeError(f"{stored} points stored instead of {len(points)}: alias not switched")

    previous = [a.collection_name for a in client.get_aliases().aliases if a.alias_name == alias]
    create = CreateAliasOperation(create_alias=CreateAlias(collection_name=new_name, alias_name=alias))
    if previous:
        delete = DeleteAliasOperation(delete_alias=DeleteAlias(alias_name=alias))
        client.update_collection_aliases(change_aliases_operations=[delete, create])
    elif client.collection_exists(alias):
        backup = _copy_collection(client, alias, f"{new_name}_backup")
        client.delete_collection(alias)
        try:
            client.update_collection_aliases(change_aliases_operations=[create])
        except Exception as exc:
            raise _restore_alias(client, alias, backup, new_name) from exc
        previous = [backup]
    else:
        client.update_collection_aliases(change_aliases_operations=[create])
    for name in previous:
        client.delete_collection(name)
    return new_name


def _copy_collection(client, source: str, target: str) -> str:
    """Copies vectors and payloads, and checks the count before returning."""
    from qdrant_client.models import PointStruct

    client.create_collection(collection_name=target,
                             vectors_config=client.get_collection(source).config.params.vectors)
    offset = None
    while True:
        records, offset = client.scroll(source, limit=256, offset=offset,
                                        with_payload=True, with_vectors=True)
        if records:
            client.upsert(target, points=[
                PointStruct(id=r.id, vector=r.vector, payload=r.payload) for r in records])
        if offset is None:
            break
    expected = client.count(source, exact=True).count
    copied = client.count(target, exact=True).count
    if copied != expected:
        client.delete_collection(target)
        raise RuntimeError(f"{copied} points copied instead of {expected}: old index left as it was")
    return target


def _restore_alias(client, alias: str, backup: str, new_name: str) -> RuntimeError:
    """Serves the copy of the old index again; returns the error to raise."""
    from qdrant_client.models import CreateAlias, CreateAliasOperation

    try:
        client.update_collection_aliases(change_aliases_operations=[
            CreateAliasOperation(create_alias=CreateAlias(collection_name=backup, alias_name=alias))])
    except Exception as exc:
        raise RuntimeError(
            f"alias '{alias}' could not be created and no index is served: point it at "
            f"'{new_name}' (new) or '{backup}' (old), both complete, or run the ingestion again"
        ) from exc
    return RuntimeError(f"alias not switched to '{new_name}': the old index is served from '{backup}'")


def main():
    from qdrant_client.models import PointStruct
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

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload={"text": chunk["text"], "source": chunk["source"]},
        )
        for chunk, emb in zip(chunks, embeddings)
    ]
    new_name = publish_collection(client, COLLECTION_NAME, int(embeddings.shape[1]), points)
    print(f"{len(points)} chunks ingested into '{new_name}', now served as '{COLLECTION_NAME}'")


if __name__ == "__main__":
    main()
