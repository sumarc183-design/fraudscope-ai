import json

import pytest

from src.eval.rag_eval import EVAL_DATASET_PATH, mean_with_ci, out_of_scope_diagnostics


def test_mean_with_ci_brackets_the_mean():
    stats = mean_with_ci([1, 0, 1, 1, 0, 1, 1, 1], n_boot=200)

    assert stats["mean"] == pytest.approx(0.75)
    assert stats["ci95_low"] <= 0.75 <= stats["ci95_high"]
    assert stats["n"] == 8


def test_out_of_scope_diagnostics_measures_refusals_and_separation():
    results = [
        {"out_of_scope": False, "retrieved_sources": ["a.md"], "top_lexical_score": 9.0},
        {"out_of_scope": False, "retrieved_sources": ["b.md"], "top_lexical_score": 7.0},
        {"out_of_scope": True, "retrieved_sources": [], "top_lexical_score": 0.0},
        {"out_of_scope": True, "retrieved_sources": ["a.md"], "top_lexical_score": 8.0},
    ]

    diagnostics = out_of_scope_diagnostics(results)

    assert diagnostics["refusal_rate"] == 0.5
    assert diagnostics["separation_auc_top_lexical_score"] == pytest.approx(0.75)
    assert diagnostics["max_top_lexical_score_out_of_scope"] == 8.0


def test_eval_dataset_is_well_formed():
    rows = [json.loads(line) for line in EVAL_DATASET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = {p.name for p in (EVAL_DATASET_PATH.parent / "reglementation").glob("*.md")}

    assert len(rows) >= 40
    assert len({r["question"] for r in rows}) == len(rows)  # no duplicates
    for row in rows:
        if row.get("out_of_scope"):
            assert row["expected_sources"] == []
        else:
            assert row["expected_sources"] and set(row["expected_sources"]) <= corpus


def test_search_reports_insufficient_source_and_filters_domain():
    from src.rag.retriever import INSUFFICIENT_SOURCE, SOURCES_FOUND, LexicalRetriever

    retriever = LexicalRetriever(top_k=3)
    off_topic = retriever.search("Comment déclarer un arrêt de travail ?")
    assert off_topic.status == INSUFFICIENT_SOURCE and off_topic.chunks == []

    dental = "Quel écart entre devis dentaire et facture finale faut-il signaler ?"
    assert retriever.search(dental).status == SOURCES_FOUND
    optical_only = retriever.search(dental, domain="optique")
    assert all("dentaire" not in c.source for c in optical_only.chunks)


def test_ingestion_switches_alias_only_after_a_complete_build():
    import pytest

    qdrant = pytest.importorskip("qdrant_client")
    from qdrant_client.models import PointStruct

    from src.rag.ingest import publish_collection

    client = qdrant.QdrantClient(":memory:")
    first = publish_collection(client, "corpus", 2, [PointStruct(id=1, vector=[1.0, 0.0], payload={})])
    second = publish_collection(client, "corpus", 2, [PointStruct(id=1, vector=[0.0, 1.0], payload={}),
                                                       PointStruct(id=2, vector=[1.0, 1.0], payload={})])

    assert client.count("corpus", exact=True).count == 2  # the alias serves the new build
    names = {c.name for c in client.get_collections().collections}
    assert second in names and first not in names


def _legacy_index(size=300):
    """An index from before the alias: a real collection named like it."""
    qdrant = pytest.importorskip("qdrant_client")
    from qdrant_client.models import Distance, PointStruct, VectorParams

    client = qdrant.QdrantClient(":memory:")
    client.create_collection("corpus", vectors_config=VectorParams(size=2, distance=Distance.COSINE))
    client.upsert("corpus", points=[PointStruct(id=i, vector=[1.0, 0.0], payload={"v": "old"})
                                    for i in range(size)])
    return client, [PointStruct(id=1, vector=[0.0, 1.0], payload={"v": "new"})]


def test_first_migration_replaces_the_old_collection_by_an_alias():
    from src.rag.ingest import publish_collection

    client, points = _legacy_index()
    name = publish_collection(client, "corpus", 2, points)
    assert client.query_points("corpus", query=[0.0, 1.0]).points[0].payload == {"v": "new"}
    assert {c.name for c in client.get_collections().collections} == {name}  # no copy left behind


def test_failed_first_migration_keeps_serving_the_old_index(monkeypatch):
    from src.rag.ingest import publish_collection

    client, points = _legacy_index()
    real, calls = client.update_collection_aliases, []

    def fail_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise ConnectionError("lost")
        return real(**kwargs)

    monkeypatch.setattr(client, "update_collection_aliases", fail_once)
    with pytest.raises(RuntimeError, match="old index is served"):
        publish_collection(client, "corpus", 2, points)
    assert client.count("corpus", exact=True).count == 300
    assert client.query_points("corpus", query=[1.0, 0.0]).points[0].payload == {"v": "old"}


def test_every_guide_has_a_declared_domain(monkeypatch, tmp_path):
    from src.rag import ingest
    from src.rag.retriever import document_domain

    assert {document_domain(d["source"]) for d in ingest.load_documents()} == {
        "optique", "dentaire", "hospitalisation"}
    (tmp_path / "99_audioprothese.md").write_text("texte", encoding="utf-8")
    monkeypatch.setattr(ingest, "CORPUS_DIR", tmp_path)
    with pytest.raises(ValueError, match="no care domain"):
        ingest.load_documents()


def test_abstention_rates_report_the_source_of_accepted_questions():
    from src.eval.calibrate_abstention import rates

    def row(score, source, expected):
        return {"answerable": bool(expected), "expected_sources": expected,
                "top_dense_similarity": score, "top_dense_source": source}

    rows = [row(0.9, "a.md", ["a.md"]), row(0.8, "b.md", ["a.md"]), row(0.1, "a.md", ["a.md"]),
            row(0.7, "a.md", []), row(0.2, "a.md", [])]
    assert rates(rows, "top_dense_similarity", 0.5) == {
        "answered_in_scope": "2/3", "right_source_when_answered": "1/2",
        "refused_out_of_scope": "1/2"}
