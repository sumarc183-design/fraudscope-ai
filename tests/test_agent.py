"""Basic tests — to be extended as the project grows. Corpus snippets are in French, like the corpus."""

import pandas as pd
from rank_bm25 import BM25Okapi

from src.eval.rag_eval import retrieval_metrics
from src.ml.features import FraudFeatureEngineer
from src.rag.retriever import HybridRetriever, RetrievedChunk, tokenize


def test_feature_engineer_adds_expected_columns():
    df = pd.DataFrame({
        "claim_id": ["a"], "age": [40], "frame_price": [300], "lens_price": [250],
        "dpec_declared": [1.5], "rc_declared": [1.2], "claim_day_of_week": [6],
        "days_since_last_claim": [10], "provider_claim_count_30d": [2],
        "phone_number_valid": [1], "free_text_note": ["ras"],
    })
    transformed = FraudFeatureEngineer().fit_transform(df)

    for col in ["delta_dpec_rc", "flag_dimanche", "age_class", "flag_phone_invalid"]:
        assert col in transformed.columns

    assert transformed["flag_dimanche"].iloc[0] == 1


def test_reciprocal_rank_fusion_prioritizes_repeated_chunks():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.top_k = 2

    shared = RetrievedChunk(text="seuil prix monture", source="prix.md", score=0.4)
    dense_only = RetrievedChunk(text="controle dimanche", source="jour.md", score=0.9)
    bm25_only = RetrievedChunk(text="telephone invalide", source="admin.md", score=4.0)

    results = retriever.reciprocal_rank_fusion(
        dense_chunks=[dense_only, shared],
        bm25_chunks=[shared, bm25_only],
    )

    assert results[0].text == shared.text
    assert len(results) == 2


def test_tokenize_normalizes_case_and_french_accents():
    tokens = tokenize("VÉRIFICATION élevée à l'hôpital")

    assert tokens == ["verification", "elevee", "a", "l", "hopital"]


def test_bm25_search_returns_lexical_match():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.top_k = 2
    retriever.bm25_chunks = [
        {"source": "prix.md", "text": "Verifier le seuil de prix des montures optiques."},
        {"source": "jour.md", "text": "Controler les reclamations deposees le dimanche."},
    ]
    retriever.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in retriever.bm25_chunks])

    results = retriever.bm25_search("prix monture")

    assert results
    assert results[0].source == "prix.md"


def test_bm25_search_matches_query_without_accents():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.top_k = 2
    retriever.bm25_chunks = [
        {"source": "controle.md", "text": "Vérification d'un montant élevé."},
        {"source": "jour.md", "text": "Contrôle des demandes du dimanche."},
    ]
    retriever.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in retriever.bm25_chunks])

    results = retriever.bm25_search("verification montant eleve")

    assert results
    assert results[0].source == "controle.md"


def test_bm25_search_ignores_zero_score_results():
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.top_k = 2
    retriever.bm25_chunks = [
        {"source": "prix.md", "text": "Verifier le seuil de prix des montures optiques."},
        {"source": "jour.md", "text": "Controler les reclamations deposees le dimanche."},
    ]
    retriever.bm25 = BM25Okapi([tokenize(chunk["text"]) for chunk in retriever.bm25_chunks])

    results = retriever.bm25_search("terme introuvable")

    assert results == []


def test_format_context_keeps_sources_visible():
    retriever = HybridRetriever.__new__(HybridRetriever)
    chunks = [
        RetrievedChunk(text="Verifier le seuil de prix.", source="prix.md", score=0.8),
        RetrievedChunk(text="Demander un justificatif.", source="dpec.md", score=0.6),
    ]

    context = retriever.format_context(chunks)

    assert "[Source: prix.md]" in context
    assert "[Source: dpec.md]" in context
    assert "Verifier le seuil de prix." in context


def test_retrieval_metrics_scores_unique_expected_source_at_top():
    metrics = retrieval_metrics(
        retrieved_sources=["prix.md", "prix.md", "jour.md", "dpec.md"],
        expected_sources=["prix.md"],
        k=3,
    )

    assert metrics["precision_at_3"] == 0.3333
    assert metrics["recall_at_3"] == 1.0
    assert metrics["ndcg_at_3"] == 1.0


def test_retrieval_metrics_does_not_reward_duplicate_sources():
    metrics = retrieval_metrics(
        retrieved_sources=["prix.md", "prix.md", "prix.md"],
        expected_sources=["prix.md", "dpec.md"],
        k=3,
    )

    assert metrics["precision_at_3"] == 0.3333
    assert metrics["recall_at_3"] == 0.5
    assert metrics["ndcg_at_3"] == 0.6131
