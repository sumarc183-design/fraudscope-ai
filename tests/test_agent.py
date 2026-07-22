"""Tests de base — à étoffer au fil des phases du projet."""

import pandas as pd
from rank_bm25 import BM25Okapi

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
