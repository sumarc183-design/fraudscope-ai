# Project Card - FraudScope AI

## One-line summary

FraudScope AI is a portfolio project that combines fraud scoring, RAG and an agentic workflow to help investigate synthetic optical healthcare claims.

## Problem

Fraud-scoring models usually return a probability, but investigators need an explanation they can review: why the claim is risky, which signals contributed to the score and which business rules are relevant.

## Solution

The project adds a GenAI investigation layer on top of a classical ML scoring pipeline:

- a supervised scoring model estimates the probability of fraud;
- a hybrid retriever searches a small regulatory corpus with BM25 and vector search;
- a LangGraph agent orchestrates scoring, retrieval and report generation;
- a Streamlit interface lets a user submit a claim and download a PDF report;
- evaluation scripts compute retrieval metrics and support LLM-as-judge checks when an LLM key is configured.

## What makes it portfolio-ready

- Synthetic data only: no confidential or personal healthcare data is exposed.
- End-to-end workflow: data generation, ML training, RAG ingestion, agent, API, UI and PDF export.
- Reproducible checks: pytest suite and GitHub Actions CI.
- Documented engineering choices: architecture, limitations and technical decisions are separated in `docs/`.
- Explicit risk framing: the system supports human investigation and never concludes that fraud is proven.
- Instant offline demo: the UI and API can generate a deterministic, source-backed report without external services.

## Current evidence

The current test suite covers feature engineering, BM25 retrieval, Reciprocal Rank Fusion, retrieval metrics, FastAPI contracts and PDF generation. Offline retrieval metrics can be reproduced without an LLM key using:

```bash
python -m src.eval.rag_eval --retrieval-only --lexical-only
```

## Known limits

- The dataset is synthetic and cannot prove production performance.
- The regulatory corpus is intentionally small and educational.
- The deployed threshold is heuristic and should be calibrated with business costs.
- The agent requires an LLM provider key for full report generation.
- The current UI is a demo, not a production case-management tool.

## Next improvements

- Add SHAP or permutation-based local explanations for the scoring model.
- Expand the annotated RAG evaluation dataset.
- Add stricter Pydantic validation for `claim_data`.
- Add screenshots of the Streamlit demo to the README.
