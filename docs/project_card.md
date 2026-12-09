# Project Card - FraudScope AI

## One-line summary

FraudScope AI is a portfolio project that combines fraud scoring, RAG and an agentic workflow to help investigate synthetic optical healthcare claims.

## Problem

Fraud-scoring models usually return a probability, but investigators need an explanation they can review: why the claim is risky, which signals contributed to the score and which business rules are relevant.

## Solution

The project adds a GenAI investigation layer on top of a classical ML scoring pipeline:

- a supervised scoring model estimates the probability of fraud and explains each score with SHAP contributions;
- a cost-calibrated threshold turns the score into an investigation recommendation;
- a hybrid retriever searches a small French regulatory corpus with BM25 and vector search;
- a LangGraph agent orchestrates scoring, retrieval and report generation, with Claude or a local Ollama model;
- a Streamlit interface lets a user submit a claim and download a PDF report;
- evaluation scripts compute retrieval metrics with confidence intervals and support LLM-as-judge checks when an LLM is configured.

## What makes it portfolio-ready

- Synthetic data only: no confidential or personal healthcare data is exposed.
- End-to-end workflow: data generation, ML training, RAG ingestion, agent, API, UI and PDF export.
- Reproducible checks: pytest suite, Ruff, pip-audit and GitHub Actions CI.
- Documented engineering choices: architecture, limitations and technical decisions are separated in `docs/`.
- Explicit risk framing: the system supports human investigation and never concludes that fraud is proven.
- Instant offline demo: the UI and API can generate a deterministic, source-backed report without external services — live at [fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/).

## Current evidence

- Selected model (XGBoost) on the synthetic test set: AUC 0.756 [0.729; 0.781], first-decile lift 3.91, ECE 0.017.
- Cost-optimal threshold 0.13: €33.62 per claim against €44.31 at a fixed 0.5 threshold (demo cost assumptions).
- Hybrid retrieval ranks the right source first for 94% of the 34 in-scope questions.
- The agent's search refuses 19 of 20 new questions that the guides do not answer and answers 17 of 20 that they do (Qwen2.5 7B, quote checked by code).

Offline retrieval metrics can be reproduced without an LLM key using:

```bash
python -m src.eval.rag_eval --retrieval-only --lexical-only
```

## Known limits

- The dataset is synthetic and cannot prove production performance.
- The regulatory corpus is intentionally small and educational.
- Cost assumptions are demo values and must be replaced by a business cost matrix.
- The refusal sets are small and written by the author; the offline mode only filters topics.
- The current UI is a demo, not a production case-management tool.

## Next improvements

- Add a second annotator for the RAG question sets.
- Evaluate the generated answers (faithfulness, correctness), not only retrieval.
- Add authentication and an investigation history to the API.
