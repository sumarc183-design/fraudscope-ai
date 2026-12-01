# Delivery status

## Executive summary

**FraudScope AI v1.0 is completed as a professional demonstrator supporting the investigation of synthetic health insurance claims.** The project shows a coherent chain of ML scoring, regulatory search, report generation and user interface, while clearly separating the offline demo from the components that need external services.

| Item | Status |
|---|---|
| v1.0 functional scope | Done |
| Real, personal or confidential data | Not used |
| Offline demo without an LLM key | Available, also online at [fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/) |
| Tests, lint and dependency audit | Part of the GitHub Actions CI |
| Operational / production use | Out of scope |

## Delivered scope

- Synthetic claim generator and feature pipeline.
- Comparison of Logistic Regression, Random Forest and XGBoost, with MLflow tracking.
- Dense + BM25 + RRF regulatory retrieval, with a local lexical fallback.
- LangGraph agent that can call the scoring, retrieval and reporting tools when an LLM is configured (Claude or a local Ollama model).
- FastAPI API, Streamlit demo and PDF report export.
- Deterministic offline mode with no LLM, Qdrant, MLflow or Langfuse.
- Retrieval evaluation and LLM-as-judge evaluation infrastructure for configured environments.

## Reproduction conditions

### Demo without external dependencies

1. Install `requirements.lock.txt` in a Python virtual environment.
2. Set `FRAUDSCOPE_MODE=offline`.
3. Start Streamlit or FastAPI.
4. Run `pytest -q` and `ruff check .`.

### Full agent path

The full path requires the environment variables described in `.env.example`, Docker for Qdrant/Langfuse, and either an Anthropic key or a local Ollama model (`LLM_PROVIDER=ollama`). Secrets stay out of Git through `.gitignore`.

## Delivery validation

v1.0 is considered delivered when:

- the offline demo works without any key or external service;
- the repository can be installed from the lockfile;
- tests, lint and the dependency audit run in CI;
- the README unambiguously separates synthetic results, demo and production;
- the system never automatically concludes that fraud occurred.

## Not included in v1.0

- anonymised real data and business validation;
- authentication, role management, audit trail and application security;
- a business-validated cost matrix, threshold governance and formalised human control (the threshold is calibrated on demo cost assumptions);
- an exhaustive, versioned and legally validated regulatory corpus;
- SLA, production monitoring or automated decisions.

Technical and methodological limitations are detailed in [limitations.md](limitations.md). Upcoming improvements are tracked in the [roadmap](roadmap.md).
