# Product and technical roadmap

## Current status

**Version: v1.0 — completed as a portfolio demonstrator.**

v1.0 demonstrates a complete chain on synthetic data. The post-v1.0 topics below describe an improvement path; they are neither available features nor deployment commitments.

## Delivered in v1.0

| Area | Status | Deliverable |
|---|---|---|
| Data | Done | Synthetic claim generator, with no personal or confidential data |
| ML scoring | Done | Features, model comparison, metrics and MLflow tracking |
| RAG | Done | Educational regulatory corpus (in French), Qdrant, BM25, RRF and local fallback |
| Agent | Done | LangGraph orchestration and function calling for scoring, sources and report |
| Output | Done | FastAPI API, Streamlit and PDF export |
| Evaluation | Done | Retrieval metrics and a configurable LLM-as-judge protocol |
| Demo | Done | Deterministic offline mode with no LLM key and no external service; live at [fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/) |
| Quality | Done | Tests, Ruff lint, dependency audit and GitHub Actions CI |

## Post-v1.0 improvements

| Priority | Topic | Goal | Completion criterion |
|---|---|---|---|
| High | Governance and data | Validate the use case on anonymised data, with business and legal expertise | Authorisations, data dictionary, bias protocol and human validation documented |
| High | Explainability and thresholds | Add SHAP or permutation importance and calibrate thresholds on business costs | **Done on 30/11/2026 under demo assumptions** (`src/ml/explain.py`, `reports/decision_policy.json`); the cost matrix and the review procedure still need business validation |
| High | Application security | Add authentication, roles, logging and secret protection | Threat model, access control and audit trail validated |
| Medium | RAG evaluation | Extend the annotated set and test refusals when sources are insufficient | **Partly done on 30/11/2026**: 44 questions including 10 out of scope, bootstrap CIs, refusal diagnostic (0/10 refusals, separation AUC 0.95). December 2026: refusal thresholds chosen on a separate set, then an answer check with a quote (19/20 new unanswerable questions refused). Remaining: a second annotator, evaluation of generated answers |
| Medium | API validation | Enforce a strict Pydantic schema for claims and handle error cases | **Done on 30/11/2026** (`src/api/schemas.py`): 9 required and bounded fields, unknown fields and conversions rejected (422), external failures as an explicit 503, 8 robustness tests |
| Medium | Observability | Track costs, latency, errors and score / prompt drift | Dashboards, alert thresholds and retention policy documented; self-hosted Langfuse v4 already traces the agent (30/11/2026) |
| Low | Case management | Add investigator comments, documents and revision history | Human-in-the-loop workflow validated with business users |

## Out of scope for v1.0

- automatic fraud accusation, detection or decision;
- processing of real health data;
- production release without legal, security and governance validation;
- exhaustive regulatory engine or automated legal advice;
- SLA, on-call support, multi-user hosting and IT system integrations.

## Evolution principles

Every change must preserve the following principles:

1. a human remains responsible for every decision;
2. confidentiality, data minimisation and security come before new features;
3. ML/RAG metrics do not replace business validation;
4. model, prompt or corpus changes are tested and traceable;
5. no system output may be phrased as evidence of fraud.
