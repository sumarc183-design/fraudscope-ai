# Changelog

All notable changes to FraudScope AI are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Live offline demo on Streamlit Community Cloud ([fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/)), with minimal dependencies in `streamlit_app/requirements.txt`.
- Local LLM provider through Ollama (`LLM_PROVIDER=ollama`, `qwen2.5:7b`); Claude remains the default.
- Self-hosted Langfuse v4 in `docker-compose.yml` (the 2.x server was incompatible with the v4 SDK), with a project created on first start.
- Explainability: SHAP contributions per claim, permutation importance and a cost-calibrated decision threshold (`reports/decision_policy.json`).
- Uncertainty and calibration: bootstrap CIs on AUC, lift and Brier, calibration table, ECE and reliability diagram.
- RAG evaluation on 44 questions (10 out of scope), with bootstrap CIs, hit@1 and a refusal diagnostic.
- Strict Pydantic API contract (422 naming the faulty field, explicit 503 on external failures).

### Changed

- Code, interfaces and documentation translated into English; the regulatory corpus and the evaluation questions stay in French.

### Fixed

- The 90th-percentile price thresholds are learned in `fit`: they were always 0 for a claim scored on its own.

### Security

- 14 dependencies updated after `pip-audit` reported known vulnerabilities (Streamlit 1.67, pillow 13, MLflow 3.18, etc.).

## [1.0.0] — 2026-09-16

### Added

- v1.0 delivery status and prioritised post-v1.0 roadmap.
- Restructured README: responsible use, offline demo, full path, results and reproduction conditions.
- Maintenance changelog.

### Security

- Lockfile regenerated with the available fixes: MLflow 3.16.0, Cryptography 50.0.1, GitPython 3.1.62, h2 4.4.1 and sqlparse 0.6.0.
- `pip-audit` of the lockfile passed with no known vulnerability.

### Validated

- Offline demo, automated tests, Ruff lint and dependency audit included in the CI chain.
- No secret or `.env` file is versioned.

## Earlier history

Architecture choices, experimental results and prototype limitations are documented in [docs/decisions.md](docs/decisions.md), [docs/architecture.md](docs/architecture.md) and [docs/limitations.md](docs/limitations.md).
