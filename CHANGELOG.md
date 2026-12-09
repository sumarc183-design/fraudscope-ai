# Changelog

All notable changes to FraudScope AI are recorded in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Review queue** in the demo: 200 synthetic claims ranked by the heuristic indicator, a daily
  capacity, and a decision with a note for each claim, downloadable as CSV.
- **Answer check** in the agent's regulatory search: the LLM must quote the sentence that
  answers, and the code checks the quote. On 40 new questions, 19/20 without an answer are
  refused (7/20 before) and 17/20 with one are answered (18/20 before).
- **Medicare benchmark** (`python -m src.ml.medicare_benchmark`): real activity of about a
  million US practitioners a year and later exclusions for fraud, trained on 2013-2020 and
  tested once on 2023. AUC 0.800, against 0.696 for the best simple rule.
- **Demo**: a second page shows the aggregated Medicare results, read from the report.
- **Public car claims benchmark** (`python -m src.ml.public_benchmark`): the same candidates and
  selection rule on 15,420 public car insurance claims, trained on 1994-1995 and tested on
  1996. The selected model does no better there than a two-field rule.

### Changed

- **Agent report**: the recommendation, score and threshold of the summary are written from
  the computed fields; LLM sentences with a figure, a risk level, a decision or an uncited
  rule are left out.
- **Langfuse**: no free text is sent by default, LLM answers and error messages included
  (`LANGFUSE_KEEP_FREE_TEXT=1` to keep it); checked on the exported spans.
- **Champion model**: a running server follows a change of the MLflow alias.
- **Ingestion**: the first migration to an alias keeps a copy of the old index until the
  switch succeeds; each guide declares its care domain in `domains.json`.
- **RAG abstention report**: right guide among accepted questions, and 12 near-scope
  questions without an answer.
- Offline demo screenshots refreshed (heuristic indicator, phone field, rule per signal).

## [1.1.0] — 2026-12-04

### Fixed (independent audit of 1 December 2026)

- **Agent report**: score, threshold, drivers and sources computed by code and written
  into the report; the LLM summary is checked against them and withheld, with the reason,
  when it adds a figure, a signal or a source, says fraud is proven, or skips
  `score_claim`. An LLM failure still returns the computed facts.
- **Regulatory search**: "insufficient source" status, thresholds chosen on
  `docs/rag_calibration_dataset.jsonl` and measured on the evaluation set
  (`python -m src.eval.calibrate_abstention`); optical investigations only search the
  optical guides; one French question per signal.
- **Offline demo**: "heuristic demo indicator", not a probability; phone validity is a
  form field; guides labelled as demonstration documents; synthetic-data warning next to
  the free-text field, capped at 2,000 characters like the API.
- **Model and threshold** loaded from the same MLflow version, shown in the report; tools
  validate the claim with the API schema.
- **API**: dependency failures return 503, other errors 500 without details; `/health`
  reports the available modes and the version.
- **Ingestion** builds a new Qdrant collection and switches an alias once it is complete.
- **Threshold sensitivity** to the cost of an investigation
  (`python -m src.ml.threshold_sensitivity`): from 0.04 at €20 to 0.43 at €200.
- **README**: metrics stated as measured on synthetic data, data paths by mode.
- **CI**: `pip-audit` on the demo manifest, check that every Docker image is pinned,
  Streamlit smoke test from the form to the PDF; Redis, Postgres and MinIO images pinned.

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
