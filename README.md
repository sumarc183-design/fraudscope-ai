# FraudScope AI

[![Tests](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml)

> Investigation support demo for synthetic health insurance claims: ML scoring, regulatory search, a GenAI agent and a traceable analysis report.

**Status: v1.1 — completed as a reproducible portfolio project, independent audit fixes applied.** FraudScope AI helps an investigator review a claim; it makes no decision, never labels a claim as fraud and must not be used as is in production. Scope and validation are detailed in the [delivery status](docs/project_status.md).

## The problem

A fraud score alone is not enough for an investigator: they need to understand the claim's signals, find the applicable rules and produce a summary that can be reviewed. FraudScope AI brings these pieces together in an end-to-end demo built on **fully synthetic data**.

| Area | Deliverable |
|---|---|
| ML scoring | Logistic Regression, Random Forest and XGBoost compared on a reproducible synthetic dataset |
| Regulatory search | Hybrid retrieval: dense Qdrant, BM25 and RRF fusion; local BM25 fallback |
| Agent | LangGraph orchestration: scoring, source search and report generation |
| Interface | FastAPI API, Streamlit demo and PDF export |
| Observability | MLflow, Langfuse and a RAG evaluation script when the services are configured |
| Demo without external services | Deterministic offline mode, with no LLM key, Qdrant, MLflow or Langfuse |

The regulatory corpus (`docs/reglementation/`) and the RAG evaluation questions are in **French**, as they model French health insurance rules; reports quote those excerpts in French.

## Offline demo preview

**Live demo: [fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/)** (claim investigation in offline mode on synthetic data, a review queue, and results on real Medicare data). The app may take about thirty seconds to wake up after a period of inactivity.

| Heuristic indicator | Rule for each signal |
|---|---|
| ![Heuristic demo indicator, not a probability, and detected signals](docs/screenshots/offline-risk-report.png) | ![Optical regulatory rule cited for each detected signal](docs/screenshots/offline-sources-report.png) |

A **review queue** page ranks 200 synthetic claims by the heuristic indicator. The investigator sets how many claims the team can review today, opens a claim to read its signals and the rule found for each, records a decision with a note, and downloads the decisions as CSV. On this batch, reviewing the first 20 claims finds 6.8 of the 24 that the generator marked as fraudulent, against 2.4 for a random order: the indicator is written by hand for the demo, and the labels are synthetic.

The last page of the demo shows the aggregated results of the [Medicare benchmark](#real-health-insurance-data-medicare), on real public data:

![Medicare results page: share of later exclusions found by the model and by two simple rules](docs/screenshots/medicare-results.png)

<details>
<summary>See the Streamlit form</summary>

![Streamlit form in offline mode](docs/screenshots/offline-form.png)

</details>

## Features

1. **Synthetic data generation** — no customer claim, no personal or confidential data.
2. **Explainable scoring** — model comparison, discrimination metrics and risk indicators presented as a prioritisation aid.
3. **Regulatory RAG** — business documents, dense and lexical retrieval, source citations in the report.
4. **Tool-using agent** — LangGraph orchestrates scoring, retrieval and the summary when an LLM is configured.
5. **Offline demo** — deterministic report and local BM25 retrieval, testable right away.
6. **Interface and traceability** — FastAPI, Streamlit, PDF export, MLflow and Langfuse for configured environments.

## Quick start: offline demo

The offline demo is the simplest and most reproducible path. It needs no API key and no Docker infrastructure.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt

$env:FRAUDSCOPE_MODE="offline"
streamlit run streamlit_app/app.py
```

To start the API in offline mode:

```powershell
$env:FRAUDSCOPE_MODE="offline"
uvicorn src.api.main:app --reload
```

`POST /investigate` enforces a strict contract (`src/api/schemas.py`): the 9 claim fields are required and bounded (for instance `claim_day_of_week` from 0 to 6, prices from 0 to €5,000), an unknown field or a number sent as text is rejected, and `claim_id` only accepts letters, digits, `-` and `_`. A malformed claim gets a **422** naming the faulty field; an LLM, MLflow model or Qdrant failure returns an explicit **503** instead of a 500 error. The full schema is documented at `http://localhost:8000/docs`.

With `FRAUDSCOPE_MODE=auto` (the default), the application switches to offline mode automatically when no LLM is configured (neither `ANTHROPIC_API_KEY` nor `LLM_PROVIDER=ollama`).

## Full path with external services

The full agent path is optional and needs an LLM, Qdrant and Docker (Langfuse is optional). Two LLM providers are supported:

- **Claude** (default): set `ANTHROPIC_API_KEY`;
- **Local LLM with [Ollama](https://ollama.com)**, with no key and no cost: `ollama pull qwen2.5:7b`, then `LLM_PROVIDER=ollama`. Tested on 30 November 2026 on an i9 CPU without a GPU: the agent calls the three tools in order (score, sources, report) and returns its summary in 2 to 3 minutes.

Never put secrets in Git; start from `.env.example`.

```bash
cp .env.example .env
# set the required variables in .env
docker compose up -d
python data/generate_synthetic_data.py
python -m src.ml.train_model
python src/rag/ingest.py
uvicorn src.api.main:app --reload
streamlit run streamlit_app/app.py
```

`docker compose up -d` starts Qdrant and **self-hosted Langfuse v4** (web, worker, Postgres, ClickHouse, Redis, MinIO; about 3 GB of RAM), bound to `127.0.0.1` only. A Langfuse project is created on first start, with local demo keys (`pk-lf-fraudscope-local` / `sk-lf-fraudscope-local`, see `.env.example`). The agent traces (LangGraph graph, LLM calls and the three tools) appear at [http://localhost:3000](http://localhost:3000), with the account `demo@fraudscope.local` / `fraudscope-demo`.

![Langfuse trace of the agent running on Ollama: LangGraph loop, ChatOllama calls, then score_claim, search_regulation and generate_investigation_report, with durations and tokens](docs/screenshots/langfuse-agent-trace.png)

MLflow uses the local SQLite database `mlflow.db` by default. To browse the runs:

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Results and evaluation

**Except for the two public benchmarks below, all the figures in this section are measured on synthetic data.** The generator injects correlations between the label and the features, so the metrics mostly show that the model recovers them; neither the calibration nor the saving per claim carries over to a real portfolio, where prevalence, costs and investigation capacity differ.

On the synthetic dataset, XGBoost is the model selected by the penalised robust score; this choice remains a prototype trade-off, not evidence of performance on real claims.

| Metric | Logistic Regression | Random Forest | XGBoost (selected) |
|---|---:|---:|---:|
| Test AUC | 0.758 | 0.764 | 0.756 |
| First-decile lift | 3.73 | 3.98 | 3.91 |
| Penalised robust score | 0.560 | 0.578 | **0.648** |

Uncertainty of the selected model on the test set (4,000 claims, 95% bootstrap CI, 1,000 draws):

| Metric | Value | 95% CI |
|---|---:|---|
| AUC | 0.756 | [0.729; 0.781] |
| First-decile lift | 3.91 | [3.55; 4.25] |
| Brier | 0.094 | [0.087; 0.102] |

The scores are close to true probabilities: the mean gap between score and actual fraud rate, per score decile (ECE), is **0.017**. The model slightly underestimates the risk of the lowest-scored claims (5.8% fraud for a mean score of 3%) and somewhat overestimates it at the top of the scale (54% for 59%). Temporal validation is not possible: the synthetic data has no dates.

![Calibration diagram of the selected model on the test set](reports/figures/calibration.png)

### Cost-based decision threshold and explainability

The threshold in "investigate if score ≥ threshold" minimises an expected cost, under **demo assumptions**: an investigation costs €50; an undetected fraud costs the claim amount (frame + lenses). The threshold is selected on the *out-of-fold* cross-validation predictions (never on the test set), then evaluated on the test set (`reports/decision_policy.json`, regenerated by `python -m src.ml.train_model`).

| Policy (test, 4,000 claims) | Mean cost per claim |
|---|---:|
| No investigation | €62.79 |
| Investigate everything | €50.00 |
| Fixed threshold 0.5 | €44.31 |
| **Cost-optimal threshold 0.13** | **€33.62** |

With this threshold, 25% of claims go to investigation, 62% of frauds are detected (precision 34%), and the saving compared with "no investigation" is **€29.17 per claim, 95% CI [24.79; 33.68]** (bootstrap, 1,000 draws). These amounts depend entirely on the cost assumptions and on the synthetic data. The threshold moves a lot with the cost of an investigation (same selection replayed by `python -m src.ml.threshold_sensitivity`, `reports/threshold_sensitivity.json`):

| Cost of an investigation | Threshold | Claims investigated (test) | Frauds detected | Saving per claim |
|---:|---:|---:|---:|---:|
| €20 | 0.04 | 88% | 95% | €42.79 |
| **€50** | **0.13** | **25%** | **62%** | **€29.17** |
| €100 | 0.25 | 13% | 44% | €18.45 |
| €200 | 0.43 | 7% | 32% | €8.96 |

A real deployment would set the threshold with the business, from its actual costs and its investigation capacity, not from these figures.

The agent's `score_claim` tool returns the investigation recommendation based on this threshold and the **three factors that weigh most on the claim's score**: exact SHAP contributions computed by XGBoost (`pred_contribs`), with no extra dependency. Global importance is measured by permutation on the test set: the valid phone number and the provider's claim count over 30 days dominate (AUC loss of about 0.065 each).

### Real health insurance data: Medicare

`src/ml/medicare_benchmark.py` applies the approach to real, recent health insurance data: the [yearly Medicare activity of US practitioners](https://data.cms.gov/provider-summary-by-type-of-service/medicare-physician-other-practitioners/medicare-physician-other-practitioners-by-provider) (CMS) and the [official list of excluded practitioners](https://oig.hhs.gov/exclusions/) (HHS-OIG). From one year of activity, the model ranks practitioners by their risk of being **excluded for a fraud-related reason in the next three years**.

The model was chosen on 2018-2020, each year scored by a model trained only on labels already known at the time. It was then trained on 2013-2020 and tested once on the 2023 activity: 1,196,526 practitioners, 93 of them excluded for fraud between 2024 and November 2026.

| Test on 2023 | AUC [95% CI] | Positives in the top 1% | In the top 10% |
|---|---|---:|---:|
| Amount paid by Medicare | 0.575 [0.512; 0.638] | 4% | 20% |
| Past rate per specialty and amount band | 0.696 [0.641; 0.749] | 8% | 29% |
| **XGBoost (selected)** | **0.800 [0.753; 0.844]** | **14%** | **46%** |

The gain over the best simple rule is **+0.104 AUC, 95% CI [0.058; 0.155]**, in line with the development years (0.796 against 0.673 on average).

What this does not show:

- **It cannot be used to accuse anyone.** Exclusions are so rare that only about 1 in 1,000 practitioners of the top 1% is later excluded: the score can order a review, nothing more.
- An exclusion is not the same thing as fraud. It comes years after the facts, most fraud never leads to one, and most rows of the list have no practitioner number, so some positives are missed.
- The 2023 activity file was published in 2025: some of the 2024-2025 exclusions were already known by then. The third year of the window is not quite complete.
- It scores practitioners, not claims, in the US system. The optical model of the demo is still trained on synthetic data, and the claim investigation does not use this model: the app only shows its aggregated results.

Names, addresses, states and patient race, sex and income are never read, and the report holds no individual result. To reproduce (about 5 GB to download, 1 GB kept): `python -m src.ml.medicare_data`, then `python -m src.ml.medicare_benchmark --final`. The list of exclusions is updated every month, so a later download can change the labels slightly (last exclusion in the file used: 19 November 2026). Report: `reports/medicare_benchmark.json`.

### Same method on public car claims

To test the method on claims the project did not generate, `src/ml/public_benchmark.py` trains the same three candidates, with the same selection rule, on a [public dataset of 15,420 car insurance claims](https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection) (1994-1996, 6% labelled as fraud, CC0 on Kaggle). Training and selection use 1994-1995; 1996 is the test. The baseline is a rule with two fields: the past fraud rate for the party at fault and the type of cover.

| Test on 1996 (4,083 claims, 213 frauds) | AUC [95% CI] | Frauds found by investigating 10% of claims |
|---|---|---:|
| Two-field rule (baseline) | 0.748 [0.724; 0.773] | 20% |
| Logistic Regression | 0.737 [0.715; 0.759] | 13% |
| **Random Forest (selected)** | 0.748 [0.723; 0.775] | 21% |
| XGBoost | 0.767 [0.747; 0.790] | 20% |

**On the following year, the selected model does no better than the two-field rule**: AUC gain 0.000, 95% CI [-0.013; +0.013]. With a random split of the same size, which mixes the years, the selected model (XGBoost there) reaches 0.826 and seems to beat the rule by 0.052 [0.031; 0.074]. A random split would therefore have given too favourable a picture, and the synthetic figures above, which have no dates, cannot rule out the same effect. No setting was changed after seeing these results.

This tests the method, not the optical model, which cannot score car claims. The data is old, its origin is poorly documented and its fraud labels cannot be checked. The commands are at the top of the script; the report is `reports/public_benchmark.json`.

### RAG evaluation

The annotated set (`docs/eval_dataset.jsonl`, in French) has **44 questions** over a corpus of 6 documents, 2 of which are distractors (dental, hospital stays): 34 in-scope questions, often rephrased without the exact wording of the text, and **10 out-of-scope** ones (physiotherapy, contract termination, sick leave, hearing aids…). Retrieval evaluation is reproducible without an LLM:

```bash
python -m src.eval.rag_eval --retrieval-only --lexical-only   # BM25 only
python -m src.eval.rag_eval --retrieval-only                  # hybrid (Qdrant + BM25, RRF)
```

| 34 in-scope questions (95% bootstrap CI) | BM25 only | Hybrid |
|---|---:|---:|
| Right source ranked first (hit@1) | 0.853 [0.735; 0.971] | **0.941 [0.853; 1.000]** |
| NDCG@5 | 0.934 [0.875; 0.985] | **0.978 [0.946; 1.000]** |

With 6 documents, Recall@5 is 1 and Precision@5 is 0.2 for every question: these two metrics carry no information here, hence hit@1. The two hybrid errors are confusions between neighbouring guides (a claim with no correction history ranked under optical prices, the indicators of a very active optician under DPEC/RC consistency).

**Out-of-scope questions: an "insufficient source" status.** The search now returns no passage when the best one is not close enough. The thresholds were chosen on a separate calibration set (`docs/rag_calibration_dataset.jsonl`, 22 answerable and 12 unanswerable questions written for this purpose) and then measured on the evaluation set above (`python -m src.eval.calibrate_abstention`, `reports/rag_abstention.json`):

| Mode | Threshold | Answerable questions answered | Right guide first, when answered | Off-topic questions refused | Near-scope questions refused |
|---|---:|---:|---:|---:|---:|
| Agent (dense cosine similarity) | 0.52 | 32/34 | 30/32 | 7/10 | 3/12 |
| Offline (BM25 + overlap score) | 10.95 | 26/34 | 23/26 | 10/10 | 7/12 |

The near-scope questions (`docs/rag_near_scope_dataset.jsonl`) are about the topics of the guides but ask for a detail they do not contain, such as the amount in euros of the 90th percentile. They played no part in the choice of the thresholds, and show their limit: a passage on the right topic is not proof that it answers the question. These figures measure the retrieval, not the generated answers.

**Does the passage answer the question?** In agent mode, the agent's own searches go through one more check (`src/rag/answer_check.py`): the LLM must copy the sentence that answers, and the code looks for that sentence in the retrieved passages. Without a real quote, the search says "insufficient source"; if the LLM is down, the passages are returned as not checked. Qwen2.5 7B and the prompt were chosen on the calibration and near-scope questions. The check was then measured once on 40 new questions written before any trial, 20 answered by the guides and 20 on the same topics that are not (`python -m src.eval.answer_check_eval --final`, `reports/rag_answer_check.json`):

| Agent mode, Qwen2.5 7B | Topic threshold only | With the answer check |
|---|---:|---:|
| New questions without an answer, refused | 7/20 | **19/20** |
| New questions with an answer, answered | 18/20 | 17/20 |
| Evaluation set, off-topic questions refused | 7/10 | 10/10 |
| Evaluation set, answerable questions answered | 32/34 | 31/34 |

It adds about 22 seconds per search on a CPU. The fixed question behind each score driver does not go through it, and neither does the offline mode.

The questions and the expected sources were written by the author, not by independent annotators; the sets are small. An investigation also only searches the **optical** guides: the dental and hospital guides stay in the corpus as distractors, and are never cited for an optical claim.

Evaluating the generated answers (faithfulness, relevancy and correctness) requires an LLM key and still needs to be extended before drawing any robust conclusion.

### How the agent report is built

The LLM agent chooses which tools to call, but it does not write the facts. The score, the threshold (read from the same MLflow model version as the model), the score drivers and one regulatory lookup per risk-increasing driver are computed by code and written into the report as they are. So are the risk level and the recommendation. The LLM only comments on the drivers and the rules: a sentence that states a figure, a risk level or a decision is left out, right or wrong, and so is a rule that cites no guide; a signal that is not among the score drivers, a guide that was not retrieved, a claim that fraud is proven, or a run that skipped `score_claim` gets the whole commentary withheld, with the reason. If the LLM is down, the report still holds every computed fact. With Qwen2.5 7B, the computed facts did not depend on the LLM in any local run and no commentary was good enough to be shown: 6 runs out of 6 withheld on 4 December 2026, 4 out of 4 on 7 December with the current rules ([details](docs/limitations.md)).

### Data paths by mode

| Mode | What leaves the process |
|---|---|
| Offline (online demo) | Nothing: heuristic, BM25 and PDF run locally. |
| Agent, `LLM_PROVIDER=anthropic` | The claim fields and the free-text summary are sent to the Anthropic API. |
| Agent, `LLM_PROVIDER=ollama` | Nothing leaves the machine; Ollama runs locally. |
| Langfuse enabled | Steps, durations, token counts, scores and known numeric fields are stored in the configured Langfuse instance (self-hosted in `docker-compose.yml`). Prompts, LLM answers, retrieved passages and error messages are masked before sending, unless `LANGFUSE_KEEP_FREE_TEXT=1`. |

The data must stay synthetic: the form says so next to the free-text field, and the API caps that field at 2,000 characters.

## Quality and tests

```bash
pytest -q
ruff check .
```

CI runs the tests, Ruff and `pip-audit` with no LLM key and no external service. Coverage includes feature engineering, BM25/RRF, retrieval metrics, FastAPI contracts, the offline demo and PDF export.

## Architecture

```text
streamlit_app/             # interactive demo
src/
├── ml/                    # features, training and MLflow tracking
├── rag/                   # ingestion, Qdrant, BM25 and hybrid retrieval
├── agent/                 # tools and LangGraph orchestration
├── api/                   # FastAPI API
├── eval/                  # retrieval metrics and LLM-as-judge
└── reporting/             # PDF generation
```

For the detailed flows and components, see [the architecture](docs/architecture.md).

## Documentation

- [Delivery status](docs/project_status.md) — v1.0 scope, validation and reproduction conditions (v1.1 changes in the [changelog](CHANGELOG.md)).
- [Roadmap](docs/roadmap.md) — what is delivered and the prioritised post-v1.0 improvements.
- [Project Card](docs/project_card.md) — short portfolio-oriented summary.
- [Technical decisions](docs/decisions.md) — implementation trade-offs and architecture choices.
- [Limitations and robustness](docs/limitations.md) — biases, risks and conditions for operational use.
- [Changelog](CHANGELOG.md) — delivery and maintenance history.

## Limitations and responsible use

- The data and ML results are synthetic; they do not carry over directly to production.
- A high score or a well-written report is never evidence of fraud.
- The regulatory sources are educational and replace neither contracts, nor procedures, nor legal expertise.
- The API has no authentication, rights management, investigation log or production guarantees.

Read the [detailed limitations](docs/limitations.md) before taking the demo any further.

## License

All rights reserved. This repository is public as a portfolio; no licence is granted to reuse, copy, modify or commercially use the code without the author's explicit permission.
