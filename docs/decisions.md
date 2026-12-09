# Technical decisions (ADR)

This document records the technical choices of the FraudScope AI project and
explains why they were made. The goal is to be able to justify the
architecture in a defence, a technical interview or a code review.

Updated as the project progressed, in the logical order of the building blocks.

---

## Block 1 - Synthetic data and business framing

### Use synthetic data rather than real data

**Decision**: generate a synthetic dataset of optical reimbursement claims with
`data/generate_synthetic_data.py`.

**Why**: the use case deals with health insurance and fraud, hence with
sensitive data. For a public portfolio project, it is better to reproduce a
plausible business logic without exposing any personal, contractual or
confidential data.

**Rejected alternative**: use an anonymised extract of real data. Even
anonymised, this would have required a legal/business review and would have
made the project hard to publish.

### Model interpretable business signals

**Decision**: include variables an investigator can understand: frame price,
lens price, declared DPEC, declared RC, claim day, time since the last claim,
provider volume over 30 days and phone validity.

**Why**: the goal is not only to maximise an ML metric but to produce an
explainable analysis. Simple business signals make it possible to link the
score to concrete human checks.

**Rejected alternative**: generate many abstract or heavily encoded variables.
It might have improved the score artificially, but would have made the project
less credible for explaining an investigation.

---

## Block 2 - Machine Learning pipeline

### Compare several model families

**Decision**: compare Logistic Regression, Random Forest and XGBoost in
`src/ml/train_model.py`.

**Why**: these three models cover several levels of complexity: an
interpretable linear baseline, a robust ensemble model and a strong gradient
boosting model. The comparison shows that the model choice rests on results,
not on an a priori preference.

**Rejected alternative**: train XGBoost directly and only. Faster to code, but
harder to defend technically, as no baseline would show whether the complex
model really adds anything.

### Select the model with a penalised robust score

**Decision**: select the model with a score that penalises the spread between
folds and the risk of overfitting, instead of looking only at the test AUC.

**Why**: in a fraud problem, a model that performs very well on one split can
be unstable. Penalising variance and spread favours a more robust model.

**Rejected alternative**: pick the best raw test score. This approach is
fragile and can favour a model that was simply lucky on the test split.

### Use MLflow and a `champion` alias

**Decision**: track experiments with MLflow and load the selected model through
`models:/fraudscope-scoring@champion`.

**Why**: the alias avoids hard-coding a model version in the agent or the API.
The rest of the application always loads the current operational model.

The default local backend is SQLite (`sqlite:///mlflow.db`), because the legacy
`./mlruns` file backend does not support the Model Registry used by the
`champion` alias with the pinned MLflow version. The script loads `.env` and
still accepts an explicit MLflow server URI.

**Rejected alternative**: load a fixed local pickle file. Simpler, but less
clean for comparing runs, tracking metrics and replacing the champion model.

### Choose the decision threshold from costs (30 November 2026)

**Decision**: the investigation threshold minimises an expected cost
(investigation: EUR 50, an assumption; undetected fraud: the claim amount). It
is selected on the out-of-fold predictions of the training cross-validation,
stored in the `decision_threshold` tag of the champion version, and evaluated
once on the test set with a bootstrap CI (`reports/decision_policy.json`).

**Why**: the fixed thresholds (0.5 for the metrics, 0.4 / 0.7 for the risk
levels) ignored both the asymmetry of errors and the amount at stake. On the
test set, the 0.13 threshold costs EUR 33.62 per claim against EUR 44.31 at
0.5. Selecting the threshold on the test set would have overestimated this
gain.

**Limitation**: the costs are demo assumptions on synthetic data; a real cost
matrix and an investigation capacity must be defined with the business.

### Explain each score with XGBoost's native SHAP contributions (30 November 2026)

**Decision**: `score_claim` returns the three factors that weigh most on the
claim's score, computed with `booster.predict(..., pred_contribs=True)` (exact
TreeSHAP) and then grouped by readable variable. Global importance is measured
by permutation (AUC loss on the test set).

**Why**: the tool description already promised these factors without
providing them. Native contributions avoid adding the `shap` library; a test
checks their additivity (sum + bias = model margin).

**Related fix**: the 90th-percentile price thresholds were recomputed in
`transform`, hence on the scored batch. For a single claim (agent, API), they
equalled its own price and the indicators always stayed at 0. They are now
learned in `fit`.

---

## Block 3 - Regulatory RAG

### Add a RAG rather than letting the LLM answer alone

**Decision**: index a corpus of business rules in Qdrant and require the agent
to cite the retrieved context.

**Why**: an LLM alone can hallucinate a rule, a threshold or a justification.
The RAG anchors the answer in identified documents.

**Rejected alternative**: put all the rules directly in the prompt. This does
not scale well and makes document updates harder.

### Combine dense search and BM25

**Decision**: use hybrid retrieval: embeddings/Qdrant for meaning, BM25 for
lexical matches, then RRF fusion.

**Why**: regulatory vocabulary contains precise terms. Dense search helps with
rephrasings, while BM25 stays sensitive to exact words.

**Rejected alternative**: use vector search only. It is semantically effective
but can miss short expressions or exact business terms.

### Provide a local Qdrant fallback

**Decision**: when the Qdrant server is not reachable, switch to a local file
mode.

**Why**: the project must remain demonstrable on a local machine without
depending on an already running Docker infrastructure.

**Rejected alternative**: let retrieval crash when Qdrant is unavailable. This
would have made the demo more fragile.

### Keep the regulatory corpus in French

**Decision**: the regulatory documents (`docs/reglementation/`) and the RAG
evaluation questions stay in French, while the code, interfaces and
documentation are in English (translated on 30 November 2026).

**Why**: the corpus models French health insurance rules, and the multilingual
embedding model handles it natively. Translating it would have changed the
data the evaluation measures. The offline demo therefore pairs each English
signal label with French search terms, and the agent is told to query the
regulatory base in French.

---

## Block 4 - GenAI agent

### Use LangGraph to orchestrate the agent

**Decision**: build an agent-tools loop with LangGraph in `src/agent/graph.py`.

**Why**: LangGraph makes the reasoning cycle explicit: the LLM can call a
tool, receive the result, then decide whether to call another tool or write
the final summary.

**Rejected alternative**: code a fixed `score -> rag -> report` pipeline. It
would be more deterministic, but less representative of a tool-using agent and
less extensible.

### Strictly frame the LLM's role

**Decision**: the system prompt forbids concluding that fraud is proven; it
only allows a level of risk justifying a human review.

**Why**: fraud is a sensitive subject. The model must assist the investigator,
not take an accusatory decision.

**Rejected alternative**: let the LLM phrase its conclusions freely. This
increases the risk of overstatement or legally inappropriate wording.

### Provide an offline demo mode

**Decision**: offer a deterministic path combining an explainable heuristic
score, BM25 on the local corpus and a structured report, with no LLM, MLflow,
Qdrant or Langfuse.

**Why**: a portfolio project must be runnable immediately. The report clearly
distinguishes this demo score from the trained model and keeps a cautious
conclusion subject to human review.

**Rejected alternative**: simulate a static LLM answer. Simpler, but it would
demonstrate neither explainable scoring nor real retrieval.

### Add a local LLM with Ollama (30 November 2026)

**Decision**: the `LLM_PROVIDER` variable selects the agent's LLM: `anthropic`
(default, unchanged) or `ollama`, with `qwen2.5:7b` by default. Mode and
provider selection lives in `src/agent/mode.py`, with no heavy dependency, so
that the online demo starts without LangChain or MLflow.

**Why**: the full agent path required a paid key. With Ollama, it can be
replayed for free and offline, with the same LangGraph graph, the same tools
and the same system prompt. Test run on 30 November 2026 on CPU (i9-13900H, no
GPU): the three tools are called in order and the summary stays cautious, in
2 to 3 minutes.

**Limitation**: a 7-billion-parameter model follows instructions less reliably
than Claude. Its summary must be reviewed like Claude's, and the quality of
the two providers has not been compared on an annotated set.

**Rejected alternative**: replace Claude with Ollama. Claude remains the
default provider, more reliable for function calling.

---

## Block 5 - API, UI and reporting

### Expose the system with FastAPI and Streamlit

**Decision**: provide both a FastAPI API and a Streamlit interface.

**Why**: FastAPI shows application integration skills, while Streamlit gives
a quick demonstration of the user journey.

**Rejected alternative**: only provide a notebook. A notebook is useful for
exploration but less convincing to show product use.

### Add a PDF export

**Decision**: generate a downloadable PDF report after an investigation.

**Why**: in an investigation context, the final deliverable must be readable,
shareable and archivable. The PDF turns the agent's answer into an operational
document.

**Rejected alternative**: only display text in the interface. Enough for a
quick demo, but further from a real business workflow.

---

## Block 6 - Evaluation and observability

### Evaluate the RAG with an in-house LLM-as-judge

**Decision**: implement an in-house evaluation in `src/eval/rag_eval.py` on two
criteria: faithfulness and answer relevancy.

**Why**: these two criteria measure whether the answer is grounded in the
retrieved context and whether it really answers the question. They suit a RAG
better than a plain classification metric.

**Rejected alternative**: use RAGAS directly. The project flags a risk of
dependency conflict with LangChain/LangGraph; an in-house evaluation avoids
weakening the environment.

### Plug in Langfuse without making it a blocking dependency

**Decision**: use Langfuse when its configuration is available, otherwise run
the agent without tracing.

**Why**: observability matters, but the local demo must not fail just because
the Langfuse credentials are missing.

**Rejected alternative**: make Langfuse mandatory. This would have complicated
the project's quick start.

---

## Post-review fixes

### Build the Langfuse CallbackHandler on demand, not at module load

**Decision**: `get_callback_config()` only builds `CallbackHandler()` when
`is_langfuse_configured()` is true, instead of instantiating a global handler
as soon as `langfuse_setup.py` is imported.

**Why**: the module-level instantiation ran as soon as `src/agent/graph.py` was
imported, even in offline mode with no Langfuse key. It always triggered a
Langfuse authentication warning ("Client initialized without public_key"),
which contradicted the Block 6 decision not to make Langfuse a blocking
dependency. Found during a code review by actually testing the offline mode.

**Rejected alternative**: keep the warning and document it as "expected". It
would have left permanent noise in the logs, possibly mistaken for a real
configuration error.

### Commit to a Claude-only LLM rather than promise an unimplemented multi-provider setup

**Decision**: remove the GPT/OpenAI/Mistral-Ollama mentions from the README, the
`.env.example` variables (`OPENAI_API_KEY`, `USE_LOCAL_LLM`, `LOCAL_LLM_MODEL`)
and the `openai` dependency from `requirements.txt`.

**Why**: the README and `.env.example` advertised a configurable LLM choice
(Claude/GPT/local Mistral), but none of these variables was read by the code:
`src/agent/graph.py` and `src/eval/rag_eval.py` were hard-wired to
`ChatAnthropic`. Publishing a documented but missing feature is riskier in an
interview (direct question -> visible gap) than honestly committing to a
Claude-only scope.

**Rejected alternative**: actually implement the provider switch (ChatOpenAI +
local Ollama). Closer to the initial ambition, but it would have added
untested code under time pressure, for a limited gain in a portfolio project
whose full agent was only tested with mocks (see the `/investigate` tests with
a mocked agent). To be reconsidered if the project grows beyond a portfolio.

**Revision of 30 November 2026**: a real Ollama provider has since been
implemented and tested end to end (see "Add a local LLM with Ollama" in
Block 4). OpenAI and Mistral remain unsupported.

### Pin the versions of the local Docker images

**Decision**: replace `qdrant/qdrant:latest` and `langfuse/langfuse:latest`
with fixed tags (`v1.18.3` and `2.95.11`) in `docker-compose.yml`.

**Why**: `:latest` makes the build non-reproducible over time — a
`docker compose up` six months apart can pull different versions without
warning. The Langfuse tag was deliberately kept on the 2.x line: Langfuse v3+
(server) adds ClickHouse, Redis and S3/blob storage as mandatory self-hosting
dependencies, which this minimal docker-compose (Postgres only) did not
provide. Moving to v3+ would therefore have broken the local stack without
reworking the compose file; for the latest Langfuse features, the documented
alternative was Langfuse Cloud (`LANGFUSE_HOST=https://cloud.langfuse.com`).

**Rejected alternative**: point directly to `langfuse/langfuse:latest` (= v4 at
the time of writing). More up to date, but it would have required adding
ClickHouse/Redis/object storage to the compose file for a service whose use is
optional in the project.

**Revision of 30 November 2026: move to self-hosted Langfuse v4.** A test
showed that the `langfuse` 4.x Python SDK in the lockfile does not work with
the 2.95.11 server: the authentication check fails and no trace arrives. The
local stack was therefore broken. `docker-compose.yml` now follows the
official Langfuse compose file, trimmed to the essentials: web and worker
`4.89.0`, Postgres 17, ClickHouse, Redis and MinIO, all bound to `127.0.0.1`.
A project and its demo keys are created on first start (`LANGFUSE_INIT_*`),
without going through the interface. Test run of 30 November 2026 with the
agent on Ollama: 19 events received (LangGraph graph, 4 `ChatOllama` calls,
the 3 tools). Cost: about 3 GB of RAM. The images come from Docker Hub
(`docker.io/langfuse/...`): the `docker.langfuse.com` mirror returned errors
during the test.

### Add lint and a security scan to CI

**Decision**: add two steps to `.github/workflows/tests.yml`: `ruff check .`
then `pip-audit -r requirements.lock.txt`, before running the tests.

**Why**: CI used to check only functional tests, with no style/quality check
and no scan for known vulnerabilities in dependencies — a gap with the MLOps
maturity the project otherwise claims. `ruff check .` (default configuration,
no dedicated config file) found 18 real errors on the first pass (unsorted
imports, overly broad excepts, `datetime.now()` without a time zone, an unused
variable); all were fixed before enabling the CI step, so as not to merge a
red pipeline from the start.

**Rejected alternative**: choose a narrower subset of ruff rules (E/F only) to
limit noise. The default rule set of the installed version only raised 18
legitimate errors across the project, which made this compromise unnecessary.

### Add a dependency lockfile and align CI with it

**Decision**: generate `requirements.lock.txt` with `pip-compile
requirements.txt` (exact versions, resolved with Python 3.13) and have CI
install from this file rather than from `requirements.txt`. The CI Python
version was raised from 3.11 to 3.13 to match the environment in which the
lockfile was generated and tested (the full test suite was replayed
successfully in a venv installed only from the lockfile, under Python 3.13).

**Why**: `requirements.txt` only uses `>=` bounds, so two installations on
different dates can resolve different versions of the whole transitive
dependency tree — a risk already visible in the code comments about deprecated
APIs encountered (MLflow stages, Qdrant `.search()`). The lockfile pins a
known-good dependency state; `requirements.txt` remains the human source
(broad bounds, intentions), to be regenerated into the lockfile with
`pip-compile requirements.txt -o requirements.lock.txt` after each change.

**Rejected alternative**: keep CI on `requirements.txt` and publish the
lockfile as a mere reference. A lockfile that CI does not use protects against
nothing; it is the same problem as the unimplemented multi-provider promise
fixed earlier in this document.

### Fix the missing environment marker on pywin32 in the lockfile

**Decision**: manually add `; sys_platform == "win32"` to the `pywin32` line of
`requirements.lock.txt`.

**Why**: the first CI run with the lockfile failed at the installation step —
`pip-compile` (pip-tools 7.6.0, without the `--universal` option) had been run
on Windows and pinned `pywin32` without the `sys_platform == "win32"` marker of
its original declaration (a conditional dependency of `docker`, checked
through the PyPI metadata of `docker==7.2.0`). `pywin32` does not exist on
Linux: installation therefore always failed on the GitHub Actions
`ubuntu-latest` runner, while it worked locally. A `grep` over the whole file
confirms that `pywin32` is the only package in the lockfile that is both
Windows-only and missing its original marker.

**Rejected alternative**: regenerate the lockfile from a Linux environment
(WSL/Docker) to avoid the problem at the source. Not available on this machine
at the time of the fix; to be considered if the lockfile is regenerated from
Windows in the future, otherwise check this marker again after regeneration.

---

## Fixes after the independent audit of 1 December 2026

### The facts of the agent report are computed by code

**Finding**: the graph could stop as soon as the LLM stopped calling tools,
and the API returned the LLM's last message as the report. In a local run,
Qwen2.5 kept the right score but called a 0.6 dioptre DPEC/RC gap "unusual",
below the 1.5 threshold of the guide.

**Decision**: the pipeline computes the score, the threshold, the drivers and
one regulatory lookup per risk-increasing driver, and writes them into the
report (`src/agent/report.py`). The LLM still chooses its tool calls and
writes a summary, which is checked against those facts and withheld, with the
reason, when it adds a figure, a signal or a source, states that fraud is
proven, or comes from a run that skipped `score_claim`. **Rejected**: asking
the LLM for a structured output and trusting it — the figures would still be
the LLM's. **Accepted limitation**: the checks are word-based (see
limitations.md).

### An "insufficient source" status instead of the least bad passage

**Finding**: on the 10 off-topic evaluation questions, the search always
returned passages; the corpus also holds a dental and a hospital guide.

**Decision**: thresholds on the best score, chosen on a separate calibration
set and measured on the evaluation set; optical investigations only search
the optical guides; each offline signal looks up its rule with its own French
question, since the thresholds were calibrated on questions.

### A quote checked by code, to know that a passage answers

**Finding**: the thresholds filter topics. On 12 questions about the topics of
the guides that they do not answer, the agent mode refused 3.

**Decision**: for its own searches, the agent's LLM must copy the sentence that
answers, and the code looks for it in the passages. **Rejected**, on the 46
development questions (22 with an answer, 12 off topic, 12 near scope): a
reranker or an extractive QA model with a threshold. They refused 7 to 9 of the
12 near-scope questions and answered 17 to 21 of the 22 answerable ones; Qwen2.5
3B without the quote check refused 9 and answered 20; Qwen2.5 7B refused 12 and
answered 19. **Accepted limitation**: about 22 seconds more per search on a CPU.

### The offline score is a heuristic indicator, not a probability

**Finding**: the offline report showed "Indicative probability" for a sum of
hand-set weights, and the form fixed the phone validity to 1.

**Decision**: "heuristic demo indicator", stated as not a probability and not
the XGBoost model, in the interface and the PDF; the phone validity is a form
field; the guides are labelled as demonstration documents.

### Model and threshold from one MLflow version

**Finding**: the model and its threshold were resolved through the alias in
two separate calls, cached separately, with a silent 0.5 fallback.

**Decision**: the alias is resolved once; the model is loaded by version
number and the threshold read from that version; the report shows the version
and where the threshold comes from.

### Ingestion builds a new collection before switching

**Finding**: the ingestion deleted the collection, then rebuilt it; an
interruption left no index.

**Decision**: a new collection is built and counted, then a Qdrant alias with
the old name is switched to it, and only then is the previous one deleted.

**First migration (7 December 2026)**: an index created before the alias is a
real collection that carries the alias name, and Qdrant cannot rename it. It is
now copied before being removed; if the alias cannot be created, it is pointed
at the copy and the ingestion fails with a message. A short interruption
remains between the two calls. To roll back by hand, point the alias at the
collection named in that message.

### The LLM no longer writes figures or decisions

**Finding**: the summary check compared percentages with the set {score,
threshold}. A summary that swapped the two, or advised against an investigation
above the threshold, was accepted.

**Decision**: the score, the threshold and the recommendation are written from
the computed fields; LLM sentences on these topics are left out, whether right
or wrong. **Rejected**: checking each figure against its field and each advice
against the decision, which means interpreting free text and its negations.

### Langfuse receives no free text by default

**Finding**: the mask replaced the summary in two known places. The LLM's
answers, LangChain message objects and error messages were sent as they were; a
test that exports real spans found a canary value in both paths.

**Decision**: an allow-list (known keys, numbers under them, known labels), and
errors reduced to their type. The test runs a small agent that repeats the
canary at every step and searches all the exported spans. **Accepted cost**:
traces show steps, durations, tokens and scores, not texts.

### A running server follows the champion

**Finding**: the model stayed in memory until the process restarted.

**Decision**: the alias is resolved at each scoring and the model reloaded only
when the version changes; if the registry stops answering, the last champion
keeps serving and a warning is logged.

### Declared care domain for each guide

**Finding**: the domain came from the file name, with "optical" by default.

**Decision**: `docs/reglementation/domains.json` declares it; a guide that is
not listed stops the ingestion.

## Cross-cutting practices

### Separate responsibilities by folder

**Decision**: structure the project into distinct layers: `data`, `ml`, `rag`,
`agent`, `api`, `streamlit_app`, `eval`, `reporting`.

**Why**: this organisation makes the project easier to read and explain. Each
building block has a clear responsibility.

**Rejected alternative**: put everything in a single demo script. Faster at
first, but hard to maintain and to defend in an interview.
