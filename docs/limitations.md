# System limitations and robustness

This document lists the known limitations of FraudScope AI and the points to
check before bringing the prototype closer to operational use.

## General principle

- A high score is never evidence of fraud.
- The system must help prioritise claims, not replace the investigator.
- Generated reports must be reviewed by a human before any decision.
- The rules cited by the RAG must be treated as analysis support, not as an
  automatic decision.

## Block 1 - Synthetic data

**Main limitation**: the data is synthetic. It reproduces a plausible business
logic but does not exactly reflect the distribution of real claims.

**Implications**:
- ML performance does not carry over to production as is;
- some signals may be too clean or too artificial;
- correlations may come from the data generator rather than from a real
  business phenomenon.

**To do before real use**:
- validate the variables with business experts;
- test on an anonymised dataset or a simulator closer to production;
- audit potential biases by population, provider, region or type of care if
  these variables exist.

## Block 2 - Machine Learning scoring

**Compared methods**: Logistic Regression, Random Forest, XGBoost.

**Current result**: XGBoost is selected through a penalised robust score. The
README however shows a higher train/test AUC gap for XGBoost than for logistic
regression and Random Forest. This choice is therefore defensible as a
prototype trade-off, but not enough to conclude that XGBoost is the best model
in real conditions.

**Known limitations**:
- the model is trained on synthetic data;
- the penalised robust score amplifies small AUC variations between folds;
  versions are pinned, seeds are fixed and XGBoost uses a single thread, but
  exact values may still vary across platforms;
- the low/medium/high risk levels remain heuristic (the investigation
  recommendation, on the other hand, uses the cost-calibrated threshold);
- the cost assumptions (EUR 50 per investigation, claim amount per missed fraud)
  are demo values, not a business cost matrix;
- temporal validation is impossible: the synthetic data has no dates;
- on public car claims (`src/ml/public_benchmark.py`), the same method, tested on
  the following year, does no better than a two-field rule (AUC 0.748 for both);
- on real Medicare data (`src/ml/medicare_benchmark.py`), XGBoost beats the best simple
  rule (AUC 0.800 against 0.696 on 2023), but the label is a later exclusion, not fraud
  itself, and only about 1 in 1,000 practitioners of the top 1% is later excluded.

**Addressed on 30 November 2026**: SHAP contributions explain each prediction
(three main factors per claim), global importance is measured by permutation,
the decision threshold is calibrated on costs (selected out of sample, saving
with a bootstrap CI), and probability calibration is measured (ECE 0.017,
reliability diagram).

**To address before operational use**:
- replace the demo costs with a business cost matrix and an investigation
  capacity;
- rerun the comparison on several splits and challenge XGBoost against Random
  Forest, whose test AUC and lift are slightly better in the current table;
- track feature and score drift over time.

## Block 3 - Regulatory RAG

**Current corpus**: short documents in `docs/reglementation`, written in French.

**Known limitations**:
- the corpus is educational and not exhaustive;
- the rules may be simplified compared with real contracts;
- a relevant chunk can be missed if the question is poorly phrased;
- retrieval depends on the quality of the embeddings and the chunking
  granularity;
- citations point to a source document, but there is no full regulatory
  versioning system yet;
- the "insufficient source" thresholds (December 2026) were chosen on 34
  calibration questions written by the author and measured on the 44
  evaluation questions: in agent mode 32/34 answerable questions answered and
  7/10 off-topic ones refused; in offline mode 26/34 and 10/10. Small sets,
  no independent annotators.
- these thresholds filter topics, not answers: on 12 questions about the topics
  of the guides that the guides do not answer, agent mode refuses 3 and offline
  mode 7 (`docs/rag_near_scope_dataset.jsonl`).
- the answer check added to the agent's own searches refuses 19 of 20 new
  questions without an answer (7 before) and answers 17 of 20 with one (18
  before). The questions come from the author of the guides' test sets, not from
  independent annotators. A real quote can still miss the question: the one
  accepted by mistake asks which form to use, and the quote only says to ask for
  the invoice. It was measured with Qwen2.5 7B only, not with Claude, and adds
  about 22 seconds per search on a CPU. The agent sometimes lists several signals in
  one query instead of asking a question: a quote about one of them is then enough;
- the fixed question behind each score driver skips this check: Qwen2.5 7B
  wrongly refused the one on lens prices, whose rule refers to the frame rule. The
  offline mode has no LLM and keeps its topic threshold only.

**Robustness measures already in place**:
- dense search with Qdrant;
- BM25 lexical search;
- RRF fusion to limit dependence on a single method;
- local fallback when the Qdrant server is not available.

**To do before real use**:
- extend the annotated question set further (44 questions today, 34 in scope):
  the confidence intervals are still wide;
- have the calibration and evaluation questions written or judged by people
  other than the author;
- version the regulatory documents;
- add tests on business synonyms.

## Block 4 - GenAI agent

**Known limitations**:
- the LLM may plan its tool calls poorly;
- it may write an overly assertive summary if the prompt is weakened;
- the result depends on the LLM provider, the model and the temperature; a
  local 7B model (Ollama) follows instructions less reliably than Claude;
- costs and latencies may vary with the size of the RAG context.

**Current safeguards**:
- temperature at 0;
- cautious system prompt;
- scoring tool separate from the LLM;
- RAG tool separate from the LLM;
- explicit instruction never to conclude that fraud is proven.

**Added in December 2026**: the score, threshold, risk level, recommendation,
drivers and sources are computed by code and written into the report as they
are. The LLM only comments on the drivers and the rules. Sentences with a
figure, a risk level or a decision, and rules without a cited guide, are left
out; a signal that is not a driver, a guide that was not retrieved, "fraud is
proven" or a run without `score_claim` withholds the whole commentary, with the
reason. A missing model or search service is an HTTP 503; an LLM failure still
yields the computed facts. The checks are word-based: a signal or a decision
phrased with unexpected words gets through, a harmless sentence can be left
out, and nothing checks that a cited guide really says what the sentence
claims, nor the direction given to a driver.

**Measured locally on 4 December 2026** (Qwen2.5 7B through Ollama, the demo
claim, 6 runs): the facts were right in every run, and no summary passed the
check. One run ended without a summary; the others added signals that were not
score drivers — one wrote about "the absence of a declared DPEC/RC" although
both were declared, and about a high lens price that was not a driver. With
this model, the checked report holds the facts and the reason the summary was
withheld; Claude was not re-measured.

**Measured again on 7 December 2026** with the current rules (same model, 4
different synthetic claims): the decision written by the pipeline matched the
score in every report, and no commentary was shown. Three mentioned signals
that were not drivers (the DPEC/RC gap each time); the fourth run failed on a
malformed tool call.

**To do before production**:
- measure how often summaries are withheld, per model, on a set of claims;
- add a human-in-the-loop step for validation or correction.

## Block 5 - API, UI and PDF

**Known limitations**:
- the API has no authentication yet;
- the Streamlit interface is a demo, not a complete business application;
- the PDF export remains simple and does not handle appendices, signatures or
  supporting documents yet.

**Addressed on 30 November 2026**: strict claim schema (Pydantic, 9 required
and bounded fields, unknown fields rejected), 422 errors naming the faulty
field, explicit 503 when an external service fails. **December 2026**: a
dependency failure is a 503 and any other error a 500 without details; the
model and its threshold come from the same MLflow version, both shown in the
report.

**To do before operational use**:
- add application logs;
- secure the API;
- add an investigation history;
- let an investigator correct or comment on a report.

## Block 6 - Evaluation and observability

**Current evaluation**: in-house LLM-as-judge with faithfulness, answer
relevancy and answer correctness, complemented by Precision@K, Recall@K, NDCG@K
and hit@1 on the expected sources, with bootstrap confidence intervals.

**Known limitations**:
- an LLM judge can itself be wrong;
- the `docs/eval_dataset.jsonl` set must remain representative and was
  annotated by a single person;
- RAG scores do not replace human review;
- Langfuse depends on correctly configured environment variables;
- the traces keep no free text by default (allow-list of keys, numbers and
  labels, tested on the spans really exported), which makes a wrong answer
  harder to debug; the numeric claim fields may still be sent, so a deployment
  on real data would also need a retention period and access rights on the
  Langfuse instance. `LANGFUSE_KEEP_FREE_TEXT=1` is for synthetic data only.

**To address before operational use**:
- extend the evaluation set and add a second annotator;
- evaluate the generated answers, not only retrieval;
- track costs, latencies, errors and tool-call rates;
- compare answers before/after a prompt or retriever change.

## Bias, compliance and accountability

**Risks to document**:
- false positives that may steer an investigation unnecessarily;
- false negatives letting a suspicious claim through;
- possible biases if some variables correlate with sensitive populations or
  geographical areas;
- risk of user over-confidence in a well-written summary.

**Chosen positioning**: FraudScope AI must remain an analysis support tool. The
final decision belongs to a human, with access to the claim's documents, the
full contractual context and internal procedures.
