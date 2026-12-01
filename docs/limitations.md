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
- temporal validation is impossible: the synthetic data has no dates.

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
- the retriever never refuses: on the 10 out-of-scope evaluation questions, it
  always returns passages (0 refusals), and the best-passage similarity
  separates the two groups well (AUC 0.95) but not perfectly.

**Robustness measures already in place**:
- dense search with Qdrant;
- BM25 lexical search;
- RRF fusion to limit dependence on a single method;
- local fallback when the Qdrant server is not available.

**To do before real use**:
- extend the annotated question set further (44 questions today, 34 in scope):
  the confidence intervals are still wide;
- choose a refusal threshold on a set separate from the one used for
  measurement;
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

**To do before production**:
- add strict validation of the output format;
- require source citations per section;
- block the report if the score or the regulatory context is unavailable;
- add a human-in-the-loop step for validation or correction.

## Block 5 - API, UI and PDF

**Known limitations**:
- the API has no authentication yet;
- the Streamlit interface is a demo, not a complete business application;
- the PDF export remains simple and does not handle appendices, signatures or
  supporting documents yet.

**Addressed on 30 November 2026**: strict claim schema (Pydantic, 9 required
and bounded fields, unknown fields rejected), 422 errors naming the faulty
field, explicit 503 when an external service fails.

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
- Langfuse depends on correctly configured environment variables.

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
