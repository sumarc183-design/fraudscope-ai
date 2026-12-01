# Architecture — FraudScope AI

## Overview

FraudScope AI combines three building blocks that, taken separately, are projects seen a thousand times — their combination on a real business use case (health insurance fraud) is what sets the project apart:

1. **A classic ML scoring model** (XGBoost) — the "boring but reliable" block
2. **A GenAI agent with RAG and function calling** — the "reasoning and explainability" block
3. **An observability/evaluation layer** (Langfuse + in-house LLM-as-judge) — the block that shows MLOps/LLMOps maturity, often missing from portfolio projects

## Why an agent rather than a plain prompt

A plain LLM prompt on the claim data could hallucinate a score or a regulatory rule. By giving the agent **tools** (real ML scoring, real document search), the LLM is forced to rely on verifiable sources rather than on its internal knowledge — the "grounding" principle.

## Why LangGraph rather than plain LangChain

LangGraph explicitly models the decision flow (score -> conditional retrieval -> report) as a state graph, which is:
- easier to read when explaining the architecture in an interview
- easier to extend (e.g. adding a human review loop, or a retry node when the score is ambiguous)
- closer to what is done in production for complex agents

## Why evaluate with LLM-as-judge + Langfuse

A GenAI agent that is not evaluated cannot be improved reliably. The project implements a structured LLM-as-judge evaluation on two axes inspired by RAGAS: faithfulness and answer relevancy. Langfuse adds the operational view (cost, latency, individual traces for debugging). Together, they detect a quality regression after a prompt change — just as an AUC score detects an ML model regression.

## Languages

The code, interfaces and documentation are in English. The regulatory corpus (`docs/reglementation/`) and the RAG evaluation questions are in French, because they model French health insurance rules; the multilingual embedding model handles them natively, and the agent queries the regulatory base in French.

## Known limitations / future improvements

- Retrieval now combines dense Qdrant search and BM25 through Reciprocal Rank Fusion; the weighting and a refusal threshold remain to be calibrated
- No human-in-the-loop feedback to correct the generated reports
- Light fine-tuning (LoRA) of an open-source model is not covered by this skeleton — a possible V2 extension
- The dataset is synthetic; performance does not carry over to a real case as is
