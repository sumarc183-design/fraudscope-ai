# Architecture — FraudScope AI

## Vue d'ensemble

FraudScope AI combine trois briques qui, prises séparément, sont des projets déjà vus mille fois — leur combinaison sur un cas d'usage métier réel (fraude assurance santé) est ce qui rend le projet différenciant :

1. **Un modèle de scoring ML classique** (XGBoost) — la brique "boring but reliable"
2. **Un agent GenAI avec RAG et function calling** — la brique "raisonnement et explicabilité"
3. **Une couche d'observabilité/évaluation** (Langfuse + RAGAS) — la brique qui montre une maturité MLOps/LLMOps, souvent absente des projets portfolio

## Pourquoi un agent plutôt qu'un simple prompt

Un simple prompt LLM sur les données du dossier pourrait halluciner un score ou une règle réglementaire. En donnant à l'agent des **tools** (scoring ML réel, recherche documentaire réelle), on force le LLM à s'appuyer sur des sources vérifiables plutôt que sur ses connaissances internes — c'est le principe de "grounding".

## Pourquoi LangGraph plutôt que LangChain simple

LangGraph permet de modéliser explicitement le flux de décision (score -> retrieval conditionnel -> rapport) comme un graphe d'états, ce qui est :
- plus lisible pour expliquer l'architecture en entretien
- plus facile à étendre (ex: ajouter une boucle de vérification humaine, un nœud de relance si le score est ambigu)
- plus proche de ce qui se fait en production sur des agents complexes

## Pourquoi évaluer avec RAGAS + Langfuse

Un agent GenAI non évalué est un agent qu'on ne peut pas améliorer de façon fiable. RAGAS donne des métriques objectives sur la qualité du RAG (faithfulness, relevancy), et Langfuse donne une vue opérationnelle (coût, latence, traces individuelles pour debug). Ensemble, ils permettent de détecter une régression de qualité après un changement de prompt — exactement comme un score AUC détecte une régression de modèle ML.

## Limites connues / axes d'amélioration futurs

- Le retrieval est pour l'instant dense uniquement — la fusion BM25/dense (RRF) reste à implémenter
- Pas de boucle de feedback humain (human-in-the-loop) pour corriger les rapports générés
- Le fine-tuning léger (LoRA) sur un modèle open-source n'est pas couvert par ce squelette — piste d'extension possible en V2
- Le dataset est synthétique ; les performances ne sont pas transposables telles quelles à un cas réel
