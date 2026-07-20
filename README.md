# FraudScope AI

Assistant d'investigation de fraude assurance santé augmenté par LLM — combine un pipeline ML classique (XGBoost/Random Forest) avec un agent GenAI (RAG + function calling) pour aider un enquêteur à instruire un dossier suspect, expliquer un score de fraude et citer les règles réglementaires pertinentes.

Projet portfolio construit en lien avec une expérience réelle de détection de fraude optique (lunettes/lentilles) en assurance santé.

## Pourquoi ce projet

Les pipelines ML de scoring de fraude produisent un score, pas une explication actionnable pour un enquêteur humain. FraudScope AI ajoute une couche GenAI par-dessus un modèle de scoring existant pour :
- expliquer *pourquoi* un dossier est suspect, en langage naturel
- citer les règles/contrats/réglementations pertinentes via RAG
- produire un rapport de synthèse structuré, prêt à être relu par un enquêteur
- être évalué et monitoré en continu (Langfuse, RAGAS) plutôt que déployé "à l'aveugle"

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Streamlit UI                             │
│              (soumission d'un dossier de sinistre)               │
└───────────────────────────┬───────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Backend                           │
└───────────────────────────┬───────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Agent LangGraph (orchestration)                 │
│                                                                     │
│   ┌──────────────┐   ┌──────────────┐   ┌───────────────────┐    │
│   │ Tool: Scoring │   │ Tool: RAG    │   │ Tool: Générateur  │    │
│   │ ML (XGBoost)  │   │ retrieval    │   │ de rapport        │    │
│   └──────┬───────┘   └──────┬───────┘   └─────────┬──────────┘    │
│          │                  │                      │               │
└──────────┼──────────────────┼──────────────────────┼───────────────┘
           ▼                  ▼                      ▼
   ┌───────────────┐  ┌───────────────┐   ┌───────────────────┐
   │ Modèle sklearn │  │  Qdrant       │   │   LLM (Claude/    │
   │ /XGBoost       │  │  (vector DB)  │   │   GPT / Mistral)  │
   │ + MLflow       │  │               │   │                    │
   └───────────────┘  └───────────────┘   └───────────────────┘

                            │
                            ▼
              ┌─────────────────────────────┐
              │  Langfuse (tracing + éval)   │
              │  RAGAS (faithfulness, etc.)  │
              └─────────────────────────────┘
```

## Stack technique

| Couche | Outils |
|---|---|
| ML classique | scikit-learn, XGBoost, MLflow |
| RAG | LangChain (loaders/splitters), Qdrant, embeddings BGE ou OpenAI |
| Agent / orchestration | LangGraph, function calling |
| LLM | API Claude / GPT (configurable), option Mistral local via Ollama |
| Observabilité & éval | Langfuse, évaluation LLM-as-judge maison |
| Backend | FastAPI |
| Frontend démo | Streamlit |
| Infra locale | Docker Compose (Qdrant + Langfuse) |

## Structure du repo

```
fraudscope-ai/
├── data/
│   └── generate_synthetic_data.py    # génère un dataset de sinistres synthétiques
├── src/
│   ├── ml/
│   │   ├── features.py               # feature engineering (inspiré du pipeline lunettes/lentilles)
│   │   └── train_model.py            # entraînement XGBoost/RF + tracking MLflow
│   ├── rag/
│   │   ├── ingest.py                 # ingestion des documents réglementaires dans Qdrant
│   │   └── retriever.py              # retrieval hybride (dense + BM25)
│   ├── agent/
│   │   ├── tools.py                  # tools exposés à l'agent (scoring, RAG, rapport)
│   │   └── graph.py                  # graphe LangGraph
│   ├── api/
│   │   └── main.py                   # API FastAPI
│   ├── eval/
│   │   ├── rag_eval.py                # évaluation RAG en LLM-as-judge maison
│   │   └── langfuse_setup.py          # config tracing Langfuse
│   └── reporting/
│       └── pdf_export.py             # export du rapport d'investigation en PDF
├── streamlit_app/
│   └── app.py                        # démo interactive
├── tests/
│   └── test_agent.py
├── docs/
│   └── architecture.md
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

## Roadmap (phases de développement — pense à committer à chaque étape pour un historique Git lisible)

- [x] **Phase 1** — Dataset synthétique + pipeline ML de scoring (comparaison Logistic Regression / Random Forest / XGBoost, sélection par score robuste pénalisé, métriques complètes : lift par décile, gap train/test, Brier score, log loss)
- [x] **Phase 2** — RAG basique sur corpus réglementaire assurance santé (Qdrant + retrieval dense)
- [x] **Phase 3** — Agent LangGraph avec function calling réel (le LLM décide lui-même des tools à appeler, via une boucle agent ↔ tools)
- [x] **Phase 4** — Intégration Langfuse (tracing, coûts, latence)
- [x] **Phase 5** — UI Streamlit + export PDF du rapport
- [x] **Phase 6** — Évaluation RAG (LLM-as-judge maison, cf. note ci-dessous) + résultats chiffrés

## Démarrage rapide

```bash
# 1. Cloner et installer
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Copier et remplir les variables d'environnement
cp .env.example .env
# renseigner ANTHROPIC_API_KEY ou OPENAI_API_KEY, LANGFUSE_*, etc.

# 3. Lancer l'infra locale (Qdrant + Langfuse)
docker compose up -d

# 4. Générer les données synthétiques
python data/generate_synthetic_data.py

# 5. Entraîner le modèle de scoring
python src/ml/train_model.py

# 6. Ingérer le corpus réglementaire dans Qdrant
python src/rag/ingest.py

# 7. Lancer l'API
uvicorn src.api.main:app --reload

# 8. Lancer la démo Streamlit
streamlit run streamlit_app/app.py
```

## Résultats (dataset synthétique — méthodologie reproduisant celle utilisée en stage)

| Métrique | Logistic Regression | Random Forest | XGBoost (retenu) |
|---|---|---|---|
| AUC test | 0.759 | 0.765 | 0.756 |
| Gap train/test AUC | 0.007 | 0.052 | 0.152 |
| Lift @ 1er décile | 3.71 | 3.96 | 3.87 |
| Score robuste pénalisé | 0.560 | 0.602 | **0.610** |

Le modèle XGBoost est retenu par le score robuste pénalisé (meilleure AUC de validation croisée), malgré un écart train/test plus élevé que la régression logistique — un compromis performance/généralisation typique de ce genre de sélection de modèle.

| Métrique RAG (LLM-as-judge) | Valeur |
|---|---|
| Faithfulness moyenne | à date de la dernière exécution de `src/eval/rag_eval.py` |
| Answer relevancy moyenne | idem |

> **Note sur l'évaluation RAG** : RAGAS a été écarté après avoir constaté un conflit de dépendances non résolu au moment du développement (RAGAS 0.4.x importe en dur un module que la dernière version de `langchain-community` a supprimé, ce qui force un downgrade de `langchain-core` incompatible avec LangGraph 1.x / `langchain-anthropic` 1.x utilisés par l'agent). L'évaluation faithfulness/relevancy est donc réimplémentée en LLM-as-judge dans `src/eval/rag_eval.py`, sans dépendance supplémentaire.

## Avertissement

Les données utilisées sont **synthétiques**, générées pour ce projet. Aucune donnée personnelle ou confidentielle réelle n'est utilisée.

## Licence

Tous droits réservés. Ce dépôt est public à titre de portfolio (consultation libre) ; aucune licence n'est accordée pour la réutilisation, la copie, la modification ou l'usage commercial du code sans autorisation explicite de l'auteur.
