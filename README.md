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
| Observabilité & éval | Langfuse, RAGAS |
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
│   └── eval/
│       ├── ragas_eval.py             # évaluation RAG (faithfulness, relevancy)
│       └── langfuse_setup.py         # config tracing Langfuse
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

- [x] **Phase 1** — Dataset synthétique + pipeline ML de scoring (reprend la logique du pipeline lunettes/lentilles : feature engineering clinique, split temporel, score robuste pénalisé)
- [ ] **Phase 2** — RAG basique sur corpus réglementaire assurance santé + évaluation retrieval (RAGAS)
- [ ] **Phase 3** — Agent LangGraph avec function calling (scoring + RAG + rapport), premier bout-en-bout
- [ ] **Phase 4** — Intégration Langfuse (tracing, coûts, latence) + dashboard d'évaluation continue
- [ ] **Phase 5** — UI Streamlit + export PDF du rapport
- [ ] **Phase 6** — README enrichi avec résultats chiffrés (AUC, lift@10%, faithfulness score, coût par dossier traité)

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

## Résultats (à compléter au fur et à mesure)

### Phase 1 — scoring ML (dataset synthétique)

Comparaison de 3 modèles candidats, sélection par score robuste pénalisé (`src/ml/train_model.py`). Métriques complètes (10 déciles de lift, Brier score, log loss, FPR/FNR) disponibles dans MLflow.

| Modèle | AUC (test) | Gap train/test AUC | Lift@10% | Précision (test) | Recall (test) |
|---|---|---|---|---|---|
| Logistic Regression | 0.759 | 0.007 | 3.71 | 0.310 | 0.653 |
| Random Forest | 0.764 | 0.048 | 3.96 | 0.378 | 0.595 |
| **XGBoost (retenu)** | 0.756 | **0.150** | 3.87 | 0.668 | 0.288 |

Le gap train/test montre que XGBoost, bien que sélectionné par le score robuste (meilleur AUC de validation croisée), overfit davantage que la régression logistique — un compromis assumé entre performance et généralisation, typique d'un vrai projet de scoring de fraude.

| Métrique | Valeur |
|---|---|
| RAGAS Faithfulness (RAG) | — |
| RAGAS Answer Relevancy | — |
| Coût moyen / dossier traité (tokens) | — |
| Latence moyenne agent (bout-en-bout) | — |

## Avertissement

Les données utilisées sont **synthétiques**, générées pour ce projet. Aucune donnée personnelle ou confidentielle réelle n'est utilisée.

## Licence

Tous droits réservés. Ce dépôt est public à titre de portfolio (consultation libre) ; aucune licence n'est accordée pour la réutilisation, la copie, la modification ou l'usage commercial du code sans autorisation explicite de l'auteur.
