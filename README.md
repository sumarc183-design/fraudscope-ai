# FraudScope AI

[![Tests](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml)

Assistant d'investigation de fraude assurance santé augmenté par LLM — combine un pipeline ML classique (XGBoost/Random Forest) avec un agent GenAI (RAG + function calling) pour aider un enquêteur à instruire un dossier suspect, expliquer un score de fraude et citer les règles réglementaires pertinentes.

Projet portfolio construit en lien avec une expérience réelle de détection de fraude optique (lunettes/lentilles) en assurance santé.

## Pourquoi ce projet

Les pipelines ML de scoring de fraude produisent un score, pas une explication actionnable pour un enquêteur humain. FraudScope AI ajoute une couche GenAI par-dessus un modèle de scoring existant pour :
- expliquer *pourquoi* un dossier est suspect, en langage naturel
- citer les règles/contrats/réglementations pertinentes via RAG
- produire un rapport de synthèse structuré, prêt à être relu par un enquêteur
- être évalué et monitoré en continu (Langfuse, évaluation LLM-as-judge maison) plutôt que déployé "à l'aveugle"

## Aperçu de la démo offline

Le parcours local produit un indicateur explicable, expose les signaux détectés
et cite les documents réglementaires retrouvés par BM25.

![Indicateur de risque et signaux détectés](docs/screenshots/offline-risk-report.png)

![Sources réglementaires et conclusion](docs/screenshots/offline-sources-report.png)

<details>
<summary>Voir le formulaire de saisie Streamlit</summary>

![Formulaire Streamlit en mode offline](docs/screenshots/offline-form.png)

</details>

## Architecture

Voir aussi la fiche courte [Project Card](docs/project_card.md), pensée pour présenter rapidement le projet dans un portfolio ou en entretien.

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
   │ Modèle sklearn │  │  Qdrant       │   │   LLM (Claude)    │
   │ /XGBoost       │  │  (vector DB)  │   │                    │
   │ + MLflow       │  │               │   │                    │
   └───────────────┘  └───────────────┘   └───────────────────┘

                            │
                            ▼
              ┌─────────────────────────────┐
              │  Langfuse (tracing + éval)   │
              │  LLM-as-judge (faithfulness) │
              └─────────────────────────────┘
```

## Stack technique

| Couche | Outils |
|---|---|
| ML classique | scikit-learn, XGBoost, MLflow |
| RAG | LangChain (splitters), Qdrant, BM25, embeddings multilingues |
| Agent / orchestration | LangGraph, function calling |
| LLM | API Claude (Anthropic) |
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
- [x] **Phase 2** — RAG sur corpus réglementaire assurance santé (Qdrant dense + BM25, fusion RRF)
- [x] **Phase 3** — Agent LangGraph avec function calling réel (le LLM décide lui-même des tools à appeler, via une boucle agent ↔ tools)
- [x] **Phase 4** — Intégration Langfuse (tracing, coûts, latence)
- [x] **Phase 5** — UI Streamlit + export PDF du rapport
- [x] **Phase 6** — Pipeline d'évaluation RAG implémenté (LLM-as-judge maison + métriques de retrieval, cf. note ci-dessous)
- [x] **Phase 7** — Mode démo offline sans clé LLM, MLflow, Qdrant ni Langfuse

## Démo offline sans clé LLM

Le mode offline utilise un score heuristique explicable et le retrieval BM25
sur le corpus local. Il est destiné à la démonstration et indique explicitement
que son score ne provient pas du modèle MLflow.

```powershell
$env:FRAUDSCOPE_MODE="offline"
streamlit run streamlit_app/app.py
```

Pour tester la même démonstration via l'API :

```powershell
$env:FRAUDSCOPE_MODE="offline"
uvicorn src.api.main:app --reload
```

Puis, dans un second terminal PowerShell :

```powershell
$body = @{
    claim_id = "CLAIM-DEMO"
    claim_summary = "Monture élevée, réclamation un dimanche et prestataire très actif."
    offline = $true
    claim_data = @{
        age = 35
        frame_price = 320
        lens_price = 280
        dpec_declared = 1.8
        rc_declared = 1.2
        claim_day_of_week = 6
        days_since_last_claim = 15
        provider_claim_count_30d = 6
        phone_number_valid = 1
    }
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/investigate `
    -ContentType "application/json" -Body $body
```

Avec `FRAUDSCOPE_MODE=auto` (valeur par défaut), l'application sélectionne
automatiquement le mode offline si `ANTHROPIC_API_KEY` est absente.

## Démarrage rapide

```bash
# 1. Cloner et installer
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Copier et remplir les variables d'environnement
cp .env.example .env
# renseigner ANTHROPIC_API_KEY, LANGFUSE_*, etc.

# 3. Lancer l'infra locale (Qdrant + Langfuse)
docker compose up -d

# 4. Générer les données synthétiques
python data/generate_synthetic_data.py

# 5. Entraîner le modèle de scoring
python -m src.ml.train_model

# 6. Ingérer le corpus réglementaire dans Qdrant
python src/rag/ingest.py

# 7. Lancer l'API
uvicorn src.api.main:app --reload

# 8. Lancer la démo Streamlit
streamlit run streamlit_app/app.py
```

L'entraînement utilise par défaut le backend SQLite `sqlite:///mlflow.db`,
compatible avec le Model Registry de la version MLflow épinglée. Le fichier
`.env` est chargé automatiquement par le script. Pour consulter les runs :

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

`docker compose up -d` démarre Qdrant et Langfuse ; MLflow reste local dans
`mlflow.db`. Un serveur MLflow distant peut être utilisé en remplaçant
`MLFLOW_TRACKING_URI` dans `.env`.

## Tests

```bash
pytest -q
```

La suite couvre actuellement :
- le feature engineering du scoring fraude ;
- la recherche BM25, la fusion RRF et le formatage des sources RAG ;
- le calcul des métriques de retrieval ;
- le contrat FastAPI (`/health` et `/investigate`, avec agent mocké pour éviter les appels LLM en CI) ;
- la génération du rapport PDF et la normalisation des caractères Unicode.

Elle reste volontairement légère afin de tourner sans clé LLM, sans Qdrant et
sans Langfuse dans GitHub Actions. Les prochains tests à ajouter porteraient
sur l'agent LangGraph complet dans un environnement configuré, puis sur des cas
d'erreur API plus réalistes.

## Résultats (dataset synthétique — méthodologie reproduisant celle utilisée en stage)

| Métrique | Logistic Regression | Random Forest | XGBoost (retenu) |
|---|---|---|---|
| AUC test | 0.759 | 0.764 | 0.756 |
| Gap train/test AUC | 0.007 | 0.048 | 0.151 |
| Lift @ 1er décile | 3.71 | 3.96 | 3.89 |
| Score robuste pénalisé | 0.560 | 0.580 | **0.649** |

Ces valeurs ont été reproduites à l'identique sur deux exécutions successives
avec le lockfile, les seeds fixées et `n_jobs=1` pour XGBoost. Le score robuste
reste sensible à de faibles variations entre folds : une identité bit-à-bit
entre systèmes et bibliothèques natives différents n'est pas garantie.

Le modèle XGBoost est retenu car il obtient le meilleur score robuste pénalisé
sur validation croisée. Ce choix doit toutefois être lu comme un compromis de
prototype, pas comme une preuve que XGBoost est intrinsèquement supérieur sur ce
cas d'usage : son AUC test est légèrement inférieure à celle de Random Forest et
son gap train/test AUC (0.151) est nettement plus élevé. Avant un usage plus
sérieux, il faudrait donc confirmer ce choix par une validation sur d'autres
splits, une calibration des probabilités, une matrice de coûts faux positifs /
faux négatifs et une analyse d'explicabilité locale (SHAP ou permutation
importance).

| Métrique RAG (LLM-as-judge) | Valeur |
|---|---|
| Faithfulness moyenne | à recalculer avec `python -m src.eval.rag_eval` après configuration de la clé LLM |
| Answer relevancy moyenne | à recalculer avec `python -m src.eval.rag_eval` après configuration de la clé LLM |
| Answer correctness moyenne | à recalculer avec `python -m src.eval.rag_eval` après configuration de la clé LLM |
| Precision@K / Recall@K / NDCG@K | calculées par `src.eval.rag_eval` à partir des `expected_sources` de `docs/eval_dataset.jsonl` |

Résultats offline publiés (`--retrieval-only --lexical-only`, BM25 sans clé LLM), sur un corpus de
6 documents réglementaires (4 documents métier optique + 2 documents distracteurs hors périmètre —
dentaire et hospitalisation — ajoutés pour vérifier que le retrieval écarte bien les documents non
pertinents plutôt que de toujours renvoyer tout le corpus) et 11 questions annotées :

| Métrique retrieval-only | Valeur |
|---|---:|
| Precision@5 moyenne | 0.200 |
| Recall@5 moyenne | 1.000 |
| NDCG@5 moyen | 0.966 |

Le score Precision@5 reste mécaniquement bas car chaque question n'a qu'un seul document
pertinent attendu sur 5 emplacements retournés ; Recall@5 = 1.000 montre que ce document est
systématiquement retrouvé, et NDCG@5 = 0.966 confirme qu'il est presque toujours classé en tête.
Avec `--top-k 3` (moins d'emplacements que de documents), Precision@3 monte logiquement à 0.333
tout en gardant Recall@3 = 1.000 : le retrieval continue de trouver le bon document même sous un
budget plus contraint.

Sans clé LLM, il est possible de lancer uniquement l'évaluation du retrieval :

```bash
python -m src.eval.rag_eval --retrieval-only --lexical-only
```

Cette commande utilise BM25 uniquement, sans Claude, sans Qdrant et sans modèle
d'embeddings. Elle permet de publier des métriques Precision@K, Recall@K et
NDCG@K reproductibles à partir du corpus local. Pour évaluer aussi les réponses
générées (`faithfulness`, `answer relevancy`, `answer correctness`), lancer :

```bash
python -m src.eval.rag_eval
```

L'évaluation RAG est implémentée dans `src/eval/rag_eval.py` avec trois jugements structurés :
faithfulness, answer relevancy et answer correctness. RAGAS a été écarté pour éviter un conflit de dépendances
avec l'écosystème LangChain/LangGraph utilisé par l'agent.
Les métriques de retrieval pures sont maintenant calculables automatiquement
grâce aux sources attendues annotées dans `docs/eval_dataset.jsonl`. Les
résultats détaillés sont écrits dans `reports/rag_eval_results.json` après
exécution, ou dans `data/rag_eval_results.json` si le dossier `reports` n'est
pas accessible en écriture. Le chemin peut aussi être forcé avec
`RAG_EVAL_RESULTS_PATH`. Aucun résultat LLM chiffré n'est publié tant que
l'évaluation LLM n'a pas été lancée dans un environnement configuré. Le jeu
actuel reste volontairement court : il sert surtout de smoke test fonctionnel
et devra être élargi pour une évaluation robuste.

## Avertissement

Les données utilisées sont **synthétiques**, générées pour ce projet. Aucune donnée personnelle ou confidentielle réelle n'est utilisée.

## Licence

Tous droits réservés. Ce dépôt est public à titre de portfolio (consultation libre) ; aucune licence n'est accordée pour la réutilisation, la copie, la modification ou l'usage commercial du code sans autorisation explicite de l'auteur.
