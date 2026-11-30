# FraudScope AI

[![Tests](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml/badge.svg)](https://github.com/sumarc183-design/fraudscope-ai/actions/workflows/tests.yml)

> Démonstrateur d'aide à l'investigation de sinistres santé synthétiques : scoring ML, recherche réglementaire, agent GenAI et rapport d'analyse traçable.

**Statut : v1.0 — finalisé comme projet portfolio reproductible.** FraudScope AI aide un enquêteur à examiner un dossier ; il ne prend aucune décision, ne qualifie pas une fraude et ne doit pas être utilisé tel quel en production. Le périmètre et les validations sont détaillés dans le [statut de livraison](docs/project_status.md).

## Le problème traité

Un score de fraude seul est insuffisant pour un enquêteur : il faut pouvoir comprendre les signaux du dossier, retrouver les règles applicables et produire une synthèse relisible. FraudScope AI assemble ces éléments dans un parcours démontrable de bout en bout, à partir de **données entièrement synthétiques**.

| Domaine | Livrable |
|---|---|
| Scoring ML | Logistic Regression, Random Forest et XGBoost comparés sur un jeu synthétique reproductible |
| Recherche réglementaire | Retrieval hybride : Qdrant dense, BM25 et fusion RRF ; fallback BM25 local |
| Agent | Orchestration LangGraph : scoring, recherche de sources et génération de rapport |
| Interface | API FastAPI, démo Streamlit et export PDF |
| Observabilité | MLflow, Langfuse et script d'évaluation RAG lorsque les services sont configurés |
| Démo sans services externes | Mode offline déterministe, sans clé LLM, Qdrant, MLflow ni Langfuse |

## Aperçu de la démo offline

**Démo en ligne : [fraudscope-ai.streamlit.app](https://fraudscope-ai.streamlit.app/)** (mode offline,
données synthétiques). L'application peut mettre une trentaine de secondes à se réveiller après une
période d'inactivité.

| Indicateur de risque | Sources et conclusion |
|---|---|
| ![Indicateur de risque et signaux détectés](docs/screenshots/offline-risk-report.png) | ![Sources réglementaires et conclusion](docs/screenshots/offline-sources-report.png) |

<details>
<summary>Voir le formulaire Streamlit</summary>

![Formulaire Streamlit en mode offline](docs/screenshots/offline-form.png)

</details>

## Fonctionnalités

1. **Génération de données synthétiques** — aucun dossier client, aucune donnée personnelle ou confidentielle.
2. **Scoring explicable** — comparaison de modèles, métriques de discrimination et indicateurs de risque présentés comme une aide à la priorisation.
3. **RAG réglementaire** — documents métier, retrieval dense et lexical, citations de sources dans le rapport.
4. **Agent outillé** — LangGraph orchestre le scoring, le retrieval et la synthèse quand une clé LLM est configurée.
5. **Démo offline** — rapport déterministe et retrieval BM25 local, immédiatement testable.
6. **Interface et traçabilité** — FastAPI, Streamlit, export PDF, MLflow et Langfuse pour les environnements configurés.

## Démarrage rapide : démo offline

La démo offline est le parcours le plus simple et le plus reproductible. Elle ne requiert ni clé API ni infrastructure Docker.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.lock.txt

$env:FRAUDSCOPE_MODE="offline"
streamlit run streamlit_app/app.py
```

Pour démarrer l'API en mode offline :

```powershell
$env:FRAUDSCOPE_MODE="offline"
uvicorn src.api.main:app --reload
```

`POST /investigate` applique un contrat strict (`src/api/schemas.py`) : les 9 champs du dossier sont obligatoires et bornés (par exemple `claim_day_of_week` de 0 à 6, prix de 0 à 5 000 €), un champ inconnu ou un nombre envoyé sous forme de texte est refusé, et `claim_id` n'accepte que lettres, chiffres, `-` et `_`. Un dossier mal formé reçoit une **422** qui nomme le champ en cause ; une panne du LLM, du modèle MLflow ou de Qdrant renvoie une **503** explicite au lieu d'une erreur 500. Le schéma complet est documenté sur `http://localhost:8000/docs`.

Avec `FRAUDSCOPE_MODE=auto` (valeur par défaut), l'application bascule automatiquement en offline si aucun LLM n'est configuré (ni `ANTHROPIC_API_KEY`, ni `LLM_PROVIDER=ollama`).

## Parcours complet avec services externes

Le parcours agent complet est optionnel et demande un LLM, Qdrant et Docker (Langfuse est facultatif). Deux fournisseurs de LLM sont possibles :

- **Claude** (par défaut) : renseigner `ANTHROPIC_API_KEY` ;
- **LLM local avec [Ollama](https://ollama.com)**, sans clé ni coût : `ollama pull qwen2.5:7b`, puis `LLM_PROVIDER=ollama`. Testé le 30 novembre 2026 sur un processeur i9 sans GPU : l'agent appelle les trois outils dans l'ordre (score, sources, rapport) et rend sa synthèse en 2 à 3 minutes.

Ne renseignez jamais de secrets dans Git ; partez de `.env.example`.

```bash
cp .env.example .env
# renseigner les variables requises dans .env
docker compose up -d
python data/generate_synthetic_data.py
python -m src.ml.train_model
python src/rag/ingest.py
uvicorn src.api.main:app --reload
streamlit run streamlit_app/app.py
```

`docker compose up -d` démarre Qdrant et **Langfuse v4 auto-hébergé** (web, worker, Postgres, ClickHouse, Redis, MinIO ; environ 3 Go de RAM), uniquement sur `127.0.0.1`. Un projet Langfuse est créé au premier démarrage, avec des clés de démonstration locales (`pk-lf-fraudscope-local` / `sk-lf-fraudscope-local`, voir `.env.example`). Les traces de l'agent (graphe LangGraph, appels au LLM et aux trois outils) apparaissent sur [http://localhost:3000](http://localhost:3000), avec le compte `demo@fraudscope.local` / `fraudscope-demo`.

![Trace Langfuse de l'agent sous Ollama : boucle LangGraph, appels ChatOllama, puis score_claim, search_regulation et generate_investigation_report, avec durées et jetons](docs/screenshots/langfuse-agent-trace.png)

MLflow utilise par défaut la base SQLite locale `mlflow.db`. Pour consulter les runs :

```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Résultats et évaluation

Sur le dataset synthétique, XGBoost est le modèle retenu par le score robuste pénalisé ; ce choix reste un compromis de prototype et non une preuve de performance sur des sinistres réels.

| Métrique | Logistic Regression | Random Forest | XGBoost retenu |
|---|---:|---:|---:|
| AUC test | 0,758 | 0,764 | 0,756 |
| Lift — premier décile | 3,73 | 3,98 | 3,91 |
| Score robuste pénalisé | 0,560 | 0,578 | **0,648** |

Incertitude du modèle retenu sur le test (4 000 dossiers, IC 95 % par bootstrap, 1 000 tirages) :

| Métrique | Valeur | IC 95 % |
|---|---:|---|
| AUC | 0,756 | [0,729 ; 0,781] |
| Lift — premier décile | 3,91 | [3,55 ; 4,25] |
| Brier | 0,094 | [0,087 ; 0,102] |

Les scores sont proches de vraies probabilités : l'écart moyen entre le score et la part réelle de fraudes, par décile de score (ECE), vaut **0,017**. Le modèle sous-estime légèrement le risque des dossiers les mieux notés (5,8 % de fraudes pour un score moyen de 3 %) et le surestime un peu en haut de l'échelle (54 % pour 59 %). Une validation temporelle n'est pas possible : les données synthétiques ne portent pas de date.

![Diagramme de calibration du modèle retenu sur le jeu de test](reports/figures/calibration.png)

### Seuil de décision fondé sur les coûts et explicabilité

Le seuil « on enquête si score ≥ seuil » minimise un coût attendu, avec des **hypothèses de démonstration** : une enquête coûte 50 € ; une fraude non détectée coûte le montant du dossier (monture + verres). Le seuil est choisi sur les prédictions *out-of-fold* de la validation croisée (jamais sur le test), puis évalué sur le test (`reports/decision_policy.json`, régénéré par `python -m src.ml.train_model`).

| Politique (test, 4 000 dossiers) | Coût moyen par dossier |
|---|---:|
| Aucune enquête | 62,79 € |
| Enquêter sur tout | 50,00 € |
| Seuil fixe 0,5 | 44,31 € |
| **Seuil coût-optimal 0,13** | **33,62 €** |

Avec ce seuil, 25 % des dossiers partent en enquête, 62 % des fraudes sont détectées (précision 34 %), et l'économie par rapport à « aucune enquête » est de **29,17 € par dossier, IC 95 % [24,79 ; 33,68]** (bootstrap, 1 000 tirages). Ces montants dépendent entièrement des hypothèses de coût et des données synthétiques.

L'outil `score_claim` de l'agent renvoie la recommandation d'enquête selon ce seuil et les **trois facteurs qui pèsent le plus sur le score du dossier** : contributions SHAP exactes calculées par XGBoost (`pred_contribs`), sans dépendance supplémentaire. L'importance globale est mesurée par permutation sur le test : le numéro de téléphone valide et le nombre de réclamations du prestataire sur 30 jours dominent (perte d'AUC d'environ 0,065 chacun).

### Évaluation du RAG

Le jeu annoté (`docs/eval_dataset.jsonl`) compte **44 questions** sur un corpus de 6 documents dont 2 distracteurs (dentaire, hospitalisation) : 34 dans le périmètre, souvent reformulées sans les mots exacts du texte, et **10 hors périmètre** (kinésithérapie, résiliation, arrêt de travail, prothèse auditive…). L'évaluation du retrieval est reproductible sans LLM :

```bash
python -m src.eval.rag_eval --retrieval-only --lexical-only   # BM25 seul
python -m src.eval.rag_eval --retrieval-only                  # hybride (Qdrant + BM25, RRF)
```

| 34 questions dans le périmètre (IC 95 % bootstrap) | BM25 seul | Hybride |
|---|---:|---:|
| Bonne source classée première (hit@1) | 0,853 [0,735 ; 0,971] | **0,941 [0,853 ; 1,000]** |
| NDCG@5 | 0,934 [0,875 ; 0,985] | **0,978 [0,946 ; 1,000]** |

Avec 6 documents, Recall@5 vaut 1 et Precision@5 vaut 0,2 pour toutes les questions : ces deux métriques n'informent pas ici, d'où le hit@1. Les deux erreurs de l'hybride sont des confusions entre guides voisins (dossier sans historique de correction rangé sous les prix optiques, indicateurs d'un opticien très actif sous la cohérence DPEC/RC).

**Questions hors périmètre : le retriever ne refuse jamais** (0 sur 10) ; il renvoie toujours ses meilleurs passages, et c'est le prompt de l'agent qui doit empêcher d'en tirer une règle. La similarité cosinus du meilleur passage sépare assez bien les deux groupes (AUC 0,95), sans séparation parfaite : la question hors sujet la plus proche (« délai de carence pour une hospitalisation », 0,589, rapprochée du guide hospitalisation) dépasse la question légitime la moins bien notée (0,476). Un seuil de refus serait donc à choisir sur un jeu distinct de celui qui sert à mesurer ; il n'est pas encore implémenté.

L'évaluation des réponses générées (faithfulness, relevancy et correctness) nécessite une clé LLM et reste à étendre avant toute conclusion robuste.

## Qualité et tests

```bash
pytest -q
ruff check .
```

La CI exécute les tests, Ruff et `pip-audit` sans clé LLM ni services externes. La couverture comprend le feature engineering, BM25/RRF, les métriques de retrieval, les contrats FastAPI, la démo offline et l'export PDF.

## Architecture

```text
streamlit_app/             # démonstration interactive
src/
├── ml/                    # features, entraînement et suivi MLflow
├── rag/                   # ingestion, Qdrant, BM25 et retrieval hybride
├── agent/                 # tools et orchestration LangGraph
├── api/                   # API FastAPI
├── eval/                  # métriques retrieval et LLM-as-judge
└── reporting/             # génération PDF
```

Pour le détail des flux et composants, voir [l'architecture](docs/architecture.md).

## Documentation

- [Statut de livraison](docs/project_status.md) — périmètre v1.0, validation et conditions de reproduction.
- [Roadmap](docs/roadmap.md) — ce qui est livré et les améliorations post-v1.0 priorisées.
- [Project Card](docs/project_card.md) — présentation courte en anglais, adaptée à un portfolio.
- [Décisions techniques](docs/decisions.md) — compromis d'implémentation et choix d'architecture.
- [Limites et robustesse](docs/limitations.md) — biais, risques et conditions d'un usage opérationnel.
- [Changelog](CHANGELOG.md) — historique de livraison et de maintenance.

## Limites et usage responsable

- Les données et résultats ML sont synthétiques ; ils ne sont pas transposables directement à la production.
- Un score élevé ou un rapport bien rédigé ne constitue jamais une preuve de fraude.
- Les sources réglementaires sont pédagogiques et ne remplacent ni les contrats, ni les procédures, ni une expertise juridique.
- L'API n'inclut pas d'authentification, de gestion des droits, de journal d'investigation ou de garanties de production.

Consulter les [limites détaillées](docs/limitations.md) avant toute évolution au-delà du démonstrateur.

## Licence

Tous droits réservés. Ce dépôt est public à titre de portfolio ; aucune licence n'est accordée pour la réutilisation, la copie, la modification ou l'usage commercial du code sans autorisation explicite de l'auteur.
