# Statut de livraison

## Résumé exécutif

**FraudScope AI v1.0 est finalisé comme démonstrateur professionnel d'aide à l'investigation de sinistres santé synthétiques.** Le projet montre une chaîne cohérente de scoring ML, recherche réglementaire, génération de rapport et interface utilisateur, tout en séparant clairement la démonstration offline des composants qui nécessitent des services externes.

| Élément | Statut |
|---|---|
| Périmètre fonctionnel v1.0 | Terminé |
| Données réelles, personnelles ou confidentielles | Non utilisées |
| Démo offline sans clé LLM | Disponible |
| Tests, lint et audit de dépendances | Intégrés à la CI GitHub Actions |
| Usage opérationnel / production | Hors périmètre |

## Périmètre livré

- Générateur de sinistres synthétiques et pipeline de features.
- Comparaison Logistic Regression, Random Forest et XGBoost, avec suivi MLflow.
- Retrieval réglementaire dense + BM25 + RRF, avec fallback lexical local.
- Agent LangGraph qui peut appeler les outils de scoring, retrieval et reporting quand le LLM est configuré.
- API FastAPI, démo Streamlit et export de rapport PDF.
- Mode offline déterministe sans LLM, Qdrant, MLflow ou Langfuse.
- Évaluation de retrieval et infrastructure d'évaluation LLM-as-judge pour les environnements configurés.

## Conditions de reproduction

### Démo sans dépendance externe

1. Installer `requirements.lock.txt` dans un environnement virtuel Python.
2. Définir `FRAUDSCOPE_MODE=offline`.
3. Lancer Streamlit ou FastAPI.
4. Exécuter `pytest -q` et `ruff check .`.

### Parcours agent complet

Le parcours complet requiert les variables d'environnement décrites dans `.env.example`, Docker pour Qdrant/Langfuse et une clé Anthropic. Les secrets restent exclus de Git via `.gitignore`.

## Validation de livraison

La v1.0 est considérée comme livrée lorsque :

- la démo offline fonctionne sans clé ni service externe ;
- le dépôt peut être installé avec le lockfile ;
- les tests, le lint et l'audit de dépendances sont exécutés par la CI ;
- le README distingue sans ambiguïté résultats synthétiques, démonstration et production ;
- le système ne conclut jamais automatiquement à une fraude.

## Non inclus dans v1.0

- données réelles anonymisées et validation métier ;
- authentification, gestion des rôles, audit trail et sécurité applicative ;
- calibration par coûts métier, gouvernance des seuils et contrôle humain formalisé ;
- corpus réglementaire exhaustif, versionné et validé juridiquement ;
- SLA, supervision de production ou décision automatisée.

Les limites techniques et méthodologiques sont détaillées dans [limitations.md](limitations.md). Les prochaines améliorations sont suivies dans la [roadmap](roadmap.md).
