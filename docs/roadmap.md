# Roadmap produit et technique

## Statut actuel

**Version : v1.0 — finalisée comme démonstrateur portfolio.**

La v1.0 démontre une chaîne complète sur données synthétiques. Les thèmes post-v1.0 ci-dessous constituent une trajectoire d'amélioration ; ils ne sont pas des fonctions disponibles ni des promesses de déploiement.

## Livré en v1.0

| Domaine | État | Livrable |
|---|---|---|
| Données | Terminé | Générateur de dossiers synthétiques, sans données personnelles ou confidentielles |
| Scoring ML | Terminé | Features, comparaison de modèles, métriques et suivi MLflow |
| RAG | Terminé | Corpus réglementaire pédagogique, Qdrant, BM25, RRF et fallback local |
| Agent | Terminé | Orchestration LangGraph et function calling pour scoring, sources et rapport |
| Restitution | Terminé | API FastAPI, Streamlit et export PDF |
| Évaluation | Terminé | Métriques de retrieval et protocole LLM-as-judge configurable |
| Démo | Terminé | Mode offline déterministe sans clé LLM ni service externe |
| Qualité | Terminé | Tests, lint Ruff, audit des dépendances et CI GitHub Actions |

## Améliorations post-v1.0

| Priorité | Sujet | Objectif | Critère de complétion |
|---|---|---|---|
| Haute | Gouvernance et données | Valider le cas d'usage sur données anonymisées, avec expertise métier et juridique | Autorisations, dictionnaire de données, protocole de biais et validation humaine documentés |
| Haute | Explicabilité et seuils | Ajouter SHAP ou permutation importance et calibrer les seuils selon les coûts métier | **Fait le 30/11/2026 sur hypothèses de démonstration** (`src/ml/explain.py`, `reports/decision_policy.json`) ; reste à faire valider la matrice de coûts et la procédure de revue par le métier |
| Haute | Sécurité applicative | Ajouter authentification, rôles, journalisation et protection des secrets | Modèle de menace, contrôle d'accès et audit trail validés |
| Moyenne | Évaluation RAG | Élargir le jeu annoté et tester les refus quand les sources sont insuffisantes | **En partie fait le 30/11/2026** : 44 questions dont 10 hors périmètre, IC bootstrap, diagnostic de refus (0/10 refus, AUC de séparation 0,95). Restent : un second annotateur, un seuil de refus choisi sur un jeu distinct, l'évaluation des réponses générées |
| Moyenne | Validation API | Imposer un schéma Pydantic strict pour les dossiers et gérer les cas d'erreur | **Fait le 30/11/2026** (`src/api/schemas.py`) : 9 champs obligatoires et bornés, champs inconnus et conversions refusés (422), pannes externes en 503 explicite, 8 tests de robustesse |
| Moyenne | Observabilité | Suivre coûts, latence, erreurs et dérive des scores / prompts | Tableaux de bord, seuils d'alerte et politique de rétention documentés |
| Basse | Cas management | Ajouter commentaires enquêteur, pièces et historique de révision | Workflow human-in-the-loop validé avec des utilisateurs métier |

## Hors périmètre v1.0

- accusation, détection ou décision automatique de fraude ;
- traitement de données de santé réelles ;
- mise en production sans validation juridique, sécurité et gouvernance ;
- moteur réglementaire exhaustif ou avis juridique automatisé ;
- SLA, astreinte, hébergement multi-utilisateur et intégrations SI.

## Principes d'évolution

Chaque évolution doit préserver les principes suivants :

1. un humain reste responsable de toute décision ;
2. la confidentialité, la minimisation des données et la sécurité précèdent l'ajout de fonctionnalités ;
3. les métriques ML/RAG ne remplacent pas la validation métier ;
4. les changements de modèle, de prompt ou de corpus sont testés et traçables ;
5. aucune sortie du système ne doit être formulée comme une preuve de fraude.
