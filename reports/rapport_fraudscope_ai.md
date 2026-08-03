# FraudScope AI

## Rapport de projet

**Assistant d'investigation de fraude en assurance sante augmente par intelligence artificielle**

**Date :** 21 juillet 2026  
**Projet :** FraudScope AI  
**Type :** Projet portfolio Data Science, Machine Learning, GenAI et MLOps/LLMOps

---

# Resume executif

FraudScope AI est un assistant d'investigation concu pour aider un enqueteur fraude a analyser des dossiers de remboursement optique en assurance sante. Le projet combine un modele de scoring classique, une couche GenAI fondee sur un agent outille, un module RAG pour citer des regles metier, une API FastAPI, une interface Streamlit et un export PDF du rapport d'investigation.

L'objectif n'est pas de remplacer l'enqueteur, mais de lui fournir une synthese argumentee : niveau de risque, facteurs suspects, regles applicables, points a verifier et limites de l'analyse. Cette posture est importante dans un contexte sensible : le systeme ne conclut jamais a une fraude averee, il signale un risque et recommande une verification humaine.

Le projet est construit sur des donnees synthetiques afin de conserver une logique metier credible sans exposer de donnees personnelles ou confidentielles. Il reprend une problematique realiste : les fraudes ou anomalies liees aux remboursements de lunettes et lentilles, avec des signaux comme le prix des equipements, l'ecart DPEC/RC, les reclamations le dimanche, l'historique prestataire ou la coherence administrative.

# Contexte et besoin metier

Dans un dispositif classique de detection de fraude, un modele de machine learning fournit souvent un score numerique. Ce score est utile pour prioriser les dossiers, mais il reste insuffisant pour un enqueteur qui doit comprendre pourquoi un dossier est suspect, quels justificatifs demander et quelles regles metier mobiliser.

FraudScope AI repond a trois besoins :

- prioriser les dossiers grace a un score de probabilite de fraude ;
- expliquer les signaux de risque dans un langage comprehensible par un analyste metier ;
- rattacher l'analyse a des regles documentaires afin d'eviter une decision opaque.

Le projet illustre donc une approche hybride : le ML classe et priorise, le RAG apporte le contexte documentaire, l'agent orchestre les outils, et l'humain garde la decision finale.

# Objectifs du projet

Les objectifs fonctionnels sont les suivants :

- calculer un score de fraude pour un dossier de remboursement optique ;
- qualifier le risque en niveau faible, moyen ou eleve ;
- rechercher les regles metier pertinentes dans un corpus documentaire ;
- generer un rapport d'investigation structure ;
- fournir une interface demonstrable via Streamlit ;
- exposer l'investigation via une API FastAPI ;
- tracer et evaluer le comportement de l'agent et du RAG.

Les objectifs techniques sont egalement importants :

- comparer plusieurs modeles ML avec une methode de selection robuste ;
- utiliser MLflow pour le suivi des experiences et l'enregistrement du modele champion ;
- utiliser Qdrant pour la recherche vectorielle ;
- orchestrer l'agent avec LangGraph et du function calling ;
- separer clairement les couches data, ML, RAG, agent, API, UI, evaluation et reporting.

# Donnees et signaux de fraude

Les donnees du projet sont synthetiques. Elles sont generees par le script `data/generate_synthetic_data.py` et stockees dans `data/synthetic_claims.csv`. Cette approche permet de construire un projet public sans divulguer d'informations sensibles.

Les variables principales representent des caracteristiques de dossiers optiques :

- age de l'assure ;
- prix de la monture ;
- prix des verres ;
- DPEC declaree ;
- RC de reference ;
- jour de reclamation ;
- nombre de jours depuis la derniere reclamation ;
- volume de reclamations du prestataire sur 30 jours ;
- validite du numero de telephone ;
- libelle libre ou note de contexte.

Le feature engineering ajoute des signaux interpretables :

- ecart entre DPEC et RC ;
- indicateur de reclamation le dimanche ;
- classe d'age ;
- indicateur de numero de telephone invalide.

Ces variables correspondent a une logique metier realiste : une fraude potentielle se manifeste rarement par un seul indicateur spectaculaire, mais plutot par une combinaison de signaux faibles.

# Architecture generale

L'architecture de FraudScope AI se presente comme une chaine d'investigation :

1. L'utilisateur saisit un dossier dans l'interface Streamlit ou appelle l'API FastAPI.
2. Le backend transmet le dossier a l'agent LangGraph.
3. L'agent appelle l'outil de scoring ML.
4. Si le risque est significatif, l'agent interroge le corpus reglementaire via RAG.
5. L'agent genere un rapport structure avec le score, les facteurs de risque et les regles pertinentes.
6. L'utilisateur peut telecharger un rapport PDF.
7. Les executions peuvent etre tracees et evaluees avec Langfuse et le module d'evaluation RAG.

Cette architecture evite de demander au LLM d'inventer un score ou une regle. Le modele de langage raisonne et redige, mais les informations critiques proviennent d'outils specialises.

# Stack technique

| Couche | Technologies |
|---|---|
| Donnees | Python, pandas, Faker, dataset synthetique |
| Feature engineering | scikit-learn Transformer |
| ML classique | Logistic Regression, Random Forest, XGBoost |
| Tracking ML | MLflow, registre de modele et alias champion |
| RAG | Qdrant, sentence-transformers, LangChain splitters |
| Agent | LangGraph, LangChain tools, function calling |
| LLM | Claude via langchain-anthropic, modele configurable |
| API | FastAPI, Pydantic |
| Interface | Streamlit |
| Reporting | fpdf2, export PDF |
| Evaluation | Langfuse, evaluation LLM-as-judge |
| Tests | pytest |

# Pipeline Machine Learning

Le pipeline ML compare trois familles de modeles :

- regression logistique ;
- random forest ;
- XGBoost.

La selection ne repose pas uniquement sur l'AUC de test. Le projet utilise un score robuste penalise qui prend en compte la moyenne de validation croisee, l'ecart entre folds et la variance. Cette strategie reduit le risque de choisir un modele performant uniquement parce qu'il sur-apprend le jeu d'entrainement.

Les metriques suivies sont completes :

- AUC ;
- F1-score ;
- precision ;
- rappel ;
- accuracy ;
- taux de faux positifs ;
- taux de faux negatifs ;
- Brier score ;
- log loss ;
- lift par decile ;
- ecart train/test.

Le README indique les resultats suivants sur le dataset synthetique :

| Modele | AUC test | Gap train/test AUC | Lift premier decile | Score robuste penalise |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.759 | 0.007 | 3.71 | 0.560 |
| Random Forest | 0.764 | 0.048 | 3.96 | 0.580 |
| XGBoost | 0.756 | 0.151 | 3.89 | 0.649 |

Ces chiffres ont ete reproduits a l'identique sur deux executions successives
avec les versions epinglees, les seeds fixees et XGBoost limite a un thread. Le
score robuste penalise amplifie toutefois les faibles variations d'AUC entre
folds : une stricte identite bit a bit entre plateformes n'est pas garantie.

XGBoost est retenu car il obtient le meilleur score robuste penalise. Le projet signale cependant son gap train/test plus eleve, ce qui montre une lecture prudente des resultats.

# RAG et corpus reglementaire

Le corpus documentaire se trouve dans `docs/reglementation`. Il contient des guides de verification portant sur :

- les seuils de prix optique ;
- la coherence entre DPEC et RC ;
- les reclamations groupees par prestataire ;
- les reclamations hors jours ouvres et la coherence administrative ;
- deux domaines distracteurs hors perimetre optique : soins dentaires et hospitalisation.

Le module d'ingestion decoupe ces documents en chunks, calcule des embeddings multilingues avec `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, puis les stocke dans Qdrant. Si le serveur Qdrant local n'est pas disponible, le projet prevoit un mode fichier local.

Le retrieval hybride est operationnel dans `HybridRetriever` : les resultats de la recherche dense Qdrant et de la recherche lexicale BM25 sont combines par `reciprocal_rank_fusion`. Le mode `--lexical-only` permet en complement d'evaluer BM25 hors ligne dans la CI, sans cle LLM, sans serveur Qdrant et sans modele d'embeddings. Le corpus compte desormais six documents, dont deux documents distracteurs hors perimetre optique pour verifier que le retrieval classe les sources pertinentes avant les contenus voisins mais non applicables.

# Agent GenAI

L'agent est implemente dans `src/agent/graph.py` avec LangGraph. Il utilise trois outils :

- `score_claim` pour charger le modele champion MLflow et calculer le score ;
- `search_regulation` pour recuperer les passages documentaires pertinents ;
- `generate_investigation_report` pour structurer le rapport final.

Le prompt systeme impose une conduite prudente :

- calculer le score ;
- rechercher les regles si le score depasse 40 pour cent ;
- produire un rapport clair ;
- rester factuel ;
- ne jamais conclure a une fraude averee.

Cette conception est adaptee a un usage sensible. L'agent ne doit pas devenir une boite noire decisionnelle ; il doit rester un assistant d'analyse et de justification.

# API et interface utilisateur

L'API FastAPI expose deux routes principales :

- `GET /health` pour verifier le statut du service ;
- `POST /investigate` pour soumettre un dossier et recevoir un rapport.

L'interface Streamlit permet de tester le projet sans ecrire de requete API. L'utilisateur saisit les variables du dossier, lance l'investigation, lit le rapport puis telecharge un PDF.

Cette double exposition est pertinente pour un projet portfolio : l'API montre la capacite d'integration backend, tandis que Streamlit rend la demonstration rapide et visuelle.

# Reporting PDF

Le projet contient deja un module d'export PDF dans `src/reporting/pdf_export.py`. Il transforme un rapport texte ou Markdown genere par l'agent en fichier PDF telechargeable.

Le present rapport complete ce module en fournissant un document de presentation global du projet. Il ne s'agit pas d'un rapport d'investigation individuel, mais d'un rapport projet destine a expliquer la conception, les choix techniques, les resultats et les limites.

# Evaluation et observabilite

Le projet integre deux dimensions souvent absentes des prototypes GenAI :

- le tracking ML avec MLflow pour les modeles de scoring ;
- l'observabilite et l'evaluation RAG/agent via Langfuse et une approche LLM-as-judge.

Le module `src/eval/rag_eval.py` evalue deux criteres :

- faithfulness : la reponse est-elle fondee sur le contexte recupere ;
- answer relevancy : la reponse repond-elle reellement a la question posee.

Le projet mentionne que RAGAS a ete ecarte pour eviter des conflits de dependances avec l'ecosysteme LangChain/LangGraph utilise. La solution retenue est donc une evaluation maison, plus simple, mais coherente avec l'environnement technique.

# Points forts du projet

- Cas d'usage metier clair, proche d'un probleme reel.
- Bonne separation des responsabilites entre ML, RAG, agent, API, UI et reporting.
- Utilisation d'un modele de scoring explicite plutot qu'une decision purement LLM.
- Grounding documentaire via RAG pour limiter les hallucinations.
- Export PDF directement utile pour un enqueteur.
- Suivi des experiences ML avec MLflow.
- Attention portee aux limites, a l'evaluation et a la validation humaine.

# Limites actuelles

Le projet reste un prototype portfolio. Ses principales limites sont :

- donnees synthetiques, donc performances non transposables directement a un environnement reel ;
- corpus reglementaire encore modeste, limite a six documents ;
- pas de boucle human-in-the-loop pour corriger ou valider les rapports ;
- explicabilite locale du modele encore limitee dans l'outil `score_claim` ;
- evaluation RAG dependante du LLM juge ;
- absence d'une politique detaillee de securite, confidentialite et gestion des donnees personnelles.

# Perspectives d'amelioration

Les ameliorations prioritaires seraient :

- ajouter une vraie explicabilite locale des predictions, par exemple SHAP ;
- continuer a elargir le corpus et le jeu d'evaluation annote ;
- ajouter une file de validation humaine des rapports ;
- enrichir les tests sur l'agent, le retrieval et l'API ;
- produire un tableau de bord de monitoring des scores, couts, latences et erreurs ;
- formaliser les garde-fous de conformite et de protection des donnees ;
- tester le systeme sur un jeu de donnees anonymise ou sur un simulateur plus proche de la production.

# Conclusion

FraudScope AI est un projet solide car il ne se limite pas a afficher un score de fraude ou a brancher un LLM sur un prompt. Il montre une architecture complete ou chaque composant a un role clair : le ML priorise, le RAG documente, l'agent orchestre, l'API expose, l'interface demontre et le PDF formalise l'analyse.

Le projet est particulierement interessant pour un portfolio Data/IA, car il couvre a la fois le machine learning classique, la GenAI appliquee, le RAG, l'orchestration agentique, l'evaluation et une logique produit orientee utilisateur final.

La prochaine etape naturelle serait de renforcer l'explicabilite et la validation humaine afin de rapprocher le prototype d'un usage operationnel responsable.
