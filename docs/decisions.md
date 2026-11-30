# Decisions techniques (ADR)

Ce document trace les choix techniques du projet FraudScope AI et explique
pourquoi ils ont ete pris. L'objectif est de pouvoir justifier l'architecture
en soutenance, en entretien technique ou lors d'une revue de code.

Mis a jour au fil du projet, dans l'ordre logique des briques construites.

---

## Bloc 1 - Donnees synthetiques et cadrage metier

### Utiliser des donnees synthetiques plutot que des donnees reelles

**Decision** : generer un dataset synthetique de dossiers de remboursement
optique avec `data/generate_synthetic_data.py`.

**Pourquoi** : le cas d'usage touche a l'assurance sante et a la fraude, donc
a des donnees sensibles. Pour un projet portfolio public, il est preferable de
reproduire une logique metier plausible sans exposer de donnees personnelles,
contractuelles ou confidentielles.

**Alternative ecartee** : utiliser un extrait anonymise de donnees reelles.
Meme anonymise, ce choix aurait demande une validation juridique/metier et
aurait rendu le projet difficile a publier.

### Modeliser des signaux metier interpretables

**Decision** : inclure des variables comprehensibles par un enqueteur :
prix monture, prix verres, DPEC declaree, RC declare, jour de reclamation,
delai depuis la derniere reclamation, volume prestataire sur 30 jours et
validite du telephone.

**Pourquoi** : le but n'est pas seulement de maximiser une metrique ML, mais
de produire une analyse explicable. Des signaux metier simples permettent
ensuite de relier le score a des controles humains concrets.

**Alternative ecartee** : generer beaucoup de variables abstraites ou
fortement encodees. Cela aurait pu ameliorer artificiellement le score, mais
aurait rendu le projet moins credible pour expliquer une investigation.

---

## Bloc 2 - Pipeline Machine Learning

### Comparer plusieurs familles de modeles

**Decision** : comparer Logistic Regression, Random Forest et XGBoost dans
`src/ml/train_model.py`.

**Pourquoi** : ces trois modeles couvrent plusieurs niveaux de complexite :
baseline lineaire interpretable, modele ensembliste robuste, et gradient
boosting performant. La comparaison montre que le choix du modele est fonde
sur des resultats, pas sur une preference a priori.

**Alternative ecartee** : entrainer directement XGBoost uniquement. Plus
rapide a coder, mais moins defendable techniquement car aucune baseline ne
permettrait de savoir si le modele complexe apporte vraiment quelque chose.

### Selectionner le modele avec un score robuste penalise

**Decision** : retenir le modele selon un score qui penalise l'ecart entre
folds et le risque d'overfitting, au lieu de regarder seulement l'AUC test.

**Pourquoi** : sur un probleme de fraude, un modele tres performant sur un
split donne peut etre instable. Penaliser la variance et les ecarts permet de
privilegier un modele plus robuste.

**Alternative ecartee** : choisir le meilleur score test brut. Cette approche
est fragile et peut favoriser un modele qui a simplement eu de la chance sur
le split de test.

### Utiliser MLflow et un alias `champion`

**Decision** : tracker les experiences avec MLflow et charger le modele retenu
via `models:/fraudscope-scoring@champion`.

**Pourquoi** : l'alias evite de coder en dur une version de modele dans
l'agent ou l'API. Le reste de l'application charge toujours le modele
operationnel courant.

Le backend local par defaut est SQLite (`sqlite:///mlflow.db`), car le backend
fichier historique `./mlruns` ne prend pas en charge le Model Registry utilise
par l'alias `champion` avec la version MLflow epinglee. Le script charge `.env`
et accepte toujours une URI de serveur MLflow explicite.

**Alternative ecartee** : charger un fichier pickle local fixe. Plus simple,
mais moins propre pour comparer les runs, tracer les metriques et remplacer le
modele champion.

### Choisir le seuil de decision selon les couts (30 novembre 2026)

**Decision** : le seuil d'enquete minimise un cout attendu (enquete : 50 EUR,
hypothese ; fraude non detectee : montant du dossier). Il est choisi sur les
predictions out-of-fold de la validation croisee de l'entrainement, stocke dans
le tag `decision_threshold` de la version champion, et evalue une seule fois
sur le test avec un IC bootstrap (`reports/decision_policy.json`).

**Pourquoi** : les seuils fixes (0,5 pour les metriques, 0,4 / 0,7 pour les
niveaux de risque) ne tenaient compte ni de l'asymetrie des erreurs ni du
montant en jeu. Sur le test, le seuil 0,13 coute 33,62 EUR par dossier contre
44,31 EUR au seuil 0,5. Choisir le seuil sur le test aurait surestime ce gain.

**Limite** : les couts sont des hypotheses de demonstration sur donnees
synthetiques ; une vraie matrice de couts et une capacite d'enquete doivent
etre definies avec le metier.

### Expliquer chaque score avec les contributions SHAP natives de XGBoost (30 novembre 2026)

**Decision** : `score_claim` renvoie les trois facteurs qui pesent le plus sur
le score du dossier, calcules par `booster.predict(..., pred_contribs=True)`
(TreeSHAP exact) puis regroupes par variable lisible. L'importance globale est
mesuree par permutation (perte d'AUC sur le test).

**Pourquoi** : la description de l'outil promettait deja ces facteurs sans les
fournir. Les contributions natives evitent d'ajouter la bibliotheque `shap` ;
un test verifie leur additivite (somme + biais = marge du modele).

**Correction associee** : les seuils de prix au 90e centile etaient recalcules
dans `transform`, donc sur le lot score. Pour un dossier seul (agent, API), ils
valaient son propre prix et les indicateurs restaient a 0. Ils sont desormais
appris dans `fit`.

---

## Bloc 3 - RAG reglementaire

### Ajouter un RAG plutot que laisser le LLM repondre seul

**Decision** : indexer un corpus de regles metier dans Qdrant et obliger
l'agent a citer le contexte recupere.

**Pourquoi** : un LLM seul peut halluciner une regle, un seuil ou une
justification. Le RAG sert a ancrer la reponse dans des documents identifies.

**Alternative ecartee** : mettre toutes les regles directement dans le prompt.
Cela ne passe pas bien a l'echelle et rend la mise a jour documentaire plus
difficile.

### Combiner recherche dense et BM25

**Decision** : utiliser un retrieval hybride : embeddings/Qdrant pour le sens,
BM25 pour les correspondances lexicales, puis fusion RRF.

**Pourquoi** : le vocabulaire reglementaire contient des termes precis. La
recherche dense aide sur les reformulations, tandis que BM25 garde une bonne
sensibilite aux mots exacts.

**Alternative ecartee** : utiliser uniquement la recherche vectorielle. Elle
est efficace semantiquement, mais peut rater des expressions courtes ou des
termes metier exacts.

### Prevoir un fallback Qdrant local

**Decision** : si le serveur Qdrant n'est pas joignable, basculer sur un mode
local fichier.

**Pourquoi** : le projet doit rester demonstrable sur un poste local sans
dependre d'une infra Docker deja lancee.

**Alternative ecartee** : faire planter le retrieval si Qdrant n'est pas
disponible. Cela aurait rendu la demo plus fragile.

---

## Bloc 4 - Agent GenAI

### Utiliser LangGraph pour orchestrer l'agent

**Decision** : construire une boucle agent-outils avec LangGraph dans
`src/agent/graph.py`.

**Pourquoi** : LangGraph rend explicite le cycle de raisonnement : le LLM
peut appeler un outil, recevoir le resultat, puis decider s'il doit appeler
un autre outil ou produire la synthese finale.

**Alternative ecartee** : coder un pipeline fixe `score -> rag -> rapport`.
Ce serait plus deterministe, mais moins representatif d'un agent outille et
moins extensible.

### Encadrer fortement le role du LLM

**Decision** : le prompt systeme impose de ne jamais conclure a une fraude
averee, seulement a un niveau de risque justifiant une verification humaine.

**Pourquoi** : la fraude est un sujet sensible. Le modele doit assister
l'enqueteur, pas prendre une decision accusatoire.

**Alternative ecartee** : laisser le LLM formuler librement ses conclusions.
Cela augmente le risque de sur-affirmation ou de formulation juridiquement
inappropriee.

### Fournir un mode de demonstration offline

**Decision** : proposer un parcours deterministe combinant un score heuristique
explicable, BM25 sur le corpus local et un rapport structure, sans LLM, MLflow,
Qdrant ni Langfuse.

**Pourquoi** : un projet portfolio doit pouvoir etre lance immediatement. Le
rapport distingue clairement ce score de demonstration du modele entraine et
conserve une conclusion prudente soumise a verification humaine.

**Alternative ecartee** : simuler une reponse LLM statique. Elle serait plus
simple, mais ne demontrerait ni le scoring explicable ni le retrieval reel.

### Ajouter un LLM local avec Ollama (30 novembre 2026)

**Decision** : la variable `LLM_PROVIDER` choisit le LLM de l'agent : `anthropic`
(defaut, inchange) ou `ollama`, avec `qwen2.5:7b` par defaut. Le choix du mode
et du fournisseur vit dans `src/agent/mode.py`, sans dependance lourde, pour
que la demo en ligne demarre sans LangChain ni MLflow.

**Pourquoi** : le parcours agent complet exigeait une cle payante. Avec Ollama,
il se rejoue gratuitement et hors ligne, avec le meme graphe LangGraph, les
memes outils et le meme prompt systeme. Essai du 30 novembre 2026 sur CPU
(i9-13900H, sans GPU) : les trois outils sont appeles dans l'ordre et la
synthese reste prudente, en 2 a 3 minutes.

**Limite** : un modele de 7 milliards de parametres suit moins surement les
consignes que Claude. Sa synthese doit etre relue comme celle de Claude, et
la qualite des deux fournisseurs n'a pas ete comparee sur un jeu annote.

**Alternative ecartee** : remplacer Claude par Ollama. Claude reste le
fournisseur par defaut, plus fiable pour le function calling.

---

## Bloc 5 - API, UI et reporting

### Exposer le systeme avec FastAPI et Streamlit

**Decision** : fournir a la fois une API FastAPI et une interface Streamlit.

**Pourquoi** : FastAPI montre la capacite d'integration applicative, tandis
que Streamlit permet une demonstration rapide du parcours utilisateur.

**Alternative ecartee** : ne fournir qu'un notebook. Un notebook est utile
pour explorer, mais moins convaincant pour montrer un usage produit.

### Ajouter un export PDF

**Decision** : generer un rapport PDF telechargeable apres investigation.

**Pourquoi** : dans un contexte d'enquete, le livrable final doit pouvoir etre
relu, partage ou archive. Le PDF transforme la reponse de l'agent en support
operationnel.

**Alternative ecartee** : afficher seulement du texte dans l'interface. C'est
suffisant pour une demo rapide, mais moins proche d'un vrai workflow metier.

---

## Bloc 6 - Evaluation et observabilite

### Evaluer le RAG avec un LLM-as-judge maison

**Decision** : implementer une evaluation maison dans `src/eval/rag_eval.py`
sur deux criteres : faithfulness et answer relevancy.

**Pourquoi** : ces deux criteres mesurent si la reponse est fondee sur le
contexte recupere et si elle repond vraiment a la question. Ils sont plus
adaptes a un RAG qu'une simple metrique de classification.

**Alternative ecartee** : utiliser RAGAS directement. Le projet signale un
risque de conflit de dependances avec LangChain/LangGraph ; une evaluation
maison evite de fragiliser l'environnement.

### Brancher Langfuse sans en faire une dependance bloquante

**Decision** : utiliser Langfuse si la configuration est disponible, sinon
lancer l'agent sans tracing.

**Pourquoi** : l'observabilite est importante, mais la demo locale ne doit pas
echouer uniquement parce que les credentials Langfuse ne sont pas renseignes.

**Alternative ecartee** : rendre Langfuse obligatoire. Cela aurait complique
le demarrage rapide du projet.

---

## Corrections post-revue

### Construire le CallbackHandler Langfuse a la demande, pas au chargement du module

**Decision** : `get_callback_config()` ne construit `CallbackHandler()` que si
`is_langfuse_configured()` est vrai, au lieu d'instancier un handler global
des l'import de `langfuse_setup.py`.

**Pourquoi** : l'instanciation au niveau module s'executait des que
`src/agent/graph.py` etait importe, meme en mode offline sans aucune cle
Langfuse. Cela declenchait systematiquement un warning d'authentification
Langfuse ("Client initialized without public_key"), ce qui contredisait la
decision du Bloc 6 de ne pas faire de Langfuse une dependance bloquante.
Detecte lors d'une revue de code en testant reellement le mode offline.

**Alternative ecartee** : laisser le warning tel quel en le documentant comme
"attendu". Cela aurait laisse un signal de bruit permanent dans les logs,
potentiellement confondu avec une vraie erreur de configuration.

### Assumer un LLM Claude uniquement plutot que promettre un multi-fournisseur non implemente

**Decision** : retirer les mentions GPT/OpenAI/Mistral-Ollama du README, du
`.env.example` (variables `OPENAI_API_KEY`, `USE_LOCAL_LLM`, `LOCAL_LLM_MODEL`)
et la dependance `openai` de `requirements.txt`.

**Pourquoi** : le README et `.env.example` annoncaient un choix de LLM
configurable (Claude/GPT/Mistral local), mais aucune de ces variables n'etait
lue dans le code : `src/agent/graph.py` et `src/eval/rag_eval.py` sont cables
en dur sur `ChatAnthropic`. Publier une fonctionnalite documentee mais absente
est plus risque en entretien (question directe -> ecart constate) que
d'assumer honnetement un perimetre Claude uniquement.

**Alternative ecartee** : implementer reellement le switch de fournisseur
(ChatOpenAI + Ollama local). Plus fidele a l'ambition initiale, mais aurait
ajoute du code non teste sous delai contraint, pour un gain limite sur un
projet portfolio dont l'agent complet n'est deja teste qu'en mock (cf. tests
`/investigate` avec agent mocke). A reconsiderer si le projet depasse le
cadre portfolio.

### Figer les versions des images Docker locales

**Decision** : remplacer `qdrant/qdrant:latest` et `langfuse/langfuse:latest`
par des tags fixes (`v1.18.3` et `2.95.11`) dans `docker-compose.yml`.

**Pourquoi** : `:latest` rend le build non reproductible dans le temps — un
`docker compose up` a six mois d'intervalle peut tirer des versions
differentes sans avertissement. Le tag Langfuse est volontairement reste sur
la lignee 2.x : Langfuse v3+ (server) ajoute ClickHouse, Redis et un stockage
S3/blob comme dependances obligatoires au self-hosting, ce que ce
docker-compose minimal (Postgres uniquement) ne fournit pas. Passer sur v3+
casserait donc le stack local sans refonte du compose ; pour beneficier des
dernieres fonctionnalites Langfuse, l'alternative documentee reste
Langfuse Cloud (`LANGFUSE_HOST=https://cloud.langfuse.com`).

**Alternative ecartee** : pointer directement sur `langfuse/langfuse:latest`
(= v4 au moment de l'ecriture). Plus a jour, mais aurait necessite d'ajouter
ClickHouse/Redis/stockage objet au compose pour un service dont l'usage
reste optionnel dans le projet.

**Revision du 30 novembre 2026 : passage a Langfuse v4 auto-heberge.** Un
essai a montre que le SDK Python `langfuse` 4.x du lockfile ne fonctionne pas
avec le serveur 2.95.11 : la verification d'authentification echoue et aucune
trace n'arrive. Le stack local etait donc casse. `docker-compose.yml` reprend
desormais le compose officiel de Langfuse, reduit a l'essentiel : web et
worker `4.89.0`, Postgres 17, ClickHouse, Redis et MinIO, tous lies a
`127.0.0.1`. Un projet et ses cles de demonstration sont crees au premier
demarrage (`LANGFUSE_INIT_*`), sans passer par l'interface. Essai du
30 novembre 2026 avec l'agent sous Ollama : 19 evenements recus (graphe
LangGraph, 4 appels `ChatOllama`, les 3 outils). Cout : environ 3 Go de RAM.
Les images viennent de Docker Hub (`docker.io/langfuse/...`) : le miroir
`docker.langfuse.com` a renvoye des erreurs lors de l'essai.

### Ajouter lint et scan de securite a la CI

**Decision** : ajouter deux etapes a `.github/workflows/tests.yml` : `ruff
check .` puis `pip-audit -r requirements.lock.txt`, avant l'execution des
tests.

**Pourquoi** : la CI ne verifiait jusque-la que les tests fonctionnels, sans
controle de style/qualite ni de vulnerabilites connues dans les dependances
— un ecart avec l'image de maturite MLOps que le projet revendique par
ailleurs. `ruff check .` (config par defaut, sans fichier de config dedie) a
releve 18 erreurs reelles au premier passage (imports non tries, except trop
larges, `datetime.now()` sans fuseau horaire, variable inutilisee) ; toutes
ont ete corrigees avant d'activer l'etape en CI, pour ne pas merger un
pipeline rouge des le depart.

**Alternative ecartee** : choisir un sous-ensemble de regles ruff plus
restreint (E/F uniquement) pour limiter le bruit. Le jeu de regles par
defaut de la version installee n'a remonte que 18 erreurs legitimes sur tout
le projet, ce qui rendait ce compromis inutile.

### Ajouter un lockfile de dependances et aligner la CI dessus

**Decision** : generer `requirements.lock.txt` via `pip-compile
requirements.txt` (versions exactes, resolues avec Python 3.13) et faire
installer la CI depuis ce fichier plutot que depuis `requirements.txt`.
Version Python de la CI relevee de 3.11 a 3.13 pour correspondre a
l'environnement dans lequel le lockfile a ete genere et teste (l'ensemble de
la suite de tests a ete rejoue avec succes dans un venv installe uniquement
depuis le lockfile, sous Python 3.13).

**Pourquoi** : `requirements.txt` n'utilise que des bornes `>=`, donc deux
installations a des dates differentes peuvent resoudre des versions
differentes de tout l'arbre de dependances transitives — risque deja
materialise par les commentaires presents dans le code sur des API
depreciees rencontrees (MLflow stages, Qdrant `.search()`). Le lockfile fixe
un etat de dependances connu-fonctionnel ; `requirements.txt` reste la
source humaine (bornes larges, intentions), a regenerer en lockfile via
`pip-compile requirements.txt -o requirements.lock.txt` a chaque changement.

**Alternative ecartee** : garder la CI sur `requirements.txt` et publier le
lockfile comme simple reference. Un lockfile que la CI n'utilise pas ne
protege contre rien ; c'est le meme probleme que la promesse multi-fournisseur
non implementee corrigee plus haut dans ce document.

### Corriger le marqueur d'environnement manquant sur pywin32 dans le lockfile

**Decision** : ajouter manuellement `; sys_platform == "win32"` a la ligne
`pywin32` de `requirements.lock.txt`.

**Pourquoi** : premiere execution de la CI avec le lockfile en echec des
l'etape d'installation — `pip-compile` (pip-tools 7.6.0, sans option
`--universal`) a ete lance sous Windows et a fige `pywin32` sans le marqueur
`sys_platform == "win32"` present dans sa declaration d'origine (dependance
conditionnelle de `docker`, verifie via les metadonnees PyPI du paquet
`docker==7.2.0`). `pywin32` n'existe pas sous Linux : l'installation
echouait donc systematiquement sur le runner `ubuntu-latest` de GitHub
Actions, alors qu'elle fonctionnait en local. Un `grep` sur tout le fichier
confirme que `pywin32` est le seul paquet du lockfile a la fois
Windows-uniquement et sans marqueur d'origine.

**Alternative ecartee** : regenerer le lockfile depuis un environnement
Linux (WSL/Docker) pour eviter le probleme a la source. Non disponible sur
ce poste au moment du correctif ; a envisager si le lockfile est regenere
depuis Windows a l'avenir, sinon verifier a nouveau ce marqueur apres
regeneration.

---

## Pratiques transverses

### Separer les responsabilites par dossier

**Decision** : structurer le projet en couches distinctes : `data`, `ml`,
`rag`, `agent`, `api`, `streamlit_app`, `eval`, `reporting`.

**Pourquoi** : cette organisation rend le projet plus lisible et plus simple
a expliquer. Chaque brique a une responsabilite claire.

**Alternative ecartee** : tout mettre dans un seul script de demonstration.
Plus rapide au debut, mais difficile a maintenir et a defendre en entretien.
