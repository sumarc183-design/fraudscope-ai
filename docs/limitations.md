# Limites et robustesse du systeme

Ce document liste les limites connues de FraudScope AI et les points a verifier
avant de rapprocher le prototype d'un usage operationnel.

## Principe general

- Un score eleve n'est jamais une preuve de fraude.
- Le systeme doit aider a prioriser les dossiers, pas remplacer l'enqueteur.
- Les rapports generes doivent etre relus par un humain avant toute decision.
- Les regles citees par le RAG doivent etre considerees comme un support
  d'analyse, pas comme une decision automatique.

## Bloc 1 - Donnees synthetiques

**Limite principale** : les donnees sont synthetiques. Elles reproduisent une
logique metier plausible, mais ne refletent pas exactement la distribution de
dossiers reels.

**Implications** :
- les performances ML ne sont pas transposables telles quelles en production ;
- certains signaux peuvent etre trop propres ou trop artificiels ;
- les correlations peuvent venir du generateur de donnees plutot que d'un
  phenomene metier reel.

**A faire avant usage reel** :
- valider les variables avec des experts metier ;
- tester sur un jeu anonymise ou un simulateur plus proche de la production ;
- auditer les biais potentiels par population, prestataire, region ou type de
  soin si ces variables existent.

## Bloc 2 - Scoring Machine Learning

**Methodes comparees** : Logistic Regression, Random Forest, XGBoost.

**Resultat actuel** : XGBoost est retenu via un score robuste penalise. Le
README indique cependant un gap train/test AUC plus eleve pour XGBoost que
pour la regression logistique et Random Forest. Ce choix est donc defendable
comme compromis de prototype, mais pas suffisant pour conclure que XGBoost est
le meilleur modele en conditions reelles.

**Limites connues** :
- le modele est entraine sur donnees synthetiques ;
- le score robuste penalise amplifie les faibles variations d'AUC entre folds ;
  les versions sont epinglees, les seeds fixees et XGBoost utilise un seul
  thread, mais les valeurs exactes peuvent encore varier selon la plateforme ;
- le seuil de risque faible/moyen/eleve reste heuristique ;
- l'explicabilite locale de la prediction n'est pas encore complete ;
- les facteurs contributifs annonces dans la doc doivent etre renforces par
  une vraie methode comme SHAP ou permutation importance locale ;
- le cout metier des faux positifs et faux negatifs n'est pas encore formalise.

**À traiter avant un usage opérationnel** :
- calibrer le seuil avec une matrice de cout metier ;
- ajouter SHAP pour expliquer chaque prediction ;
- verifier la calibration des probabilites ;
- relancer la comparaison sur plusieurs splits et challenger XGBoost face a
  Random Forest, dont l'AUC test et le lift sont legerement meilleurs sur le
  tableau actuel ;
- suivre la derive des features et des scores dans le temps.

## Bloc 3 - RAG reglementaire

**Corpus actuel** : documents courts dans `docs/reglementation`.

**Limites connues** :
- le corpus est pedagogique et non exhaustif ;
- les regles peuvent etre simplifiees par rapport a des contrats reels ;
- un chunk pertinent peut etre manque si la question est mal formulee ;
- le retrieval depend de la qualite des embeddings et de la granularite du
  decoupage ;
- les citations indiquent une source documentaire, mais pas encore un systeme
  complet de versioning reglementaire.

**Points de robustesse deja prevus** :
- recherche dense avec Qdrant ;
- recherche lexicale BM25 ;
- fusion RRF pour limiter la dependance a une seule methode ;
- fallback local si le serveur Qdrant n'est pas disponible.

**A faire avant usage reel** :
- elargir le jeu de questions annotees utilise pour Precision@K, Recall@K et
  NDCG ; le calcul est implemente, mais le jeu actuel reste trop court pour
  conclure solidement ;
- versionner les documents reglementaires ;
- signaler explicitement quand aucun passage fiable n'est recupere ;
- ajouter des tests sur les reformulations et les synonymes metier.

## Bloc 4 - Agent GenAI

**Limites connues** :
- le LLM peut mal planifier les appels d'outils ;
- il peut produire une synthese trop affirmative si le prompt est affaibli ;
- le resultat depend du fournisseur LLM, du modele et de la temperature ;
- les couts et latences peuvent varier selon la taille du contexte RAG.

**Garde-fous actuels** :
- temperature a 0 ;
- prompt systeme prudent ;
- outil de scoring separe du LLM ;
- outil RAG separe du LLM ;
- consigne explicite de ne jamais conclure a une fraude averee.

**A faire avant production** :
- ajouter une validation stricte du format de sortie ;
- forcer les citations source par section ;
- bloquer le rapport si le score ou le contexte reglementaire est indisponible ;
- ajouter une boucle human-in-the-loop pour validation ou correction.

## Bloc 5 - API, UI et PDF

**Limites connues** :
- l'API ne contient pas encore d'authentification ;
- la validation Pydantic de `claim_data` est encore trop permissive ;
- l'interface Streamlit est une demo, pas une application metier complete ;
- l'export PDF reste simple et ne gere pas encore les annexes, signatures ou
  pieces justificatives.

**A faire avant usage operationnel** :
- definir un schema strict de dossier ;
- ajouter gestion des erreurs, logs applicatifs et codes retour detailles ;
- securiser l'API ;
- ajouter historique des investigations ;
- permettre a un enqueteur de corriger ou commenter un rapport.

## Bloc 6 - Evaluation et observabilite

**Evaluation actuelle** : LLM-as-judge maison avec faithfulness, answer
relevancy et answer correctness, complété par Precision@K, Recall@K et NDCG@K
sur les sources attendues.

**Limites connues** :
- un LLM juge peut lui-meme se tromper ;
- le jeu `docs/eval_dataset.jsonl` doit rester representatif ;
- les scores RAG ne remplacent pas une revue humaine ;
- Langfuse depend de variables d'environnement correctement configurees.

**À traiter avant un usage opérationnel** :
- enrichir le jeu d'evaluation ;
- ajouter des cas pieges ou le systeme doit refuser de repondre ;
- suivre les couts, latences, erreurs et taux d'appels outils ;
- comparer les reponses avant/apres changement de prompt ou de retriever.

## Biais, conformite et responsabilite

**Risques a documenter** :
- faux positifs pouvant orienter inutilement une enquete ;
- faux negatifs laissant passer un dossier suspect ;
- biais possibles si certaines variables sont correlees a des populations ou
  zones geographiques sensibles ;
- risque de sur-confiance de l'utilisateur dans une synthese bien formulee.

**Positionnement retenu** : FraudScope AI doit rester un outil d'aide a
l'analyse. La decision finale appartient a un humain, avec acces aux pieces du
dossier, au contexte contractuel complet et aux procedures internes.
