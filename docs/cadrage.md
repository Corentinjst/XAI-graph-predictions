# Détection explicable du blanchiment d’argent sur un graphe de transactions

**Projet de SGBD — Master 2 IASD (Intelligence artificielle, systèmes, données).** Document de cadrage et architecture du projet.

[Dépôt du groupe](https://github.com/Corentinjst/XAI-graph-predictions) · 4 membres · Exploration initiale sur la branche `bogdan`.

**État au 15 novembre 2026 :** premier prototype exécuté sur un extrait IBM, avec Neo4j,
Multi-GIN et PGExplainer adapté. Voir le [parcours du code](premier_prototype.md) et les
[résultats mesurés](resultats_prototype.md). La validation logicielle est distincte de
la validation scientifique : le très faible nombre de positifs limite les conclusions.

## 1. Objectif et question de recherche

Prédire si une transaction est suspecte, puis expliquer la prédiction par un petit ensemble de transactions voisines. Le projet privilégie l’adaptation de méthodes publiées et la qualité des explications.

> Pour un GNN de détection de transactions suspectes fixé, peut-on produire des explications plus petites et reliées à la transaction cible, sans dégrader leur fidélité, et dans quelles conditions cette amélioration échoue-t-elle ?

La **fidélité** mesure si l’explication reflète le comportement du modèle ; une explication visuellement plausible n’est pas nécessairement fidèle.

## 2. Choix retenus et positionnement

- **Données : IBM/AMLworld**, d’abord un petit sous-ensemble de `HI-Small`. Ces données sont synthétiques et étiquetées ; les conclusions dépendront des hypothèses du simulateur [1].
- **Graphe : multigraphe dirigé.** Un nœud représente un compte identifié avec sa banque ; chaque transaction conserve son arête, son identifiant, sa date et ses attributs, y compris entre deux comptes déjà reliés.
- **Prédicteur : Multi-GIN**, réutilisé depuis IBM Multi-GNN [2], pour classifier les transactions existantes.
- **Premier explicateur : PGExplainer**, adapté à cette cible. MAGE et GNNShap seront étudiés après validation du premier prototype.
- **Base de données : Neo4j dès le premier prototype**, conformément au sujet. PyTorch/PyTorch Geometric assurent l’apprentissage ; le GPU Kaggle sert aux expériences plus importantes.

### Repères techniques

Un **GNN (Graph Neural Network)** apprend des représentations vectorielles des nœuds, appelées *embeddings*, par échange et agrégation de messages entre voisins. Empiler les couches étend le contexte exploité dans le graphe. Ici, on utilise ces représentations pour prédire une classe par transaction, donc par arête.

**GIN (Graph Isomorphism Network)** agrège par somme les représentations des voisins, les combine avec celle du nœud central puis applique un **MLP**, ou perceptron multicouche. L’implémentation IBM utilise **GINEConv**, une variante intégrant aussi les attributs d’arêtes dans les messages. **Multi-GIN** ajoute les adaptations aux multigraphes dirigés proposées dans Multi-GNN : propagation inverse des messages, repères sur les nœuds cibles (*ego IDs*) et numérotation locale des connexions (*ports*), avec mises à jour optionnelles des représentations d’arêtes. Ces options seront explicitées dans la configuration [2].

Les modèles prédictifs et les explicateurs ont des rôles distincts : un explicateur **post-hoc** analyse un prédicteur déjà entraîné, dont les paramètres restent figés.

| Approche | Principe et intérêt | Limite pour ce projet |
|---|---|---|
| Multi-GIN [2] | Produire des embeddings de comptes et de transactions. Pour une transaction `e = (u, v)`, un MLP classifie la concaténation des représentations de l’émetteur, du destinataire et de l’arête. | Le gain prédictif ne garantit pas une explication fidèle. |
| PGExplainer [3] | Un MLP auxiliaire apprend, à partir des embeddings du GNN, une probabilité de conserver chaque arête. Des masques différentiables permettent de préserver la prédiction tout en pénalisant les explications trop grandes. | L’implémentation PyG inspectée cible les nœuds et les graphes ; la classification de transactions nécessite une adaptation. |
| MAGE, ICML 2024 [4] | Estimer les contributions conjointes de groupes de nœuds par l’indice de Myerson–Taylor, puis sélectionner des motifs connectés sous un budget de taille. | Évalué sur d’autres tâches ; plusieurs motifs connectés ne forment pas nécessairement une seule explication reliée à la transaction cible. |
| GNNShap, WWW 2024 [5] | Estimer une valeur de Shapley par arête : sa contribution marginale à la prédiction, moyennée sur différentes combinaisons d’arêtes. Le calcul est approximé par échantillonnage sur GPU. | Pas de garantie directe de connectivité ; adapter la cible et les attributs de transactions. |

La pile logicielle permet de réutiliser ces méthodes :

| Technologie | Rôle dans le projet |
|---|---|
| **PyTorch** | Calcul tensoriel sur CPU/GPU, différentiation automatique et optimisation des paramètres du GNN et de PGExplainer. |
| **PyG — PyTorch Geometric** [6] | Bibliothèque construite sur PyTorch : couches de GNN, représentation des graphes, échantillonnage de voisinages, traitement par lots et explicateurs. Elle fournit notamment `GINEConv` et une implémentation de PGExplainer. |
| **Docker Compose** | Décrire et démarrer l’environnement Neo4j local depuis `compose.yaml`, de façon reproductible pour le groupe. |
| **Jupyter / Kaggle** | Jupyter sert à inspecter les données et les résultats pas à pas ; Kaggle fournit un environnement de notebooks avec GPU pour exécuter les expériences. |

Concrètement, un graphe PyG contient `x` de forme `[N, F_n]` pour les attributs des comptes, `edge_index` de forme `[2, E]` pour les couples source/destination et `edge_attr` de forme `[E, F_e]` pour les attributs des transactions. Notre cible `y` a la forme `[E]`. Les colonnes d’`edge_index`, les lignes d’`edge_attr` et les identifiants de transaction doivent rester alignés ; les arêtes parallèles restent distinctes [6].

**Approche proposée :** stabiliser le détecteur, vérifier PGExplainer, puis comparer les explicateurs sur les mêmes prédictions. Hypothèse : une sélection structurée des transactions explicatives améliore la concision sans perte excessive de fidélité.

**Différence envisagée :** étudier ce compromis sur des transactions dirigées et multiples, avec une explication ancrée sur la transaction cible. La connectivité et les budgets de taille existent déjà ; la contribution sera précisée à partir des limites observées.

## 3. Premier prototype : petit, compréhensible et vérifiable

Le premier jalon doit permettre de suivre une transaction depuis son import dans Neo4j jusqu’à sa prédiction et à l’affichage de son explication.

1. **Préparer les données.** Sélectionner une fenêtre IBM cohérente conservant le contexte utile, avec des exemples positifs dans chaque partition. Consigner le fichier source et les identifiants retenus.
2. **Importer dans Neo4j.** Schéma : `(Account)-[:TRANSACTION]->(Account)`. Préserver les arêtes parallèles et permettre un réimport sans doublons. Conserver la correspondance entre identifiants Neo4j et arêtes PyG.
3. **Entraîner Multi-GIN.** Découper chronologiquement entraînement, validation et test ; ajuster les transformations sur l’entraînement uniquement. Cadre proposé : analyse rétrospective de fenêtres closes, avec contexte visible explicitement défini.
4. **Adapter PGExplainer.** Conditionner l’explication sur la transaction cible et ses extrémités. Le détecteur reste figé ; l’explicateur apprend à expliquer ses prédictions. Cette première version explique le contexte relationnel, en gardant les attributs de la transaction cible fixes.
5. **Inspecter quelques cas.** Afficher dans un notebook le voisinage, le score initial, les transactions sélectionnées et le score après masquage, pour des prédictions correctes et des erreurs.

### Critères de validation avant extension

- **Données :** concordance CSV/Neo4j/PyG ; labels exclus des variables d’entrée ; absence d’informations postérieures à la fenêtre autorisée.
- **Prédicteur :** sauvegarde/rechargement reproductibles ; précision, rappel et Average Precision (résumé de la courbe précision-rappel) sur un test réservé. Une référence simple vérifie l’intérêt du graphe malgré le déséquilibre des classes.
- **Adaptation :** conserver tout le contexte doit retrouver le score de référence à la tolérance numérique près. La cible reste définie ; les arêtes inverses techniques restent associées aux transactions d’origine.
- **Explications :** scores avec contexte explicatif conservé puis retiré, taille, connectivité, stabilité et temps. Comparer à une sélection aléatoire de même taille ; une suppression ne doit pas nécessairement changer la prédiction.
- **Traçabilité :** configuration, graines, versions, modèle, partition et résultats enregistrés ; masquage et traitement des attributs dérivés explicités.

Ces contrôles doivent établir que l’adaptation explique bien le score de la transaction choisie, au-delà d’une exécution sans erreur.

## 4. Architecture du dépôt

```text
XAI-graph-predictions/
├── README.md                    # Installation et parcours du premier prototype
├── pyproject.toml               # Dépendances figées dans uv.lock (CPU)
├── compose.yaml                 # Neo4j pour le développement local
├── .env.example                 # Paramètres de connexion attendus
├── configs/
│   └── prototype.yaml           # Sous-ensemble, fenêtres, modèle, explainer, graines
├── docs/
│   ├── cadrage.md               # Ce document
│   ├── premier_prototype.md     # Explications du code
│   └── resultats_prototype.md   # Résultats mesurés et limites
├── vendor/multi_gnn/            # Sources IBM réutilisées, licence et commit d’origine
├── src/xai_aml/
│   ├── data.py                  # Lecture IBM, sélection, partitions et conversion PyG
│   ├── neo4j_store.py           # Import, export et stockage des explications
│   ├── model.py                 # Adaptateur Multi-GIN et prédiction
│   ├── common.py                # Configuration, graines et empreintes
│   ├── visualization.py         # Affichage des transactions sélectionnées
│   ├── explainers/
│   │   └── pg_explainer.py      # Adaptation à une transaction cible
│   └── evaluation.py           # Mesures prédictives et qualité des explications
├── scripts/
│   ├── download_ibm.py          # Téléchargement et empreinte du CSV source
│   ├── prepare.py               # CSV → Neo4j → données d’apprentissage
│   ├── train.py                 # Entraînement et sauvegarde de Multi-GIN
│   ├── explain.py               # Explication, évaluation et enregistrement
│   └── compare_explanations.py  # Stabilité entre graines de PGExplainer
├── notebooks/
│   └── 01_walkthrough.ipynb     # Lecture guidée de quelques transactions
├── tests/                      # Intégrité du graphe, adaptation et reproductibilité
├── data/                       # Données brutes/préparées, non versionnées
└── outputs/                    # Modèles, explications et mesures, non versionnés
```

Les scripts et le notebook partagent les mêmes modules. Neo4j conserve le graphe ; l’entraînement utilise des exports identifiés par un manifeste. Chaque explication enregistrée référence sa transaction cible, le modèle, l’explicateur et les transactions sélectionnées.

## 5. Progression prévue

1. **Relire le prototype Neo4j + Multi-GIN + PGExplainer exécuté**, avec le notebook et les contrôles ci-dessus. Déterminer quelles prédictions dépendent effectivement du contexte.
2. **Étendre les données et les répétitions**, sans changer simultanément le modèle et l’explicateur.
3. **Ajouter MAGE et GNNShap** dans `explainers/`, en réutilisant les mêmes entrées et le même protocole. Vérifier les dépendances de MAGE, dont le solveur d’optimisation sous contraintes **MOSEK**, et le coût GPU de GNNShap.
4. **Choisir une amélioration ciblée** selon les résultats. En cas de limite bloquante, documenter celle-ci et sélectionner un autre explicateur. Comparer les méthodes à taille ou fidélité équivalente.

## 6. Ressources à réutiliser

1. **AMLworld / IBM** — [Article NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/5f38404edff6f3f642d6fa5892479c42-Paper-Datasets_and_Benchmarks.pdf) · [Données Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml).
2. **Multi-GIN / Multi-GNN** — [Article sur les multigraphes dirigés, AAAI 2024](https://arxiv.org/abs/2306.11586) · [Code IBM](https://github.com/IBM/Multi-GNN) · [Architecture et classification des arêtes](https://github.com/IBM/Multi-GNN/blob/main/models.py).
3. **PGExplainer** — [Article initial, NeurIPS 2020](https://arxiv.org/abs/2011.04573) · [Prolongement TPAMI 2024](https://scispace.com/papers/towards-inductive-and-efficient-explanations-for-graph-1aa5yflpze) · [Code des auteurs](https://github.com/flyingdoog/PGExplainer) · [Implémentation PyG à adapter](https://github.com/pyg-team/pytorch_geometric/blob/master/torch_geometric/explain/algorithm/pg_explainer.py).
4. **MAGE** — [Article ICML 2024](https://proceedings.mlr.press/v235/bui24b.html) · [Code](https://github.com/ngocbh/MAGE).
5. **GNNShap** — [Article WWW 2024](https://arxiv.org/abs/2401.04829) · [Code](https://github.com/HipGraph/GNNShap).
6. **PyG / PyTorch** — [Introduction aux objets et modèles PyG](https://pytorch-geometric.readthedocs.io/en/latest/get_started/introduction.html) · [Différentiation automatique dans PyTorch](https://docs.pytorch.org/docs/stable/autograd.html).

*Recherche bibliographique via SciSpace ; publications et codes originaux consultés. Document préparé avec assistance IA.*
