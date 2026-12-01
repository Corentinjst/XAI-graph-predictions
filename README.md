# Fidèle n'est pas juste : expliquer une alerte anti-blanchiment avec un graphe Neo4j

Projet de SGBD NoSQL, M2 IASD, Université Paris Dauphine-PSL. Sujet 5 : « Peut-on
expliquer une prédiction à partir d'un graphe ? »

Corentin Juste, Bogdan Gorelov, Felix Charotte, Solal Berrebi.

**Chaîne étudiée :** IBM AMLworld → Neo4j → règles Cypher, gradient boosting et
Multi-GIN → cinq stratégies d'explication et une méthode guidée → mesures de fidélité et de
justesse.

| Document | Contenu |
|---|---|
| [Article](article.pdf) ([source LaTeX](docs/article.tex)) | Étude complète : état de l'art, méthodes, protocole, résultats, limites |
| [Journal de recherche](docs/journal.md) | Démarche itérative : question, changement, mesure, décision |
| [Sujet](docs/5.xaiGraph.pdf) et [consignes](docs/consignes.pdf) | Attendus du projet |
| [Notebook de démonstration finale](notebooks/02_demonstration_finale.ipynb) | Chaîne finale dans Neo4j : M0/M1, E1–E5, G\*, justesse Cypher et leurres |
| [Notebook du prototype](notebooks/01_walkthrough.ipynb) | Suivre une transaction pas à pas (premier prototype 3 h) |
| [Code IBM réutilisé](vendor/multi_gnn/UPSTREAM.md) | Provenance, licence et adaptations |

## Sommaire

- [Question et résultats](#question-et-résultats)
- [Données et Property Graph](#données-et-property-graph)
- [Modèles et explications](#modèles-et-explications)
- [Installer](#installer)
- [Reproduire les expériences](#reproduire-les-expériences)
- [Article et figures](#article-et-figures)
- [Vérifications](#vérifications)
- [Explorer le graphe dans Neo4j](#explorer-le-graphe-dans-neo4j)
- [Organisation du dépôt](#organisation-du-dépôt)
- [Limites](#limites)
- [Usage de l'IA](#usage-de-lia)

## Question et résultats

Quelles informations d'un graphe de transactions expliquent, de façon fidèle et courte,
pourquoi une transaction est jugée suspecte, et comment la structure du graphe change-t-elle
ces explications ?

Deux qualités sont distinguées :

- la **fidélité** : l'explication reflète-t-elle le raisonnement du modèle ?
- la **justesse** : désigne-t-elle le vrai motif de blanchiment ? La vérité terrain
  d'AMLworld permet de le mesurer.

**Résultats principaux**

- Les explications les plus fidèles citent un raccourci du simulateur, le format de paiement
  ACH (91 % des blanchiments contre 14 % du trafic normal), et ne retrouvent presque rien du
  motif.
- Les virements récents des deux comptes (E1), extraits en Cypher en moins de 0,2 ms,
  forment l'explication faite de transactions la plus juste (rappel de 0,49). Leur fidélité
  n'est pas établie de façon robuste.
- La méthode guidée est beaucoup plus fidèle que les références, en moins de 0,2 s, mais au
  détriment de la justesse.
- Ajouter de faux chemins dans le graphe réduit peu la nécessité des explications, mais les
  rend moins justes.

**Prédiction** sur le test (67 102 transactions, dont 143 blanchiments), moyenne ±
écart-type sur trois graines :

| Modèle | AP | F1 au seuil de validation |
|---|---:|---:|
| Aléatoire | 0,002 | 0,005 |
| M0, règles Cypher | 0,029 | 0,136 |
| M1, gradient boosting avec descripteurs du graphe | 0,111 ± 0,058 | 0,155 |
| M2, Multi-GIN | 0,075 ± 0,018 | 0,133 |

Ces scores sont bien inférieurs à ceux publiés sur HI-Small complet : 48 h de données sans
historique, un contexte limité au passé et un entraînement sur CPU.

**Hypothèses**

| Hypothèse | Verdict |
|---|---|
| H1. Le GNN bat les règles, avec peu d'écart avec le gradient boosting | À nuancer : M1 fait au moins aussi bien que M2 en AP ; au seuil, aucun ne bat nettement les règles |
| H2. Le voisinage suffit pour les motifs locaux, les motifs longs demandent des chemins | En partie réfutée : les chemins ne servent qu'aux cycles |
| H3. Les chemins alternatifs rendent une explication courte moins nécessaire | Confirmée pour M1 seulement, effet faible |
| H4. Fidèle n'implique pas juste | Confirmée et robuste |
| H5. Une sélection guidée offre un meilleur compromis fidélité / taille | Confirmée sur la fidélité, au prix de la justesse |

## Données et Property Graph

### AMLworld HI-Small

Transactions bancaires synthétiques (IBM, NeurIPS 2023) : 5 078 345 transactions et
515 088 comptes sur une dizaine de jours de septembre 2022. `HI-Small_Patterns.txt` décrit
370 tentatives de blanchiment selon huit motifs (FAN-OUT, FAN-IN, CYCLE, SCATTER-GATHER,
GATHER-SCATTER, STACK, BIPARTITE, RANDOM) : c'est la vérité terrain des explications. 38 %
des transactions illicites ne suivent aucun motif.

| Période étudiée | Week-end (principale) | Jours ouvrés (structure) |
|---|---:|---:|
| Dates | 3 au 5 septembre | 5 au 7 septembre |
| Transactions | 414 812 | 964 739 |
| Comptes | 162 388 | 234 947 |
| Positifs (train / validation / test) | 457 / 188 / 153 | 548 / 245 / 209 |

Le découpage 60 / 20 / 20 suit le temps.

### Schéma

```text
(:Account)-[:HELD_AT]->(:Bank)
(:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
(:Transaction)-[:IN_PATTERN {line}]->(:Pattern)            vérité terrain, jamais une feature
(:Explanation)-[:EXPLAINS]->(:Transaction)                  transaction expliquée
(:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)    transactions retenues
```

Une transaction est un **nœud**, et non une relation :

- le label porte sur la transaction ;
- une explication est un ensemble de transactions ;
- une relation ne peut pas pointer vers une autre relation.

Motifs et explications deviennent ainsi des objets du graphe, et la justesse se calcule par
une requête (`CORRECTNESS_QUERY`). Chaque type de nœud a une contrainte d'unicité sur
`(dataset_id, id)` ; les transactions sont indexées sur `(dataset_id, timestamp)` et
`(dataset_id, split)`. Plusieurs périodes cohabitent dans la même base, distinguées par
`dataset_id`. Le schéma est défini dans `src/xai_aml/neo4j_store.py`.

### Protocole temporel

`data.temporal` fixe ce que le modèle peut connaître au moment de prédire une transaction.

- **`strict`** (étude finale) : seulement les transactions d'une minute strictement
  antérieure. La même minute est exclue, car l'horodatage IBM est à la minute et l'ordre du
  CSV n'est pas chronologique. Les ports IBM sont recalculés selon la même règle.
- **`retrospective`** (valeur par défaut, prototype et choix de la fenêtre) : tout le graphe
  visible de la partition, y compris les transactions postérieures. Ce protocole laisse
  passer de l'information future.

Les données préparées enregistrent leur protocole. `train.py` et `explain.py` refusent une
configuration qui ne suit pas le même.

Le **contexte** d'une transaction est son voisinage à deux sauts, dans les deux sens. Les
contextes de plus de 1 000 transactions sont exclus et comptés.

## Modèles et explications

### Prédiction

| Modèle | Principe |
|---|---|
| **M0** | Cinq règles Cypher (éventails, relation nouvelle, chaîne amont, cycle) ; le score est le nombre de règles vérifiées |
| **M1** | `HistGradientBoostingClassifier` sur 40 features : 25 attributs propres, 2 ports, 13 descripteurs Cypher |
| **M2** | Multi-GIN d'IBM, deux couches de dimension 32, avec ports, ego IDs et messages inverses |

M1 et M2 s'entraînent sur le même échantillon (457 positifs, 1 024 négatifs), avec les
graines 42, 43 et 44.

### Explications

| Stratégie | Contenu | Modèles |
|---|---|---|
| **E0** | k transactions du contexte tirées au hasard (témoin) | M1, M2 |
| **E1** | Les k transactions antérieures les plus récentes des deux comptes (Cypher) | M1, M2 |
| **E2** | Cycles, puis chaînes amont de 2 sauts, puis virements entrants `y → u` (Cypher) | M1, M2 |
| **E3** | Les k transactions les mieux notées par PGExplainer | M2 |
| **E5** | Groupes d'attributs de la cible : heure, montant, ports, devise, format | M1, M2 |
| **E1+E5** | Règle fixe : k − 1 transactions de E1 et le premier groupe de E5 | M1, M2 |
| **G-structure** | Recherche gloutonne sur des transactions et des unités nommées | M1, M2 |
| **G-complète** | La même, avec en plus des attributs et des absences (relation nouvelle, compte sans passé) | M1, M2 |
| **G\*** | G-complète, arrêtée dès que l'explication seule garde 90 % du score | M1, M2 |

La qualité est mesurée par la fidélité (Fid+, Fid−, J = Fid+ − Fid−, en log-odds), la
fidélité robuste (Zheng et al., ICLR 2024), la justesse (précision, rappel et IoU avec la
partie visible du motif), la taille, la stabilité, la compréhensibilité (par indicateurs) et
le coût. Les définitions sont dans l'[article](article.pdf).

## Installer

Prérequis : Python 3.12 via `uv`, Docker avec Compose, environ 2 Go pour l'environnement
Python et 476 Mo pour le CSV. Les dépendances et `uv.lock` figent la configuration **CPU**
vérifiée ici (PyTorch 2.4.1, PyG 2.6.1, scikit-learn 1.5.1, Neo4j 5.26 Community).

```bash
uv sync --locked --python 3.12
cp .env.example .env            # puis choisir un mot de passe Neo4j local
docker compose up -d
docker compose ps               # attendre l'état « healthy »
uv run --locked python scripts/download_ibm.py
```

Neo4j Browser : <http://localhost:7475> ; connexion Bolt : `bolt://localhost:7688`. Le nom
d'utilisateur est `neo4j` ; le mot de passe est celui de `.env`.

`download_ibm.py` télécharge les transactions et les motifs HI-Small depuis
[Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml)
dans `data/raw/`, et enregistre leur SHA-256 ; une copie déjà vérifiée est réutilisée.

Le fichier `.env`, les données (`data/`) et les résultats (`outputs/`) sont exclus de Git.

## Reproduire les expériences

Chaque étape a son fichier de configuration et écrit dans `outputs/`. **L'ordre compte** :
les itérations relisent les sorties des précédentes.

Les temps indiqués sont des ordres de grandeur sur CPU (Apple Silicon). Multi-GIN donne des
résultats identiques d'une exécution à l'autre sur une même machine, mais pas d'une machine à
l'autre : les chiffres peuvent donc différer légèrement de ceux de l'article. Les
configurations des itérations 4 à 7 désignent les modèles expliqués (M2 graine 43, M1
graine 42), choisis sur l'AP de validation.

### 1. Données (fenêtre du week-end, protocole strict)

```bash
uv run --locked python scripts/prepare.py --config configs/iter2.yaml       # ~1 min 30
uv run --locked python scripts/descriptors.py --config configs/iter2.yaml   # étude des descripteurs
```

`prepare.py` lit la source complète pour sélectionner la fenêtre, l'importe dans Neo4j,
vérifie le réimport et l'aller-retour, puis crée les graphes PyG.

### 2. Prédiction (M0, M1, M2)

```bash
uv run --locked python scripts/features.py --config configs/iter3.yaml      # descripteurs, ~9 min
uv run --locked python scripts/rules.py --config configs/iter3.yaml         # M0
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml     # M1
for seed in 42 43 44; do
  uv run --locked python scripts/train.py --config configs/iter3.yaml --seed $seed  # M2, ~7 min
done
uv run --locked python scripts/compare_models.py --config configs/iter3.yaml
```

La règle M0 retenue est écrite comme une requête Cypher autonome dans
`outputs/iter3/m0/rules/rules.cypher` (paramètres `$ids`, `$dataset`, `$cap`).

### 3. Explications de référence

```bash
uv run --locked python scripts/explain_strategies.py --config configs/iter4.yaml
uv run --locked python scripts/explanation_report.py --config configs/iter4.yaml
```

- `explain_strategies.py` explique les 143 blanchiments du test et 50 fausses alertes par
  modèle, avec E0, E1, E2, E3 et E5.
- Il contrôle que les sélections et les descripteurs Cypher sont égaux à leur recalcul
  Python, que le masque identité redonne les scores enregistrés et que la justesse calculée
  en Cypher égale celle calculée en Python.
- Les explications sont enregistrées dans Neo4j avec `run: 'iter4'`.

### 4. Explication guidée et budget k

```bash
uv run --locked python scripts/explain_budget.py --config configs/iter5.yaml
uv run --locked python scripts/budget_report.py --config configs/iter5.yaml
```

- k varie : 1, 3, 5, 10 et 20 éléments.
- La méthode guidée (`src/xai_aml/explainers/guided.py`) choisit par une recherche
  gloutonne des unités nommées (`units.py`), des transactions isolées et, pour la variante
  complète, des attributs et des absences.
- Le script vérifie qu'à k = 5, E1, E2 et E3 redonnent les fidélités de l'étape précédente.
- Les explications à k = 5 et G\* sont enregistrées avec `run: 'iter5'`.

### 5. Structure du graphe et règle de guidage

```bash
# 6a : la fenêtre des jours ouvrés, de la préparation aux explications (~2 h)
uv run --locked python scripts/prepare.py --config configs/iter6a.yaml
uv run --locked python scripts/features.py --config configs/iter6a.yaml
uv run --locked python scripts/rules.py --config configs/iter6a.yaml
uv run --locked python scripts/train_gbm.py --config configs/iter6a.yaml
for seed in 42 43 44; do
  uv run --locked python scripts/train.py --config configs/iter6a.yaml --seed $seed
done
uv run --locked python scripts/compare_models.py --config configs/iter6a.yaml
uv run --locked python scripts/explain_budget.py --config configs/iter6a.yaml
uv run --locked python scripts/budget_report.py --config configs/iter6a.yaml
uv run --locked python scripts/structure_report.py --part 6a

# 6b : leurres locaux, modèles figés (~15 min)
uv run --locked python scripts/perturb_structure.py --config configs/iter6b.yaml
uv run --locked python scripts/structure_report.py --part 6b

# 6c : règle de guidage (après les étapes 3, 4 et 6a)
uv run --locked python scripts/guidance_rule.py --config configs/iter6c.yaml
```

- 6a choisit les modèles expliqués sur la seule AP de validation
  (`select: best_validation_ap`).
- 6b ajoute autour de chaque cible des chemins alternatifs ou un témoin de bruit, sans
  toucher les comptes des cibles (`src/xai_aml/decoys.py`). Chaque niveau a sa petite base,
  `<dataset>-6b-<sorte>-<niveau>`, où les leurres portent le label `:Decoy`. L'indicateur
  d'explication non unique y est aussi mesuré.
- 6c apprend deux arbres de profondeur 3 au plus (`src/xai_aml/guidance.py`) : faut-il citer
  la structure ? Voisins ou chemins ?

### 6. Robustesse

```bash
uv run --locked python scripts/robust_fidelity.py --config configs/iter7.yaml     # 7a, ~3 min
uv run --locked python scripts/explain_seeds.py --config configs/iter7.yaml       # 7b, ~5 min
for s in 43 44; do
  uv run --locked python scripts/perturb_structure.py --config configs/iter7c_s$s.yaml  # 7c
done
uv run --locked python scripts/robustness_report.py --config configs/iter7.yaml
```

- 7a : fidélité robuste (α₁ = 0,1, α₂ = 0,9, 50 tirages).
- 7b : les explications refaites avec les autres graines des modèles.
- 7c : deux nouveaux tirages de leurres.
- `robustness_report.py` éprouve les conclusions C1 à C6 et écrit
  `outputs/iter7/robustness.md`.

### Études préliminaires (facultatif)

| Configuration | Rôle | Commande |
|---|---|---|
| `configs/window_study.yaml` | Comparer six fenêtres, sans entraînement | `window_study.py` |
| `configs/iter1.yaml` | Fenêtre retenue et rattachement de la vérité terrain | `prepare.py` |
| `configs/context_study.yaml` | Effet du protocole temporel sur les contextes | `window_study.py` |
| `configs/prototype.yaml` | Premier prototype, protocole rétrospectif | `prepare.py`, `train.py`, `explain.py` |
| `configs/prototype_causal.yaml` | Prototype, protocole strict | `prepare.py`, `train.py`, `explain.py` |

Le prototype porte sur trois heures de données et ne contient que deux positifs de test
admissibles : il sert à comprendre la chaîne, pas à conclure.

```bash
uv run --locked python scripts/prepare.py --config configs/prototype.yaml
uv run --locked python scripts/train.py --config configs/prototype.yaml
uv run --locked python scripts/explain.py --config configs/prototype.yaml
uv run --locked python scripts/explain.py --config configs/prototype.yaml --seed 43
uv run --locked python scripts/compare_explanations.py
```

Le notebook relit ces artefacts sans relancer les entraînements : l'ouvrir avec le noyau
Python de `.venv`, puis exécuter les cellules dans l'ordre.

## Article et figures

```bash
uv run --locked python scripts/paper_figures.py        # écrit docs/figures/
cd docs && tectonic -X compile article.tex             # écrit docs/article.pdf
```

Les figures relisent les résultats de l'étape 4, de 6b et de l'étape 6, sans rien
recalculer.
[`article.pdf`](article.pdf), à la racine, est la version compilée versionnée.

## Vérifications

```bash
uv run --locked pytest -q
uv run --locked ruff check src scripts tests
```

Les 77 tests vérifient notamment l'absence de fuite temporelle, la concordance entre Cypher
et Python et la non-régression. Les tests d'intégration nécessitent Neo4j et ne nettoient que
leurs propres données temporaires. Pour les contrôles indépendants de la base :
`uv run --locked pytest -m "not integration"`.

## Explorer le graphe dans Neo4j

Les requêtes sur les explications supposent que les étapes correspondantes ont été
exécutées.

```cypher
MATCH (e:Explanation)-[:EXPLAINS]->(target:Transaction)
RETURN e.id, target.tx_id, COUNT { (e)-[:INCLUDES]->() } AS taille, e.metrics_json
LIMIT 10;
```

Pour visualiser une explication précise, remplacer l'identifiant ci-dessous par celui
d'un résultat :

```cypher
MATCH (e:Explanation {id: 'IDENTIFIANT_EXPLICATION'})-[:EXPLAINS|INCLUDES]->(t:Transaction)
MATCH (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
RETURN e, t, u, s, r, v;
```

Pour visualiser un motif de blanchiment et ses transactions :

```cypher
MATCH (p:Pattern {type: 'CYCLE'})<-[:IN_PATTERN]-(t:Transaction)
WITH p LIMIT 1
MATCH (p)<-[i:IN_PATTERN]-(t:Transaction), (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
RETURN p, i, t, u, s, r, v;
```

Une transaction de motif `CYCLE` qui ferme un cycle avec des virements antérieurs, dans
l'ordre du temps. C'est le descripteur `cycles_len*` de `src/xai_aml/descriptors.py`.

```cypher
MATCH (:Pattern {type: 'CYCLE'})<-[:IN_PATTERN]-(t:Transaction)
MATCH (u:Account)-[s:SENT]->(t)-[r:TO]->(v:Account)
MATCH c = (v) ((:Account)-[:SENT]->(x:Transaction WHERE x.timestamp < t.timestamp)
               -[:TO]->(:Account)){2,3} (u)
WHERE all(i IN range(0, size(x) - 2) WHERE x[i].timestamp <= x[i + 1].timestamp)
RETURN u, s, t, r, v, c LIMIT 1;
```

Une explication E1 (voisinage immédiat) de M1 pour une transaction de motif `FAN-OUT` :

```cypher
MATCH (e:Explanation {run: 'iter4', model: 'M1', strategy: 'E1'})-[:EXPLAINS]->(t:Transaction)
      -[:IN_PATTERN]->(p:Pattern {type: 'FAN-OUT'})
WITH e, t, p ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e, t, u, s0, r0, v, p, i, x, a, s, r, b;
```

Une explication E2 (chemins temporels) qui retrouve un cycle de blanchiment :

```cypher
MATCH (e:Explanation {run: 'iter4', model: 'M2', strategy: 'E2'})-[:EXPLAINS]->(t:Transaction)
      -[:IN_PATTERN]->(p:Pattern {type: 'CYCLE'})
WHERE EXISTS { (e)-[:INCLUDES]->(:Transaction)-[:IN_PATTERN]->(p) }
WITH e, t, p ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e, t, u, s0, r0, v, p, i, x, a, s, r, b;
```

Justesse par stratégie : part des transactions de l'explication qui appartiennent au motif
de la cible. La requête complète, avec la partie antérieure du motif, est
`CORRECTNESS_QUERY` dans `src/xai_aml/neo4j_store.py`.

```cypher
MATCH (e:Explanation {run: 'iter4'})-[:EXPLAINS]->(t:Transaction)
WHERE EXISTS { (t)-[:IN_PATTERN]->() } AND e.strategy <> 'E5'
WITH e, COUNT { (e)-[:INCLUDES]->() } AS size,
     COUNT { MATCH (e)-[:INCLUDES]->(x:Transaction)
             WHERE EXISTS { (t)-[:IN_PATTERN]->(:Pattern)<-[:IN_PATTERN]-(x) }
             RETURN DISTINCT x } AS hits
WHERE size > 0
RETURN e.model AS modele, e.strategy AS strategie, count(*) AS n,
       round(avg(toFloat(hits) / size), 2) AS precision
ORDER BY modele, strategie;
```

Une explication guidée G\* qui mêle attribut, propriété d'absence et unité nommée. Les
éléments sans transaction sont des propriétés du nœud `Explanation` :

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})-[:EXPLAINS]->(t:Transaction)
WHERE e.attributes IS NOT NULL AND e.absences IS NOT NULL AND EXISTS { (e)-[:INCLUDES]->() }
WITH e, t ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e.units AS unites, e.attributes AS attributs, e.absences AS absences,
       e, t, u, s0, r0, v, i, x, a, s, r, b;
```

Part des explications G\* qui citent le format de paiement, par modèle :

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})
RETURN e.model AS modele, count(*) AS n,
       round(avg(size(coalesce(e.units, []))), 1) AS unites_choisies,
       round(avg(CASE WHEN 'format' IN coalesce(e.attributes, []) THEN 1.0 ELSE 0.0 END), 2)
         AS avec_format
ORDER BY modele;
```

Une explication G-structure qui cite des leurres (6b, chemins à 100 %) :

```cypher
MATCH (e:Explanation {run: 'iter6b-chemins-100', strategy: 'G-structure'})
      -[:INCLUDES]->(:Decoy)
WITH DISTINCT e LIMIT 1
MATCH (e)-[:EXPLAINS]->(t:Transaction), (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e.model AS modele, labels(x) AS etiquettes, e, t, u, s0, r0, v, i, x, a, s, r, b;
```

Part des explications qui citent au moins un leurre, par niveau et par stratégie :

```cypher
MATCH (e:Explanation)
WHERE e.run STARTS WITH 'iter6b-' AND e.strategy IN ['E1', 'E2', 'E3', 'G-structure']
RETURN e.decoy_kind AS sorte, e.decoy_level AS niveau, e.strategy AS strategie,
       round(avg(CASE WHEN EXISTS { (e)-[:INCLUDES]->(:Decoy) } THEN 1.0 ELSE 0.0 END), 2)
         AS cite_un_leurre
ORDER BY sorte, niveau, strategie;
```

Les deux fenêtres comparées (6a) :

```cypher
MATCH (d:Dataset) WHERE d.id IN ['ccc478f125007695', '829eb4632a0644aa']
RETURN d.id AS fenetre,
       COUNT { (t:Transaction {dataset_id: d.id}) } AS transactions,
       COUNT { (a:Account {dataset_id: d.id}) } AS comptes,
       COUNT { (p:Pattern {dataset_id: d.id}) } AS tentatives;
```

## Organisation du dépôt

```text
compose.yaml          Neo4j 5.26 Community
configs/              une configuration YAML par étude
scripts/              un script par étape ; les *_report.py produisent tableaux et figures
src/xai_aml/          code de l'approche
tests/                tests unitaires et d'intégration Neo4j
notebooks/            démonstration finale (`02_demonstration_finale.ipynb`) et prototype (`01_walkthrough.ipynb`)
vendor/multi_gnn/     code IBM réutilisé sans modification
docs/                 journal, article, figures, sujet et consignes
data/, outputs/       données et résultats, non versionnés
```

| Module de `src/xai_aml/` | Rôle |
|---|---|
| `data.py` | Lecture IBM, découpage, contextes, ports stricts |
| `neo4j_store.py` | Schéma, import et export, explications, requête de justesse |
| `patterns.py` | Vérité terrain des motifs |
| `descriptors.py` | Descripteurs du voisinage en Cypher et recalcul Python |
| `rules.py`, `tabular.py`, `model.py` | M0, features de M1, adaptateur Multi-GIN |
| `scorers.py` | Interroger M1 et M2 sur un contexte modifié |
| `explainers/` | E1 et E2 (`cypher.py`), E3 (`pg_explainer.py`), E5 (`attributes.py`), unités et absences (`units.py`), méthode guidée (`guided.py`) |
| `explanation_quality.py`, `evaluation.py` | Mesures de prédiction et d'explication |
| `cohort.py`, `explain_run.py` | Cohorte expliquée et boucle d'explication commune |
| `decoys.py`, `guidance.py` | Leurres et règle de guidage |
| `common.py`, `visualization.py` | Configurations, graines, artefacts et dessins |

## Limites

- **Données** : une seule source, synthétique, et deux périodes de 48 h ; les motifs sont
  tronqués et rien n'est connu avant le début de la fenêtre. Le raccourci ACH est peut-être
  propre au simulateur.
- **Effectifs** : 21 (M2) et 30 (M1) alertes justes analysables, 56 cas pour la justesse,
  5 cycles.
- **Structure** : entre les deux périodes, densité, taille et prévalence changent ensemble ;
  les leurres ne sont placés qu'autour des transactions expliquées.
- **Méthode** : la transaction fictive qui contredit une absence repose sur des choix de
  modélisation ; la compréhensibilité n'est estimée que par des indicateurs.
- **Non réalisé** : LI-Small, variations contrôlées de densité et de taille, explication
  contrefactuelle (E4), verbalisation par un LLM.

## Usage de l'IA

Des outils d'IA générative ont servi à explorer et comprendre l'état de l'art, au
développement (*coding agents* Claude Code, Codex et Gemini) et à la rédaction et mise en page de
l'article. Aucun LLM n'intervient dans l'exécution des modèles ou des explicateurs ; les
expériences ont été lancées à la main et les résultats revus par le groupe. Le détail des
éléments repris, modifiés et rejetés figure dans la déclaration de l'[article](article.pdf).

Le code tiers (Multi-GNN d'IBM, licence Apache 2.0) conserve sa provenance dans
[`vendor/multi_gnn/`](vendor/multi_gnn/UPSTREAM.md).
