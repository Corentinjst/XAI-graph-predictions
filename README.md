# XAI graph predictions — premier prototype

Prototype M2 IASD : **IBM AMLworld → Neo4j → Multi-GIN → PGExplainer**.
Le premier objectif est de comprendre et vérifier la chaîne sur un petit extrait.
Les résultats actuels ne constituent pas une reproduction des performances du papier IBM.

- [Cadrage scientifique et architecture](docs/cadrage.md)
- [Comprendre le code étape par étape](docs/premier_prototype.md)
- [Notebook de lecture guidée](notebooks/01_walkthrough.ipynb)
- [Résultats et limites de la première exécution](docs/resultats_prototype.md)
- [Sources IBM réutilisées et adaptations](vendor/multi_gnn/UPSTREAM.md)

## Installer et démarrer

Prérequis : Python 3.12 via `uv`, Docker avec Compose, environ 2 Go pour
l'environnement Python, 476 Mo pour le CSV et un service Neo4j local.
Les dépendances et `uv.lock` figent la configuration **CPU** vérifiée ici.

```bash
uv sync --locked --python 3.12
```

Créer `.env` à partir de `.env.example` et y choisir un mot de passe local.
Le fichier `.env`, les données et les résultats volumineux sont exclus de Git.

```bash
docker compose up -d
docker compose ps
```

Neo4j Browser : <http://localhost:7475> ; connexion Bolt : `bolt://localhost:7688`.
Le nom d'utilisateur est `neo4j` ; le mot de passe est celui de `.env`.

## Exécuter les trois étapes

Les scripts `prepare.py`, `train.py` et `explain.py` acceptent `--config configs/prototype.yaml`. Le téléchargement vérifie
la présence d'un CSV IBM et enregistre son SHA-256 ; une copie déjà vérifiée est réutilisée.

```bash
uv run --locked python scripts/download_ibm.py
uv run --locked python scripts/prepare.py
uv run --locked python scripts/train.py
uv run --locked python scripts/explain.py
```

1. **`prepare.py`** lit la source complète pour sélectionner une fenêtre chronologique,
   importe ses transactions dans Neo4j, vérifie le réimport et l'aller-retour, puis crée
   les graphes PyG. Les relations parallèles sont conservées.
2. **`train.py`** entraîne le modèle IBM et une régression logistique de référence.
   Le meilleur epoch est choisi sur la validation ; le test est évalué ensuite.
3. **`explain.py`** fige le détecteur, entraîne PGExplainer sur des contextes de train
   et examine des cas de validation/test. Les explications et leur provenance sont
   enregistrées en JSON, en images et dans Neo4j.

Les sorties sont dans `data/processed/` et `outputs/prototype/`. Le notebook utilise
ces artefacts sans relancer les entraînements : l'ouvrir dans VS Code avec le noyau
Python de `.venv`, puis exécuter les cellules dans l'ordre.

Une seconde graine de PGExplainer permet de mesurer la stabilité sur **le même**
modèle et les mêmes transactions :

```bash
uv run --locked python scripts/explain.py --seed 43
uv run --locked python scripts/compare_explanations.py
```

## Protocole temporel

`data.temporal` fixe ce que le modèle peut connaître au moment de prédire une transaction.

- **`retrospective`** (valeur par défaut, prototype et itération 1) : tout le graphe visible
  de la partition, y compris les transactions postérieures.
- **`strict`** : seulement les transactions d'une minute strictement antérieure. Les
  virements de la même minute sont ignorés, pour deux raisons :
  - l'horodatage IBM est à la minute ;
  - l'ordre du CSV n'est pas chronologique.

  Les ports IBM sont recalculés selon la même règle.

Les données préparées enregistrent leur protocole. `train.py` et `explain.py` refusent une
configuration qui ne suit pas le même.

## Études et configurations

`docs/journal.md` décrit chaque étape de la démarche. Chaque configuration se relance avec
les commandes indiquées (`--config <fichier>`). `download_ibm.py` télécharge aussi
`HI-Small_Patterns.txt`, la vérité terrain des motifs de blanchiment.

| Configuration | Rôle | Scripts |
|---|---|---|
| `configs/prototype.yaml` | Prototype, protocole rétrospectif | `prepare.py`, `train.py`, `explain.py` |
| `configs/window_study.yaml` | Comparer six fenêtres, sans entraînement | `window_study.py` |
| `configs/iter1.yaml` | Fenêtre retenue (3 au 5 septembre) et vérité terrain | `prepare.py` |
| `configs/context_study.yaml` | Effet du protocole temporel sur les contextes | `window_study.py` |
| `configs/prototype_causal.yaml` | Prototype, protocole strict | `prepare.py`, `train.py`, `explain.py` |
| `configs/iter2.yaml` | Fenêtre retenue, protocole strict ; descripteurs du voisinage local calculés en Cypher | `prepare.py`, `descriptors.py` |
| `configs/iter3.yaml` | Modèles de prédiction M0, M1 et M2 sur les données de `iter2`, trois graines | voir ci-dessous |
| `configs/iter4.yaml` | Explications E0 à E5 de M1 et M2, fidélité, justesse et stabilité | voir ci-dessous |
| `configs/iter5.yaml` | Explication guidée (unités nommées, attributs, absences) et budget k | voir ci-dessous |
| `configs/iter6a.yaml` | Toute la chaîne rejouée sur la fenêtre des jours ouvrés (5 au 7 septembre) | voir ci-dessous |
| `configs/iter6b.yaml` | Leurres locaux autour des cibles, modèles figés ; redondance des explications | voir ci-dessous |
| `configs/iter6c.yaml` | Règle de guidage apprise sur les descripteurs locaux | voir ci-dessous |
| `configs/iter7.yaml` | Robustesse : fidélité robuste (7a) et autres graines des modèles (7b) | voir ci-dessous |
| `configs/iter7c_s43.yaml`, `configs/iter7c_s44.yaml` | Robustesse : nouveaux tirages des leurres de 6b (7c) | voir ci-dessous |

Itération 3, après `prepare.py --config configs/iter2.yaml` :

```bash
uv run --locked python scripts/features.py --config configs/iter3.yaml   # descripteurs Cypher
uv run --locked python scripts/rules.py --config configs/iter3.yaml      # M0, règles
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml  # M1, boosting
for seed in 42 43 44; do
  uv run --locked python scripts/train.py --config configs/iter3.yaml --seed $seed  # M2
done
uv run --locked python scripts/compare_models.py --config configs/iter3.yaml
```

La règle M0 retenue est écrite comme une requête Cypher autonome dans
`outputs/iter3/m0/rules/rules.cypher` (paramètres `$ids`, `$dataset`, `$cap`).

Itération 4, après l'itération 3 (`train_gbm.py` enregistre aussi le modèle M1) :

```bash
uv run --locked python scripts/explain_strategies.py --config configs/iter4.yaml  # explications
uv run --locked python scripts/explanation_report.py --config configs/iter4.yaml  # tableaux
```

- `explain_strategies.py` explique les 143 blanchiments du test et 50 fausses alertes par
  modèle, avec cinq stratégies :
  - E0, tirage aléatoire ;
  - E1, voisinage, et E2, chemins temporels, extraits en Cypher
    (`src/xai_aml/explainers/cypher.py`) ;
  - E3, PGExplainer (M2 seulement) ;
  - E5, attributs de la cible.
- Le script contrôle que :
  - les sélections Cypher sont égales à leur recalcul Python ;
  - les descripteurs recalculés en Python sont égaux à ceux de Cypher ;
  - le masque identité redonne les scores enregistrés ;
  - la justesse calculée en Cypher est égale à celle calculée en Python.
- Les explications sont enregistrées dans Neo4j, avec les propriétés `run: 'iter4'`,
  `model` et `strategy`.

Itération 5, après l'itération 4 :

```bash
uv run --locked python scripts/explain_budget.py --config configs/iter5.yaml  # budgets et guidage
uv run --locked python scripts/budget_report.py --config configs/iter5.yaml   # tableaux et figures
```

- `explain_budget.py` reprend la cohorte de l'itération 4 et fait varier le budget k
  (1, 3, 5, 10, 20 éléments).
- Un élément est une transaction, un groupe d'attributs de la cible ou une propriété
  d'absence (relation nouvelle, émetteur ou destinataire sans passé). Une absence est
  contredite par une transaction antérieure fictive.
- La méthode guidée (`src/xai_aml/explainers/guided.py`) choisit par une recherche
  gloutonne :
  - des unités nommées, extraites en Cypher (`src/xai_aml/explainers/units.py`) :
    éventails, virements reçus ou émis, parallèles, cycles, chaînes amont ;
  - des transactions isolées ;
  - pour la variante complète, des attributs et des absences.
- Le script vérifie qu'à k = 5, E1, E2 et E3 redonnent les fidélités de l'itération 4.
- Les explications à k = 5 et G* sont enregistrées avec `run: 'iter5'`, et les propriétés
  `units`, `attributes` et `absences`.
- `budget_report.py` écrit les tableaux (`outputs/iter5/explanations.md`) et les figures
  de l'article (`outputs/iter5/figures/`).

Itération 6, trois tâches indépendantes. La boucle d'explication est commune
(`src/xai_aml/explain_run.py`).

```bash
# 6a : la fenêtre des jours ouvrés, de la préparation aux explications (environ 2 h)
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
uv run --locked python scripts/structure_report.py --part 6a   # comparaison des fenêtres

# 6b : leurres locaux, modèles de l'itération 5 figés (environ 15 min)
uv run --locked python scripts/perturb_structure.py --config configs/iter6b.yaml
uv run --locked python scripts/structure_report.py --part 6b

# 6c : règle de guidage (après les itérations 4, 5 et 6a)
uv run --locked python scripts/guidance_rule.py --config configs/iter6c.yaml
```

- 6a choisit les modèles expliqués sur la seule AP de validation (`select:
  best_validation_ap`).
- 6b ajoute, autour de chaque cible, des chemins alternatifs (chaînes amont, cycles) ou un
  témoin de bruit, sans toucher les comptes des cibles (`src/xai_aml/decoys.py`).
  - Chaque niveau a sa petite base Neo4j, `<dataset>-6b-<sorte>-<niveau>`, où les leurres
    portent l'étiquette `:Decoy`.
  - Le script vérifie qu'au niveau 0, cette base redonne les descripteurs de la base
    complète et les explications de l'itération 5.
  - La redondance : `redundancy_check` cherche une seconde explication disjointe de
    G-structure.
- 6c apprend deux arbres de profondeur 3 au plus (`src/xai_aml/guidance.py`) :
  - citer la structure ? (le contexte incrimine-t-il ?) ;
  - voisins ou chemins ?

Itération 7, robustesse des conclusions (après les itérations 5 et 6) :

```bash
uv run --locked python scripts/robust_fidelity.py --config configs/iter7.yaml     # 7a, ~3 min
uv run --locked python scripts/explain_seeds.py --config configs/iter7.yaml       # 7b, ~5 min
for s in 43 44; do
  uv run --locked python scripts/perturb_structure.py --config configs/iter7c_s$s.yaml  # 7c
done
uv run --locked python scripts/robustness_report.py --config configs/iter7.yaml
```

- 7a : `robust_fidelity` (`src/xai_aml/explanation_quality.py`) suit Zheng et al.
  (ICLR 2024).
  - Chaque élément de l'explication est défait avec la probabilité α₁ = 0,1.
  - Chaque autre transaction est gardée avec la probabilité α₂ = 0,9.
  - Le script vérifie d'abord que la fidélité classique recalculée égale celle de
    l'itération 5.
- 7b : les explications de l'itération 5 refaites pour les autres graines des modèles.
- 7c : deux nouveaux tirages de leurres, dans les petites bases `<dataset>-7c-s43-…` et
  `<dataset>-7c-s44-…`.
- `robustness_report.py` éprouve les conclusions C1 à C6 et écrit
  `outputs/iter7/robustness.md`.

## Vérifications

```bash
uv run --locked pytest -q
uv run --locked ruff check src scripts tests
```

Les tests d'intégration nécessitent Neo4j et ne nettoient que leurs propres données
temporaires. Pour les contrôles indépendants de la base : `uv run --locked pytest -m "not integration"`.

## Lire le graphe et les explications dans Neo4j

Schéma du Property Graph (détaillé dans `src/xai_aml/neo4j_store.py`) :

```text
(:Account)-[:HELD_AT]->(:Bank)
(:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
(:Transaction)-[:IN_PATTERN {line}]->(:Pattern)            vérité terrain IBM
(:Explanation)-[:EXPLAINS]->(:Transaction)                  transaction expliquée
(:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)    transactions retenues
```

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

Une explication guidée G* (itération 5) qui mêle attribut, propriété d'absence et unité
nommée. Les éléments sans transaction sont des propriétés du nœud `Explanation` :

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})-[:EXPLAINS]->(t:Transaction)
WHERE e.attributes IS NOT NULL AND e.absences IS NOT NULL AND EXISTS { (e)-[:INCLUDES]->() }
WITH e, t ORDER BY t.tx_id LIMIT 1
MATCH (u:Account)-[s0:SENT]->(t)-[r0:TO]->(v:Account)
MATCH (e)-[i:INCLUDES]->(x:Transaction), (a:Account)-[s:SENT]->(x)-[r:TO]->(b:Account)
RETURN e.units AS unites, e.attributes AS attributs, e.absences AS absences,
       e, t, u, s0, r0, v, i, x, a, s, r, b;
```

Part des explications G* qui citent le format de paiement, par modèle :

```cypher
MATCH (e:Explanation {run: 'iter5', strategy: 'G*'})
RETURN e.model AS modele, count(*) AS n,
       round(avg(size(coalesce(e.units, []))), 1) AS unites_choisies,
       round(avg(CASE WHEN 'format' IN coalesce(e.attributes, []) THEN 1.0 ELSE 0.0 END), 2)
         AS avec_format
ORDER BY modele;
```

Une explication G-structure qui cite des leurres (itération 6b, chemins à 100 %) :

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

Les deux fenêtres comparées (itération 6a) :

```cypher
MATCH (d:Dataset) WHERE d.id IN ['ccc478f125007695', '829eb4632a0644aa']
RETURN d.id AS fenetre,
       COUNT { (t:Transaction {dataset_id: d.id}) } AS transactions,
       COUNT { (a:Account {dataset_id: d.id}) } AS comptes,
       COUNT { (p:Pattern {dataset_id: d.id}) } AS tentatives;
```

## Périmètre et suite

La fenêtre initiale contient 100 560 transactions. Les contextes à deux sauts dépassant
1 000 arêtes sont exclus et comptabilisés ; le test admissible ne contient que deux
transactions positives. Les scores ne sont pas calibrés, notamment parce que les
négatifs sont sous-échantillonnés en entraînement.

Le masque de PGExplainer agit sur les **messages**, dans les deux directions, à
attributs et ports fixes. La transaction cible reste présente. Une explication de
contexte vide peut être pertinente si la prédiction dépend des seuls attributs propres.

MAGE et GNNShap restent des extensions prévues, après examen de ce prototype.
Le passage à Kaggle/GPU nécessitera une installation de PyTorch compatible CUDA ;
le verrouillage CPU actuel privilégie la reproductibilité locale.

Recherche et développement assistés par IA ; provenance du code tiers conservée.
