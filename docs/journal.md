# Journal de recherche

Une entrée par itération : question, changement, mesures, conclusion, décision.
Les chiffres proviennent des fichiers JSON indiqués et peuvent être régénérés
par les commandes listées.

---

## Référence locale du prototype — 27 novembre 2026

**Question.** Les résultats du prototype (`docs/resultats_prototype.md`) se
reproduisent-ils sur une autre machine ?

**Changement.** Aucun : code et configuration `configs/prototype.yaml` inchangés.
Machine : macOS (Apple Silicon), CPU, Python 3.12, torch 2.4.1, PyG 2.6.1.

```bash
uv run --locked python scripts/prepare.py
uv run --locked python scripts/train.py
uv run --locked python scripts/explain.py
uv run --locked python scripts/explain.py --seed 43
uv run --locked python scripts/compare_explanations.py
```

**Mesures.** Données identiques : même SHA-256 source, dataset `de0b7a910a68a772`,
100 560 transactions, 31 illicites (23 / 5 / 3). Les 12 tests et Ruff passent.

| Mesure (`training.json`) | Documenté | Reproduit |
|---|---:|---:|
| Meilleur epoch | 5 | 5 |
| AP validation, Multi-GIN | 0,01881 | 0,02100 |
| AP test, Multi-GIN | 0,00200 | 0,00180 |
| AP validation, régression logistique | 0,00186 | 0,00186 |
| AP test, régression logistique | 0,00212 | 0,00212 |

| Moyenne des 8 cas de test (`pg_seed42`, `pg_seed43`) | Documenté | Reproduit |
|---|---:|---:|
| Sufficiency gap PG (42 / 43) | 0,061 / 0,050 | 0,128 / 0,128 |
| Sufficiency gap aléatoire | 0,059 | 0,133 |
| Comprehensiveness PG (42 / 43) | 0,100 / 0,099 | 0,080 / 0,080 |
| Comprehensiveness aléatoire | 0,096 | 0,077 |
| Classe préservée | 7 / 8 | 7 / 8 |
| Jaccard entre graines (cas non triviaux) | 0,667 | 0,944 |

**Conclusion.**

- Deux entraînements successifs sur la même machine donnent un historique
  identique : l'exécution est **déterministe sur une plateforme donnée**.
- Elle ne l'est **pas d'une plateforme à l'autre** : la référence logistique est
  identique, mais Multi-GIN diffère, et les cas expliqués aussi, puisqu'ils
  dépendent de ses scores.
- Les conclusions qualitatives tiennent : Multi-GIN ne dépasse pas la référence
  en test, et PGExplainer ne se distingue pas d'une sélection aléatoire de même
  taille.
- La stabilité entre graines dépend fortement du détecteur expliqué (Jaccard de
  0,667 contre 0,944).

**Décision.** Désormais, tous les chiffres rapportés viendront de la même
machine, avec sa description. Les résultats documentés le 15 novembre restent la
trace de la première exécution. L'obstacle principal reste le nombre de positifs
(2 en test) : c'est l'objet de l'itération suivante.

---

## Des données suffisantes pour conclure — 27 novembre 2026

**Question.** Quelle fenêtre fournit assez de positifs, par partition et par motif,
sans dégrader la couverture des contextes ni dépasser ce que le CPU peut traiter ?
Peut-on relier la vérité terrain des motifs aux transactions ?

**Changement.** Seules les données changent ; modèle, entraînement et explicateur
restent ceux du prototype.

- `HI-Small_Patterns.txt` est téléchargé avec son empreinte, lu par
  `src/xai_aml/patterns.py` et rattaché aux transactions par égalité exacte de
  toutes les colonnes IBM sauf le label.
- Chaque tentative présente dans la fenêtre devient un nœud
  `(:Pattern {id, type, detail, tx_ids, lines_total, lines_matched, complete})`.
  Ces nœuds sont stockés à part des transactions : la vérité terrain n'entre jamais
  dans les attributs, ce que vérifie un test.
- `scripts/window_study.py` compare six fenêtres sans entraînement. Pour chaque
  partition, la couverture est mesurée sur tous les positifs et sur 300 négatifs tirés.

```bash
uv run --locked python scripts/download_ibm.py
uv run --locked python scripts/window_study.py
uv run --locked python scripts/prepare.py --config configs/iter1.yaml
```

**Vérité terrain.** Sur toute la source, les **3 209 lignes de motif** se rattachent
chacune à une transaction unique : aucune ligne ambiguë ou introuvable, aucune
rattachée à une transaction licite. Les 5 177 positifs se répartissent en 3 209
transactions de motif et **1 968 hors motif** (38 %), qui ne pourront être évalués
que par la fidélité. Le fichier contient 370 tentatives de 8 types. Leur durée
médiane est de **75 h**, et 65 % durent plus de 48 h.

**Fenêtres** (`outputs/window_study/window_study.md`, plafond de 1 000 arêtes) :

| Fenêtre | Transactions | Positifs (train / val / test) | Positifs test exclus | Négatifs test exclus | Motifs en test |
|---|---:|---:|---:|---:|---:|
| Prototype, 1er sept. 01 h–04 h | 100 560 | 23 / 5 / 3 | 33 % | 7 % | 2 / 8 |
| 1er sept., 12 h | 401 626 | 81 / 38 / 21 | 33 % | 11 % | 6 / 8 |
| 1er sept., 24 h | 816 113 | 175 / 72 / 69 | 39 % | 17 % | 5 / 8 |
| 1er–3 sept., 48 h | 1 547 534 | 370 / 195 / 151 | 33 % | 28 % | 8 / 8 |
| **3–5 sept. (week-end), 48 h** | **414 812** | **457 / 188 / 153** | **7 %** | **15 %** | **8 / 8** |
| 5–7 sept., 48 h | 964 739 | 548 / 245 / 209 | 26 % | 21 % | 8 / 8 |

La ligne « Prototype » reproduit exactement les comptes de la première exécution :
23 / 5 / 3 positifs, 5 positifs de train et 1 positif de test exclus. Elle sert de
contrôle du script.

**Conclusion.**

- **La position de la fenêtre compte autant que sa durée.** Le 1er septembre
  concentre beaucoup de trafic légitime (1 sur 3 460 transactions est illicite). Le
  week-end en a moins (1 sur 520).
- **Le plafond de contexte crée un biais de couverture contre les positifs** dans
  les fenêtres du 1er septembre : 33 à 39 % des positifs de test sont exclus, contre
  7 à 28 % des négatifs. Les comptes illicites y touchent des comptes très connectés.
  Dans la fenêtre du week-end, la tendance s'inverse (7 % contre 15 %).
- La fenêtre du week-end offre le meilleur compromis : 153 positifs en test, dont 98
  de motif, les 8 types représentés, et un volume comparable à une fenêtre de 12 h.
  En test, par type : FAN-OUT 16, FAN-IN 12, CYCLE 10, GATHER-SCATTER 20,
  SCATTER-GATHER 20, STACK 9, BIPARTITE 9, RANDOM 2.
- **Les motifs sont presque toujours tronqués par la fenêtre** : seules 14 des 124
  tentatives présentes y sont entières. La justesse d'une explication devra donc
  être mesurée par rapport à la partie *visible* du motif.

**Jalon J1 atteint** : au moins 50 positifs en test, et plusieurs motifs.

**Décisions.**

- Fenêtre retenue : `configs/iter1.yaml`, du 3 septembre 00 h au 5 septembre 00 h.
  Découpage 60 / 20 / 20 : train jusqu'au 4 septembre 04 h 48, validation jusqu'à
  14 h 24. Dataset `18d1de0fbc0c4389`, 162 388 comptes, 27 attributs (les catégories
  observées en train diffèrent de celles du prototype). Import et vérification
  Neo4j : environ 1 min 30.
- Plafond de contexte conservé à 1 000 arêtes, pour ne changer qu'une chose à la fois.
- Analyses par motif : STACK, BIPARTITE et RANDOM ont moins de 10 positifs en test.
  Ils seront aussi rapportés en groupes « locaux » (FAN-IN, FAN-OUT) et « longs »
  (les autres).
- Limites à documenter :
  - comportement propre au week-end, avec moins de trafic légitime ;
  - absence d'historique avant le 3 septembre ;
  - motifs partiels.
- Point de vigilance pour la suite : `train.py` évalue toutes les cibles de
  validation et de test, soit environ 77 000 contextes chacune, contre 16 000 dans
  le prototype.

---

## Les transactions deviennent des nœuds — 27 novembre 2026

**Origine.** Le plan a été relu à la lumière des consignes du sujet 5 et des consignes
générales. Cinq écarts ont été relevés :

1. Neo4j ne servait qu'au stockage, alors que le sujet demande un Property Graph pensé
   pour les requêtes (§2).
2. Le contexte d'une transaction contient des transactions postérieures, ce que le §2
   demande explicitement d'éviter.
3. La stabilité sous petite perturbation des données n'était pas prévue dans la
   première expérimentation (§6).
4. Les explications par propriétés n'étaient qu'une option, alors que le §4 les cite.
5. La variation de structure (§7) et l'approche proposée arrivaient en fin de
   calendrier.

Le plan a été réordonné en conséquence. Cette entrée traite le premier point. Le
second fera l'objet de la suivante.

**Question.** Comment représenter une transaction pour qu'une explication et un motif
de blanchiment soient des objets du graphe, et pas seulement des listes
d'identifiants ?

**Changement.** Seul le stockage change : les données, les attributs, le modèle et
l'explicateur restent identiques.

- Avant : `(:Account)-[:TRANSACTION]->(:Account)`. Une relation ne pouvant pas en
  viser une autre, `:Pattern` et `:Explanation` gardaient des listes `tx_ids`.
- Après, schéma du cadrage :

  ```text
  (:Account)-[:HELD_AT]->(:Bank)
  (:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
  (:Transaction)-[:IN_PATTERN {line}]->(:Pattern)
  (:Explanation)-[:EXPLAINS]->(:Transaction)
  (:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)
  ```

- Contraintes d'unicité sur `(dataset_id, id)` pour chaque type de nœud. Index sur
  `(dataset_id, timestamp)` et `(dataset_id, split)` des transactions.
- L'export vers PyG reconstruit les banques et les comptes à partir de la structure
  (`SENT`, `TO`) et non plus de propriétés recopiées. L'aller-retour vérifie donc aussi
  le graphe.

**Mesures.**

- Les deux fenêtres ont été supprimées puis réimportées. Les exports d'apprentissage
  sont **identiques au bit près** : transactions, manifestes, encodeur, motifs et
  tenseurs des trois partitions.
- Les explications PGExplainer du prototype, régénérées pour les graines 42 et 43,
  sont identiques à celles de l'entrée précédente, hors temps de calcul.
- Durée d'import et de vérification de la fenêtre retenue : 70 s, sans changement.
- Graphe des deux fenêtres : 515 372 nœuds `:Transaction`, 245 392 `:Account`,
  7 247 `:Bank`, 124 `:Pattern` et 48 `:Explanation`.

**Conclusion.** Le modèle de graphe change sans effet sur les données d'apprentissage.
Comparer une explication à son motif devient une requête sur le graphe : on suit
`INCLUDES` et `IN_PATTERN` jusqu'aux mêmes nœuds `:Transaction`.

**Décision.** Ce schéma sert désormais de base aux règles Cypher, aux features et aux
explications. La projection `(:Account)-[:PAID]->(:Account)` du cadrage, utile aux
chemins et aux cycles, ne sera ajoutée que si les requêtes de chemins l'exigent.
