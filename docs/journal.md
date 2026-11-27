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

---

## Ne voir que le passé — 27 novembre 2026

**Question.** Quelles informations sont réellement disponibles au moment de prédire une
transaction (§2 du sujet), et que change le fait de s'y restreindre ?

**Audit des entrées du modèle** (fenêtre retenue, lecture seule) :

- **Attributs propres** (montant, devise, format, horodatage) : connus au moment de la
  transaction. L'encodeur est appris sur le train seul.
- **Contexte** : le voisinage à 2 sauts est pris dans tout le graphe visible de la
  partition, transactions postérieures comprises.
- **Ports IBM** : `add_ports()` numérote les voisins d'un compte par ordre de première
  apparition, avec un tri instable.
  - Quand un compte reçoit de plusieurs voisins dans la même minute, leur ordre est
    arbitraire, et il change quand on ajoute des transactions ultérieures : les ports de
    8 086 arêtes de train diffèrent entre le graphe de train et celui de validation.
  - Toutes ces différences sont des égalités de minute.
- **La minute partagée est fréquente chez les illicites.** 47,5 % des positifs et 66,7 % des
  transactions de motif partagent leur minute avec une autre transaction du même compte,
  contre 15,8 % des négatifs.

**Changement.** Seul le protocole temporel change (`data.temporal: strict`) : fenêtre,
attributs, modèle et explicateur restent ceux de l'itération précédente.

- Le contexte est le voisinage à 2 sauts dans le graphe des transactions d'une minute
  **strictement antérieure**, plus la cible (`ContextIndex`).
- La même minute est exclue, faute de pouvoir l'ordonner : l'horodatage est à la minute et
  l'ordre du CSV n'est pas chronologique.
- Les ports sont recalculés avec la même définition, mais sans dépendre de la même minute :
  des voisins apparus dans la même minute partagent un port (`strict_ports`).
- Le mode `retrospective` reste la valeur par défaut. Les exports du prototype régénérés
  sont identiques au bit près, et l'étude des fenêtres donne les mêmes chiffres.
- Tests (`tests/test_temporal.py`) :
  - contextes comparés à une référence brute pour les trois règles ;
  - aucune arête de minute ≥ à celle de la cible ;
  - ports invariants à l'ajout de transactions futures ;
  - ports égaux à ceux d'IBM en l'absence d'égalités ;
  - rejet d'une configuration qui diverge des données préparées.

```bash
uv run --locked python scripts/window_study.py --config configs/context_study.yaml
uv run --locked python scripts/prepare.py --config configs/prototype_causal.yaml
uv run --locked python scripts/train.py --config configs/prototype_causal.yaml
uv run --locked python scripts/explain.py --config configs/prototype_causal.yaml
uv run --locked python scripts/prepare.py --config configs/iter2.yaml
```

**Effet sur les contextes** : fenêtre retenue, 2 sauts, tous les positifs et 300 négatifs
tirés par partition (`outputs/context_study/window_study.json`).

| Partition | Contexte | Taille médiane (+ / −) | Part postérieure (+ / −) | Exclus > 1 000 (+ / −) | Positifs de motif voyant une autre transaction du motif | dont postérieures |
|---|---|---:|---:|---:|---:|---:|
| train | rétrospectif | 10 / 11 | 45 % / 51 % | 11 % / 9 % | 63 % | 50 % |
| train | strict | 4 / 4 | 0 | 8 % / 6 % | 42 % | 0 |
| validation | rétrospectif | 17 / 14 | 15 % / 15 % | 9 % / 8 % | 80 % | 17 % |
| validation | strict | 12 / 12 | 0 | 8 % / 8 % | 75 % | 0 |
| test | rétrospectif | 20 / 15 | 18 % / 14 % | 7 % / 11 % | 70 % | 12 % |
| test | strict | 15 / 12 | 0 | 7 % / 11 % | 65 % | 0 |

La règle `inclusive` (même minute comprise), mesurée pour la sensibilité, est très proche
de la règle stricte : taille médiane 16 / 12 en test, 7 % / 1 % d'arêtes de la même minute.

**Effet sur les ports** (`data/processed/iter2` comparé à `iter1`) :

- Les ports changent pour 6,6 % des transactions de train, 7,2 % de validation et 7,1 % de
  test. Ils ne font que baisser, puisque les égalités prennent le plus petit rang.
- Les positifs sont bien plus touchés : 35 % en train (160 sur 457), 32 % en validation et
  30 % en test. Le port sortant porte l'essentiel des écarts, car un émetteur en éventail
  envoie plusieurs virements dans la même minute.

**Prototype en mode strict** : même fenêtre, mêmes données, même graine que la référence
locale (`outputs/prototype_causal`).

| Mesure | Rétrospectif | Strict |
|---|---:|---:|
| Contextes de train exclus (dont positifs) | 63 (5) | 28 (1) |
| Meilleur epoch | 5 | 1 |
| AP validation, Multi-GIN / régression logistique | 0,0210 / 0,0019 | 0,0181 / 0,0025 |
| AP test, Multi-GIN / régression logistique | 0,0018 / 0,0021 | 0,0006 / 0,0011 |
| Comprehensiveness PG / aléatoire (8 cas de test) | 0,080 / 0,077 | 0,001 / 0,001 |
| Sufficiency gap PG / aléatoire | 0,128 / 0,133 | 0,029 / 0,029 |
| Classe préservée | 7 / 8 | 5 / 8 |

La régression logistique change elle aussi : elle n'utilise pas les ports, mais elle est
apprise sur les contextes admis, qui ne sont plus les mêmes.

**Conclusion.**

- **Le protocole rétrospectif entraînait le modèle sur des contextes qu'il ne verra jamais
  au moment de prédire.** En train, la moitié des arêtes d'un contexte sont postérieures à
  la cible, contre 14 à 18 % en test. La moitié des transactions de motif visibles par un
  positif de train appartiennent à son futur.
- La restriction stricte réduit fortement les contextes de train (médiane de 10 à 4). Elle
  touche peu ceux de test, dont le passé couvre déjà l'essentiel de la fenêtre. Le biais
  entre train et test disparaît.
- **Une explication causale ne peut désigner que la partie antérieure d'un motif.** En test,
  65 % des positifs de motif voient au moins une autre transaction de leur motif dans le
  contexte strict. Pour les autres, seuls les attributs propres ou un contexte hors motif
  peuvent expliquer la prédiction.
- **Le prototype strict ne permet pas de conclure** (2 positifs en test), mais il fonctionne
  de bout en bout. Le modèle y dépend à peine de son contexte : retirer celui-ci ne change
  presque pas la prédiction (comprehensiveness 0,001). Ce point devra être vérifié sur la
  grande fenêtre.

**Jalon J2 atteint** : un test garantit qu'aucune information postérieure n'entre dans les
contextes ni dans les ports, et l'effet est mesuré.

**Décisions.**

- Toutes les itérations suivantes utilisent le protocole strict : `configs/iter2.yaml`,
  dataset `ccc478f125007695`. Ses transactions sont identiques à celles de l'itération 1,
  et l'import Neo4j a pris 70 s.
- Le mode rétrospectif ne sert plus qu'à reproduire les entrées précédentes du journal.
- La justesse d'une explication sera mesurée par rapport à la partie du motif **antérieure à
  la cible et présente dans son contexte**.
- Neo4j contient désormais quatre datasets : prototype et itération 1 en rétrospectif,
  prototype et itération 2 en strict.

---

## Décrire le voisinage local — 27 novembre 2026

**Question.** Le voisinage local d'une transaction, tel qu'il est connu au moment de la
prédiction, diffère-t-il selon la classe et le motif ? Neo4j peut-il le calculer à un coût
raisonnable ?

**Changement.** Aucune modification des données ni du modèle : ajout de mesures.

- `src/xai_aml/descriptors.py` calcule en Cypher, sur les transactions d'une minute
  strictement antérieure à la cible u→v, onze descripteurs répartis en trois familles de
  requêtes :
  - **degrés** : degrés entrant et sortant des deux comptes, contreparties distinctes,
    virements parallèles u→v ;
  - **cycles** : chemins v→…→u de 1 à 3 transactions qui ferment un cycle de longueur 2 à 4
    avec la cible ;
  - **chemins amont** : chemins w→y→u de 2 transactions.
- Les chemins respectent l'ordre du temps et sont écrits avec un *quantified path pattern*.
  Leurs comptages sont plafonnés à 1 000.
- La taille du contexte est celle du modèle (`ContextIndex`, protocole strict).
- Échantillon : tous les positifs et 300 négatifs tirés par partition, soit 1 698
  transactions dont 798 positifs.
- Contrôles :
  - les degrés Cypher sont recalculés en pandas sur tout l'échantillon, et les deux calculs
    sont identiques ;
  - un test d'intégration vérifie chaque descripteur sur un petit graphe écrit à la main
    (cycle ordonné, virement parallèle, transactions de la même minute et postérieures) ;
  - deux exécutions donnent le même résultat.

```bash
uv run --locked python scripts/descriptors.py --config configs/iter2.yaml
```

**Mesures** (`outputs/iter2/descriptors.md`, valeurs médianes sauf les parts) :

| Groupe | n | Degré sortant émetteur | Degré entrant destinataire | Contreparties émetteur / destinataire | Parallèle ≥ 1 | Cycle ≥ 1 | Chemin amont ≥ 1 | Contexte |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Négatifs | 900 | 4 | 2 | 1 / 1 | 81 % | 3 % | 15 % | 8 |
| Positifs hors motif | 347 | 0 | 1 | 0 / 1 | 15 % | 1 % | 3 % | 2 |
| FAN-OUT | 67 | 3 | 0 | 3 / 0 | 4 % | 4 % | 48 % | 10 |
| FAN-IN | 46 | 0 | 4 | 0 / 2 | 9 % | 9 % | 17 % | 13 |
| CYCLE | 45 | 0 | 0 | 0 / 0 | 7 % | 7 % | 51 % | 4 |
| GATHER-SCATTER | 83 | 0 | 2 | 0 / 2 | 5 % | 13 % | 24 % | 11 |
| SCATTER-GATHER | 83 | 2 | 0 | 2 / 0 | 2 % | 2 % | 47 % | 13 |
| STACK | 67 | 0 | 0 | 0 / 0 | 6 % | 4 % | 19 % | 4 |
| BIPARTITE | 43 | 0 | 0 | 0 / 0 | 2 % | 2 % | 5 % | 4 |
| RANDOM | 17 | 0 | 0 | 0 / 0 | 6 % | 18 % | 35 % | 6 |

Aucun comptage de chemins n'atteint le plafond. 23 % des positifs, contre 7 % des négatifs,
n'ont aucun historique : aucun des deux comptes n'a émis ni reçu de transaction avant eux.

**Coût** :

- Temps cumulé pour 1 698 transactions, par lots de 200 :
  - degrés : 1,32 s (0,8 ms par transaction) ;
  - cycles : 0,27 s ;
  - chemins amont : 0,14 s.
- `PROFILE` sur la transaction dont les comptes sont les plus connectés : 684 accès à la
  base pour les degrés, **15 551 pour les cycles**, 950 pour les chemins amont, chaque
  requête en 31 ms au plus.
- `PROFILE` sur un cas médian : 100, 72 et 18 accès.
- Le coût des chemins croît avec le degré des comptes traversés.

**Conclusion.**

- **Le trafic licite est répétitif, le blanchiment crée des relations nouvelles.**
  - 81 % des négatifs ont déjà payé le même destinataire, contre 2 à 9 % des transactions
    de motif.
  - Ce signal dépend de la fenêtre : sans historique avant le 3 septembre, une relation
    ancienne peut paraître nouvelle.
- **Le voisinage causal reflète la forme du motif.**
  - L'émetteur d'un FAN-OUT a déjà envoyé les branches précédentes (médiane 3).
  - Le destinataire d'un FAN-IN a déjà reçu les précédentes (médiane 4).
  - Les motifs en couches (FAN-OUT, CYCLE, SCATTER-GATHER) ont environ une fois sur deux
    un chemin amont, contre 15 % des négatifs.
- **Un cycle est presque invisible au moment de la prédiction.** Seule la transaction qui
  le ferme le voit, et les motifs sont tronqués par la fenêtre : 7 % des transactions CYCLE
  ferment un cycle visible, contre 3 % des négatifs. Une règle M0 fondée sur les cycles
  aura donc un rappel faible. Les cycles restent utiles pour expliquer *a posteriori* la
  transaction qui les ferme.
- Les contextes de CYCLE, STACK et BIPARTITE sont petits (médiane 4) : leurs explications
  par sous-graphe disposeront de peu de candidats.
- Neo4j calcule ces descripteurs à moins d'une milliseconde par transaction et par famille.
  Les étendre aux quelque 155 000 cibles de M1 prendrait environ 3 minutes.

**Décisions.**

- Les descripteurs serviront de variables de ventilation pour les résultats d'explication
  (itération 4) et de règle de guidage (itération 6). Hypothèse à tester : la stratégie
  d'explication la plus fidèle dépend du motif.
- Les degrés, contreparties, virements parallèles et chemins amont forment la base des
  features Cypher de M1. M0 s'appuiera d'abord sur les degrés et les relations nouvelles,
  les cycles seulement en complément.
- La projection `(:Account)-[:PAID]->(:Account)` reste inutile : les chemins de longueur 3
  s'écrivent directement sur `SENT` / `TO` à un coût faible.
