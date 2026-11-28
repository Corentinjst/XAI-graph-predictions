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

---

## Prédire, du plus simple au plus complexe — 28 novembre 2026

**Question.** Les modèles apprennent-ils assez pour que leurs explications portent sur un
comportement réellement appris (§3, H1) ? Le graphe apporte-t-il quelque chose par rapport
aux attributs seuls ? M2 utilise-t-il son contexte ? Sur le prototype strict, retirer le
contexte ne changeait presque rien.

**Changement.** Les données (`iter2`, protocole strict) et la configuration de M2 sont
inchangées. Seuls les modèles varient.

- **Même échantillon d'apprentissage pour tous** (`training_selection`) : les 457 positifs
  de train et 1 024 négatifs tirés par graine (42, 43, 44). M2 en écarte en plus les
  contextes de plus de 1 000 arêtes, dont 36 positifs.
- **M0** : cinq règles sur les descripteurs Cypher (éventail sortant ≥ d1, éventail
  entrant ≥ d2, relation nouvelle, chaîne amont, cycle). Le score est le nombre de règles
  déclenchées.
  - Les seuils d1 = d2 = 5 sont choisis par l'AP de validation.
  - La règle finale est une requête Cypher autonome (`outputs/iter3/m0/rules/rules.cypher`).
    Exécutée dans Neo4j sur les 77 397 cibles de test, elle redonne exactement les scores
    calculés en Python.
- **M1** : `HistGradientBoostingClassifier` aux paramètres par défaut, en deux variantes :
  - attributs propres seuls (25 features) ;
  - attributs, ports stricts et 13 descripteurs Cypher (40 features).

  Les descripteurs incluent deux nouveaux, de récence : minutes depuis la dernière
  transaction antérieure de chaque compte. Les montants agrégés sont écartés, car ils
  mélangeraient des devises.
- **M2** : Multi-GIN, configuration du prototype.
  - Les contextes de validation et de test sont reconstruits par lots, pour ne pas garder
    154 000 contextes en mémoire. Le prototype régénéré est identique au bit près.
  - Diagnostic « cible seule » : le même modèle prédit avec tous les messages du contexte
    masqués, sauf ceux de la cible.
- **Évaluation** (`compare_models.py`) :
  - ensemble commun : les cibles dont M2 construit le contexte, soit 66 804 en validation et
    67 102 en test, dont 143 positifs (prévalence 0,21 %) ;
  - seuil choisi sur la validation (F1 maximal) puis appliqué au test ;
  - moyenne ± écart-type sur les graines.

```bash
uv run --locked python scripts/features.py --config configs/iter3.yaml
uv run --locked python scripts/rules.py --config configs/iter3.yaml
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml
for seed in 42 43 44; do uv run --locked python scripts/train.py --config configs/iter3.yaml --seed $seed; done
uv run --locked python scripts/compare_models.py --config configs/iter3.yaml
```

**Mesures** (`outputs/iter3/models.md`, test sauf la première colonne) :

| Modèle | AP validation | AP test | F1 | Précision | Rappel | Rappel à précision ≥ 0,2 |
|---|---:|---:|---:|---:|---:|---:|
| Aléatoire | 0,003 | 0,002 | 0,005 | 0,003 | — | 0 |
| M0 règles | 0,020 | 0,029 | 0,136 | 0,122 | 0,154 | 0,007 |
| Régression logistique, attributs | 0,024 ± 0,000 | 0,022 ± 0,000 | 0,050 | 0,026 | 0,459 | 0 |
| M1, attributs | 0,035 ± 0,002 | 0,028 ± 0,001 | 0,069 | 0,042 | 0,245 | 0 |
| **M1, attributs + graphe** | 0,146 ± 0,063 | **0,111 ± 0,058** | 0,155 ± 0,094 | 0,173 | 0,193 | 0,091 |
| **M2 Multi-GIN** | 0,104 ± 0,036 | **0,075 ± 0,018** | 0,133 ± 0,034 | 0,104 | 0,207 | 0,040 |
| M2, cible seule | 0,025 ± 0,004 | 0,028 ± 0,006 | 0,051 | 0,029 | 0,319 | 0,002 |

Pour le tirage aléatoire, le seuil de validation varie d'une graine à l'autre, de 431 à
52 598 alertes. Son rappel n'a donc pas de sens.

AP de test par groupe : les positifs du groupe contre tous les négatifs.

| Modèle | Tous (143) | Locaux : FAN-IN, FAN-OUT (27) | Longs (67) | Hors motif (49) |
|---|---:|---:|---:|---:|
| M0 règles | 0,029 | 0,013 | 0,024 | 0,003 |
| M1, attributs | 0,028 | 0,012 | 0,016 | 0,005 |
| M1, attributs + graphe | 0,111 | 0,069 | 0,081 | 0,017 |
| M2 Multi-GIN | 0,075 | 0,044 | 0,051 | 0,014 |
| M2, cible seule | 0,028 | 0,014 | 0,017 | 0,005 |

Le détail par type est dans `models.md`. Il compte 9 à 20 positifs par type, et les écarts
entre graines y sont du même ordre que les moyennes.

**Règles M0** (taux de déclenchement en test, positifs / négatifs) :

| Règle | Positifs | Négatifs |
|---|---:|---:|
| Relation nouvelle | 91 % | 5 % |
| Chaîne amont | 34 % | 16 % |
| Éventail entrant ≥ 5 | 14 % | 3 % |
| Cycle | 9 % | 2 % |
| Éventail sortant ≥ 5 | 13 % | 14 % |

Le seuil de validation (au moins 3 règles) donne 180 alertes en test.

**Coût.**

- **Descripteurs Cypher** des 414 812 transactions : 537 s, réparties en :
  - degrés : 0,70 ms par transaction ;
  - récence : 0,55 ms ;
  - cycles et chemins amont : 0,04 ms à eux deux.
- Ces temps ont été mesurés pendant les entraînements de M2. Pour les degrés, le coût par
  transaction reste proche de celui mesuré sans charge à l'itération 2 (0,78 ms).
- Le compte le plus actif (14 880 virements émis) coûte 148 853 accès pour les degrés, en
  67 ms. Aucun comptage de chemins n'atteint le plafond.
- Le recalcul pandas des degrés et de la récence est identique sur les 414 812
  transactions.
- La requête Cypher de M0 sur tout le test prend 35 s.
- M2 prend 6 min 45 par graine (trois graines en parallèle), M1 moins d'une seconde par
  apprentissage.

**Conclusion.**

- **Jalon J3 atteint** : en AP de test, M1 (0,111 ± 0,058) et M2 (0,075 ± 0,018) dépassent
  M0 (0,029) et l'aléatoire (0,002), même en retranchant un écart-type. Ils sont 2,6 à 3,8
  fois meilleurs que les règles pour classer les transactions.
- **Au seuil de décision, l'avantage disparaît** : le F1 de M1 et M2 (0,16 et 0,13) est
  proche de celui des règles (0,14). La précision reste basse : au mieux une alerte sur six
  est vraie.
- **C'est le graphe qui porte le signal.**
  - Les attributs propres seuls font à peine mieux que les règles (AP 0,022 à 0,028).
  - Les ajouter aux descripteurs Cypher multiplie l'AP de M1 par 4.
  - **M2 utilise réellement son contexte** : le masquer divise son AP par 2,7 (0,075 contre
    0,028). Expliquer M2 par des éléments de son contexte a donc un sens, ce qui n'était
    pas le cas du prototype.
- **La relation nouvelle est la règle la plus discriminante** (91 % des positifs contre 5 %
  des négatifs). L'éventail sortant ne discrimine pas : il se déclenche autant pour les
  négatifs (14 %) que pour les positifs (13 %), car beaucoup de comptes licites paient
  déjà de nombreux destinataires.
- **Les positifs hors motif sont mal détectés** par tous les modèles (AP ≤ 0,017). Les
  écarts entre motifs locaux et longs sont faibles devant la variabilité entre graines.
- **M1 est instable d'une graine à l'autre** (AP de test de 0,075 à 0,178), car il apprend
  sur 1 481 transactions. M2 l'est moins. Ses meilleurs epochs (16 à 19 sur 20) suggèrent
  qu'il n'a pas fini d'apprendre.
- L'exclusion des grands contextes change peu les résultats : sur toutes les cibles de
  test, l'AP de M0 vaut 0,028 au lieu de 0,029.

**Décisions.**

- L'itération 4 explique **M2**, qui exploite son contexte, et **M1**, le meilleur en AP.
  On retient pour chacun l'exécution de meilleure AP de validation, sans regarder le test :
  - M2 : graine 43 (0,134) ;
  - M1 : graine 42 (0,208).
- La parade (davantage de négatifs) n'est pas déclenchée. Elle reste une piste
  d'amélioration, à n'essayer qu'en changeant une seule chose, si les explications
  l'exigent.
- Les positifs hors motif ne pourront être évalués que par la fidélité, faute de vérité
  terrain.
- Les règles M0 sont leur propre explication. Elles serviront de référence lisible pour la
  compréhensibilité à l'itération 4.

## Expliquer les prédictions — 28 novembre 2026

**Question.** Quelle information du graphe explique fidèlement une prédiction : voisinage,
chemins, sous-graphe appris ou attributs (§4 à §6) ? Et laquelle retrouve le vrai motif
(H2, H4) ?

**Changement.** Les modèles et les données sont figés : M2 graine 43 et M1 graine 42 de
l'itération 3, données `iter2`. Seuls les explicateurs et leurs mesures sont nouveaux. Le
protocole est fixé dans `configs/iter4.yaml`, commité avant tout résultat.

- **Cohorte.** L'échantillon du cadrage (« 25 vrais positifs par motif ») n'existe pas : au
  seuil de validation, M2 ne détecte que 25 des 143 blanchiments du test. On explique donc :
  - les **143 blanchiments** du test de l'ensemble commun, les mêmes pour M1 et M2 ;
  - **50 fausses alertes par modèle**, tirées parmi ses alertes.

  On explique le score, que la transaction soit détectée ou non. 20 blanchiments n'ont
  aucun contexte et 26 en ont au plus 5 transactions ; les comparaisons de fidélité
  portent sur les 97 qui ont plus de k = 5 candidats.
- **Retirer une transaction** a le même sens pour les deux modèles : elle disparaît du
  graphe visible, tandis que les attributs et les ports de la cible restent fixes.
  - **M2** : son message est masqué, dans les deux sens et à toutes les couches. Un test
    vérifie que cela équivaut à supprimer l'arête.
  - **M1** : les 13 descripteurs sont recalculés en Python sur les transactions restantes.
    Sur le contexte complet, ce recalcul redonne exactement les valeurs Cypher, pour chaque
    cible et sur 5 533 contextes de contrôle.
- **Stratégies** (budget k = 5 transactions) :
  - **E0** : tirage aléatoire dans le contexte. Il sert aussi de témoin de même taille
    pour chaque stratégie (10 tirages).
  - **E1** : les 5 transactions antérieures les plus récentes des deux comptes (Cypher).
  - **E2** : chemins temporels (Cypher) : cycles v⇝u, puis chaînes amont w→y→u, puis y→u.
    Un chemin n'est ajouté que s'il tient en entier dans le budget restant.
  - **E3** : PGExplainer sur M2, entraîné sur 64 contextes de train. La graine 42 est
    déclarée principale ; la graine 43 sert à mesurer la stabilité.
  - **E5** : le groupe d'attributs de la cible (heure, montant, ports, devise, format) dont
    le remplacement fait le plus baisser le score. Remplacer, c'est prendre les valeurs de
    10 transactions de train et faire la moyenne des scores.
- **Mesures** :
  - **Fidélité** : Fid+ = f(G) − f(G \ E) et Fid− = f(G) − f(E ∪ cible), en probabilité et
    en log-odds. Les scores sont très concentrés : les seuils valent 0,988 pour M2 et
    0,996 pour M1.
  - **Décision** : alerte perdue sans E, alerte gardée avec E seule.
  - **Taille, connexité** et forme nommée (cycle, éventail, chaîne amont).
  - **Coût**.
  - **Stabilité** : retrait de 5 % des transactions licites hors explication, et Jaccard
    entre les graines.
  - **Justesse** : calculée par une requête Cypher sur `INCLUDES` et `IN_PATTERN`, et
    vérifiée en Python sur 696 explications.

```bash
uv run --locked python scripts/train_gbm.py --config configs/iter3.yaml   # enregistre M1
uv run --locked python scripts/explain_strategies.py --config configs/iter4.yaml
uv run --locked python scripts/explanation_report.py --config configs/iter4.yaml
```

**Mesures** (`outputs/iter4/explanations.md`). Les 97 blanchiments dont le contexte a plus
de 5 candidats, en log-odds :

| Modèle | Stratégie | Fid+ | Fid+ du témoin E0 | Fid− | Taille | Connexe | Forme nommée | Jaccard sous perturbation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | Tout le contexte | −2,90 | — | 0 | 38,1 | — | — | — |
| M2 | E1 voisinage | −1,52 | −0,65 | −1,29 | 4,6 | 100 % | 80 % | 1 |
| M2 | E2 chemins | −0,32 | −0,30 | −2,62 | 2,7 | 100 % | 67 % | 1 |
| M2 | E3 PGExplainer (graine 42) | −0,43 | −0,67 | −2,39 | 5,0 | 45 % | 53 % | 0,90 |
| M2 | E3 PGExplainer (graine 43) | −0,61 | −0,67 | −2,24 | 5,0 | 42 % | 45 % | — |
| M2 | E5 attributs (1 groupe) | **7,50** | 2,14 | 2,83 | 1 | — | — | 1 |
| M1 | Tout le contexte | 0,74 | — | 0 | 38,1 | — | — | — |
| M1 | E1 voisinage | **0,58** | −0,04 | −0,23 | 4,6 | 100 % | 80 % | 1 |
| M1 | E2 chemins | 0,07 | −0,01 | 0,04 | 2,7 | 100 % | 67 % | 1 |
| M1 | E5 attributs (1 groupe) | **6,11** | 1,51 | 1,25 | 1 | — | — | 1 |

Sous la perturbation hors explication, E1 et E2 sont stables par construction : un test le
vérifie, ce n'est pas un résultat.

**Décision au seuil**, sur les blanchiments détectés dont le contexte a plus de 5
candidats (21 pour M2, 30 pour M1) :

| Modèle | Stratégie | Alerte perdue sans E | Alerte gardée avec E seule |
|---|---|---:|---:|
| M2 | E0 | 5 % | 86 % |
| M2 | E1 | 10 % | 81 % |
| M2 | E3 (graine 42) | 19 % | 95 % |
| M2 | E5 | 100 % | 0 % |
| M1 | E0 | 13 % | 47 % |
| M1 | E1 | **60 %** | **97 %** |
| M1 | E2 | 30 % | 60 % |
| M1 | E5 | 100 % | 0 % |

**Jalon J4** : différence appariée entre Fid+ et le témoin, avec IC à 95 % par bootstrap.

| Modèle | Stratégie | Probabilité | Log-odds |
|---|---|---|---|
| M1 | E1 | **+0,021 [0,006 ; 0,038]** | +0,62 [0,39 ; 0,84] |
| M1 | E2 | +0,002 [−0,005 ; 0,009] | +0,08 [−0,06 ; 0,23] |
| M2 | E1 | −0,054 [−0,091 ; −0,024] | −0,87 [−1,09 ; −0,66] |
| M2 | E2 | −0,009 [−0,036 ; 0,013] | −0,02 [−0,20 ; 0,15] |
| M2 | E3 (graine 42) | +0,021 [−0,002 ; 0,040] | +0,25 [0,07 ; 0,40] |
| M2 | E3 (graine 43) | +0,010 [−0,012 ; 0,030] | +0,06 [−0,12 ; 0,23] |

**Justesse.** Elle porte sur les 60 blanchiments de motif qui ont au moins un partenaire
de motif dans leur contexte. 89 % de la partie antérieure des motifs est visible dans le
contexte à deux sauts. E1 et E2 ne dépendent pas du modèle.

| Stratégie | Précision | Rappel | IoU | Rappel, locaux (19) | Rappel, longs (41) | Rappel, CYCLE (5) |
|---|---:|---:|---:|---:|---:|---:|
| E0 aléatoire | 0,20 | 0,28 | 0,14 | 0,23 | 0,30 | 0,40 |
| **E1 voisinage** | **0,47** | **0,52** | **0,34** | 0,57 | 0,50 | 0,43 |
| E2 chemins | 0,12 | 0,14 | 0,07 | 0,05 | 0,19 | 0,63 |
| E3 (graine 42) | 0,31 | 0,44 | 0,22 | 0,45 | 0,44 | 0,63 |
| E3 (graine 43) | 0,17 | 0,25 | 0,12 | 0,24 | 0,26 | 0,33 |

**Attributs (E5).** On mesure la baisse moyenne du log-odds sur les 143 blanchiments.

| Modèle | Format | Ports | Montant | Heure | Devise | Tous les attributs | Tout le contexte |
|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | 7,72 | 2,27 | 0,53 | 0,31 | −0,10 | 11,16 | −2,23 |
| M1 | 5,80 | −0,12 | 1,44 | 0,27 | −0,02 | 7,25 | 0,53 |

Le format est le groupe choisi pour 83 % des blanchiments avec M2 et 97 % avec M1. Dans
la fenêtre, 91 % des blanchiments sont des virements ACH, contre 14 % des transactions
licites.

**Le contexte, à charge ou à décharge.**

- **Pour M2, il joue à décharge.** Pour les 118 blanchiments qu'il manque, retirer tout le
  contexte fait monter le score dans 100 % des cas (−2,52 log-odds en moyenne). Pour les 25
  qu'il détecte, l'effet est plus faible (−0,90).
- **Pour M1, il joue à charge.** Pour les 32 blanchiments qu'il détecte, le contexte fait
  monter le score dans 100 % des cas (+1,79).

**Coût.**

- **Cypher**, par cible et par lots : 0,18 ms pour E1, 0,13 ms pour E2, sans aucun appel
  au modèle. Le `PROFILE` du plus grand contexte (613 arêtes) donne 81 et 110 accès à la
  base.
- **PGExplainer** : 1,3 s d'entraînement par graine, puis 0,4 ms et un appel au modèle par
  explication.
- **E5** : 2 à 3,5 ms et 50 appels au modèle.
- **Neo4j** : enregistrement des 1 704 explications en 0,4 s ; requête de justesse en
  0,04 s.
- Les explications et leurs mesures, pour les deux modèles, prennent 17 s au total.

**Conclusion.**

- **Jalon J4 atteint, mais par M1 seulement.** Pour M1, le voisinage immédiat E1 dépasse
  son témoin de même taille en Fid+, et l'IC exclut 0. Pour M2, seul PGExplainer fait
  mieux que le hasard, uniquement en log-odds et uniquement avec la graine 42.
- **Q1, information la plus utile.**
  - **Attributs.** La plus fidèle, pour les deux modèles, n'est pas dans le graphe : c'est
    le format de paiement. Le remplacer fait tomber toutes les alertes justes analysées
    (21 pour M2, 30 pour M1).
  - **Structure.** Parmi les explications structurelles, le voisinage immédiat est le
    meilleur, pour les deux modèles :
    - il est fidèle à M1 : sans lui, M1 perd 60 % de ses alertes justes ; avec lui seul,
      il en garde 97 % ;
    - il est le plus juste : sa précision (0,47) et son IoU (0,34) valent plus du double du
      hasard ;
    - il est compact : 4,6 transactions, toujours connexes.
- **H2 est en partie réfutée.**
  - Le voisinage immédiat retrouve aussi bien les motifs longs (rappel de 0,50) que les
    motifs locaux (0,57).
  - Au moment d'une transaction, la partie déjà visible d'un motif long touche surtout ses
    deux comptes.
  - Les chemins ne font mieux que pour les cycles (rappel de 0,63 sur 5 cas). Ailleurs, ils
    sont moins justes que le hasard (précision 0,12 contre 0,20) : une chaîne amont suit
    rarement le motif.
- **H4 est confirmée : fidèle n'est pas juste.** L'explication la plus fidèle, le format
  ACH, est un raccourci de la simulation et ne dit rien du motif.
- **Expliquer M2 par retrait ne marche pas bien.**
  - Son contexte joue à décharge : retirer n'importe quelles transactions, même au hasard,
    augmente le score.
  - Ce qui rend une transaction suspecte pour M2, c'est en partie une absence : pas
    d'historique, une relation nouvelle. Un sous-ensemble de transactions présentes ne peut
    pas exprimer une absence.
  - PGExplainer est stable sous perturbation (Jaccard de 0,90), mais pas d'une graine à
    l'autre (0,53).
- **Compromis.** E1 est à la fois le moins cher (0,2 ms en Cypher, aucun appel au modèle),
  le plus lisible (connexe, forme nommée dans 80 % des cas) et le plus juste. Il n'est
  fidèle qu'au modèle dont les features sont locales, M1. E3 coûte un entraînement et des
  appels au modèle, sans être plus fidèle.
- **Limites.**
  - Les effectifs sont petits : 21 et 30 alertes justes analysables, 1 à 18 cas par type de
    motif.
  - La fidélité robuste n'a pas été calculée. Le jalon ne la déclenchait pas, mais le
    comportement de M2 la justifie.

**Décisions pour l'itération 5.**

- La méthode guidée doit pouvoir combiner des unités de nature différente :
  - des groupes d'attributs (le format) ;
  - des unités de voisinage tirées de E1 et regroupées par compte et par sens (éventail
    entrant vers v, éventail sortant de u, virements reçus par u) ;
  - les cycles de E2 ;
  - des propriétés d'absence, comme la relation nouvelle de M0, puisque le retrait ne peut
    pas les exprimer.
- **Modèle expliqué.** Les explications structurelles portent d'abord sur M1. M2 reste le
  contre-exemple, expliqué par suffisance plutôt que par nécessité.
- **Résultats de E3.** Ils seront rapportés sur les deux graines, et non sur la seule
  graine principale.
- **Budget k.** On le fait varier (5b) en gardant la même cohorte et les mêmes témoins.

## Guider l'explication — 28 novembre 2026

**Question.** Une recherche guidée par la fidélité, sur des unités nommées, fait-elle
mieux que les stratégies fixes à budget égal (H5, §8) ? Quelle taille faut-il, et à quel
coût (§6, Q4) ?

**Changement.** Modèles, cohorte et sens du retrait sont ceux de l'itération 4. Deux
choses changent, chacune mesurée à part :

- **le budget k**, de 1 à 20 éléments ;
- **la méthode guidée** : une recherche gloutonne qui ajoute à chaque pas l'élément qui
  augmente le plus le gain J = Fid+ − Fid− (log-odds).

Le protocole est fixé dans `configs/iter5.yaml`, commité avant les résultats.

- **Éléments.** Une explication peut combiner trois types d'éléments, chacun défini par
  ce qu'on fait pour le défaire (nécessité) et pour ne garder que lui (suffisance) :
  - **une transaction** : on la retire, ou on ne garde qu'elle ;
  - **un groupe d'attributs** de la cible : on le remplace par les valeurs d'un donneur
    de train ; s'il n'est pas cité, il est remplacé dans le test de suffisance ;
  - **une propriété d'absence** (relation nouvelle, émetteur sans passé, destinataire
    sans passé) : on la contredit en ajoutant une transaction antérieure fictive, datée
    de t − 12 min (côté émetteur) ou t − 10 min (côté destinataire). Ce sont les délais
    médians mesurés sur le train.
- **Unités nommées**, extraites en Cypher (`UNITS`) et vérifiées en Python :
  - éventail sortant de u ;
  - virements reçus par u ;
  - éventail entrant vers v ;
  - virements émis par v ;
  - virements parallèles u→v ;
  - les cycles et les chaînes amont de E2.
- **Deux variantes de la méthode guidée** :
  - **G-structure** : transactions et unités seulement, Fid− à attributs fixes. Elle se
    compare à E0–E3 et mesure l'effet de la recherche.
  - **G-complète** : ajoute attributs et absences, Fid− complète. Elle se compare à E5 et
    à la règle fixe **E1+E5** (meilleur attribut et voisins récents), et mesure l'effet des
    éléments plus riches.
  - **G\*** : G-complète, arrêtée dès que l'explication seule garde 90 % du score (règle
    du cadrage), au plus 20 éléments.
- **Donneurs.** La recherche utilise 10 lignes de train ; l'évaluation, 10 autres. La
  méthode guidée optimise J : son avantage n'est crédible que s'il tient avec des
  donneurs qu'elle n'a pas vus.

```bash
uv run --locked python scripts/explain_budget.py --config configs/iter5.yaml
uv run --locked python scripts/budget_report.py --config configs/iter5.yaml
```

**Mesures** (`outputs/iter5/explanations.md`, figures dans `outputs/iter5/figures/`). Les
97 blanchiments dont le contexte a plus de 5 candidats, à k = 5. La justesse porte sur les
56 qui ont un partenaire de motif visible. E3 est la moyenne de ses deux graines.

| Modèle | Stratégie | J à attributs fixes | J complet | Éléments | Rappel du motif | Précision | Temps (ms) | Jaccard sous perturbation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| M2 | E1 voisinage | −0,23 | −12,05 | 4,6 | **0,49** | 0,45 | 0,03 | 1 |
| M2 | E3 PGExplainer | 1,80 | −9,98 | 5,0 | 0,30 | 0,22 | 0,4 | 0,89 |
| M2 | G-structure | **3,29** | −8,82 | 3,8 | 0,21 | 0,22 | 23 | 0,87 |
| M2 | E5 attributs | 14,05 | 14,05 | 5,0 | — | — | 3 | 1 |
| M2 | E1+E5 | 8,79 | 6,66 | 4,8 | 0,40 | 0,44 | 3 | 1 |
| M2 | G-complète | 19,44 | **19,23** | 5,0 | 0,00 | 0,06 | 112 | 0,98 |
| M2 | G* (taille libre) | 15,67 | 14,20 | 2,6 | 0,09 | 0,40 | 55 | 0,97 |
| M1 | E1 voisinage | 0,81 | −8,46 | 4,6 | **0,49** | 0,45 | 0,03 | 1 |
| M1 | G-structure | **1,89** | −7,80 | 3,3 | 0,37 | 0,42 | 28 | 0,95 |
| M1 | E5 attributs | 8,22 | 8,22 | 5,0 | — | — | 7 | 1 |
| M1 | E1+E5 | 7,90 | 6,08 | 4,8 | 0,40 | 0,44 | 7 | 1 |
| M1 | G-complète | 11,96 | **12,45** | 5,0 | 0,15 | 0,40 | 51 | 0,97 |
| M1 | G* (taille libre) | 9,50 | 9,62 | 2,9 | 0,04 | 0,33 | 37 | 0,98 |

**J complet selon k** (même strate) :

| Modèle | Stratégie | k = 1 | k = 3 | k = 5 | k = 10 | k = 20 |
|---|---|---:|---:|---:|---:|---:|
| M2 | E1+E5 | 9,31 | 8,01 | 6,66 | 4,32 | 2,84 |
| M2 | G-complète | 9,34 | 17,83 | 19,23 | 19,71 | 19,78 |
| M1 | E1+E5 | 5,49 | 6,04 | 6,08 | 5,45 | 4,88 |
| M1 | G-complète | 5,46 | 10,69 | 12,45 | 13,28 | 13,62 |

À attributs fixes, pour M2, J de E1 baisse de 2,01 à −2,74 quand k passe de 1 à 20. Plus
on cite de contexte, plus on cite ce qui joue à décharge.

**Jalon J5** (k = 5, différence appariée, IC à 95 % par bootstrap) :

| Modèle | Comparaison | Différence de J | IC à 95 % | Temps médian |
|---|---|---:|---|---:|
| M2 | G-complète − E1+E5 | +12,57 | [11,46 ; 13,69] | 79 ms |
| M1 | G-complète − E1+E5 | +6,37 | [5,85 ; 6,84] | 42 ms |
| M2 | G-structure − E3 | +1,50 | [1,13 ; 1,92] | 11 ms |
| M1 | G-structure − E1 | +1,07 | [0,72 ; 1,50] | 21 ms |

**G\* : taille nécessaire et éléments choisis.**

| Modèle | Cibles | Éléments (médiane) | ≤ 3 éléments | Avec le format | Avec une absence | Avec une unité nommée |
|---|---|---:|---:|---:|---:|---:|
| M2 | blanchiments détectés (25) | 2 | 84 % | 100 % | 44 % | 8 % |
| M2 | blanchiments manqués (118) | 2 | 88 % | 93 % | 31 % | 4 % |
| M2 | fausses alertes (50) | 2 | 96 % | 100 % | 46 % | 4 % |
| M1 | blanchiments détectés (32) | 2 | 100 % | 100 % | 38 % | 0 % |
| M1 | blanchiments manqués (111) | 3 | 74 % | 98 % | 63 % | 10 % |
| M1 | fausses alertes (50) | 3 | 98 % | 100 % | 74 % | 2 % |

**Ce que G\* choisit**, en dehors du format :
- **M1** : le montant (71 à 96 % des blanchiments selon le groupe de motifs) et la
  relation nouvelle. Celle-ci est choisie pour 12 % des FAN-OUT, contre 78 % des
  blanchiments hors motif.
- **M2** : les ports (35 à 52 % selon le groupe, 85 % pour GATHER-SCATTER) et la relation
  nouvelle (9 à 56 % selon le type).
- **Rarement de la structure** : les cycles et les chaînes ne sont presque jamais
  choisis.

**Au seuil de décision** (blanchiments détectés, contexte > 5) :
- **Garder 90 % du score ne garde pas l'alerte.** G* atteint cette suffisance dans 98 à
  100 % des cas, mais 90 % d'un score de 0,99 reste sous les seuils (0,988 et 0,996).
- **G-complète à k = 5** garde l'alerte avec ses seuls éléments dans 52 % (M2) et 83 %
  (M1) des cas.
- **Sans ses éléments**, l'alerte tombe toujours.

**Coût.**
- Cypher : 0,01 à 0,03 s par budget pour E1 et E2 sur les 242 cibles ; 0,02 s pour les
  unités.
- Méthode guidée :
  - G-structure : 20 à 30 ms et 160 à 200 évaluations du modèle par explication ;
  - G-complète : 20 à 200 ms et environ 2 000 évaluations.
- Ordres de grandeur : la recherche coûte 3 à 4 ordres de grandeur de plus que E1 en
  Cypher (0,03 ms), et 3 à 30 fois plus que E5 (3 à 7 ms).
- L'expérience complète prend environ 6 min (339 s pour les explications et leurs mesures).
- **Non-régression** : à k = 5, E1, E2 et E3 redonnent les fidélités de l'itération 4 sur
  990 explications. La justesse Cypher est égale à Python sur 1 636 explications.

**Conclusion.**

- **Jalon J5 atteint**, avec une réserve : il mesure ce que la méthode optimise.
  - **Résultat.** G-complète dépasse la règle fixe E1+E5 de 6 à 13 log-odds, avec des
    donneurs d'évaluation qu'elle n'a pas vus. Elle prend moins de 0,1 s par explication.
  - **Réserve.** J5 compare deux méthodes sur le critère même qu'optimise l'une d'elles.
    Le résultat dit surtout que la recherche ne surapprend pas ses donneurs.
- **Guider vers la fidélité, c'est guider vers les raccourcis** (Q2, H4).
  - **Composition.** L'explication guidée la plus fidèle tient en 2 ou 3 éléments : le
    format, puis le montant (M1) ou les ports (M2), souvent la relation nouvelle. Elle ne
    contient presque aucune transaction.
  - **Justesse.** Elle s'effondre : rappel du motif de 0,00 (M2) et 0,15 (M1) à k = 5,
    contre 0,49 pour le simple voisinage E1.
  - **Pertinence.** C'est une description fidèle de ce que les modèles ont appris de la
    simulation, pas du blanchiment.
- **Même en ne cherchant que dans la structure**, plus fidèle veut dire moins juste.
  - **Fidélité.** G-structure bat E1 et E3 en J.
  - **Justesse.** Elle retrouve moins le motif que E1 (rappel de 0,21 et 0,37 contre 0,49).
  - **Bilan.** Le voisinage récent reste l'explication structurelle la plus juste.
- **Compromis fidélité, taille et coût** (Q4).
  - **Taille.** Pour les explications mixtes, l'essentiel est atteint en 3 à 5 éléments :
    G-complète plafonne dès k = 5 pour M2, et ne gagne plus que 1,2 log-odds entre 5 et
    20 pour M1. Au-delà, ajouter des voisins dégrade E1+E5.
  - **Coût.** La recherche coûte 3 à 4 ordres de grandeur de plus que E1, mais reste sous
    0,2 s.
  - **M2.** À attributs fixes, citer davantage de contexte rend l'explication moins
    fidèle, puisque ce contexte joue à décharge.
- **Stabilité.** Les explications guidées sont stables sous perturbation (Jaccard de 0,87
  à 0,98), plus que PGExplainer (0,89 sous perturbation, 0,53 entre graines à k = 5).
- **Q5, peut-on guider ?** Oui, automatiquement et à faible coût, si le but est la
  fidélité au modèle. Mais aucun critère disponible au moment de la prédiction ne guide
  vers le vrai motif : la justesse n'est mesurable qu'avec la vérité terrain.
- **Limites.**
  - La transaction fictive qui contredit une absence est une hypothèse : un délai unique
    et des attributs de donneurs.
  - Les effectifs restent petits : 56 cas pour la justesse, 21 et 30 alertes justes.
  - La fidélité robuste n'a pas été calculée.

**Décisions pour la suite.**

- **Itération 6, règle de guidage (6c).** On cherchera si les descripteurs locaux
  prédisent quand une explication structurelle (E1 ou G-structure) est assez fidèle pour
  être préférée à une explication par attributs. Ce serait un guidage qui ménage la
  justesse.
- **Indicateur de redondance (5c).** Il reste prévu après 6a. Il portera sur G-structure,
  car G-complète ne contient presque pas de transactions.
- **Pour l'article.** La méthode guidée, les courbes en k et le constat « fidèle = raccourci »
  forment l'expérience 3 et la réponse à Q4 et Q5.
