# Première exécution — 15 novembre 2026

La chaîne **IBM → Neo4j → Multi-GIN → PGExplainer** a été exécutée sur CPU.
Ce jalon vérifie l'intégration et permet d'inspecter le comportement des modèles.
Il ne démontre pas encore une bonne qualité prédictive ou explicative.

## Données et protocole

Source : `HI-Small_Trans.csv`, 5 078 345 lignes, SHA-256
`b19d39f515523373f991b689c07e11e7b0b95c17a2c27a87d91584ae16c5b040`.
La fenêtre du 1er septembre 2022, de 01:00 à 04:00, contient **100 560 transactions**
et **83 004 comptes**. Dataset local : `de0b7a910a68a772`.

| Partition | Transactions de la fenêtre | Illicites | Cibles effectivement utilisées | Illicites utilisées |
|---|---:|---:|---:|---:|
| Train, 01:00–03:00 | 67 055 | 23 | 984 | 18 |
| Validation, 03:00–03:30 | 16 759 | 5 | 15 965 | 5 |
| Test, 03:30–04:00 | 16 746 | 3 | 15 922 | 2 |

En train, on sélectionne les 23 positifs et 1 024 négatifs, puis on exclut 63 cibles
dont le contexte dépasse 1 000 arêtes, dont 5 positives. En validation/test, il n'y a
pas de sous-échantillonnage des négatifs : le même plafond exclut respectivement
794 et 824 cibles, dont une positive du test. Les contextes utilisent aussi les
transactions autorisées qui ne sont pas des cibles d'apprentissage.

Le protocole est rétrospectif, avec contexte cumulatif jusqu'à la fin de chaque
partition. Les transformations sont ajustées sur train. Le plafond de contexte
introduit un biais de couverture ; les résultats ne décrivent donc pas tous les virements.

## Détection

Multi-GIN : deux couches, dimension cachée 32, propagation inverse, ports, ego IDs
et mises à jour d'arêtes. Le meilleur checkpoint est l'epoch 5 sur 20, sélectionné
par l'Average Precision de validation. La régression logistique utilise les mêmes
cibles d'entraînement et les attributs propres, sans ports ni voisinage.

| Mesure | Multi-GIN | Régression logistique |
|---|---:|---:|
| Average Precision, validation | 0,01881 | 0,00186 |
| Average Precision, test | 0,00200 | 0,00212 |
| Précision à 0,5, test | 0,00127 | 0,00137 |
| Rappel à 0,5, test | 0,50 | 1,00 |

L'Average Precision résume la courbe précision-rappel ; ce n'est pas son intégrale
trapézoïdale. La prévalence du test admissible est 0,000126. **Deux positifs ne
permettent pas une comparaison robuste** : Multi-GIN ne dépasse pas la référence
sur ce test. Le sous-échantillonnage et la pondération de la perte impliquent aussi
que les scores ne sont pas calibrés à la prévalence réelle.

## Explications

PGExplainer est entraîné sur 64 contextes de train pendant 15 epochs, avec le
détecteur figé. Deux graines, 42 et 43, partagent les mêmes cas : 16 en validation
et 8 en test. Cette cohorte d'inspection est délibérément non représentative.
Le budget est de 5 transactions de contexte ; les messages des deux directions
sont masqués ensemble, à attributs et ports fixes. La cible reste présente.

| Moyenne sur les 8 cas de test | PG, graine 42 | PG, graine 43 | Aléatoire, même budget |
|---|---:|---:|---:|
| Sufficiency gap : baisse du score en ne gardant que l'explication | 0,06115 | 0,04965 | 0,05872 |
| Comprehensiveness : baisse du score en retirant l'explication | 0,09993 | 0,09918 | 0,09578 |

Les écarts portent sur la classe initialement prédite et peuvent être négatifs.
Les deux graines préservent la classe sur 7 cas sur 8. Le Jaccard moyen entre les
sélections vaut 0,75 ; il descend à **0,667 sur les 6 cas où une sélection est
réellement nécessaire**. Les deux autres contextes ont moins de voisins que le budget.
Ces moyennes ne montrent pas d'avantage établi sur l'aléatoire et ne constituent
pas un test de significativité.

Exemples à examiner dans le notebook :

- **Cas 0 :** transaction illicite isolée, manquée par le détecteur ; le contexte
  explicatif est vide.
- **Cas 2 :** faux positif à score élevé, presque inchangé sans messages voisins.
  La conservation du score ne suffit pas à établir l'utilité de la sélection.
- **Cas 4 :** contexte de 321 voisins, sélection déconnectée ; les deux graines
  sélectionnent des ensembles disjoints.
- **Cas 6 :** transaction licite dont le score passe de 0,063 à 0,917 lorsque tous
  les messages voisins sont coupés. Les messages ont ici un effet mesurable.

## Vérifications et artefacts

**12 tests passent**, dont un test d'intégration sur Neo4j. Ils couvrent notamment
les arêtes parallèles, l'alignement des cibles, l'absence de labels dans les entrées,
le masque identité, les gradients du masque, le couplage des directions, les
contextes vides et le gel du détecteur. Ruff passe également.

L'aller-retour Neo4j et l'idempotence ont été vérifiés sur les 100 560 transactions.
Les checkpoints de Multi-GIN et PGExplainer reproduisent leurs scores après
rechargement. Les 7 cellules exécutables du notebook passent, avec lecture réelle
de Neo4j et comparaison aux résultats enregistrés.

Les mesures détaillées sont dans `outputs/prototype/training.json`,
`pg_seed42/explanations.json`, `pg_seed43/explanations.json` et `stability.json`.
Les configurations, versions et empreintes accompagnent les artefacts ; ceux-ci
et les données sont exclus de Git. Le code IBM et sa licence sont conservés dans
`vendor/multi_gnn/`, avec le commit d'origine.

**Suite proposée :** relire ces cas, puis élargir la fenêtre et améliorer la couverture
des contextes. On pourra ensuite comparer les explicateurs sur un détecteur plus
solide, sans changer simultanément tous les composants.
