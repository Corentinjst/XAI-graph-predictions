# Lire le prototype dans l'ordre

Le [notebook](../notebooks/01_walkthrough.ipynb) permet de suivre une transaction réelle
du jeu synthétique IBM. Le code des modèles n'est pas réécrit dans le notebook.

## 1. D'une ligne CSV à une arête PyG

Dans [`data.py`](../src/xai_aml/data.py), `read_subset()` parcourt tout le fichier :
les lignes IBM ne sont pas strictement triées par date. On conserve la fenêtre
du 1er septembre 2022 de 01:00 à 04:00, puis on sépare train, validation et test.

Chaque transaction reçoit `tx_id = préfixe_SHA256_source:numéro_de_ligne`.
Chaque compte est identifié par `banque:compte`. Deux virements entre les mêmes
comptes gardent deux identifiants et deux colonnes d'`edge_index`.

[`neo4j_store.py`](../src/xai_aml/neo4j_store.py) importe le graphe par lots avec
`MERGE`. `prepare.py` vérifie l'égalité exacte des données après export et réimport.
Les objets PyG d'apprentissage sont réellement construits à partir de cet export.

Les attributs contiennent la date, le logarithme du montant reçu, les ports IBM,
la devise reçue et le format de paiement. Les catégories et statistiques sont apprises
sur train uniquement. Ni `tx_id`, ni les labels, ni les identifiants de compte ne sont
des variables d'entrée. Les ports constituent toutefois une information structurelle.

## 2. Un contexte de prédiction explicite

Le protocole est **rétrospectif** : une transaction de validation peut utiliser le
contexte disponible à la fin de la fenêtre de validation, jamais les transactions du
test. Cela ne simule pas une alerte instantanée à l'heure exacte du virement.

`ContextIndex` extrait le voisinage à deux sauts des deux extrémités de la transaction,
en tenant compte des deux directions. Un contexte dépassant le plafond configuré est
exclu et déclaré dans le rapport, plutôt que tronqué silencieusement.

`collate_contexts()` réunit plusieurs contextes en un graphe disjoint. Les positions
des cibles sont décalées explicitement. Chaque contexte conserve ses deux repères ego.

## 3. Le prédicteur Multi-GIN

[`model.py`](../src/xai_aml/model.py) instancie le `GINe` IBM conservé dans `vendor/`.
`to_hetero` crée les relations originales et inverses, avec une moyenne des messages.
Les ports sont échangés sur une **copie** des attributs des relations inverses.

Après les couches GINE, le classifieur reçoit, pour chaque arête, la concaténation
`z_e = [h_source, h_destination, h_transaction]`. Un hook lit ce vecteur à l'entrée
du classifieur pour le réutiliser dans l'explicateur, sans modifier le code IBM.

La boucle d'entraînement utilise une perte de classification pondérée. La référence
tabulaire utilise les mêmes transactions d'entraînement, mais sans ports ni voisinage.
La sélection du checkpoint utilise l'Average Precision de validation. Les probabilités
softmax produites ne doivent pas être interprétées comme des risques calibrés.

## 4. Ce que PGExplainer apprend

[`pg_explainer.py`](../src/xai_aml/explainers/pg_explainer.py) réutilise le MLP, la
relaxation Concrete, la température et la perte de PGExplainer dans PyG 2.6.1.
Pour une arête candidate `e` et la transaction cible `t`, son entrée est
`concat(z_e, z_t)`. Le vecteur d'arête distingue les transactions parallèles.

Le MLP produit un masque continu. La perte combine préservation de la classe prédite,
pénalité de taille et entropie du masque. Le label IBM n'est pas la cible de cette
perte : on explique **la prédiction du détecteur figé**, y compris ses erreurs.

Le même poids masque une transaction dans les deux directions et à toutes les couches.
Le poids de la cible reste fixé à 1. Les ports et les autres attributs ne sont pas
recalculés : on explique l'usage des messages dans cette représentation, pas les effets
économiques d'une suppression réelle du virement.

## 5. Lire les mesures sans surinterpréter

Pour une même transaction, [`evaluation.py`](../src/xai_aml/evaluation.py) compare :

- le contexte complet ;
- les `k` transactions les mieux classées par PGExplainer ;
- le contexte privé de ces transactions ;
- la transaction cible seule ;
- plusieurs sélections aléatoires de même taille.

Le **sufficiency gap** est la baisse du score de la classe initialement prédite quand
on ne conserve que l'explication. La **comprehensiveness** est sa baisse lorsqu'on
retire l'explication. Les écarts peuvent être négatifs. Un score préservé ne prouve
pas que les transactions choisies sont nécessaires : la comparaison avec le contexte
vide et l'aléatoire est essentielle.

La cohorte d'inspection privilégie positifs, scores élevés et voisinages non triviaux.
Ses moyennes ne décrivent pas la population entière. Une arête isolée peut avoir une
explication contextuelle vide. PGExplainer ne garantit pas la connectivité.
