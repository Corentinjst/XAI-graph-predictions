# Sources IBM réutilisées

- Dépôt : https://github.com/IBM/Multi-GNN
- Commit figé : `252b0252afca109d1d216c411c59ff70753b25fc` (13 février 2024).
- Licence : Apache 2.0, conservée dans `LICENSE`.
- `models.py` et `data_util.py` sont des copies non modifiées.

Le prototype réutilise `GINe`, les ports de `GraphData.add_ports()` et la conversion
`to_hetero(..., aggr="mean")` employée par IBM pour la propagation inverse.
Il ne reprend pas l'orchestration W&B ni l'intégralité du pipeline d'entraînement.

Adaptations situées dans `src/xai_aml/` :

- lecture des données via Neo4j et traçabilité des transactions ;
- catégories encodées en one-hot, montants/ports en `log1p`, normalisation sur train ;
- contextes exacts à deux sauts, disjoints par transaction, avec repères ego propres ;
- attributs inverses copiés avant échange des ports, sans alias avec les originaux ;
- accès aux embeddings avant le classifieur par un hook, sans modifier le modèle ;
- même masque pour les messages originaux et inverses d'une transaction ;
- en protocole `strict` (`data.temporal`), ports recalculés par `strict_ports` : même
  définition (rang de première apparition du voisin), mais les voisins apparus dans la
  même minute partagent un port et aucune transaction postérieure n'intervient. Le tri
  instable d'`add_ports()` ordonne ces égalités arbitrairement, et cet ordre change quand
  des transactions sont ajoutées ensuite. En protocole rétrospectif, `add_ports()` reste
  utilisé tel quel.

L'adaptation PGExplainer réutilise l'implémentation de PyTorch Geometric **2.6.1**
(MLP, relaxation Concrete, température, perte et régularisations). Sa boucle est
adaptée à une cible transaction et à la propagation hétérogène de Multi-GIN.
