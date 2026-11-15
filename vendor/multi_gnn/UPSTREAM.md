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
- même masque pour les messages originaux et inverses d'une transaction.

L'adaptation PGExplainer réutilise l'implémentation de PyTorch Geometric **2.6.1**
(MLP, relaxation Concrete, température, perte et régularisations). Sa boucle est
adaptée à une cible transaction et à la propagation hétérogène de Multi-GIN.
