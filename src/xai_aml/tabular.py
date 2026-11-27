"""Matrice de features de M1 : attributs encodés de la transaction et descripteurs Cypher.

Les attributs viennent de `edge_attr` (même encodage que M2, appris sur le train) ; les
labels, identifiants et la vérité terrain n'en font jamais partie.
"""

import numpy as np

from xai_aml.descriptors import DESCRIPTORS

# Colonnes des ports IBM dans `edge_attr` (après l'heure et le montant) : features de graphe.
PORT_COLUMNS = (2, 3)


def feature_matrix(graph, indices, feature_names, descriptors=None, ports=True):
    """Features des transactions `indices` du graphe ; descripteurs joints par `tx_id`."""
    keep = [i for i in range(graph.edge_attr.shape[1]) if ports or i not in PORT_COLUMNS]
    matrix = graph.edge_attr[indices][:, keep].numpy().astype(np.float64)
    names = [feature_names[i] for i in keep]
    if descriptors is not None:
        tx_ids = [graph.tx_ids[int(i)] for i in indices]
        values = descriptors.set_index("tx_id").loc[tx_ids, DESCRIPTORS].to_numpy(np.float64)
        matrix = np.column_stack([matrix, values])
        names = names + DESCRIPTORS
    return matrix, names
