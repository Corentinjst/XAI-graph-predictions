"""Une même interface pour interroger M1 et M2 sur un contexte modifié.

Un scoreur répond à deux questions sur la transaction cible d'un contexte :

- `score(context, masks)` : score quand on ne garde que les transactions de chaque masque
  (une ligne par masque, une colonne par transaction du contexte ; la cible est toujours
  gardée) ;
- `score_attributes(context, rows)` : score quand les attributs de la cible sont remplacés
  par chaque ligne de `rows` (contexte complet).

Les deux renvoient `(p_illicite, log_odds)`. Retirer une transaction a le même sens pour
les deux modèles : elle disparaît du graphe visible, tandis que les attributs et les ports
de la cible restent fixes (ils relèvent de l'explication par attributs).

- M2 : le message de la transaction est masqué à 0, dans les deux directions et à toutes
  les couches (équivalent à supprimer l'arête, voir les tests).
- M1 : les descripteurs Cypher sont recalculés sur les transactions gardées
  (`frame_descriptors`), ce qui suppose un contexte complet pour ces descripteurs : c'est
  le cas du contexte strict à deux sauts.
"""

import numpy as np
import torch

from xai_aml.data import collate_contexts
from xai_aml.descriptors import DESCRIPTORS, frame_descriptors


def _as_masks(context, masks):
    masks = np.asarray(masks, dtype=bool).reshape(-1, context.num_edges).copy()
    masks[:, int(context.target_pos)] = True
    return masks


class M2Scorer:
    name = "M2"

    def __init__(self, model, device="cpu", max_edges=200_000):
        self.model, self.device, self.max_edges = model.eval(), device, max_edges

    def _run(self, contexts, masks=None):
        p, logits = [], []
        step = max(1, self.max_edges // max(1, contexts[0].num_edges))
        with torch.no_grad():
            for start in range(0, len(contexts), step):
                part = contexts[start:start + step]
                batch, targets = collate_contexts(part)
                mask = None
                if masks is not None:
                    mask = torch.as_tensor(masks[start:start + step].reshape(-1),
                                           dtype=torch.float32, device=self.device)
                out = self.model(batch.to(self.device), mask)[targets.to(self.device)]
                p.extend(out.softmax(-1)[:, 1].cpu().tolist())
                logits.extend((out[:, 1] - out[:, 0]).cpu().tolist())
        return np.array(p), np.array(logits)

    def score(self, context, masks):
        masks = _as_masks(context, masks)
        return self._run([context] * len(masks), masks)

    def score_attributes(self, context, rows):
        target = int(context.target_pos)
        copies = []
        for row in np.asarray(rows, dtype=np.float32):
            copy = context.clone()
            copy.edge_attr = context.edge_attr.clone()
            copy.edge_attr[target] = torch.from_numpy(row)
            copies.append(copy)
        return self._run(copies)


class M1Scorer:
    """Gradient boosting : attributs et ports de `edge_attr`, puis les 13 descripteurs."""
    name = "M1"

    def __init__(self, model, graph, path_cap=1000):
        self.model, self.cap = model, path_cap
        self.pairs = graph.edge_index.T.numpy()
        self.times = graph.timestamps.numpy()

    def descriptors(self, context, keep=None):
        edges = context.original_edge_indices.numpy()
        target = int(context.target_pos)
        if keep is None:
            keep = np.ones(len(edges), dtype=bool)
        positions = np.flatnonzero(keep)
        chosen = edges[positions]
        values = frame_descriptors(self.pairs[chosen, 0], self.pairs[chosen, 1],
                                   self.times[chosen], int(np.searchsorted(positions, target)),
                                   self.cap)
        return [values[name] for name in DESCRIPTORS]

    def _predict(self, rows):
        rows = np.asarray(rows, dtype=np.float64)
        return self.model.predict_proba(rows)[:, 1], self.model.decision_function(rows)

    def score(self, context, masks):
        attributes = context.edge_attr[int(context.target_pos)].numpy().astype(np.float64)
        return self._predict([np.concatenate([attributes, self.descriptors(context, mask)])
                              for mask in _as_masks(context, masks)])

    def score_attributes(self, context, rows):
        descriptors = self.descriptors(context)
        return self._predict([np.concatenate([np.asarray(row, dtype=np.float64), descriptors])
                              for row in rows])
