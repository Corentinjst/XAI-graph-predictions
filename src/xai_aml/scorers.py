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

from dataclasses import dataclass, field

import numpy as np
import torch
from torch_geometric.data import Data

from xai_aml.data import collate_contexts
from xai_aml.descriptors import DESCRIPTORS, frame_descriptors


@dataclass(frozen=True)
class Added:
    """Transaction fictive ajoutée au contexte (pour contredire une propriété d'absence).

    `source` et `target` sont des nœuds locaux du contexte ; un entier négatif désigne un
    compte nouveau (le même entier, le même compte). `attributes` est la ligne encodée
    (date comprise) lue par M2 ; M1 n'en utilise que la structure et la date.
    """
    source: int
    target: int
    timestamp: int
    attributes: tuple


@dataclass
class World:
    """Une version modifiée du contexte : transactions gardées, attributs de la cible,
    transactions ajoutées. Les valeurs par défaut décrivent le contexte inchangé."""
    keep: np.ndarray | None = None
    attributes: np.ndarray | None = None
    added: tuple = field(default_factory=tuple)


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

    def _world(self, context, world):
        target = int(context.target_pos)
        keep = np.ones(context.num_edges, dtype=bool) if world.keep is None else world.keep
        keep = np.asarray(keep, dtype=bool).copy()
        keep[target] = True
        edge_attr = context.edge_attr
        if world.attributes is not None:
            edge_attr = edge_attr.clone()
            edge_attr[target] = torch.as_tensor(np.asarray(world.attributes, dtype=np.float32))
        x, edge_index, y = context.x, context.edge_index, context.y
        if world.added:
            fresh = sorted({a for t in world.added for a in (t.source, t.target) if a < 0},
                           reverse=True)
            index = {a: context.num_nodes + j for j, a in enumerate(fresh)}
            x = torch.cat([x, torch.tensor([[1.0, 0.0]] * len(fresh))])
            pairs = [[index.get(t.source, t.source), index.get(t.target, t.target)]
                     for t in world.added]
            edge_index = torch.cat([edge_index, torch.tensor(pairs, dtype=torch.long).T], dim=1)
            rows = torch.tensor(np.array([t.attributes for t in world.added]),
                                dtype=torch.float32)
            edge_attr = torch.cat([edge_attr, rows])
            y = torch.cat([y, torch.zeros(len(world.added), dtype=y.dtype)])
            keep = np.concatenate([keep, np.ones(len(world.added), dtype=bool)])
        return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y,
                    target_pos=context.target_pos), keep

    def score_worlds(self, context, worlds):
        """Score de la cible dans chaque monde (contexte modifié), par lots."""
        built = [self._world(context, w) for w in worlds]
        p, logits = [], []
        start = 0
        with torch.no_grad():
            while start < len(built):
                stop, edges = start, 0
                while stop < len(built) and (stop == start
                                             or edges + built[stop][0].num_edges <= self.max_edges):
                    edges += built[stop][0].num_edges
                    stop += 1
                batch, targets = collate_contexts([data for data, _ in built[start:stop]])
                mask = torch.as_tensor(np.concatenate([m for _, m in built[start:stop]]),
                                       dtype=torch.float32, device=self.device)
                out = self.model(batch.to(self.device), mask)[targets.to(self.device)]
                p.extend(out.softmax(-1)[:, 1].cpu().tolist())
                logits.extend((out[:, 1] - out[:, 0]).cpu().tolist())
                start = stop
        return np.array(p), np.array(logits)


class M1Scorer:
    """Gradient boosting : attributs et ports de `edge_attr`, puis les 13 descripteurs."""
    name = "M1"

    def __init__(self, model, graph, path_cap=1000):
        self.model, self.cap = model, path_cap
        self.pairs = graph.edge_index.T.numpy()
        self.times = graph.timestamps.numpy()

    def descriptors(self, context, keep=None, added=()):
        edges = context.original_edge_indices.numpy()
        target = int(context.target_pos)
        keep = np.ones(len(edges), dtype=bool) if keep is None else np.asarray(keep, bool).copy()
        keep[target] = True
        positions = np.flatnonzero(keep)
        chosen = edges[positions]
        source, destination = self.pairs[chosen, 0], self.pairs[chosen, 1]
        times = self.times[chosen]
        if added:
            nodes = context.original_node_indices.numpy()
            # Comptes nouveaux : identifiants négatifs, absents du graphe.
            account = [int(nodes[a]) if a >= 0 else a for t in added for a in (t.source, t.target)]
            source = np.concatenate([source, account[0::2]])
            destination = np.concatenate([destination, account[1::2]])
            times = np.concatenate([times, [t.timestamp for t in added]])
        values = frame_descriptors(source, destination, times,
                                   int(np.searchsorted(positions, target)), self.cap)
        return [values[name] for name in DESCRIPTORS]

    def score_worlds(self, context, worlds):
        """Score de la cible dans chaque monde ; descripteurs calculés une fois par structure."""
        original = context.edge_attr[int(context.target_pos)].numpy().astype(np.float64)
        cache, rows = {}, []
        for world in worlds:
            keep = None if world.keep is None else np.asarray(world.keep, dtype=bool)
            key = (None if keep is None else keep.tobytes(),
                   tuple((t.source, t.target, t.timestamp) for t in world.added))
            if key not in cache:
                cache[key] = self.descriptors(context, keep, world.added)
            attributes = original if world.attributes is None else np.asarray(world.attributes,
                                                                             dtype=np.float64)
            rows.append(np.concatenate([attributes, cache[key]]))
        return self._predict(rows)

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
