"""E1 et E2 : explications extraites du graphe par des requêtes Cypher, sans le modèle.

- **E1, voisinage immédiat** : les k transactions antérieures les plus récentes des deux
  comptes de la cible (envoyées ou reçues), égalités départagées par `tx_id`.
- **E2, chemins temporels** : des chemins d'horodatage croissant qui aboutissent à la
  cible, par ordre de priorité :
  0. cycles v⇝u de 1 à 3 transactions, que la cible u→v referme ;
  1. chaînes amont w→y→u de 2 transactions ;
  2. chaînes amont y→u d'une transaction.

  Dans chaque catégorie, le chemin dont la dernière transaction est la plus récente passe
  en premier (puis le plus court, puis l'ordre des identifiants). Un chemin n'est ajouté
  que si ses nouvelles transactions tiennent en entier dans le budget restant : E2 peut
  être plus petite que k, ou vide.

Comme pour les descripteurs, seules les transactions d'une minute strictement antérieure
sont visibles. Les deux sélections tiennent donc dans le contexte strict à deux sauts du
GNN. Les fonctions `reference_*` refont les mêmes sélections en Python sur un ensemble de
transactions : contrôle croisé de Cypher et recalcul après une perturbation du graphe.
"""

import time

import numpy as np

from xai_aml.descriptors import _BEFORE, _INCREASING, TARGET

NEIGHBOURS = TARGET + f"""CALL (t, u, v) {{
  UNWIND [u, v] AS account
  MATCH (account)-[:SENT|TO]-(x:Transaction)
  WHERE {_BEFORE}
  WITH DISTINCT x
  ORDER BY x.timestamp DESC, x.tx_id
  LIMIT $k
  RETURN collect(x.tx_id) AS selection
}}
RETURN t.tx_id AS tx_id, selection"""

PATH_KINDS = ("cycle", "chaîne amont de 2", "chaîne amont de 1")

PATHS = TARGET + f"""CALL (t, u, v) {{
  MATCH (v) ((:Account)-[:SENT]->(x:Transaction WHERE {_BEFORE})-[:TO]->(:Account)){{1,3}} (u)
  WHERE {_INCREASING}
  RETURN 0 AS kind, x AS path
  UNION ALL
  MATCH (:Account) ((:Account)-[:SENT]->(x:Transaction WHERE {_BEFORE})-[:TO]->(:Account)){{2}} (u)
  WHERE {_INCREASING}
  RETURN 1 AS kind, x AS path
  UNION ALL
  MATCH (:Account)-[:SENT]->(x:Transaction)-[:TO]->(u)
  WHERE {_BEFORE}
  RETURN 2 AS kind, [x] AS path
}}
WITH t, kind, [y IN path | y.tx_id] AS ids, path[-1].timestamp AS last
ORDER BY kind, last DESC, size(ids), reduce(s = '', i IN ids | s + i + ' ')
WITH t, collect({{kind: kind, ids: ids}}) AS paths
WITH t, paths, reduce(acc = {{ids: [], kinds: []}}, p IN paths |
  CASE WHEN size([i IN p.ids WHERE NOT i IN acc.ids]) > 0
        AND size(acc.ids) + size([i IN p.ids WHERE NOT i IN acc.ids]) <= $k
       THEN {{ids: acc.ids + [i IN p.ids WHERE NOT i IN acc.ids], kinds: acc.kinds + [p.kind]}}
       ELSE acc END) AS chosen
RETURN t.tx_id AS tx_id, chosen.ids AS selection, chosen.kinds AS units,
       [kind IN range(0, 2) | size([p IN paths WHERE p.kind = kind])] AS available"""


def cypher_candidates(store, dataset_id, tx_ids, k, batch_size=100):
    """E1 et E2 de chaque transaction, et temps cumulé (secondes) par requête."""
    tx_ids = list(tx_ids)
    out = {tx_id: {} for tx_id in tx_ids}
    seconds = {"E1": 0.0, "E2": 0.0}
    for start in range(0, len(tx_ids), batch_size):
        ids = tx_ids[start:start + batch_size]
        started = time.perf_counter()
        rows = store.query(NEIGHBOURS, dataset=dataset_id, ids=ids, k=k)
        seconds["E1"] += time.perf_counter() - started
        for row in rows:
            out[row["tx_id"]]["E1"] = row["selection"]
        started = time.perf_counter()
        rows = store.query(PATHS, dataset=dataset_id, ids=ids, k=k)
        seconds["E2"] += time.perf_counter() - started
        for row in rows:
            out[row["tx_id"]]["E2"] = {key: row[key] for key in ("selection", "units",
                                                                 "available")}
    missing = [tx_id for tx_id, found in out.items() if "E1" not in found]
    if missing:
        raise ValueError(f"Transactions absentes de Neo4j : {missing[:3]}.")
    for found in out.values():
        # Sans aucun chemin, la sous-requête ne renvoie pas de ligne pour la cible.
        found.setdefault("E2", {"selection": [], "units": [], "available": [0, 0, 0]})
    return out, seconds


def reference_neighbours(source, target, timestamp, tx_ids, position, k):
    """E1 en Python, sur un ensemble de transactions contenant la cible `position`."""
    source, target, timestamp = map(np.asarray, (source, target, timestamp))
    u, v, limit = source[position], target[position], timestamp[position]
    found = [i for i in range(len(source)) if timestamp[i] < limit
             and (source[i] in (u, v) or target[i] in (u, v))]
    found.sort(key=lambda i: (-timestamp[i], tx_ids[i]))
    return [tx_ids[i] for i in found[:k]]


def _walks(source, target, timestamp, start, end, length):
    """Chemins de `length` transactions distinctes, d'horodatage croissant, vers `end`."""
    into = {}
    for i in range(len(source)):
        into.setdefault(target[i], []).append(i)
    found = []

    def walk(account, depth, latest, path):
        for i in into.get(account, []):
            if timestamp[i] > latest or i in path:
                continue
            if depth == 1:
                if start is None or source[i] == start:
                    found.append([i, *path])
            else:
                walk(source[i], depth - 1, timestamp[i], [i, *path])

    walk(end, length, np.inf, [])
    return found


def reference_paths(source, target, timestamp, tx_ids, position, k):
    """E2 en Python : sélection, catégories des chemins retenus, chemins disponibles."""
    source, target, timestamp = map(np.asarray, (source, target, timestamp))
    u, v, limit = source[position], target[position], timestamp[position]
    before = np.flatnonzero(timestamp < limit)
    s, d, ts = source[before], target[before], timestamp[before]
    ids = [tx_ids[i] for i in before]
    paths = [(0, p) for n in (1, 2, 3) for p in _walks(s, d, ts, v, u, n)]
    paths += [(1, p) for p in _walks(s, d, ts, None, u, 2)]
    paths += [(2, p) for p in _walks(s, d, ts, None, u, 1)]
    paths = [(kind, [ids[i] for i in p], ts[p[-1]]) for kind, p in paths]
    paths.sort(key=lambda p: (p[0], -p[2], len(p[1]), "".join(i + " " for i in p[1])))
    chosen, units = [], []
    for kind, path, _ in paths:
        new = [i for i in path if i not in chosen]
        if new and len(chosen) + len(new) <= k:
            chosen += new
            units.append(kind)
    available = [sum(1 for p in paths if p[0] == kind) for kind in range(3)]
    return {"selection": chosen, "units": units, "available": available}
