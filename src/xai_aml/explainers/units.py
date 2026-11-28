"""Unités nommées et propriétés d'absence : les briques de l'explication guidée.

Autour d'une cible u→v, et parmi les transactions d'une minute strictement antérieure :

- **unités de voisinage** : éventail sortant de u (vers d'autres comptes que v),
  virements reçus par u, éventail entrant vers v (depuis d'autres comptes que u),
  virements émis par v, virements parallèles u→v ;
- **chemins** : les cycles v⇝u et les chaînes amont w→y→u, dans l'ordre de E2 ;
- **propriétés d'absence** : relation nouvelle (aucun u→v antérieur), émetteur sans
  passé, destinataire sans passé.

Une absence ne peut pas être « retirée » : on la contredit en ajoutant une transaction
antérieure fictive (`Contradiction`). La requête `UNITS` extrait tout dans Neo4j ;
`reference_units` refait le même calcul en Python sur un ensemble de transactions.
"""

import numpy as np

from xai_aml.descriptors import _BEFORE, _INCREASING, TARGET
from xai_aml.explainers.cypher import _walks
from xai_aml.scorers import Added

GROUP_UNITS = {
    "fan_out_u": "éventail sortant de u",
    "received_u": "virements reçus par u",
    "fan_in_v": "éventail entrant vers v",
    "sent_v": "virements émis par v",
    "parallel": "virements parallèles u→v",
}
ABSENCES = {"new_relation": "relation nouvelle", "new_sender": "émetteur sans passé",
            "new_receiver": "destinataire sans passé"}


def _ids(pattern, condition=""):
    return (f"COLLECT {{ MATCH {pattern} WHERE {_BEFORE}{condition} "
            f"RETURN x.tx_id AS member ORDER BY member }}")


def _paths(start, length, limit):
    return (f"COLLECT {{ MATCH {start} ((:Account)-[:SENT]->(x:Transaction WHERE {_BEFORE})"
            f"-[:TO]->(:Account)){{{length}}} (u) WHERE {_INCREASING} "
            f"WITH [y IN x | y.tx_id] AS ids, x[-1].timestamp AS last "
            f"ORDER BY last DESC, size(ids), reduce(s = '', i IN ids | s + i + ' ') "
            f"LIMIT {limit} RETURN ids }}")


def units_query(cycles=5, chains=5):
    groups = {
        "fan_out_u": _ids("(u)-[:SENT]->(x:Transaction)-[:TO]->(w:Account)", " AND w <> v"),
        "received_u": _ids("(:Account)-[:SENT]->(x:Transaction)-[:TO]->(u)"),
        "fan_in_v": _ids("(w:Account)-[:SENT]->(x:Transaction)-[:TO]->(v)", " AND w <> u"),
        "sent_v": _ids("(v)-[:SENT]->(x:Transaction)-[:TO]->(:Account)"),
        "parallel": _ids("(u)-[:SENT]->(x:Transaction)-[:TO]->(v)"),
        "cycles": _paths("(v)", "1,3", cycles),
        "chains": _paths("(:Account)", "2", chains),
        "new_sender": f"COUNT {{ (u)-[:SENT|TO]-(x:Transaction) WHERE {_BEFORE} }} = 0",
        "new_receiver": f"COUNT {{ (v)-[:SENT|TO]-(x:Transaction) WHERE {_BEFORE} }} = 0",
    }
    return TARGET + "RETURN t.tx_id AS tx_id,\n  " + ",\n  ".join(
        f"{expression} AS {name}" for name, expression in groups.items())


def _finish(row):
    row = dict(row)
    row["new_relation"] = not row["parallel"]
    return row


def cypher_units(store, dataset_id, tx_ids, cycles=5, chains=5, batch_size=100):
    query = units_query(cycles, chains)
    out = {}
    for start in range(0, len(tx_ids), batch_size):
        for row in store.query(query, dataset=dataset_id,
                               ids=list(tx_ids[start:start + batch_size])):
            tx_id = row.pop("tx_id")
            out[tx_id] = _finish(row)
    missing = set(tx_ids) - set(out)
    if missing:
        raise ValueError(f"Transactions absentes de Neo4j : {sorted(missing)[:3]}.")
    return out


def reference_units(source, target, timestamp, tx_ids, position, cycles=5, chains=5):
    """Les mêmes unités en Python, sur un ensemble de transactions contenant la cible."""
    source, target, timestamp = map(np.asarray, (source, target, timestamp))
    u, v, limit = source[position], target[position], timestamp[position]
    before = np.flatnonzero(timestamp < limit)
    s, d, ts = source[before], target[before], timestamp[before]
    ids = [tx_ids[i] for i in before]

    def chosen(mask):
        return sorted(ids[i] for i in np.flatnonzero(mask))

    def ordered(paths, limit_count):
        paths = [([ids[i] for i in p], ts[p[-1]]) for p in paths]
        paths.sort(key=lambda p: (-p[1], len(p[0]), "".join(i + " " for i in p[0])))
        return [p[0] for p in paths[:limit_count]]

    row = {
        "fan_out_u": chosen((s == u) & (d != v)), "received_u": chosen(d == u),
        "fan_in_v": chosen((d == v) & (s != u)), "sent_v": chosen(s == v),
        "parallel": chosen((s == u) & (d == v)),
        "cycles": ordered([p for n in (1, 2, 3) for p in _walks(s, d, ts, v, u, n)], cycles),
        "chains": ordered(_walks(s, d, ts, None, u, 2), chains),
        "new_sender": not bool(((s == u) | (d == u)).any()),
        "new_receiver": not bool(((s == v) | (d == v)).any()),
    }
    return _finish(row)


class Contradiction:
    """Transactions fictives qui contredisent des propriétés d'absence de la cible.

    La transaction est datée de t − Δ (Δ en secondes) ; ses attributs sont ceux d'un
    donneur, date réencodée. Pour un compte sans passé, le sens alterne d'un donneur au
    suivant (envoi vers un compte nouveau, puis réception depuis un compte nouveau) :
    la moyenne sur les donneurs couvre les deux sens.
    """

    def __init__(self, context, timestamp, delays, time_column, time_mean, time_std):
        self.u, self.v = context.edge_index[:, int(context.target_pos)].tolist()
        self.timestamp, self.delays = int(timestamp), delays
        self.column, self.mean, self.std = time_column, time_mean, time_std

    def _row(self, donor, when):
        row = np.array(donor, dtype=np.float64, copy=True)
        row[self.column] = (when / 3600 - self.mean) / self.std
        return tuple(row.tolist())

    def __call__(self, absences, donor, index):
        added = []
        for name in absences:
            if name == "relation nouvelle":
                when = self.timestamp - self.delays["source"]
                added.append(Added(self.u, self.v, when, self._row(donor, when)))
            else:
                account, fresh, side = ((self.u, -1, "source") if name == "émetteur sans passé"
                                        else (self.v, -2, "target"))
                when = self.timestamp - self.delays[side]
                pair = (account, fresh) if index % 2 == 0 else (fresh, account)
                added.append(Added(*pair, when, self._row(donor, when)))
        return added
