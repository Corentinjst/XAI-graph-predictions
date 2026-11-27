"""Descripteurs du voisinage local d'une transaction, calculés en Cypher dans Neo4j.

Tout est mesuré sur les transactions d'une minute **strictement antérieure** à la cible
(même règle que le protocole `strict`) : les descripteurs décrivent ce qui est connu au
moment de la prédiction et peuvent donc servir de features.

Trois familles de requêtes, chronométrées séparément :

- `degrees` : degrés des deux comptes, contreparties distinctes, virements parallèles ;
- `cycles` : chemins v→…→u de 1 à 3 transactions qui ferment un cycle avec la cible u→v ;
- `upstream` : chemins w→y→u de 2 transactions qui aboutissent à l'émetteur.

Un chemin respecte le temps : ses transactions sont d'horodatage croissant (égalités
admises, la minute ne permettant pas de les ordonner). Les comptages de chemins sont
plafonnés (`path_cap`) pour borner le coût sur les comptes très connectés.
"""

import time

import numpy as np
import pandas as pd

DEGREES = ["src_out", "src_in", "dst_in", "dst_out", "src_counterparties",
           "dst_counterparties", "parallel"]
CYCLES = ["cycles_len2", "cycles_len3", "cycles_len4"]
UPSTREAM = ["upstream_paths_2"]
DESCRIPTORS = DEGREES + CYCLES + UPSTREAM
FAMILIES = {"degrees": DEGREES, "cycles": CYCLES, "upstream": UPSTREAM}

_TARGET = """
UNWIND $ids AS id
MATCH (u:Account)-[:SENT]->(t:Transaction {dataset_id: $dataset, tx_id: id})-[:TO]->(v:Account)
"""
_INCREASING = "all(i IN range(0, size(x) - 2) WHERE x[i].timestamp <= x[i + 1].timestamp)"

QUERIES = {
    "degrees": _TARGET + """
RETURN t.tx_id AS tx_id,
  COUNT { (u)-[:SENT]->(x:Transaction) WHERE x.timestamp < t.timestamp } AS src_out,
  COUNT { (x:Transaction)-[:TO]->(u) WHERE x.timestamp < t.timestamp } AS src_in,
  COUNT { (x:Transaction)-[:TO]->(v) WHERE x.timestamp < t.timestamp } AS dst_in,
  COUNT { (v)-[:SENT]->(x:Transaction) WHERE x.timestamp < t.timestamp } AS dst_out,
  COUNT { MATCH (u)-[:SENT]->(x:Transaction)-[:TO]->(w:Account)
          WHERE x.timestamp < t.timestamp RETURN DISTINCT w } AS src_counterparties,
  COUNT { MATCH (w:Account)-[:SENT]->(x:Transaction)-[:TO]->(v)
          WHERE x.timestamp < t.timestamp RETURN DISTINCT w } AS dst_counterparties,
  COUNT { (u)-[:SENT]->(x:Transaction)-[:TO]->(v) WHERE x.timestamp < t.timestamp } AS parallel
""",
    "cycles": _TARGET + "RETURN t.tx_id AS tx_id" + "".join(f""",
  COUNT {{ MATCH (v) ((:Account)-[:SENT]->(x:Transaction WHERE x.timestamp < t.timestamp)
                     -[:TO]->(:Account)){{{n}}} (u)
          WHERE {_INCREASING} RETURN 1 AS hit LIMIT $cap }} AS cycles_len{n + 1}"""
                                                    for n in (1, 2, 3)),
    "upstream": _TARGET + f"""
RETURN t.tx_id AS tx_id,
  COUNT {{ MATCH (:Account) ((:Account)-[:SENT]->(x:Transaction WHERE x.timestamp < t.timestamp)
                            -[:TO]->(:Account)){{2}} (u)
          WHERE {_INCREASING} RETURN 1 AS hit LIMIT $cap }} AS upstream_paths_2
""",
}


def local_descriptors(store, dataset_id, tx_ids, batch_size=200, path_cap=1000):
    """Descripteurs par transaction et temps cumulé (secondes) par famille de requêtes."""
    tx_ids = list(tx_ids)
    parts = {family: [] for family in QUERIES}
    seconds = dict.fromkeys(QUERIES, 0.0)
    for start in range(0, len(tx_ids), batch_size):
        ids = tx_ids[start:start + batch_size]
        for family, query in QUERIES.items():
            started = time.perf_counter()
            parts[family].extend(store.query(query, dataset=dataset_id, ids=ids, cap=path_cap))
            seconds[family] += time.perf_counter() - started
    frame = pd.DataFrame({"tx_id": tx_ids})
    for family, rows in parts.items():
        found = pd.DataFrame(rows, columns=["tx_id", *FAMILIES[family]])
        frame = frame.merge(found, on="tx_id", how="left", validate="one_to_one")
    if frame[DESCRIPTORS].isna().any().any():
        raise ValueError("Une transaction demandée est absente de Neo4j.")
    return frame[["tx_id", *DESCRIPTORS]].astype({c: "int64" for c in DESCRIPTORS}), seconds


def profile_descriptors(store, dataset_id, tx_id, path_cap=1000):
    """`PROFILE` de chaque famille sur une transaction : accès à la base et durée."""
    def hits(plan):
        return plan.get("dbHits", 0) + sum(hits(child) for child in plan.get("children", []))
    report = {}
    for family, query in QUERIES.items():
        with store.driver.session(database=store.database) as session:
            summary = session.run("PROFILE " + query, dataset=dataset_id, ids=[tx_id],
                                  cap=path_cap).consume()
        report[family] = {"db_hits": hits(summary.profile),
                          "milliseconds": summary.result_available_after
                          + summary.result_consumed_after}
    return report


def reference_degrees(frame, tx_ids):
    """Recalcul indépendant (pandas) des degrés, pour contrôler les requêtes Cypher."""
    def grouped(by, other):
        ordered = frame.sort_values("timestamp", kind="stable")
        return {key: (part.timestamp.to_numpy(), part[other].to_numpy())
                for key, part in ordered.groupby(by, sort=False)}
    out_by, in_by = grouped("source", "target"), grouped("target", "source")
    pairs = {key: np.sort(part.timestamp.to_numpy())
             for key, part in frame.groupby(["source", "target"], sort=False)}
    empty = (np.array([], dtype=np.int64), np.array([], dtype=object))
    targets = frame.set_index("tx_id").loc[list(tx_ids)]
    rows = []
    for tx_id, row in targets.iterrows():
        limit = row.timestamp

        def before(index, account):
            times, others = index.get(account, empty)
            k = np.searchsorted(times, limit, side="left")
            return k, len(set(others[:k]))
        src_out, src_cp = before(out_by, row.source)
        dst_in, dst_cp = before(in_by, row.target)
        rows.append({
            "tx_id": tx_id, "src_out": src_out, "src_in": before(in_by, row.source)[0],
            "dst_in": dst_in, "dst_out": before(out_by, row.target)[0],
            "src_counterparties": src_cp, "dst_counterparties": dst_cp,
            "parallel": int(np.searchsorted(pairs[(row.source, row.target)], limit)),
        })
    return pd.DataFrame(rows, columns=["tx_id", *DEGREES])
