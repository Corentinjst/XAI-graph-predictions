"""Neo4j stocke le Property Graph et la provenance ; le GNN lit un export stable.

Schéma (chaque élément porte le `dataset_id` de la fenêtre importée) :

    (:Account)-[:HELD_AT]->(:Bank)
    (:Account)-[:SENT]->(:Transaction)-[:TO]->(:Account)
    (:Transaction)-[:IN_PATTERN {line}]->(:Pattern)            vérité terrain
    (:Explanation)-[:EXPLAINS]->(:Transaction)                  cible expliquée
    (:Explanation)-[:INCLUDES {rank, score}]->(:Transaction)    transactions retenues

Une transaction est un nœud : c'est l'objet classé, et une explication ou un motif
est un ensemble de transactions, relié à elles dans le graphe.
"""

import json
import os

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

from xai_aml.common import ROOT
from xai_aml.data import CANONICAL

# Propriétés propres au nœud Transaction ; banques et comptes sont portés par la structure.
TRANSACTION_PROPERTIES = [
    "tx_id", "source_row", "timestamp", "amount_received", "receiving_currency",
    "amount_paid", "payment_currency", "payment_format", "label", "split",
]
SCHEMA = [
    "CREATE CONSTRAINT aml_dataset IF NOT EXISTS FOR (d:Dataset) REQUIRE d.id IS UNIQUE",
    "CREATE CONSTRAINT aml_bank IF NOT EXISTS "
    "FOR (b:Bank) REQUIRE (b.dataset_id, b.id) IS UNIQUE",
    "CREATE CONSTRAINT aml_account IF NOT EXISTS "
    "FOR (a:Account) REQUIRE (a.dataset_id, a.uid) IS UNIQUE",
    "CREATE CONSTRAINT aml_transaction_id IF NOT EXISTS "
    "FOR (t:Transaction) REQUIRE (t.dataset_id, t.tx_id) IS UNIQUE",
    "CREATE CONSTRAINT aml_pattern IF NOT EXISTS "
    "FOR (p:Pattern) REQUIRE (p.dataset_id, p.id) IS UNIQUE",
    "CREATE CONSTRAINT aml_explanation IF NOT EXISTS FOR (e:Explanation) REQUIRE e.id IS UNIQUE",
    "CREATE INDEX aml_transaction_time IF NOT EXISTS "
    "FOR (t:Transaction) ON (t.dataset_id, t.timestamp)",
    "CREATE INDEX aml_transaction_split IF NOT EXISTS "
    "FOR (t:Transaction) ON (t.dataset_id, t.split)",
    # Ancien schéma (transactions en relations) : index devenu inutile.
    "DROP INDEX aml_transaction IF EXISTS",
]


# Justesse : transactions de l'explication qui appartiennent à un motif de la cible, et
# partie du motif antérieure à la cible (ce qu'une explication causale peut retrouver).
CORRECTNESS_QUERY = """
MATCH (e:Explanation {dataset_id: $dataset, run: $run})-[:EXPLAINS]->(t:Transaction)
WHERE EXISTS { (t)-[:IN_PATTERN]->(:Pattern) }
RETURN e.id AS id,
       COUNT { (e)-[:INCLUDES]->() } AS size,
       COUNT { MATCH (e)-[:INCLUDES]->(x:Transaction)
               WHERE EXISTS { (t)-[:IN_PATTERN]->(:Pattern)<-[:IN_PATTERN]-(x) }
               RETURN DISTINCT x } AS hits,
       COUNT { MATCH (t)-[:IN_PATTERN]->(:Pattern)<-[:IN_PATTERN]-(m:Transaction)
               WHERE m.timestamp < t.timestamp
               RETURN DISTINCT m } AS prior_mates
"""


class Neo4jStore:
    def __init__(self):
        load_dotenv(ROOT / ".env")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", "bolt://localhost:7688"),
            auth=(os.getenv("NEO4J_USER", "neo4j"), os.environ["NEO4J_PASSWORD"]),
        )
        self.driver.verify_connectivity()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.driver.close()

    def query(self, query, **params):
        with self.driver.session(database=self.database) as session:
            return session.run(query, **params).data()

    def profile(self, query, **params):
        """`PROFILE` d'une requête : accès à la base (db hits) et durée en millisecondes."""
        def hits(plan):
            return plan.get("dbHits", 0) + sum(hits(child) for child in plan.get("children", []))
        with self.driver.session(database=self.database) as session:
            summary = session.run("PROFILE " + query, **params).consume()
        return {"db_hits": hits(summary.profile),
                "milliseconds": summary.result_available_after + summary.result_consumed_after}

    def ensure_schema(self):
        for statement in SCHEMA:
            self.query(statement)

    def import_transactions(self, df, manifest, batch_size=5000):
        self.ensure_schema()
        dataset_id = manifest["dataset_id"]
        self.query("MERGE (d:Dataset {id: $id}) SET d.manifest = $manifest",
                   id=dataset_id, manifest=json.dumps(manifest))
        # 1. Banques et comptes, une seule fois chacun.
        accounts = pd.concat([
            df[["source", "from_bank", "from_account"]].set_axis(["uid", "bank", "account"], axis=1),
            df[["target", "to_bank", "to_account"]].set_axis(["uid", "bank", "account"], axis=1),
        ]).drop_duplicates("uid")
        for start in range(0, len(accounts), batch_size):
            self.query("""
                UNWIND $rows AS row
                MERGE (b:Bank {dataset_id: $dataset, id: row.bank})
                MERGE (a:Account {dataset_id: $dataset, uid: row.uid})
                  SET a.bank = row.bank, a.account = row.account
                MERGE (a)-[:HELD_AT]->(b)
            """, rows=accounts.iloc[start:start + batch_size].to_dict("records"),
                       dataset=dataset_id)
        # 2. Transactions et leurs deux extrémités ; les virements parallèles restent distincts.
        rows = df[["source", "target", *TRANSACTION_PROPERTIES]]
        for start in range(0, len(rows), batch_size):
            self.query("""
                UNWIND $rows AS row
                MATCH (u:Account {dataset_id: $dataset, uid: row.source})
                MATCH (v:Account {dataset_id: $dataset, uid: row.target})
                MERGE (t:Transaction {dataset_id: $dataset, tx_id: row.tx_id})
                  SET t += row {.*, source: null, target: null}
                MERGE (u)-[:SENT]->(t)
                MERGE (t)-[:TO]->(v)
            """, rows=rows.iloc[start:start + batch_size].to_dict("records"),
                       dataset=dataset_id)

    def fetch_transactions(self, dataset_id, chunk_seconds=6 * 3600):
        """Export reconstruit depuis la structure : comptes et banques viennent des nœuds.

        Lu par tranches de temps disjointes et croissantes (index sur `timestamp`) : l'ordre
        global (minute, ligne source) est celui d'une seule requête, sans trier en mémoire
        tout le jeu, ce qui dépassait le tas de Neo4j au-delà de 900 000 transactions.
        """
        bounds = self.query("""
            MATCH (t:Transaction {dataset_id: $dataset})
            RETURN min(t.timestamp) AS first, max(t.timestamp) AS last
        """, dataset=dataset_id)[0]
        rows = []
        if bounds["first"] is not None:
            for start in range(bounds["first"], bounds["last"] + 1, chunk_seconds):
                rows += self.query("""
                    MATCH (t:Transaction {dataset_id: $dataset})
                    WHERE $start <= t.timestamp < $stop
                    MATCH (u:Account)-[:SENT]->(t)-[:TO]->(v:Account)
                    RETURN t {.*, source: u.uid, target: v.uid, from_bank: u.bank,
                              from_account: u.account, to_bank: v.bank,
                              to_account: v.account} AS row
                    ORDER BY t.timestamp, t.source_row
                """, dataset=dataset_id, start=start, stop=start + chunk_seconds)
        return pd.DataFrame([r["row"] for r in rows])[CANONICAL]

    def import_patterns(self, records):
        """Vérité terrain : un nœud par tentative, relié à ses transactions."""
        self.ensure_schema()
        datasets = {r["dataset_id"] for r in records}
        if len(datasets) > 1:
            raise ValueError("Les motifs importés doivent provenir d'un seul dataset.")
        for dataset_id in datasets:
            self._check_transactions(dataset_id, [t for r in records for t in r["tx_ids"]],
                                     "Un motif")
        self.query("""
            UNWIND $records AS record
            MERGE (p:Pattern {dataset_id: record.dataset_id, id: record.id})
              SET p += record {.*, tx_ids: null, lines: null}
            WITH p, record
            UNWIND range(0, size(record.tx_ids) - 1) AS i
            MATCH (t:Transaction {dataset_id: record.dataset_id, tx_id: record.tx_ids[i]})
            MERGE (t)-[r:IN_PATTERN]->(p)
              SET r.line = record.lines[i]
        """, records=records)

    def fetch_patterns(self, dataset_id):
        rows = self.query("""
            MATCH (p:Pattern {dataset_id: $dataset})
            OPTIONAL MATCH (t:Transaction)-[r:IN_PATTERN]->(p)
            WITH p, t, r ORDER BY r.line
            WITH p, collect(t.tx_id) AS tx_ids, collect(r.line) AS lines
            RETURN p {.*, tx_ids: tx_ids, lines: lines} AS row ORDER BY p.attempt
        """, dataset=dataset_id)
        return [r["row"] for r in rows]

    def _check_transactions(self, dataset_id, tx_ids, owner):
        count = self.query("""
            MATCH (t:Transaction {dataset_id: $dataset})
            WHERE t.tx_id IN $ids RETURN count(DISTINCT t) AS n
        """, dataset=dataset_id, ids=tx_ids)[0]["n"]
        if count != len(set(tx_ids)):
            raise ValueError(f"{owner} référence une transaction absente de Neo4j.")

    def save_explanation(self, record):
        """Nœud Explanation relié à sa cible et, dans l'ordre, aux transactions retenues."""
        selected = record["selected_tx_ids"]
        self._check_transactions(record["dataset_id"], [record["target_tx_id"]] + selected,
                                 "L'explication")
        relational = {"metrics", "target_tx_id", "selected_tx_ids", "selected_scores"}
        properties = {k: v for k, v in record.items() if k not in relational}
        properties["metrics_json"] = json.dumps(record["metrics"], allow_nan=False)
        scores = record.get("selected_scores", [None] * len(selected))
        self.query("""
            MERGE (e:Explanation {id: $id}) SET e += $properties
            WITH e
            OPTIONAL MATCH (e)-[old:EXPLAINS|INCLUDES]->()
            DELETE old
            WITH DISTINCT e
            MATCH (target:Transaction {dataset_id: $dataset, tx_id: $target})
            MERGE (e)-[:EXPLAINS]->(target)
            WITH e
            UNWIND range(0, size($selected) - 1) AS rank
            MATCH (t:Transaction {dataset_id: $dataset, tx_id: $selected[rank]})
            MERGE (e)-[r:INCLUDES]->(t)
              SET r.rank = rank, r.score = $scores[rank]
        """, id=record["id"], properties=properties, dataset=record["dataset_id"],
                   target=record["target_tx_id"], selected=selected, scores=scores)

    def save_explanations(self, records, batch_size=500):
        """Comme `save_explanation`, par lots ; une explication sans transaction (E5)
        n'a pas de relation `INCLUDES`."""
        relational = {"metrics", "target_tx_id", "selected_tx_ids", "selected_scores"}
        for dataset_id in {r["dataset_id"] for r in records}:
            ids = {t for r in records if r["dataset_id"] == dataset_id
                   for t in [r["target_tx_id"], *r["selected_tx_ids"]]}
            self._check_transactions(dataset_id, list(ids), "Une explication")
        rows = [{"id": r["id"], "dataset_id": r["dataset_id"], "target": r["target_tx_id"],
                 "selected": r["selected_tx_ids"],
                 "scores": r.get("selected_scores") or [None] * len(r["selected_tx_ids"]),
                 "properties": {**{k: v for k, v in r.items() if k not in relational},
                                "metrics_json": json.dumps(r["metrics"], allow_nan=False)}}
                for r in records]
        for start in range(0, len(rows), batch_size):
            self.query("""
                UNWIND $rows AS row
                MERGE (e:Explanation {id: row.id}) SET e += row.properties
                WITH e, row
                CALL (e) { OPTIONAL MATCH (e)-[old:EXPLAINS|INCLUDES]->() DELETE old }
                MATCH (target:Transaction {dataset_id: row.dataset_id, tx_id: row.target})
                MERGE (e)-[:EXPLAINS]->(target)
                WITH e, row
                CALL (e, row) {
                  UNWIND range(0, size(row.selected) - 1) AS rank
                  MATCH (t:Transaction {dataset_id: row.dataset_id, tx_id: row.selected[rank]})
                  MERGE (e)-[r:INCLUDES]->(t)
                    SET r.rank = rank, r.score = row.scores[rank]
                }
            """, rows=rows[start:start + batch_size])

    def fetch_explanation(self, explanation_id):
        rows = self.query("""
            MATCH (e:Explanation {id: $id})-[:EXPLAINS]->(target:Transaction)
            OPTIONAL MATCH (e)-[r:INCLUDES]->(t:Transaction)
            WITH e, target, r, t ORDER BY r.rank
            WITH e, target, collect(t.tx_id) AS selected
            RETURN e {.*, target_tx_id: target.tx_id, selected_tx_ids: selected} AS row
        """, id=explanation_id)
        return rows[0]["row"] if rows else None

    def delete_dataset(self, dataset_id):
        """Supprimer tout ce qui appartient à une fenêtre importée, par lots."""
        for label in ("Explanation", "Pattern", "Transaction", "Account", "Bank"):
            self.query(f"""
                MATCH (n:{label} {{dataset_id: $id}})
                CALL (n) {{ DETACH DELETE n }} IN TRANSACTIONS OF 10000 ROWS
            """, id=dataset_id)
        self.query("MATCH (d:Dataset {id: $id}) DELETE d", id=dataset_id)
