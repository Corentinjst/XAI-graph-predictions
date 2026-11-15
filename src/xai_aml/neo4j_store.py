"""Neo4j stocke les données et la provenance ; le GNN lit un export stable."""

import json
import os

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

from xai_aml.common import ROOT
from xai_aml.data import CANONICAL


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

    def import_transactions(self, df, manifest, batch_size=2000):
        self.query("CREATE CONSTRAINT aml_account IF NOT EXISTS "
                   "FOR (a:Account) REQUIRE (a.dataset_id, a.uid) IS UNIQUE")
        self.query("CREATE CONSTRAINT aml_dataset IF NOT EXISTS "
                   "FOR (d:Dataset) REQUIRE d.id IS UNIQUE")
        self.query("CREATE CONSTRAINT aml_explanation IF NOT EXISTS "
                   "FOR (e:Explanation) REQUIRE e.id IS UNIQUE")
        self.query("CREATE INDEX aml_transaction IF NOT EXISTS "
                   "FOR ()-[t:TRANSACTION]-() ON (t.dataset_id, t.tx_id)")
        dataset_id = manifest["dataset_id"]
        self.query("MERGE (d:Dataset {id: $id}) SET d.manifest = $manifest",
                   id=dataset_id, manifest=json.dumps(manifest))
        query = """
        UNWIND $rows AS row
        MERGE (u:Account {dataset_id: $dataset, uid: row.source})
          SET u.bank = row.from_bank, u.account = row.from_account
        MERGE (v:Account {dataset_id: $dataset, uid: row.target})
          SET v.bank = row.to_bank, v.account = row.to_account
        MERGE (u)-[t:TRANSACTION {dataset_id: $dataset, tx_id: row.tx_id}]->(v)
          SET t += row
        """
        for start in range(0, len(df), batch_size):
            self.query(query, rows=df.iloc[start:start + batch_size].to_dict("records"),
                       dataset=dataset_id)

    def fetch_transactions(self, dataset_id):
        rows = self.query("""
            MATCH ()-[t:TRANSACTION {dataset_id: $dataset}]->()
            RETURN properties(t) AS row ORDER BY t.timestamp, t.source_row
        """, dataset=dataset_id)
        return pd.DataFrame([r["row"] for r in rows])[CANONICAL]

    def save_explanation(self, record):
        ids = [record["target_tx_id"]] + record["selected_tx_ids"]
        count = self.query("""
            MATCH ()-[t:TRANSACTION {dataset_id: $dataset}]->()
            WHERE t.tx_id IN $ids RETURN count(DISTINCT t.tx_id) AS n
        """, dataset=record["dataset_id"], ids=ids)[0]["n"]
        if count != len(set(ids)):
            raise ValueError("L'explication référence une transaction absente de Neo4j.")
        properties = {k: v for k, v in record.items() if k != "metrics"}
        properties["metrics_json"] = json.dumps(record["metrics"], allow_nan=False)
        self.query("MERGE (e:Explanation {id: $id}) SET e += $properties",
                   id=record["id"], properties=properties)
