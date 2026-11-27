import uuid

import pandas as pd
import pytest

from xai_aml.data import CANONICAL
from xai_aml.neo4j_store import Neo4jStore


@pytest.mark.integration
def test_neo4j_roundtrip_idempotency_and_provenance(transactions):
    dataset_id = "integration-" + uuid.uuid4().hex
    with Neo4jStore() as store:
        try:
            manifest = {"dataset_id": dataset_id}
            store.import_transactions(transactions, manifest)
            store.import_transactions(transactions, manifest)
            restored = store.fetch_transactions(dataset_id)
            pd.testing.assert_frame_equal(restored, transactions[CANONICAL], check_dtype=False)
            store.save_explanation({
                "id": dataset_id + ":explanation", "dataset_id": dataset_id,
                "target_tx_id": "fixture:0", "selected_tx_ids": ["fixture:1"],
                "metrics": {"sufficiency_gap": 0.01},
            })
            assert store.query("MATCH (e:Explanation {dataset_id: $id}) RETURN count(e) AS n",
                               id=dataset_id)[0]["n"] == 1
            pattern = {"id": "p:0", "dataset_id": dataset_id, "attempt": 0, "type": "FAN-OUT",
                       "detail": "", "tx_ids": ["fixture:1", "fixture:3"], "lines_total": 2,
                       "lines_matched": 2, "complete": True}
            store.import_patterns([pattern])
            store.import_patterns([pattern])
            assert store.fetch_patterns(dataset_id) == [pattern]
            with pytest.raises(ValueError, match="absente"):
                store.import_patterns([{**pattern, "id": "p:1", "tx_ids": ["missing"]}])
        finally:
            # Nettoyage limité à l'identifiant aléatoire créé par CE test.
            store.query("MATCH (a:Account {dataset_id: $id}) DETACH DELETE a", id=dataset_id)
            store.query("MATCH (e:Explanation {dataset_id: $id}) DELETE e", id=dataset_id)
            store.query("MATCH (p:Pattern {dataset_id: $id}) DELETE p", id=dataset_id)
            store.query("MATCH (d:Dataset {id: $id}) DELETE d", id=dataset_id)
