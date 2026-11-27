import uuid

import pandas as pd
import pytest

from xai_aml.data import CANONICAL
from xai_aml.descriptors import DEGREES, DESCRIPTORS, local_descriptors, reference_degrees
from xai_aml.neo4j_store import Neo4jStore

# (émetteur, destinataire, minute). La cible t2 (C→A, minute 4) ferme le cycle A→B→C.
EDGES = [("A", "B", 0), ("B", "C", 2), ("C", "A", 4), ("C", "A", 4), ("C", "A", 1),
         ("A", "B", 6), ("D", "C", 0), ("B", "D", 3)]


def frame(dataset_id):
    rows = [{"tx_id": f"{dataset_id}:{i}", "source_row": i, "source": "1:" + u,
             "target": "1:" + v, "from_bank": "1", "from_account": u, "to_bank": "1",
             "to_account": v, "timestamp": 1_662_000_000 + 60 * minute,
             "amount_received": 10.0, "amount_paid": 10.0, "receiving_currency": "USD",
             "payment_currency": "USD", "payment_format": "ACH", "label": 0,
             "split": "train"} for i, (u, v, minute) in enumerate(EDGES)]
    return pd.DataFrame(rows)[CANONICAL]


@pytest.mark.integration
def test_descriptors_use_only_strictly_earlier_transactions():
    dataset_id = "integration-" + uuid.uuid4().hex
    df = frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            result, seconds = local_descriptors(store, dataset_id, df.tx_id, batch_size=3)
            assert set(seconds) == {"degrees", "cycles", "upstream"}
            rows = result.set_index("tx_id")
            # Cible t2 : t3 (même minute) et t5 (postérieure) sont ignorées ; t4 est un
            # virement parallèle antérieur ; A→B→D→C ne respecte pas l'ordre du temps.
            assert rows.loc[f"{dataset_id}:2"].to_dict() == {
                "src_out": 1, "src_in": 2, "dst_in": 1, "dst_out": 1,
                "src_counterparties": 1, "dst_counterparties": 1, "parallel": 1,
                "cycles_len2": 0, "cycles_len3": 1, "cycles_len4": 0, "upstream_paths_2": 1,
            }
            # Première transaction : rien n'est encore connu.
            assert rows.loc[f"{dataset_id}:0"].to_dict() == dict.fromkeys(DESCRIPTORS, 0)
            reference = reference_degrees(df, df.tx_id).set_index("tx_id")
            pd.testing.assert_frame_equal(rows[DEGREES], reference[DEGREES], check_dtype=False)
            with pytest.raises(ValueError, match="absente"):
                local_descriptors(store, dataset_id, ["missing"])
        finally:
            store.delete_dataset(dataset_id)
