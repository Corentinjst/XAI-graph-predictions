import uuid

import pandas as pd
import pytest

from xai_aml.descriptors import (DEGREES, DESCRIPTORS, RECENCY, local_descriptors,
                                 reference_descriptors)
from xai_aml.neo4j_store import Neo4jStore


@pytest.mark.integration
def test_descriptors_use_only_strictly_earlier_transactions(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            result, seconds = local_descriptors(store, dataset_id, df.tx_id, batch_size=3)
            assert set(seconds) == {"degrees", "cycles", "upstream", "recency"}
            rows = result.set_index("tx_id")
            # Cible t2 : t3 (même minute) et t5 (postérieure) sont ignorées ; t4 est un
            # virement parallèle antérieur ; A→B→D→C ne respecte pas l'ordre du temps.
            # Dernières transactions antérieures : t1 (minute 2) pour C, t4 (minute 1) pour A.
            assert rows.loc[f"{dataset_id}:2"].to_dict() == {
                "src_out": 1, "src_in": 2, "dst_in": 1, "dst_out": 1,
                "src_counterparties": 1, "dst_counterparties": 1, "parallel": 1,
                "cycles_len2": 0, "cycles_len3": 1, "cycles_len4": 0, "upstream_paths_2": 1,
                "src_since_last": 2, "dst_since_last": 3,
            }
            # Première transaction : rien n'est encore connu.
            assert rows.loc[f"{dataset_id}:0"].to_dict() == {
                **dict.fromkeys(DESCRIPTORS, 0), "src_since_last": -1, "dst_since_last": -1}
            reference = reference_descriptors(df, df.tx_id).set_index("tx_id")
            pd.testing.assert_frame_equal(rows[DEGREES + RECENCY], reference[DEGREES + RECENCY],
                                          check_dtype=False)
            with pytest.raises(ValueError, match="absente"):
                local_descriptors(store, dataset_id, ["missing"])
        finally:
            store.delete_dataset(dataset_id)
