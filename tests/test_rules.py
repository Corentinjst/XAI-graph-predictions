import uuid

import numpy as np
import pandas as pd
import pytest

from xai_aml.data import build_graphs
from xai_aml.descriptors import DESCRIPTORS, local_descriptors
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.rules import RULES, rule_flags, rule_query, rule_score
from xai_aml.tabular import feature_matrix

THRESHOLDS = {"fan_out": 2, "fan_in": 3}


def test_rule_score_counts_fired_rules():
    d = pd.DataFrame({name: [0, 0] for name in DESCRIPTORS})
    d.loc[0, ["src_counterparties", "dst_counterparties", "upstream_paths_2", "cycles_len3"]] = \
        [2, 3, 1, 1]
    d.loc[1, ["src_counterparties", "dst_counterparties", "parallel"]] = [1, 2, 4]
    flags = rule_flags(d, THRESHOLDS)
    assert list(flags.columns) == list(RULES)
    assert flags.loc[0].all() and not flags.loc[1].any()
    assert rule_score(d, THRESHOLDS).tolist() == [5, 0]


@pytest.mark.integration
def test_cypher_rule_query_matches_python(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            descriptors, _ = local_descriptors(store, dataset_id, df.tx_id)
            for thresholds in (THRESHOLDS, {"fan_out": 1, "fan_in": 1}):
                rows = store.query(rule_query(thresholds), dataset=dataset_id,
                                   ids=df.tx_id.tolist(), cap=1000)
                cypher = pd.DataFrame(rows).set_index("tx_id").score.reindex(df.tx_id)
                expected = rule_score(descriptors, thresholds)
                assert cypher.tolist() == expected.tolist()
                assert expected.max() > 0
        finally:
            store.delete_dataset(dataset_id)


def test_tabular_features_exclude_labels_patterns_and_ids(transactions):
    graphs, encoder = build_graphs(transactions)
    graph = graphs["train"]
    descriptors = pd.DataFrame({"tx_id": graph.tx_ids,
                                **{name: np.arange(graph.num_edges) for name in DESCRIPTORS}})
    matrix, names = feature_matrix(graph, np.arange(graph.num_edges),
                                   encoder["feature_names"], descriptors)
    assert matrix.shape == (graph.num_edges, len(names))
    assert not any(word in name.lower() for name in names
                   for word in ("label", "pattern", "tx_id", "split"))
    attributes, plain = feature_matrix(graph, np.arange(graph.num_edges),
                                       encoder["feature_names"], ports=False)
    assert "log_in_port" not in plain and "log_out_port" not in plain
    assert attributes.shape[1] == len(encoder["feature_names"]) - 2
