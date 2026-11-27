import uuid

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.ensemble import HistGradientBoostingClassifier

from xai_aml.data import ContextIndex, build_graphs, drop_edges
from xai_aml.descriptors import (DEGREES, DESCRIPTORS, RECENCY, frame_descriptors,
                                 local_descriptors, reference_descriptors)
from xai_aml.model import MultiGIN
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.scorers import M1Scorer, M2Scorer
from xai_aml.tabular import feature_matrix


def all_frame_descriptors(df, cap=1000):
    rows = [frame_descriptors(df.source, df.target, df.timestamp, i, cap) for i in range(len(df))]
    return pd.DataFrame(rows, index=df.tx_id)


def test_frame_descriptors_follow_the_cypher_definition(cycle_frame):
    df = cycle_frame("fixture")
    rows = all_frame_descriptors(df)
    # Mêmes valeurs attendues que pour les requêtes Cypher (`test_descriptors.py`).
    assert rows.loc["fixture:2"].to_dict() == {
        "src_out": 1, "src_in": 2, "dst_in": 1, "dst_out": 1,
        "src_counterparties": 1, "dst_counterparties": 1, "parallel": 1,
        "cycles_len2": 0, "cycles_len3": 1, "cycles_len4": 0, "upstream_paths_2": 1,
        "src_since_last": 2, "dst_since_last": 3,
    }
    assert rows.loc["fixture:0"].to_dict() == {
        **dict.fromkeys(DESCRIPTORS, 0), "src_since_last": -1, "dst_since_last": -1}
    reference = reference_descriptors(df, df.tx_id).set_index("tx_id")
    pd.testing.assert_frame_equal(rows[DEGREES + RECENCY], reference[DEGREES + RECENCY],
                                  check_dtype=False, check_names=False)
    # Retirer A→B (t0) coupe le cycle et la chaîne amont de t2.
    kept = df.drop(index=0).reset_index(drop=True)
    after = frame_descriptors(kept.source, kept.target, kept.timestamp, 1)
    assert after["cycles_len3"] == 0 and after["upstream_paths_2"] == 0


@pytest.mark.integration
def test_frame_descriptors_match_cypher(cycle_frame):
    dataset_id = "integration-" + uuid.uuid4().hex
    df = cycle_frame(dataset_id)
    with Neo4jStore() as store:
        try:
            store.import_transactions(df, {"dataset_id": dataset_id})
            for cap in (1000, 1):
                cypher, _ = local_descriptors(store, dataset_id, df.tx_id, path_cap=cap)
                pd.testing.assert_frame_equal(all_frame_descriptors(df, cap),
                                              cypher.set_index("tx_id"), check_dtype=False)
        finally:
            store.delete_dataset(dataset_id)


def test_zero_mask_equals_edge_removal(config, context):
    context.original_edge_indices = torch.arange(context.num_edges)
    context.original_node_indices = torch.arange(context.num_nodes)
    scorer = M2Scorer(MultiGIN(context.edge_attr.shape[1], config["model"]).eval())
    mask = np.array([True, False, True, False, True])
    masked, masked_logit = scorer.score(context, mask)
    removed, removed_logit = scorer.score(drop_edges(context, [1, 3]), np.ones(3))
    np.testing.assert_allclose(masked_logit, removed_logit, atol=1e-6)
    # La cible reste gardée, même si le masque l'omet.
    np.testing.assert_allclose(scorer.score(context, ~np.eye(5, dtype=bool)[0])[0],
                               scorer.score(context, np.ones(5))[0], atol=1e-7)
    with pytest.raises(ValueError, match="cible"):
        drop_edges(context, [0])


def test_m1_scorer_rebuilds_the_feature_matrix(cycle_frame):
    df = cycle_frame("fixture")
    df["label"] = [0, 1, 1, 0, 0, 1, 0, 0]
    graphs, encoder = build_graphs(df, "strict")
    graph = graphs["train"]
    frame = pd.DataFrame({"source": graph.edge_index[0].numpy(),
                          "target": graph.edge_index[1].numpy(),
                          "timestamp": graph.timestamps.numpy(), "tx_id": graph.tx_ids})
    descriptors = all_frame_descriptors(frame).reset_index()
    everything = np.arange(graph.num_edges)
    matrix, _ = feature_matrix(graph, everything, encoder["feature_names"], descriptors)
    model = HistGradientBoostingClassifier(max_iter=5, min_samples_leaf=1)
    model.fit(matrix, graph.y.numpy())
    scorer = M1Scorer(model, graph)
    index = ContextIndex(graph, 2, 1000, "strict")
    target = graph.tx_ids.index("fixture:2")
    context = index.context(target)
    expected = model.predict_proba(feature_matrix(graph, [target], encoder["feature_names"],
                                                  descriptors)[0])[:, 1]
    np.testing.assert_array_equal(scorer.score(context, np.ones(context.num_edges))[0],
                                  expected)
    # Sans contexte, les descripteurs sont ceux d'une transaction sans passé.
    alone = scorer.descriptors(context, np.eye(context.num_edges, dtype=bool)[
        int(context.target_pos)])
    assert alone == [0] * 11 + [-1, -1]
