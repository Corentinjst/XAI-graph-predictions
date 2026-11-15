"""Étape 1 : CSV IBM → Neo4j → export PyG vérifié."""

import argparse

import pandas as pd
import torch

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import build_graphs, read_subset
from xai_aml.neo4j_store import Neo4jStore


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    frame, manifest = read_subset(config)
    print(manifest["splits"], flush=True)
    for split in ("train", "validation", "test"):
        stats = manifest["splits"].get(split, {})
        if not 0 < stats.get("positive", 0) < stats.get("transactions", 0):
            raise ValueError(f"La partition {split} doit contenir les deux classes.")
    with Neo4jStore() as store:
        store.import_transactions(frame, manifest)
        restored = store.fetch_transactions(manifest["dataset_id"])
        pd.testing.assert_frame_equal(frame, restored, check_dtype=False, check_exact=True)
        # Le second import vérifie l'idempotence réelle sur l'ensemble du sous-ensemble.
        store.import_transactions(frame, manifest)
        pd.testing.assert_frame_equal(
            restored, store.fetch_transactions(manifest["dataset_id"]), check_dtype=False,
            check_exact=True,
        )
    print("Aller-retour Neo4j et réimport vérifiés.", flush=True)
    graphs, encoder = build_graphs(restored)
    folder = ROOT / config["data"]["processed"]
    folder.mkdir(parents=True, exist_ok=True)
    restored.to_parquet(folder / "transactions.parquet", index=False)
    for split, graph in graphs.items():
        torch.save(graph, folder / f"{split}.pt")
    write_json(folder / "manifest.json", manifest)
    write_json(folder / "encoder.json", encoder)
    print(f"Exports PyG prêts : {len(restored):,} transactions, "
          f"{graphs['test'].num_nodes:,} comptes, {graphs['test'].edge_attr.shape[1]} attributs.")


if __name__ == "__main__":
    main()
