"""M0 : choisir les seuils des règles sur la validation, puis les appliquer en Cypher.

Les seuils d'éventail sont choisis par l'AP de validation, à partir des descripteurs
calculés par `features.py`. La règle finale est écrite comme une requête Cypher, exécutée
dans Neo4j sur toutes les cibles de test et comparée au calcul Python.
"""

import argparse
import itertools
import json
import time

import pandas as pd
from sklearn.metrics import average_precision_score

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.data import check_temporal
from xai_aml.neo4j_store import Neo4jStore
from xai_aml.rules import RULES, rule_flags, rule_query, rule_score

SPLITS = ("validation", "test")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter3.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    run = out / "m0" / "rules"
    manifest = json.loads((folder / "manifest.json").read_text())
    check_temporal(manifest, config)
    frame = pd.read_parquet(folder / "transactions.parquet")[["tx_id", "split", "label"]]
    data = frame.merge(pd.read_parquet(out / "descriptors.parquet"), on="tx_id",
                       validate="one_to_one")
    parts = {split: data[data.split == split].reset_index(drop=True) for split in SPLITS}
    grid = []
    candidates = config["rules"]["counterparty_thresholds"]
    for fan_out, fan_in in itertools.product(candidates, candidates):
        thresholds = {"fan_out": fan_out, "fan_in": fan_in}
        score = rule_score(parts["validation"], thresholds)
        grid.append({**thresholds, "validation_average_precision":
                     float(average_precision_score(parts["validation"].label, score))})
    best = max(grid, key=lambda g: g["validation_average_precision"])
    thresholds = {"fan_out": best["fan_out"], "fan_in": best["fan_in"]}
    run.mkdir(parents=True, exist_ok=True)
    firing = {}
    for split, part in parts.items():
        flags = rule_flags(part, thresholds)
        firing[split] = {
            label: {rule: float(flags[rule][part.label == value].mean()) for rule in RULES}
            for label, value in (("positive", 1), ("negative", 0))}
        pd.concat([part[["tx_id", "label"]], rule_score(part, thresholds).rename("score"),
                   flags.astype(int)], axis=1).to_csv(run / f"{split}_predictions.csv",
                                                      index=False)
    query = rule_query(thresholds)
    (run / "rules.cypher").write_text(query + ";\n")
    # La requête Cypher seule doit redonner exactement les scores calculés en Python.
    test = parts["test"]
    started, rows, size = time.perf_counter(), [], config["descriptors"]["batch_size"]
    with Neo4jStore() as store:
        for start in range(0, len(test), size):
            rows.extend(store.query(query, dataset=manifest["dataset_id"],
                                    ids=test.tx_id.iloc[start:start + size].tolist(),
                                    cap=config["descriptors"]["path_cap"]))
    cypher_seconds = time.perf_counter() - started
    cypher = pd.DataFrame(rows).set_index("tx_id").score.reindex(test.tx_id)
    if not (cypher.to_numpy() == rule_score(test, thresholds).to_numpy()).all():
        raise AssertionError("Les scores de la requête Cypher diffèrent du calcul Python.")
    report = {"thresholds": thresholds, "grid": grid, "rules": RULES,
              "firing_rate": firing, "cypher_test_seconds": cypher_seconds,
              "cypher_test_transactions": len(test), "cypher_matches_python": True}
    write_json(run / "run.json", report)
    print(json.dumps({k: report[k] for k in ("thresholds", "firing_rate",
                                             "cypher_test_seconds")}, indent=2,
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
