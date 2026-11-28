"""Fidélité robuste des explications de l'itération 5 (7a).

Les explications à k = 5 et G* sont relues dans `explanations.parquet`, sans nouvelle
recherche. Pour chacune, on vérifie d'abord que la fidélité classique recalculée redonne
celle de l'itération 5. On mesure ensuite la fidélité robuste de Zheng et al.
(ICLR 2024), qui ne perturbe qu'une petite part du graphe :
- Fid+ : chaque élément de l'explication est défait avec la probabilité α₁ ;
- Fid− : chaque autre transaction est gardée avec la probabilité α₂.
"""

import argparse
import time

import numpy as np
import pandas as pd

from xai_aml.common import ROOT, load_config, state_fingerprint, write_json
from xai_aml.explain_run import contradiction_for, prepare_setting
from xai_aml.explainers.units import ABSENCES, reference_units
from xai_aml.explanation_quality import (ROBUST_KEYS, Elements, evaluate_explanations,
                                         robust_fidelity)
from xai_aml.scorers import M2Scorer

CLASSICAL = {"fid_plus": "fid_plus", "fid_minus_fixed": "fid_minus_fixed", "fid_minus": "fid_minus",
             "gain_fixed": "gain_fixed", "gain": "gain"}
KEEP = ["model", "tx_id", "label", "cohort", "pattern", "n_candidates", "threshold",
        "mates_context", "strategy", "budget", "size", "n_transactions", "transactions",
        "attributes", "absences", "recall", "precision", "p_original", "logit_original",
        *[k for k in ROBUST_KEYS], *[f"random_{k}" for k in ROBUST_KEYS]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter7.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Essai rapide : seulement les N premières cibles de chaque modèle")
    args = parser.parse_args()
    config = load_config(args.config)
    rcfg, gcfg = config["robust"], config["explanation"]["guided"]
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    setting = prepare_setting(config)
    frame = pd.read_parquet(ROOT / rcfg["explanations"])
    frame = frame[(frame.budget == rcfg["budget"]) | (frame.strategy == "G*")]
    if args.limit:
        keep = {m: set(g.tx_id.drop_duplicates().head(args.limit))
                for m, g in frame.groupby("model")}
        frame = frame[[t in keep[m] for m, t in zip(frame.model, frame.tx_id)]]
        out = out / "essai"
        out.mkdir(parents=True, exist_ok=True)
    strategies = sorted(frame.strategy.unique())
    records, started = [], time.perf_counter()
    for code, (name, scorer) in enumerate(setting.scorers.items()):
        tolerance = 1e-5 if isinstance(scorer, M2Scorer) else 1e-12
        rows = frame[frame.model == name]
        for tx, group in rows.groupby("tx_id", sort=False):
            context = setting.index.context(setting.edge_of[tx])
            *columns, ids, position = setting.arrays(context)
            local = {t: j for j, t in enumerate(ids)}
            units = reference_units(*columns, ids, position, gcfg["cycles"], gcfg["chains"])
            holding = [label for key, label in ABSENCES.items() if units[key]]
            contradict = contradiction_for(setting, context, tx)
            for r in group.itertuples(index=False):
                elements = Elements(tuple(sorted(local[t] for t in r.transactions)),
                                    tuple(r.attributes), tuple(r.absences))
                classical = evaluate_explanations(scorer, context, [elements], setting.groups,
                                                  setting.evaluation, contradict)[0]
                for key, column in CLASSICAL.items():
                    if abs(classical[key] - getattr(r, column)) > tolerance:
                        raise AssertionError(f"Fidélité classique ≠ itération 5 : {name} "
                                             f"{r.strategy} {tx} ({key}).")
                rng = np.random.default_rng([config["seed"], code, setting.edge_of[tx],
                                             strategies.index(r.strategy)])
                measured = robust_fidelity(scorer, context, elements, setting.groups,
                                           setting.evaluation, contradict, holding,
                                           rcfg["alpha_plus"], rcfg["alpha_minus"],
                                           rcfg["samples"], rng)
                base = {k: getattr(r, k) for k in KEEP
                        if k not in measured and not k.startswith("random_")}
                records.append({**base, **{f"classical_{k}": getattr(r, k) for k in ROBUST_KEYS
                                           if hasattr(r, k)},
                                **{f"classical_random_{k}": getattr(r, f"random_{k}")
                                   for k in ROBUST_KEYS if hasattr(r, f"random_{k}")},
                                **{f"robust_{k}": v for k, v in measured.items()
                                   if k not in ("p_original", "logit_original")}})
        print(f"{name} : {rows.tx_id.nunique()} cibles, {len(rows)} explications, "
              f"{time.perf_counter() - started:.0f} s", flush=True)
    if state_fingerprint(setting.model) != setting.fingerprint:
        raise AssertionError("Les paramètres de M2 ont changé pendant la mesure.")
    pd.DataFrame(records).to_parquet(out / "robust.parquet", index=False)
    write_json(out / "robust_run.json", {
        "explanations": len(records), "settings": rcfg, "seconds": time.perf_counter() - started,
        "checks": {"classical_fidelity_reproduced": len(records), "model_unchanged": True}})
    print(f"{len(records)} explications ; fidélité classique reproduite ; sorties dans {out}")


if __name__ == "__main__":
    main()
