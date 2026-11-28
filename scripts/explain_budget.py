"""Faire varier le budget k des explications et construire l'explication guidée.

Même cohorte et mêmes modèles qu'à l'itération 4 (ou, pour une autre fenêtre, les modèles
de meilleure AP de validation). Pour chaque budget k (en éléments : transactions, groupes
d'attributs, propriétés d'absence), on compare les stratégies fixes (E0, E1, E2, E3 sur
deux graines, E5, E1+E5) et la méthode guidée (G-structure, G-complète), puis G* (arrêt
dès que l'explication seule garde 90 % du score). La boucle elle-même est dans
`xai_aml.explain_run`. Les explications à k = 5 et G* sont enregistrées dans Neo4j.
"""

import argparse

import pandas as pd

from xai_aml.cohort import choose_cohort
from xai_aml.common import ROOT, load_config, write_json
from xai_aml.explain_run import explain_cohort, prepare_setting, save_and_check


def check_regression(records, path):
    """À k = 5, E1, E2 et E3 redonnent les fidélités de l'itération 4."""
    previous = pd.read_parquet(ROOT / path).set_index(["model", "strategy", "tx_id"])
    compared = 0
    for r in records:
        if r["budget"] == 5 and r["strategy"] in ("E1", "E2", "E3", "E3 graine 43"):
            old = previous.loc[(r["model"], r["strategy"], r["tx_id"])]
            tolerance = 1e-5 if r["model"] == "M2" else 1e-12
            if (abs(old.fid_plus - r["fid_plus"]) > tolerance
                    or abs(old.fid_minus - r["fid_minus_fixed"]) > tolerance):
                raise AssertionError(f"Fidélité différente de l'itération 4 : {r['tx_id']}.")
            compared += 1
    return compared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter5.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Essai rapide : seulement les N premières cibles de chaque modèle")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, run = config["explanation"], config["run"]
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    setting = prepare_setting(config)
    positives, alerts = choose_cohort(setting.test, setting.thresholds, setting.scores,
                                      config["cohort"]["false_alerts"], config["seed"])
    cohort = {name: positives + alerts[name] for name in config["models"]}
    if args.limit:
        cohort = {name: members[:args.limit] for name, members in cohort.items()}
        out = out / "essai"
        out.mkdir(parents=True, exist_ok=True)
    print(f"PGExplainer prêt ; délais des absences : {setting.delays} s", flush=True)
    records, report = explain_cohort(setting, cohort, cfg["budgets"],
                                     redundancy=cfg.get("redundancy"))
    compared = check_regression(records, config["regression"]) if config.get("regression") \
        else None
    saved = [r for r in records if r["budget"] == cfg["stability_budget"]
             or r["strategy"] == "G*"]
    save_seconds, checked = save_and_check(setting, saved, run)

    pd.DataFrame(records).to_parquet(out / "explanations.parquet", index=False)
    write_json(out / "run.json", {
        "dataset_id": setting.dataset_id, "temporal": setting.temporal, "run": run,
        "budgets": cfg["budgets"], "models": config["models"], "thresholds": setting.thresholds,
        "cohort": {"positives": len(positives),
                   "false_alerts": {n: len(a) for n, a in alerts.items()},
                   "targets": report["targets"]},
        "absence_delays_seconds": setting.delays,
        **{key: report[key] for key in ("cypher_seconds", "units_seconds", "units_profiles",
                                        "explanation_seconds", "context_edges_max")},
        "pg": {str(s): r for s, r in setting.pg_report.items()},
        "neo4j_save_seconds": save_seconds,
        "checks": {"cypher_matches_python": True, "units_match_python": True,
                   "descriptors_match_cypher": True, "identity_mask_matches_predictions": True,
                   "model_unchanged": True, "iteration4_fidelity_reproduced": compared,
                   "correctness_cypher_matches_python": checked},
    })
    print(f"{len(records)} explications ; itération 4 reproduite sur {compared} ; justesse "
          f"vérifiée sur {checked} ; sorties dans {out}", flush=True)


if __name__ == "__main__":
    main()
