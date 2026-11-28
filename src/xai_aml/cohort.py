"""Cohorte expliquée et ingrédients partagés par les expériences d'explication.

- `resolve_models` : exécution de meilleure AP de validation, quand la configuration ne
  fixe pas l'exécution à expliquer ;
- `load_predictions` : prédictions des modèles, seuil choisi sur la validation de
  l'ensemble commun (cibles dont M2 construit le contexte) ;
- `choose_cohort` : tous les blanchiments du test et des fausses alertes de chaque modèle ;
- `train_pg` : PGExplainer entraîné sur des contextes de train, détecteur figé ;
- `pattern_index` : type de motif et partenaires de motif de chaque transaction.
"""

import json
import time

import numpy as np
import pandas as pd

from xai_aml.common import ROOT, seed_everything, state_fingerprint
from xai_aml.evaluation import choose_threshold
from xai_aml.explainers.pg_explainer import TransactionPGExplainer

SPLITS = ("validation", "test")


def resolve_models(config):
    """Pour une famille marquée `select: best_validation_ap`, fixe `run` à l'exécution de
    meilleure AP de validation dans `models.json` (le test n'est pas regardé)."""
    for spec in config["models"].values():
        if spec.get("select") != "best_validation_ap" or "run" in spec:
            continue
        report = json.loads((ROOT / config["output"] / "models.json").read_text())
        runs = report["results"][spec["family"]]
        best = max(sorted(runs), key=lambda r: runs[r]["validation_average_precision"])
        spec["run"] = f"{spec['runs']}/{best}"
    return config


def load_predictions(config):
    """Prédictions de l'itération 3, seuil de validation sur l'ensemble commun (M2)."""
    runs = {name: {split: pd.read_csv(ROOT / spec["run"] / f"{split}_predictions.csv")
                   for split in SPLITS} for name, spec in config["models"].items()}
    m2 = next(n for n, spec in config["models"].items() if spec["kind"] == "m2")
    common = {split: set(runs[m2][split].tx_id) for split in SPLITS}
    thresholds, scores = {}, {}
    for name, run in runs.items():
        parts = {s: run[s][run[s].tx_id.isin(common[s])] for s in SPLITS}
        thresholds[name] = choose_threshold(parts["validation"].label, parts["validation"].score)
        scores[name] = dict(zip(parts["test"].tx_id, parts["test"].score))
    return runs[m2]["test"], thresholds, scores


def choose_cohort(test, thresholds, scores, count, seed):
    positives = test[test.label == 1].tx_id.tolist()
    rng = np.random.default_rng(seed)
    alerts = {}
    for name, threshold in thresholds.items():
        licit = [t for t in test[test.label == 0].tx_id if scores[name][t] >= threshold]
        alerts[name] = sorted(rng.choice(licit, min(count, len(licit)), replace=False).tolist())
    return positives, alerts


def train_pg(model, index, train_indices, cfg, seed, device):
    """PGExplainer sur des contextes de train (moitié positifs) ; M2 reste figé."""
    rng = np.random.default_rng(seed)
    labels = index.graph.y.numpy()
    order = rng.permutation(np.asarray(train_indices))
    half = cfg["training_cases"] // 2
    cases = []
    for label in (1, 0):
        for i in order[labels[order] == label]:
            context = index.context(int(i))
            if context is not None and context.num_edges >= 2:
                cases.append(context.to(device))
            if len(cases) == half * (2 - label):
                break
    explainers, report = {}, {}
    for pg_seed in cfg["seeds"]:
        seed_everything(pg_seed)
        explainer = TransactionPGExplainer(cfg["epochs"], cfg["learning_rate"],
                                           cfg["edge_size"], cfg["edge_entropy"]).to(device)
        order_rng = np.random.default_rng(pg_seed)
        started, history = time.perf_counter(), []
        for epoch in range(cfg["epochs"]):
            losses = [explainer.fit_step(epoch, model, cases[i])
                      for i in order_rng.permutation(len(cases))]
            history.append(float(np.mean(losses)))
        explainers[pg_seed] = explainer
        report[pg_seed] = {"seconds": time.perf_counter() - started, "loss": history,
                           "cases": len(cases), "fingerprint": state_fingerprint(explainer)}
    return explainers, report


def pattern_index(path, tx_ids, timestamps):
    """Type de motif et partenaires de motif (toutes tentatives) de chaque transaction."""
    patterns = pd.read_parquet(path)
    members = patterns.groupby("attempt").tx_id.apply(set).to_dict()
    kinds = patterns.drop_duplicates("tx_id").set_index("tx_id").pattern_type.to_dict()
    mates = {tx: set().union(*(members[a] for a in attempts)) - {tx}
             for tx, attempts in patterns.groupby("tx_id").attempt.apply(set).items()}
    time_of = dict(zip(tx_ids, timestamps))
    prior = {tx: {m for m in found if time_of[m] < time_of[tx]} for tx, found in mates.items()}
    return kinds, mates, prior
