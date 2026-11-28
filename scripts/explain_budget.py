"""Faire varier le budget k des explications et construire l'explication guidée.

Même cohorte et mêmes modèles qu'à l'itération 4. Pour chaque budget k (en éléments :
transactions, groupes d'attributs, propriétés d'absence), on compare les stratégies fixes
(E0, E1, E2, E3 sur deux graines, E5, E1+E5) et la méthode guidée (G-structure,
G-complète), puis G* (arrêt dès que l'explication seule garde 90 % du score). Toutes les
explications sont évaluées avec les mêmes donneurs d'évaluation, distincts de ceux de la
recherche. Les explications à k = 5 et G* sont enregistrées dans Neo4j.
"""

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch

from xai_aml.cohort import choose_cohort, load_predictions, pattern_index, train_pg
from xai_aml.common import ROOT, load_config, seed_everything, state_fingerprint, write_json
from xai_aml.data import ContextIndex, check_temporal, drop_edges
from xai_aml.descriptors import DESCRIPTORS
from xai_aml.explainers.attributes import attribute_groups, rank_groups
from xai_aml.explainers.cypher import (cypher_candidates, reference_neighbours,
                                       reference_paths)
from xai_aml.explainers.guided import best_singles, candidates, guided_explanation
from xai_aml.explainers.pg_explainer import topk_context
from xai_aml.explainers.units import (ABSENCES, Contradiction, cypher_units, reference_units,
                                      units_query)
from xai_aml.explanation_quality import (Elements, characterization, composite_fidelity,
                                         jaccard, perturbation, shape)
from xai_aml.model import load_model
from xai_aml.neo4j_store import CORRECTNESS_QUERY, Neo4jStore
from xai_aml.scorers import M1Scorer, M2Scorer

RUN = "iter5"


def donor_sets(attributes, counts, seed):
    """Lignes de train disjointes : recherche, puis évaluation."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(attributes), counts["search"] + counts["evaluation"], replace=False)
    search, evaluation = np.sort(chosen[:counts["search"]]), np.sort(chosen[counts["search"]:])
    return attributes[search], attributes[evaluation]


def absence_delays(config, folder):
    """Délai médian (secondes) depuis la dernière transaction d'un compte, sur le train."""
    frame = pd.read_parquet(folder / "transactions.parquet")[["tx_id", "split"]]
    train = pd.read_parquet(ROOT / config["descriptors"]).merge(frame, on="tx_id")
    train = train[train.split == "train"]
    return {side: int(60 * train[column][train[column] >= 0].median())
            for side, column in (("source", "src_since_last"), ("target", "dst_since_last"))}


def names_of(elements, ids):
    """Noms comparables d'une explication à l'autre (identifiants de transactions)."""
    return ({ids[i] for i in elements.transactions} | set(elements.attributes)
            | set(elements.absences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter5.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Essai rapide : seulement les N premières cibles de chaque modèle")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg, gcfg, pg_cfg = (config["explanation"], config["explanation"]["guided"],
                         config["explanation"]["pg"])
    seed, budgets, repeats = config["seed"], cfg["budgets"], cfg["random_repeats"]
    device = config["training"]["device"]
    seed_everything(seed, config["training"]["threads"])
    folder, out = ROOT / config["data"]["processed"], ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    dataset_id = manifest["dataset_id"]
    graphs = {s: torch.load(folder / f"{s}.pt", weights_only=False) for s in ("train", "test")}
    test_graph = graphs["test"]
    hops, cap = config["model"]["layers"], config["training"]["max_context_edges"]
    index = ContextIndex(test_graph, hops, cap, temporal)
    pairs, times = test_graph.edge_index.T.numpy(), test_graph.timestamps.numpy()
    edge_of = {tx: i for i, tx in enumerate(test_graph.tx_ids)}

    test, thresholds, scores = load_predictions(config)
    positives, alerts = choose_cohort(test, thresholds, scores,
                                      config["cohort"]["false_alerts"], seed)
    cohort = {name: positives + alerts[name] for name in config["models"]}
    if args.limit:
        cohort = {name: members[:args.limit] for name, members in cohort.items()}
        out = out / "essai"
        out.mkdir(parents=True, exist_ok=True)
    targets = sorted(set().union(*cohort.values()), key=edge_of.get)
    contexts = {tx: index.context(edge_of[tx]) for tx in targets}
    kinds, mates, prior_mates = pattern_index(ROOT / config["data"]["patterns"],
                                              test_graph.tx_ids, times)

    def arrays(context):
        edges = context.original_edge_indices.numpy()
        return (pairs[edges, 0], pairs[edges, 1], times[edges],
                [test_graph.tx_ids[i] for i in edges], int(context.target_pos))

    # Cypher : E1 et E2 pour chaque budget, unités nommées ; contrôle contre Python.
    sizes = {tx: contexts[tx].num_edges for tx in targets}
    by_size = sorted(targets, key=sizes.get)
    probes = {"médian": by_size[len(by_size) // 2], "plus grand": by_size[-1]}
    found, cypher_seconds = {}, {}
    query = units_query(gcfg["cycles"], gcfg["chains"])
    with Neo4jStore() as store:
        for k in budgets:
            found[k], cypher_seconds[k] = cypher_candidates(store, dataset_id, targets, k)
        started = time.perf_counter()
        units = cypher_units(store, dataset_id, targets, gcfg["cycles"], gcfg["chains"])
        units_seconds = time.perf_counter() - started
        profiles = {name: {"tx_id": tx, "context_edges": sizes[tx],
                           "units": store.profile(query, dataset=dataset_id, ids=[tx])}
                    for name, tx in probes.items()}
    for tx in targets:
        *columns, ids, position = arrays(contexts[tx])
        for k in budgets:
            expected = {"E1": reference_neighbours(*columns, ids, position, k),
                        "E2": reference_paths(*columns, ids, position, k)}
            if found[k][tx] != expected:
                raise AssertionError(f"E1/E2 Cypher différents de Python ({tx}, k = {k}).")
        if units[tx] != reference_units(*columns, ids, position, gcfg["cycles"], gcfg["chains"]):
            raise AssertionError(f"Unités Cypher différentes de Python pour {tx}.")
    print(f"Cypher : E1/E2 {cypher_seconds}, unités {units_seconds:.2f} s", flush=True)

    m2_spec = next(s for s in config["models"].values() if s["kind"] == "m2")
    model, checkpoint = load_model(ROOT / m2_spec["run"] / "model.pt", device)
    model.requires_grad_(False)
    fingerprint = state_fingerprint(model)
    scorers = {}
    for name, spec in config["models"].items():
        if spec["kind"] == "m2":
            scorers[name] = M2Scorer(model, device)
        else:
            gbm = pickle.loads((ROOT / spec["run"] / "model.pkl").read_bytes())
            scorers[name] = M1Scorer(gbm, test_graph, cfg["path_cap"])
    descriptors = pd.read_parquet(ROOT / config["descriptors"]).set_index("tx_id")
    m1 = next(s for s in scorers.values() if isinstance(s, M1Scorer))
    for tx in targets:
        if m1.descriptors(contexts[tx]) != descriptors.loc[tx, DESCRIPTORS].tolist():
            raise AssertionError(f"Descripteurs recalculés différents de Cypher pour {tx}.")
    for name, scorer in scorers.items():
        tolerance = 1e-5 if isinstance(scorer, M2Scorer) else 1e-12
        for tx in cohort[name]:
            got = scorer.score(contexts[tx], np.ones(contexts[tx].num_edges))[0][0]
            if abs(got - scores[name][tx]) > tolerance:
                raise AssertionError(f"{name} : masque identité ≠ score enregistré ({tx}).")

    explainers, pg_report = train_pg(model, ContextIndex(graphs["train"], hops, cap, temporal),
                                     checkpoint["train_indices"], pg_cfg, seed, device)
    encoder = json.loads((folder / "encoder.json").read_text())
    groups = attribute_groups(encoder["feature_names"])
    time_column = encoder["feature_names"].index("timestamp_hours")
    train = graphs["train"]
    search, evaluation = donor_sets(train.edge_attr[train.target_indices].numpy(),
                                    cfg["donors"], seed)
    delays = absence_delays(config, folder)
    print(f"PGExplainer prêt ; délais des absences : {delays} s", flush=True)

    def selections(scorer, context, ids, position, local, k, tx, cache):
        """Explications de budget k : stratégies fixes et méthode guidée, avec leur coût."""
        n = context.num_edges - 1
        out = {}
        if n:
            pool = [j for j in range(context.num_edges) if j != position]
            out["E0"] = (Elements(tuple(sorted(cache["rng"].choice(pool, min(k, n),
                                                                    replace=False).tolist()))),
                         0.0, 0, None)
            for strategy in ("E1", "E2"):
                chosen = found[k][tx][strategy]
                chosen = chosen if strategy == "E1" else chosen["selection"]
                out[strategy] = (Elements(tuple(sorted(local[t] for t in chosen))),
                                 cypher_seconds[k][strategy] / len(targets), 0, None)
            for key, (mask, seconds) in cache.get("E3", {}).items():
                out[key] = (Elements(tuple(sorted(topk_context(mask, position, k)))),
                            seconds, 1, None)
        order, e5_seconds = cache["E5"]
        out["E5"] = (Elements(attributes=tuple(sorted(order[:min(k, len(order))]))),
                     e5_seconds, len(groups) * len(search), None)
        neighbours = [local[t] for t in found[k][tx]["E1"]][:k - 1] if n else []
        out["E1+E5"] = (Elements(tuple(sorted(neighbours)), (order[0],)),
                        e5_seconds + (cypher_seconds[k]["E1"] / len(targets) if n else 0.0),
                        len(groups) * len(search), None)
        for variant in ("G-structure", "G-complète"):
            started = time.perf_counter()
            elements, names, _, calls = guided_explanation(
                scorer, context, cache["options"][variant], k, groups, search,
                cache["contradict"], variant)
            out[variant] = (elements, time.perf_counter() - started + cache["prep_seconds"],
                            calls + cache["prep_calls"], names)
        return out

    numeric = encoder["numeric_features"].index("timestamp_hours")

    def contradiction(context, tx):
        return Contradiction(context, int(times[edge_of[tx]]), delays, time_column,
                             encoder["mean"][numeric], encoder["std"][numeric])

    def e5_order(scorer, context):
        logit0 = scorer.score(context, np.ones(context.num_edges))[1][0]
        return rank_groups(scorer, context, groups, search, logit0)[0]

    def guided_options(scorer, context, ids, position, target_units, contradict):
        local = {t: j for j, t in enumerate(ids)}
        singles, calls = best_singles(scorer, context, gcfg["single_transactions"], groups,
                                      search, contradict)
        return {v: candidates(context, target_units, groups, local, singles, v)
                for v in ("G-structure", "G-complète")}, calls

    def prepare(scorer, context, ids, position, tx, rng):
        """Ce qui ne dépend pas de k : classement E5, masques E3, candidats guidés."""
        local = {t: j for j, t in enumerate(ids)}
        cache = {"rng": rng, "contradict": contradiction(context, tx)}
        started = time.perf_counter()
        cache["E5"] = (e5_order(scorer, context), None)
        cache["E5"] = (cache["E5"][0], time.perf_counter() - started)
        if isinstance(scorer, M2Scorer) and context.num_edges > 1:
            cache["E3"] = {}
            for pg_seed, explainer in explainers.items():
                started = time.perf_counter()
                mask = explainer.score(model, context)
                key = "E3" if pg_seed == pg_cfg["seeds"][0] else f"E3 graine {pg_seed}"
                cache["E3"][key] = (mask, time.perf_counter() - started)
        started = time.perf_counter()
        cache["options"], cache["prep_calls"] = guided_options(
            scorer, context, ids, position, units[tx], cache["contradict"])
        cache["prep_seconds"] = time.perf_counter() - started
        holding = [name for key, name in ABSENCES.items() if units[tx][key]]
        return local, cache, holding

    def recompute(strategy, k, scorer, reduced, tx):
        """Une seule stratégie, recalculée sur un contexte perturbé (stabilité)."""
        *columns, ids, position = arrays(reduced)
        index_of = {t: j for j, t in enumerate(ids)}

        def neighbours(count):
            return [index_of[t] for t in reference_neighbours(*columns, ids, position, count)]
        if strategy == "E1":
            return Elements(tuple(sorted(neighbours(k))))
        if strategy == "E2":
            chosen = reference_paths(*columns, ids, position, k)["selection"]
            return Elements(tuple(sorted(index_of[t] for t in chosen)))
        if strategy == "E3":
            mask = explainers[pg_cfg["seeds"][0]].score(model, reduced)
            return Elements(tuple(sorted(topk_context(mask, position, k))))
        if strategy in ("E5", "E1+E5"):
            order = e5_order(scorer, reduced)
            if strategy == "E5":
                return Elements(attributes=tuple(sorted(order[:min(k, len(order))])))
            return Elements(tuple(sorted(neighbours(k - 1) if k > 1 else [])), (order[0],))
        contradict = contradiction(reduced, tx)
        target_units = reference_units(*columns, ids, position, gcfg["cycles"], gcfg["chains"])
        options, _ = guided_options(scorer, reduced, ids, position, target_units, contradict)
        variant = "G-complète" if strategy == "G*" else strategy
        stop = gcfg["sufficiency"] if strategy == "G*" else None
        return guided_explanation(scorer, reduced, options[variant], k, groups, search,
                                  contradict, variant, stop)[0]

    records, started_all = [], time.perf_counter()
    for code, (name, scorer) in enumerate(scorers.items()):
        threshold = thresholds[name]
        for tx in cohort[name]:
            context = contexts[tx]
            *_, ids, position = arrays(context)
            rng = np.random.default_rng([seed, code, edge_of[tx]])
            label = int(test_graph.y[edge_of[tx]])
            base = {"model": name, "tx_id": tx, "label": label,
                    "cohort": "blanchiment" if label else "fausse alerte",
                    "pattern": kinds.get(tx, "hors motif") if label else None,
                    "n_candidates": context.num_edges - 1, "threshold": threshold,
                    "mates_context": None, "mates_prior": None}
            if label and tx in mates:
                base["mates_context"] = len(set(ids) & mates[tx])
                base["mates_prior"] = len(prior_mates[tx])
            local, cache, holding = prepare(scorer, context, ids, position, tx, rng)

            def record(strategy, k, elements, seconds, calls, names):
                m = composite_fidelity(scorer, context, elements, groups, evaluation,
                                       cache["contradict"], holding, repeats, rng)
                p0 = m["p_original"]
                detected = p0 >= threshold
                chosen = [ids[i] for i in elements.transactions]
                r = {**base, "strategy": strategy, "budget": k, **m,
                     "transactions": chosen, "attributes": list(elements.attributes),
                     "absences": list(elements.absences),
                     "units": [n if not n.startswith("transaction ")
                               else f"transaction {ids[int(n.split()[1])]}" for n in names]
                     if names is not None else None,
                     "size": elements.size, "n_transactions": len(chosen),
                     **shape(context, list(elements.transactions)),
                     "detected": bool(detected),
                     "alert_lost_on_removal": bool(detected and m["p_undo"] < threshold),
                     "alert_kept_alone": bool(detected and m["p_keep"] >= threshold),
                     "alert_kept_alone_fixed": bool(detected and m["p_keep_fixed"] >= threshold),
                     "characterization": characterization(m["fid_plus"], m["fid_minus"]),
                     "seconds": seconds, "model_calls": calls}
                if base["mates_context"] is not None:
                    hits = len(set(chosen) & mates[tx])
                    union = len(chosen) + base["mates_context"] - hits
                    r.update(hits=hits, precision=hits / len(chosen) if chosen else np.nan,
                             recall=hits / base["mates_context"] if base["mates_context"]
                             else np.nan, iou=hits / union if union else np.nan)
                records.append(r)
                return r

            for k in budgets:
                chosen_k = selections(scorer, context, ids, position, local, k, tx, cache)
                for strategy, (elements, seconds, calls, names) in chosen_k.items():
                    r = record(strategy, k, elements, seconds, calls, names)
                    if k == cfg["stability_budget"] and strategy not in ("E0", "E3 graine 43"):
                        r["elements"] = elements
                if "E3" in chosen_k:
                    seed_jaccard = jaccard(chosen_k["E3"][0].transactions,
                                           chosen_k["E3 graine 43"][0].transactions)
                    for r in records[-len(chosen_k):]:
                        if r["strategy"].startswith("E3"):
                            r["seed_jaccard"] = seed_jaccard
            started = time.perf_counter()
            star, names, _, calls = guided_explanation(
                scorer, context, cache["options"]["G-complète"], gcfg["max_budget"], groups,
                search, cache["contradict"], "G-complète", gcfg["sufficiency"])
            star_record = record("G*", gcfg["max_budget"], star,
                                 time.perf_counter() - started + cache["prep_seconds"],
                                 calls + cache["prep_calls"], names)
            star_record["elements"] = star

            # Stabilité : retrait de transactions licites hors explication, modèle figé.
            mine = [r for r in records if r["model"] == name and r["tx_id"] == tx
                    and "elements" in r]
            for r in mine:
                elements = r.pop("elements")
                k = r["budget"]
                jaccards = []
                for _ in range(cfg["perturbation"]["repeats"]):
                    removed = perturbation(context, list(elements.transactions),
                                           cfg["perturbation"]["fraction"], rng)
                    if removed is None:
                        break
                    reduced = drop_edges(context, removed)
                    r_ids = arrays(reduced)[3]
                    again = recompute(r["strategy"], k, scorer, reduced, tx)
                    jaccards.append(jaccard(names_of(elements, ids), names_of(again, r_ids)))
                r["stability_jaccard"] = float(np.mean(jaccards)) if jaccards else np.nan
        print(f"{name} expliqué : {len(cohort[name])} cibles, "
              f"{time.perf_counter() - started_all:.0f} s", flush=True)
    if state_fingerprint(model) != fingerprint:
        raise AssertionError("Les paramètres de M2 ont changé pendant l'explication.")

    # Non-régression : à k = 5, E1, E2 et E3 redonnent les fidélités de l'itération 4.
    previous = pd.read_parquet(ROOT / "outputs/iter4/explanations.parquet").set_index(
        ["model", "strategy", "tx_id"])
    compared = 0
    for r in records:
        if r["budget"] == 5 and r["strategy"] in ("E1", "E2", "E3", "E3 graine 43"):
            old = previous.loc[(r["model"], r["strategy"], r["tx_id"])]
            tolerance = 1e-5 if r["model"] == "M2" else 1e-12
            if (abs(old.fid_plus - r["fid_plus"]) > tolerance
                    or abs(old.fid_minus - r["fid_minus_fixed"]) > tolerance):
                raise AssertionError(f"Fidélité différente de l'itération 4 : {r['tx_id']}.")
            compared += 1

    def node_id(r):
        return f"{RUN}:{r['model']}:{r['strategy']}:{r['budget']}:{r['tx_id']}"
    saved = [r for r in records if r["budget"] == 5 or r["strategy"] == "G*"]
    stored = ("fid_plus", "fid_plus_logit", "fid_minus", "fid_minus_logit", "fid_minus_fixed",
              "gain", "gain_fixed", "p_original", "p_undo", "p_keep")
    with Neo4jStore() as store:
        started = time.perf_counter()
        store.save_explanations([{
            "id": node_id(r), "dataset_id": dataset_id, "run": RUN, "model": r["model"],
            "strategy": r["strategy"], "k": r["budget"], "cohort": r["cohort"],
            "label": r["label"], "split": "test", "target_tx_id": r["tx_id"],
            "selected_tx_ids": r["transactions"], "units": r["units"],
            "attributes": r["attributes"] or None, "absences": r["absences"] or None,
            "model_fingerprint": fingerprint if r["model"] == "M2" else None,
            "metrics": {key: r[key] for key in stored}} for r in saved])
        save_seconds = time.perf_counter() - started
        correctness = {row["id"]: row for row in
                       store.query(CORRECTNESS_QUERY, dataset=dataset_id, run=RUN)}
    checked = 0
    for r in saved:
        if r["mates_context"] is None:
            continue
        row = correctness[node_id(r)]
        if (row["hits"], row["size"], row["prior_mates"]) != (r["hits"], r["n_transactions"],
                                                              r["mates_prior"]):
            raise AssertionError(f"Justesse Cypher ≠ Python pour {node_id(r)}.")
        checked += 1

    pd.DataFrame(records).to_parquet(out / "explanations.parquet", index=False)
    write_json(out / "run.json", {
        "dataset_id": dataset_id, "temporal": temporal, "budgets": budgets,
        "models": config["models"], "thresholds": thresholds,
        "cohort": {"positives": len(positives),
                   "false_alerts": {n: len(a) for n, a in alerts.items()},
                   "targets": len(targets)},
        "absence_delays_seconds": delays,
        "cypher_seconds": {str(k): v for k, v in cypher_seconds.items()},
        "units_seconds": units_seconds, "units_profiles": profiles,
        "pg": {str(s): r for s, r in pg_report.items()},
        "neo4j_save_seconds": save_seconds,
        "explanation_seconds": time.perf_counter() - started_all,
        "checks": {"cypher_matches_python": True, "units_match_python": True,
                   "descriptors_match_cypher": True, "identity_mask_matches_predictions": True,
                   "model_unchanged": True, "iteration4_fidelity_reproduced": compared,
                   "correctness_cypher_matches_python": checked},
    })
    print(f"{len(records)} explications ; itération 4 reproduite sur {compared} ; justesse "
          f"vérifiée sur {checked} ; sorties dans {out.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
