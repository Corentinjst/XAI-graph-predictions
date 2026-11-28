"""Expérience d'explication rejouable sur un autre graphe (itérations 5 et 6).

Pour une cohorte de transactions de test et des budgets k, on calcule les stratégies
fixes (E0, E1, E2, E3 sur deux graines, E5, E1+E5) et la méthode guidée (G-structure,
G-complète), puis G* (arrêt dès que l'explication seule garde 90 % du score). Toutes les
explications sont évaluées avec les mêmes donneurs d'évaluation, distincts de ceux de la
recherche.

- `prepare_setting` charge le graphe de test, les modèles, les seuils, PGExplainer, les
  donneurs et la vérité terrain. Le graphe, la base Neo4j et les explicateurs peuvent
  être substitués : c'est ainsi que l'itération 6b rejoue l'expérience sur un graphe
  perturbé, modèles et explicateurs figés.
- `explain_cohort` extrait E1, E2 et les unités nommées en Cypher, les contrôle contre
  Python, puis explique chaque cible. En option : stabilité sous perturbation et
  redondance (seconde explication disjointe de G-structure).
- `save_and_check` enregistre des explications dans Neo4j et compare leur justesse
  calculée en Cypher à celle calculée en Python.
"""

import json
import pickle
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from xai_aml.cohort import load_predictions, pattern_index, resolve_models, train_pg
from xai_aml.common import ROOT, seed_everything, state_fingerprint
from xai_aml.data import ContextIndex, check_temporal, drop_edges
from xai_aml.descriptors import DESCRIPTORS
from xai_aml.explainers.attributes import attribute_groups, rank_groups
from xai_aml.explainers.cypher import (cypher_candidates, reference_neighbours,
                                       reference_paths)
from xai_aml.explainers.guided import (best_singles, candidates, guided_explanation,
                                       redundancy_check)
from xai_aml.explainers.pg_explainer import topk_context
from xai_aml.explainers.units import (ABSENCES, Contradiction, cypher_units, reference_units,
                                      units_query)
from xai_aml.explanation_quality import (Elements, characterization, composite_fidelity,
                                         jaccard, perturbation, shape)
from xai_aml.model import load_model
from xai_aml.neo4j_store import CORRECTNESS_QUERY, Neo4jStore
from xai_aml.scorers import M1Scorer, M2Scorer

STORED_METRICS = ("fid_plus", "fid_plus_logit", "fid_minus", "fid_minus_logit",
                  "fid_minus_fixed", "gain", "gain_fixed", "p_original", "p_undo", "p_keep")


def descriptors_path(config):
    """Table des descripteurs Cypher : chemin explicite, ou celle de la sortie du run."""
    value = config["descriptors"]
    return ROOT / value if isinstance(value, str) else ROOT / config["output"] / "descriptors.parquet"


def donor_sets(attributes, counts, seed):
    """Lignes de train disjointes : recherche, puis évaluation."""
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(attributes), counts["search"] + counts["evaluation"], replace=False)
    search, evaluation = np.sort(chosen[:counts["search"]]), np.sort(chosen[counts["search"]:])
    return attributes[search], attributes[evaluation]


def absence_delays(config, folder):
    """Délai médian (secondes) depuis la dernière transaction d'un compte, sur le train."""
    frame = pd.read_parquet(folder / "transactions.parquet")[["tx_id", "split"]]
    train = pd.read_parquet(descriptors_path(config)).merge(frame, on="tx_id")
    train = train[train.split == "train"]
    return {side: int(60 * train[column][train[column] >= 0].median())
            for side, column in (("source", "src_since_last"), ("target", "dst_since_last"))}


def names_of(elements, ids):
    """Noms comparables d'une explication à l'autre (identifiants de transactions)."""
    return ({ids[i] for i in elements.transactions} | set(elements.attributes)
            | set(elements.absences))


@dataclass
class Setting:
    """Tout ce dont l'explication d'une cohorte a besoin, pour un graphe donné."""
    config: dict
    graph: object
    index: ContextIndex
    dataset_id: str
    temporal: str
    model: object
    fingerprint: str
    scorers: dict
    thresholds: dict
    scores: dict
    test: pd.DataFrame
    explainers: dict
    pg_report: dict
    encoder: dict
    groups: dict
    search: np.ndarray
    evaluation: np.ndarray
    delays: dict
    kinds: dict
    mates: dict
    prior_mates: dict
    descriptors: pd.DataFrame
    edge_of: dict = field(default_factory=dict)

    def arrays(self, context):
        pairs, times = self.graph.edge_index.T.numpy(), self.graph.timestamps.numpy()
        edges = context.original_edge_indices.numpy()
        return (pairs[edges, 0], pairs[edges, 1], times[edges],
                [self.graph.tx_ids[i] for i in edges], int(context.target_pos))


def prepare_setting(config, graph=None, dataset_id=None, explainers=None, pg_report=None,
                    descriptors=None, max_context_edges=None):
    """Charge le graphe de test, les modèles et les ingrédients de l'explication.

    `graph`, `dataset_id`, `explainers` et `descriptors` remplacent ceux de la
    configuration (graphe perturbé, base Neo4j réduite, PGExplainer figé, descripteurs
    Cypher de la base réduite) ; `max_context_edges` relève le plafond des contextes.
    """
    resolve_models(config)
    cfg, pg_cfg = config["explanation"], config["explanation"]["pg"]
    seed, device = config["seed"], config["training"]["device"]
    seed_everything(seed, config["training"]["threads"])
    folder = ROOT / config["data"]["processed"]
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    train_graph = torch.load(folder / "train.pt", weights_only=False)
    test_graph = graph if graph is not None else torch.load(folder / "test.pt",
                                                            weights_only=False)
    hops, cap = config["model"]["layers"], config["training"]["max_context_edges"]
    index = ContextIndex(test_graph, hops, max_context_edges or cap, temporal)
    test, thresholds, scores = load_predictions(config)

    m2_spec = next(s for s in config["models"].values() if s["kind"] == "m2")
    model, checkpoint = load_model(ROOT / m2_spec["run"] / "model.pt", device)
    model.requires_grad_(False)
    scorers = {}
    for name, spec in config["models"].items():
        if spec["kind"] == "m2":
            scorers[name] = M2Scorer(model, device)
        else:
            gbm = pickle.loads((ROOT / spec["run"] / "model.pkl").read_bytes())
            scorers[name] = M1Scorer(gbm, test_graph, cfg["path_cap"])
    if explainers is None:
        explainers, pg_report = train_pg(model, ContextIndex(train_graph, hops, cap, temporal),
                                         checkpoint["train_indices"], pg_cfg, seed, device)
    encoder = json.loads((folder / "encoder.json").read_text())
    search, evaluation = donor_sets(train_graph.edge_attr[train_graph.target_indices].numpy(),
                                    cfg["donors"], seed)
    kinds, mates, prior_mates = pattern_index(folder / "patterns.parquet",
                                              test_graph.tx_ids, test_graph.timestamps.numpy())
    if descriptors is None:
        descriptors = pd.read_parquet(descriptors_path(config)).set_index("tx_id")
    return Setting(
        config=config, graph=test_graph, index=index,
        dataset_id=dataset_id or manifest["dataset_id"], temporal=temporal, model=model,
        fingerprint=state_fingerprint(model), scorers=scorers, thresholds=thresholds,
        scores=scores, test=test, explainers=explainers, pg_report=pg_report or {},
        encoder=encoder, groups=attribute_groups(encoder["feature_names"]), search=search,
        evaluation=evaluation, delays=absence_delays(config, folder), kinds=kinds, mates=mates,
        prior_mates=prior_mates, descriptors=descriptors,
        edge_of={tx: i for i, tx in enumerate(test_graph.tx_ids)})


def contradiction_for(setting, context, tx):
    """Transactions fictives qui contredisent les absences de la cible `tx` (itération 5)."""
    encoder = setting.encoder
    numeric = encoder["numeric_features"].index("timestamp_hours")
    return Contradiction(context, int(setting.graph.timestamps[setting.edge_of[tx]]),
                         setting.delays, encoder["feature_names"].index("timestamp_hours"),
                         encoder["mean"][numeric], encoder["std"][numeric])


def fetch_candidates(setting, targets, contexts, budgets):
    """E1, E2 (chaque budget) et unités nommées en Cypher, contrôlés contre Python."""
    gcfg = setting.config["explanation"]["guided"]
    sizes = {tx: contexts[tx].num_edges for tx in targets}
    by_size = sorted(targets, key=sizes.get)
    probes = {"médian": by_size[len(by_size) // 2], "plus grand": by_size[-1]}
    found, cypher_seconds = {}, {}
    query = units_query(gcfg["cycles"], gcfg["chains"])
    with Neo4jStore() as store:
        for k in budgets:
            found[k], cypher_seconds[k] = cypher_candidates(store, setting.dataset_id, targets, k)
        started = time.perf_counter()
        units = cypher_units(store, setting.dataset_id, targets, gcfg["cycles"], gcfg["chains"])
        units_seconds = time.perf_counter() - started
        profiles = {name: {"tx_id": tx, "context_edges": sizes[tx],
                           "units": store.profile(query, dataset=setting.dataset_id, ids=[tx])}
                    for name, tx in probes.items()}
    for tx in targets:
        *columns, ids, position = setting.arrays(contexts[tx])
        for k in budgets:
            expected = {"E1": reference_neighbours(*columns, ids, position, k),
                        "E2": reference_paths(*columns, ids, position, k)}
            if found[k][tx] != expected:
                raise AssertionError(f"E1/E2 Cypher différents de Python ({tx}, k = {k}).")
        if units[tx] != reference_units(*columns, ids, position, gcfg["cycles"], gcfg["chains"]):
            raise AssertionError(f"Unités Cypher différentes de Python pour {tx}.")
    return found, cypher_seconds, units, {"units_seconds": units_seconds,
                                          "units_profiles": profiles}


def explain_cohort(setting, cohort, budgets, stability=True, redundancy=None,
                   check_scores=True):
    """Explique chaque cible de chaque modèle ; renvoie les lignes et un rapport de coût.

    `stability` : retrait de transactions licites hors explication, au budget de
    stabilité. `redundancy` : seuil de la seconde explication disjointe de G-structure
    (même budget), ou None. `check_scores` : le masque identité doit redonner le score
    enregistré (faux sur un graphe perturbé, où le score change).
    """
    config = setting.config
    cfg, gcfg, pg_cfg = config["explanation"], config["explanation"]["guided"], \
        config["explanation"]["pg"]
    seed, repeats = config["seed"], cfg["random_repeats"]
    graph, groups, search, evaluation = (setting.graph, setting.groups, setting.search,
                                         setting.evaluation)
    edge_of = setting.edge_of
    targets = sorted(set().union(*cohort.values()), key=edge_of.get)
    contexts = {tx: setting.index.context(edge_of[tx]) for tx in targets}
    missing = [tx for tx, c in contexts.items() if c is None]
    if missing:
        raise ValueError(f"{len(missing)} contextes dépassent le plafond : {missing[:3]}.")
    found, cypher_seconds, units, units_report = fetch_candidates(setting, targets, contexts,
                                                                  budgets)
    print(f"Cypher : E1/E2 {cypher_seconds}, unités {units_report['units_seconds']:.2f} s",
          flush=True)

    m1 = next(s for s in setting.scorers.values() if isinstance(s, M1Scorer))
    for tx in targets:
        if m1.descriptors(contexts[tx]) != setting.descriptors.loc[tx, DESCRIPTORS].tolist():
            raise AssertionError(f"Descripteurs recalculés différents de Cypher pour {tx}.")
    if check_scores:
        for name, scorer in setting.scorers.items():
            tolerance = 1e-5 if isinstance(scorer, M2Scorer) else 1e-12
            for tx in cohort[name]:
                got = scorer.score(contexts[tx], np.ones(contexts[tx].num_edges))[0][0]
                if abs(got - setting.scores[name][tx]) > tolerance:
                    raise AssertionError(f"{name} : masque identité ≠ score enregistré ({tx}).")

    model, explainers = setting.model, setting.explainers

    def selections(scorer, context, local, k, tx, cache):
        """Explications de budget k : stratégies fixes et méthode guidée, avec leur coût."""
        n = context.num_edges - 1
        position = int(context.target_pos)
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

    def contradiction(context, tx):
        return contradiction_for(setting, context, tx)

    def e5_order(scorer, context):
        logit0 = scorer.score(context, np.ones(context.num_edges))[1][0]
        return rank_groups(scorer, context, groups, search, logit0)[0]

    def guided_options(scorer, context, ids, target_units, contradict):
        local = {t: j for j, t in enumerate(ids)}
        singles, calls = best_singles(scorer, context, gcfg["single_transactions"], groups,
                                      search, contradict)
        return {v: candidates(context, target_units, groups, local, singles, v)
                for v in ("G-structure", "G-complète")}, calls

    def prepare(scorer, context, ids, tx, rng):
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
            scorer, context, ids, units[tx], cache["contradict"])
        cache["prep_seconds"] = time.perf_counter() - started
        holding = [name for key, name in ABSENCES.items() if units[tx][key]]
        return local, cache, holding

    def recompute(strategy, k, scorer, reduced, tx):
        """Une seule stratégie, recalculée sur un contexte perturbé (stabilité)."""
        *columns, ids, position = setting.arrays(reduced)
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
        options, _ = guided_options(scorer, reduced, ids, target_units, contradict)
        variant = "G-complète" if strategy == "G*" else strategy
        stop = gcfg["sufficiency"] if strategy == "G*" else None
        return guided_explanation(scorer, reduced, options[variant], k, groups, search,
                                  contradict, variant, stop)[0]

    records, started_all = [], time.perf_counter()
    for code, (name, scorer) in enumerate(setting.scorers.items()):
        threshold = setting.thresholds[name]
        for tx in cohort[name]:
            context = contexts[tx]
            *_, ids, position = setting.arrays(context)
            rng = np.random.default_rng([seed, code, edge_of[tx]])
            label = int(graph.y[edge_of[tx]])
            only = np.eye(context.num_edges, dtype=bool)[position]
            p_alone, logit_alone = scorer.score(context, only[None, :])
            base = {"model": name, "tx_id": tx, "label": label,
                    "cohort": "blanchiment" if label else "fausse alerte",
                    "pattern": setting.kinds.get(tx, "hors motif") if label else None,
                    "n_candidates": context.num_edges - 1, "threshold": threshold,
                    "mates_context": None, "mates_prior": None,
                    "p_target_only": float(p_alone[0]),
                    "logit_target_only": float(logit_alone[0])}
            if label and tx in setting.mates:
                base["mates_context"] = len(set(ids) & setting.mates[tx])
                base["mates_prior"] = len(setting.prior_mates[tx])
            local, cache, holding = prepare(scorer, context, ids, tx, rng)

            def record(strategy, k, elements, seconds, calls, names):
                m = composite_fidelity(scorer, context, elements, groups, evaluation,
                                       cache["contradict"], holding, repeats, rng)
                detected = m["p_original"] >= threshold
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
                    hits = len(set(chosen) & setting.mates[tx])
                    union = len(chosen) + base["mates_context"] - hits
                    r.update(hits=hits, precision=hits / len(chosen) if chosen else np.nan,
                             recall=hits / base["mates_context"] if base["mates_context"]
                             else np.nan, iou=hits / union if union else np.nan)
                records.append(r)
                return r

            for k in budgets:
                chosen_k = selections(scorer, context, local, k, tx, cache)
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

            mine = [r for r in records if r["model"] == name and r["tx_id"] == tx
                    and "elements" in r]
            if redundancy is not None:
                for r in mine:
                    if r["strategy"] == "G-structure":
                        started = time.perf_counter()
                        found_r = redundancy_check(
                            scorer, context, cache["options"]["G-structure"], r["budget"],
                            groups, search, evaluation, cache["contradict"], r["elements"],
                            redundancy)
                        second = found_r.pop("second")
                        r.update(found_r, second_transactions=[ids[i] for i in
                                                               second.transactions],
                                 redundancy_seconds=time.perf_counter() - started)
            # Stabilité : retrait de transactions licites hors explication, modèle figé.
            for r in mine:
                elements = r.pop("elements")
                if not stability:
                    continue
                k = r["budget"]
                jaccards = []
                for _ in range(cfg["perturbation"]["repeats"]):
                    removed = perturbation(context, list(elements.transactions),
                                           cfg["perturbation"]["fraction"], rng)
                    if removed is None:
                        break
                    reduced = drop_edges(context, removed)
                    r_ids = setting.arrays(reduced)[3]
                    again = recompute(r["strategy"], k, scorer, reduced, tx)
                    jaccards.append(jaccard(names_of(elements, ids), names_of(again, r_ids)))
                r["stability_jaccard"] = float(np.mean(jaccards)) if jaccards else np.nan
        print(f"{name} expliqué : {len(cohort[name])} cibles, "
              f"{time.perf_counter() - started_all:.0f} s", flush=True)
    if state_fingerprint(model) != setting.fingerprint:
        raise AssertionError("Les paramètres de M2 ont changé pendant l'explication.")
    report = {"targets": len(targets), "cypher_seconds": {str(k): v for k, v in
                                                          cypher_seconds.items()},
              **units_report, "explanation_seconds": time.perf_counter() - started_all,
              "context_edges_max": max(c.num_edges for c in contexts.values())}
    return records, report


def node_id(run, r):
    return f"{run}:{r['model']}:{r['strategy']}:{r['budget']}:{r['tx_id']}"


def save_and_check(setting, records, run, extra=None):
    """Enregistre des explications dans Neo4j ; justesse Cypher = Python.

    `extra(r)` ajoute des propriétés propres à une expérience (niveau de leurres…).
    """
    with Neo4jStore() as store:
        started = time.perf_counter()
        store.save_explanations([{
            "id": node_id(run, r), "dataset_id": setting.dataset_id, "run": run,
            "model": r["model"], "strategy": r["strategy"], "k": r["budget"],
            "cohort": r["cohort"], "label": r["label"], "split": "test",
            "target_tx_id": r["tx_id"], "selected_tx_ids": r["transactions"],
            "units": r["units"], "attributes": r["attributes"] or None,
            "absences": r["absences"] or None,
            "model_fingerprint": setting.fingerprint if r["model"] == "M2" else None,
            "metrics": {key: r[key] for key in STORED_METRICS},
            **(extra(r) if extra else {})} for r in records])
        seconds = time.perf_counter() - started
        correctness = {row["id"]: row for row in
                       store.query(CORRECTNESS_QUERY, dataset=setting.dataset_id, run=run)}
    checked = 0
    for r in records:
        if r["mates_context"] is None:
            continue
        row = correctness[node_id(run, r)]
        if (row["hits"], row["size"], row["prior_mates"]) != (r["hits"], r["n_transactions"],
                                                              r["mates_prior"]):
            raise AssertionError(f"Justesse Cypher ≠ Python pour {node_id(run, r)}.")
        checked += 1
    return seconds, checked
