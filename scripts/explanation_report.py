"""Tableaux de l'itération 4 à partir de `explanations.parquet` (explain_strategies.py).

Strate principale : les blanchiments dont le contexte a plus de k candidats (la sélection
y est un vrai choix). Chaque stratégie est comparée à son témoin aléatoire de même taille
(E0) ; le jalon J4 demande qu'au moins une stratégie dépasse ce témoin en Fid+, avec un
intervalle de confiance à 95 % (bootstrap apparié) entièrement au-dessus de 0.
"""

import argparse
import json

import numpy as np
import pandas as pd

from xai_aml.common import ROOT, load_config, write_json
from xai_aml.evaluation import LOCAL_PATTERNS
from xai_aml.explainers.attributes import GROUPS
from xai_aml.explanation_quality import bootstrap_ci

STRATEGIES = ["E0", "E1", "E2", "E3", "E3 graine 43", "E5"]
NAMES = {"E0": "E0 aléatoire", "E1": "E1 voisinage", "E2": "E2 chemins",
         "E3": "E3 PGExplainer", "E3 graine 43": "E3 PGExplainer (graine 43)",
         "E5": "E5 attributs", "Contexte": "Tout le contexte"}
STRUCTURAL = ["E1", "E2", "E3", "E3 graine 43"]


def clean(value):
    """Valeurs JSON : NaN devient null, types numpy convertis."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    return value


def group_of(pattern):
    if pattern is None or pattern == "hors motif":
        return "hors motif"
    return "locaux" if pattern in LOCAL_PATTERNS else "longs"


def size_class(n):
    if n <= 5:
        return "1 à 5"
    return "6 à 20" if n <= 20 else ("21 à 100" if n <= 100 else "plus de 100")


def fmt(value, digits=3):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{value:.{digits}f}"


def share(series):
    return float(series.mean()) if len(series) else np.nan


def summary(part):
    """Moyennes d'une stratégie sur une strate."""
    return {
        "n": len(part),
        "fid_plus": share(part.fid_plus), "random_fid_plus": share(part.random_fid_plus),
        "fid_minus": share(part.fid_minus), "random_fid_minus": share(part.random_fid_minus),
        "fid_plus_logit": share(part.fid_plus_logit),
        "random_fid_plus_logit": share(part.random_fid_plus_logit),
        "fid_minus_logit": share(part.fid_minus_logit),
        "random_fid_minus_logit": share(part.random_fid_minus_logit),
        "characterization": share(part.characterization), "size": share(part["size"]),
        "accounts": share(part.accounts.dropna()),
        "connected": share(part.connected.dropna().astype(float)),
        "named": share((part["shape"].dropna() != "aucun").astype(float)),
        "seconds": share(part.seconds), "model_calls": share(part.model_calls),
        "stability_jaccard": share(part.stability_jaccard.dropna()),
        "stability_delta_p": share(part.stability_delta_p.dropna()),
    }


def context_rows(frame):
    """Référence « tout le contexte » : on retire tout, ou on garde tout."""
    rows = frame[frame.strategy == "E1"].copy()
    rows["strategy"] = "Contexte"
    rows["fid_plus"] = rows.p_original - rows.p_empty
    rows["fid_plus_logit"] = rows.logit_original - rows.logit_empty
    rows[["fid_minus", "fid_minus_logit", "random_fid_minus", "random_fid_minus_logit"]] = 0.0
    rows["random_fid_plus"] = rows.fid_plus
    rows["random_fid_plus_logit"] = rows.fid_plus_logit
    rows["characterization"] = [min(max(x, 0.0), 1.0) * 2 / (min(max(x, 0.0), 1.0) + 1)
                                for x in rows.fid_plus]
    rows["size"] = rows.n_candidates
    rows[["seconds", "model_calls"]] = 0.0
    rows[["stability_jaccard", "stability_delta_p", "accounts"]] = np.nan
    rows["connected"], rows["shape"] = np.nan, None
    return rows


def main_table(frame, models):
    lines = ["| Modèle | Stratégie | n | Fid+ | Fid+ E0 | Fid− | Fid− E0 | Fid+ log-odds "
             "| Fid+ log-odds E0 | Fid− log-odds | Caract. | Taille | Comptes | Connexe "
             "| Forme nommée | Temps (ms) | Appels | Jaccard perturb. |",
             "|" + "---|" * 18]
    out = {}
    for model in models:
        part = frame[frame.model == model]
        for strategy in ["Contexte", *STRATEGIES]:
            rows = part[part.strategy == strategy]
            if rows.empty:
                continue
            s = summary(rows)
            out[f"{model}:{strategy}"] = s
            lines.append(
                f"| {model} | {NAMES[strategy]} | {s['n']} | {fmt(s['fid_plus'])} "
                f"| {fmt(s['random_fid_plus'])} | {fmt(s['fid_minus'])} "
                f"| {fmt(s['random_fid_minus'])} | {fmt(s['fid_plus_logit'], 2)} "
                f"| {fmt(s['random_fid_plus_logit'], 2)} | {fmt(s['fid_minus_logit'], 2)} "
                f"| {fmt(s['characterization'])} | {fmt(s['size'], 1)} | {fmt(s['accounts'], 1)} "
                f"| {fmt(s['connected'], 2)} | {fmt(s['named'], 2)} "
                f"| {fmt(1000 * s['seconds'], 1)} | {fmt(s['model_calls'], 0)} "
                f"| {fmt(s['stability_jaccard'], 2)} |")
    return lines, out


def milestone(frame, models, repeats, seed):
    """J4 : différence appariée Fid+ − Fid+ du témoin, IC à 95 % par bootstrap."""
    rng = np.random.default_rng(seed)
    result = {}
    for model in models:
        for strategy in STRUCTURAL:
            rows = frame[(frame.model == model) & (frame.strategy == strategy)]
            if rows.empty:
                continue
            for scale, column in (("p", "fid_plus"), ("log-odds", "fid_plus_logit")):
                diff = rows[column] - rows[f"random_{column}"]
                result[f"{model}:{strategy}:{scale}"] = bootstrap_ci(diff, repeats, rng)
    met = any(v["low"] > 0 for key, v in result.items()
              if key.endswith(":p") and "graine" not in key)
    return result, met


def correctness_tables(frame, models):
    rows = frame[frame.mates_context.notna() & (frame.mates_context > 0)
                 & frame.strategy.isin(["E0", *STRUCTURAL])]
    groups = ["tous", "locaux", "longs", *sorted(rows.pattern.unique())]
    header = "| Modèle | Stratégie | " + " | ".join(
        f"{g} ({rows[(rows.model == models[0]) & (rows.strategy == 'E1')].pipe(lambda r: len(r) if g == 'tous' else len(r[r.group == g]) if g in ('locaux', 'longs') else len(r[r.pattern == g]))})"
        for g in groups) + " |"
    out, tables = {}, {}
    for metric in ("precision", "recall", "iou"):
        lines = [header, "|" + "---|" * (len(groups) + 2)]
        for model in models:
            for strategy in ["E0", *STRUCTURAL]:
                part = rows[(rows.model == model) & (rows.strategy == strategy)]
                if part.empty:
                    continue
                cells = []
                for g in groups:
                    members = part if g == "tous" else (
                        part[part.group == g] if g in ("locaux", "longs") else part[part.pattern == g])
                    value = share(members[metric].dropna())
                    out[f"{metric}:{model}:{strategy}:{g}"] = value
                    cells.append(fmt(value, 2))
                lines.append(f"| {model} | {NAMES[strategy]} | " + " | ".join(cells) + " |")
        tables[metric] = lines
    bound = rows[(rows.model == models[0]) & (rows.strategy == "E1")]
    visible = {"pattern_positives": int(frame[(frame.model == models[0])
                                              & (frame.strategy == "E5")
                                              & frame.mates_context.notna()].shape[0]),
               "with_visible_mates": int(len(bound)),
               "mates_context_mean": share(bound.mates_context),
               "mates_prior_mean": share(bound.mates_prior),
               "share_prior_in_context": float(bound.mates_context.sum() / bound.mates_prior.sum())}
    return tables, out, visible


def attribute_tables(frame, models):
    e5 = frame[(frame.strategy == "E5") & (frame.cohort == "blanchiment")]
    lines = ["| Modèle | Groupe de motifs | n | " + " | ".join(GROUPS)
             + " | Groupe le plus souvent choisi | Retrait de tous les attributs "
             "| Retrait de tout le contexte |", "|" + "---|" * (len(GROUPS) + 6)]
    out = {}
    for model in models:
        part = e5[e5.model == model]
        for g in ["tous", "locaux", "longs", "hors motif"]:
            members = part if g == "tous" else part[part.group == g]
            if members.empty:
                continue
            drops = {a: share(members[f"drop_logit_{a}"]) for a in GROUPS}
            top = members.attribute.value_counts(normalize=True)
            out[f"{model}:{g}"] = {"n": len(members), "drop_logit": drops,
                                   "top_share": top.to_dict(),
                                   "attributes_drop_logit": share(members.attributes_drop_logit),
                                   "structure_drop_logit": share(members.structure_drop_logit)}
            lines.append(f"| {model} | {g} | {len(members)} | "
                         + " | ".join(fmt(drops[a], 2) for a in GROUPS)
                         + f" | {top.index[0]} ({top.iloc[0]:.0%}) "
                         f"| {fmt(share(members.attributes_drop_logit), 2)} "
                         f"| {fmt(share(members.structure_drop_logit), 2)} |")
    return lines, out


def breakdown(frame, models, column, values):
    lines = ["| Modèle | Stratégie | " + " | ".join(str(v) for v in values) + " |",
             "|" + "---|" * (len(values) + 2)]
    out = {}
    for model in models:
        for strategy in STRUCTURAL:
            part = frame[(frame.model == model) & (frame.strategy == strategy)]
            if part.empty:
                continue
            cells = []
            for v in values:
                members = part[part[column] == v]
                gap = share(members.fid_plus_logit - members.random_fid_plus_logit)
                out[f"{model}:{strategy}:{v}"] = {"n": len(members), "gap_logit": gap}
                cells.append(f"{fmt(gap, 2)} ({len(members)})")
            lines.append(f"| {model} | {NAMES[strategy]} | " + " | ".join(cells) + " |")
    return lines, out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter4.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["output"]
    k = config["explanation"]["budget"]
    run = json.loads((out / "run.json").read_text())
    frame = pd.read_parquet(out / "explanations.parquet")
    frame["group"] = [group_of(p) if c == "blanchiment" else "fausse alerte"
                      for p, c in zip(frame.pattern, frame.cohort)]
    frame["size_class"] = frame.n_candidates.map(size_class)
    models = list(config["models"])
    frame = pd.concat([frame, context_rows(frame)], ignore_index=True)
    positives = frame[frame.cohort == "blanchiment"]
    chosen = positives[~positives.trivial | (positives.strategy == "E5")]
    main_lines, main_out = main_table(chosen[chosen.n_candidates > k], models)
    alert_lines, alert_out = main_table(frame[(frame.cohort == "fausse alerte")
                                              & (frame.n_candidates > k)], models)
    detected = positives[positives.detected & (positives.n_candidates > k)]
    decision_lines = ["| Modèle | Stratégie | n | Alerte perdue sans E | Alerte gardée avec E seule |",
                      "|---|---|---|---|---|"]
    decision_out = {}
    for model in models:
        for strategy in ["E0", *STRUCTURAL, "E5"]:
            part = detected[(detected.model == model) & (detected.strategy == strategy)]
            if part.empty:
                continue
            lost, kept = share(part.alert_lost_on_removal), share(part.alert_kept_alone)
            decision_out[f"{model}:{strategy}"] = {"n": len(part), "lost": lost, "kept": kept}
            decision_lines.append(f"| {model} | {NAMES[strategy]} | {len(part)} | {lost:.0%} "
                                  f"| {kept:.0%} |")
    j4, j4_met = milestone(positives[(positives.n_candidates > k)], models,
                           config["explanation"]["bootstrap"], config["seed"])
    tables, correctness, visible = correctness_tables(positives, models)
    attr_lines, attr_out = attribute_tables(frame, models)
    nontrivial = positives[positives.n_candidates > k]
    detect_lines, detect_out = breakdown(nontrivial, models, "detected", [True, False])
    size_lines, size_out = breakdown(positives, models, "size_class",
                                     ["1 à 5", "6 à 20", "21 à 100", "plus de 100"])
    group_lines, group_out = breakdown(nontrivial, models, "group",
                                       ["locaux", "longs", "hors motif"])
    e2 = positives[(positives.strategy == "E2") & (positives.model == models[0])]
    units = pd.Series([u for us in e2.units for u in us]).value_counts().to_dict()
    coverage = {"positives_with_context": len(e2), "non_empty": share(e2["size"] > 0),
                "with_cycle": share(e2.paths_available.map(lambda a: a[0] > 0)),
                "units": units}
    m0 = positives[(positives.strategy == "E5") & (positives.model == models[0])]
    report = {
        "budget": k, "thresholds": run["thresholds"], "cohort": run["cohort"],
        "positives_by_context": m0.size_class.value_counts().to_dict(),
        "positives_without_context": int((m0.n_candidates == 0).sum()),
        "main": main_out, "false_alerts": alert_out, "decision": decision_out,
        "milestone_j4": {"met": j4_met, "differences": j4},
        "correctness": correctness, "visible_pattern": visible, "attributes": attr_out,
        "by_detection": detect_out, "by_context_size": size_out, "by_group": group_out,
        "e2_coverage": coverage,
        "cost": {"cypher_ms_per_target": {s: 1000 * v / run["cohort"]["targets"]
                                          for s, v in run["cypher_seconds"].items()},
                 "cypher_profiles": run["cypher_profiles"],
                 "pg_training_seconds": {s: r["seconds"] for s, r in run["pg"].items()},
                 "neo4j_save_seconds": run["neo4j_save_seconds"],
                 "correctness_query_seconds": run["correctness_query_seconds"]},
    }
    write_json(out / "explanations.json", clean(report))
    j4_lines = ["| Modèle | Stratégie | Échelle | Fid+ − témoin | IC à 95 % | n |",
                "|---|---|---|---|---|---|"]
    for key, v in j4.items():
        model, strategy, scale = key.split(":")
        if strategy == "E3 graine 43":
            continue  # Graine principale déclarée : 42 ; la graine 43 mesure la stabilité.
        j4_lines.append(f"| {model} | {NAMES[strategy]} | {scale} | {fmt(v['mean'])} "
                        f"| [{fmt(v['low'])} ; {fmt(v['high'])}] | {v['n']} |")
    text = [
        f"Budget k = {k}. Cohorte : {run['cohort']['positives']} blanchiments du test "
        f"(ensemble commun) et des fausses alertes de chaque modèle "
        f"({', '.join(f'{m} {n}' for m, n in run['cohort']['false_alerts'].items())}). "
        f"Seuils de validation : {', '.join(f'{m} {t:.4f}' for m, t in run['thresholds'].items())}.",
        "",
        f"Blanchiments sans aucun contexte : {report['positives_without_context']} ; "
        f"tailles de contexte : {report['positives_by_context']}.",
        "",
        f"## Blanchiments dont le contexte a plus de {k} candidats",
        "", *main_lines, "",
        "E0 : témoin aléatoire de même taille (moyenne de tirages). Fid+ = f(G) − f(G \\ E) ; "
        "Fid− = f(G) − f(E ∪ cible). « Tout le contexte » : retirer tout le contexte, ou "
        "garder tout. Pour E5, la taille est 1 groupe d'attributs et le témoin est un groupe "
        "pris au hasard.",
        "", "## Fausses alertes dont le contexte a plus de k candidats", "", *alert_lines, "",
        "## Décision au seuil (blanchiments détectés, contexte > k)", "", *decision_lines, "",
        f"## Jalon J4 : {'atteint' if j4_met else 'non atteint'}", "", *j4_lines, "",
        "## Justesse (blanchiments ayant au moins un partenaire de motif dans le contexte)", "",
        f"Partenaires de motif : {fmt(visible['mates_context_mean'], 1)} en moyenne dans le "
        f"contexte, pour {fmt(visible['mates_prior_mean'], 1)} antérieurs ; "
        f"{visible['share_prior_in_context']:.0%} de la partie antérieure des motifs est "
        f"visible dans le contexte à deux sauts.", "",
        "### Précision", "", *tables["precision"], "",
        "### Rappel (partie du motif visible dans le contexte)", "", *tables["recall"], "",
        "### IoU", "", *tables["iou"], "",
        "## Attributs de la cible (E5) : baisse moyenne du log-odds au retrait de chaque groupe",
        "", *attr_lines, "",
        "## Écart à E0 en Fid+ (log-odds) selon la détection (contexte > k)", "",
        *detect_lines, "",
        "## Écart à E0 en Fid+ (log-odds) selon la taille du contexte", "", *size_lines, "",
        "## Écart à E0 en Fid+ (log-odds) selon le groupe de motifs (contexte > k)", "",
        *group_lines, "",
        f"## Couverture de E2 : {coverage['non_empty']:.0%} des blanchiments avec contexte "
        f"ont au moins un chemin ; {coverage['with_cycle']:.0%} un cycle. Chemins retenus : "
        f"{coverage['units']}.", "",
        "## Coûts", "",
        f"- Cypher, par cible : E1 {report['cost']['cypher_ms_per_target']['E1']:.2f} ms, "
        f"E2 {report['cost']['cypher_ms_per_target']['E2']:.2f} ms.",
        "- PROFILE : " + "; ".join(
            f"{name} ({p['context_edges']} arêtes) E1 {p['E1']['db_hits']} db hits / "
            f"{p['E1']['milliseconds']} ms, E2 {p['E2']['db_hits']} db hits / "
            f"{p['E2']['milliseconds']} ms" for name, p in run["cypher_profiles"].items()) + ".",
        "- Entraînement de PGExplainer : " + ", ".join(
            f"graine {s} {r['seconds']:.0f} s" for s, r in run["pg"].items()) + ".",
        f"- Enregistrement des explications dans Neo4j : {run['neo4j_save_seconds']:.1f} s ; "
        f"requête de justesse : {run['correctness_query_seconds']:.2f} s.",
    ]
    (out / "explanations.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
