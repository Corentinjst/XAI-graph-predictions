"""Tableaux et figures de l'itération 6 : variation naturelle (6a) et leurres locaux (6b).

- `--part 6b` lit `outputs/iter6b/explanations.parquet` (perturb_structure.py). Strate
  principale : les cibles où un chemin alternatif a pu être ajouté (u a un passé entrant).
  Le jalon J6 (H3) demande, pour au moins un modèle :
  - une baisse du Fid+ de G-structure à k = 5 entre le niveau 0 et le niveau 100 % de
    chemins (IC apparié < 0) ;
  - une baisse plus forte qu'avec le témoin de bruit (IC de la différence < 0) ;
  - une hausse de la part d'explications non uniques.
- `--part 6a` compare la fenêtre des jours ouvrés (`configs/iter6a.yaml`) au week-end
  (itérations 3 à 5) : caractéristiques des graphes mesurées en Cypher, qualité des
  modèles, explications à k = 5 et critères de réplication R1 à R7.
"""

import argparse
import json

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from budget_report import COLORS, GRID, INK, MARKERS, SURFACE, style, with_e3_mean  # noqa: E402
from budget_report import milestone as j5_milestone  # noqa: E402
from explanation_report import clean, fmt, share  # noqa: E402

from xai_aml.common import ROOT, load_config, write_json  # noqa: E402
from xai_aml.explanation_quality import bootstrap_ci  # noqa: E402
from xai_aml.guidance import TOLERANCE  # noqa: E402
from xai_aml.neo4j_store import Neo4jStore  # noqa: E402

STRATEGIES = ["E1", "E2", "E3", "G-structure", "E5", "G-complète", "G*"]
CURVES = ["E1", "E2", "E3", "G-structure"]


def ci_text(stat, digits=2):
    if stat is None:
        return "—"
    return (f"{fmt(stat['mean'], digits)} [{fmt(stat['low'], digits)} ; "
            f"{fmt(stat['high'], digits)}]")


# --- 6b : leurres locaux ------------------------------------------------------------------

def level_rows(frame, models):
    """Mesures par modèle, sorte, niveau et stratégie, sur la strate « chemin possible »."""
    out, lines = {}, ["| Modèle | Leurres | Niveau | Stratégie | n | Leurres dans le contexte "
                      "| Fid+ | J fixe | J complet | Cite un leurre | Rappel | Jaccard / niveau 0 "
                      "| Non unique |", "|" + "---|" * 13]
    zero = frame[frame.kind == "aucun"]
    for model in models:
        for kind in ("chemins", "bruit"):
            for level in sorted(frame.level.unique()):
                part = zero if level == 0 else frame[(frame.kind == kind) & (frame.level == level)]
                for strategy in STRATEGIES:
                    rows = part[(part.model == model) & (part.strategy == strategy)]
                    if rows.empty:
                        continue
                    visible = rows[rows.mates_context.fillna(0) > 0]
                    s = {"n": len(rows), "decoys_context": share(rows.decoys_in_context),
                         "fid_plus": share(rows.fid_plus_logit), "gain_fixed": share(rows.gain_fixed),
                         "gain": share(rows.gain),
                         "cites_decoy": share((rows.decoys_in_explanation > 0).astype(float)),
                         "recall": share(visible.recall.dropna()),
                         "jaccard": share(rows.jaccard_level0),
                         "non_unique": share(rows.non_unique.dropna().astype(float))
                         if strategy == "G-structure" else np.nan}
                    out[f"{model}:{kind}:{level}:{strategy}"] = s
                    lines.append(
                        f"| {model} | {kind} | {level:.0%} | {strategy} | {s['n']} "
                        f"| {fmt(s['decoys_context'], 1)} | {fmt(s['fid_plus'], 2)} "
                        f"| {fmt(s['gain_fixed'], 2)} | {fmt(s['gain'], 2)} "
                        f"| {fmt(s['cites_decoy'], 2)} | {fmt(s['recall'], 2)} "
                        f"| {fmt(s['jaccard'], 2)} | {fmt(s['non_unique'], 2)} |")
    return out, lines


def prediction_shift(frame, models):
    """Décalage du score (log-odds) et alertes perdues au seuil figé, par niveau."""
    base = frame[(frame.strategy == "E5") & (frame.kind == "aucun")].set_index(["model", "tx_id"])
    out, lines = {}, ["| Modèle | Leurres | Niveau | Décalage moyen du score (log-odds) "
                      "| Alertes perdues | Alertes gagnées |", "|---|---|---|---|---|---|"]
    for model in models:
        for kind in ("chemins", "bruit"):
            for level in sorted(frame.level[frame.level > 0].unique()):
                rows = frame[(frame.model == model) & (frame.strategy == "E5")
                             & (frame.kind == kind) & (frame.level == level)].set_index(
                                 ["model", "tx_id"])
                ref = base.loc[rows.index]
                shift = (rows.logit_original - ref.logit_original).mean()
                lost = (ref.detected & ~rows.detected).sum()
                gained = (~ref.detected & rows.detected).sum()
                out[f"{model}:{kind}:{level}"] = {"shift": float(shift), "lost": int(lost),
                                                  "gained": int(gained),
                                                  "detected": int(ref.detected.sum())}
                lines.append(f"| {model} | {kind} | {level:.0%} | {shift:+.3f} "
                             f"| {lost} / {int(ref.detected.sum())} | {gained} |")
    return out, lines


def j6(frame, models, top, repeats, seed):
    """Jalon J6 sur la strate « chemin possible », G-structure à k = 5."""
    rng = np.random.default_rng(seed)
    result, lines = {}, ["| Modèle | Mesure | Valeur | IC à 95 % | n |", "|---|---|---|---|---|"]
    met = False
    for model in models:
        g = frame[(frame.model == model) & (frame.strategy == "G-structure") & frame.path_possible]
        zero = g[g.kind == "aucun"].set_index("tx_id")
        paths = g[(g.kind == "chemins") & (g.level == top)].set_index("tx_id")
        noise = g[(g.kind == "bruit") & (g.level == top)].set_index("tx_id")
        common = zero.index.intersection(paths.index).intersection(noise.index)
        d_paths = (paths.fid_plus_logit - zero.fid_plus_logit).loc[common].to_numpy()
        d_noise = (noise.fid_plus_logit - zero.fid_plus_logit).loc[common].to_numpy()
        stats = {"ΔFid+ chemins": bootstrap_ci(d_paths, repeats, rng),
                 "ΔFid+ bruit": bootstrap_ci(d_noise, repeats, rng),
                 "ΔFid+ chemins − bruit": bootstrap_ci(d_paths - d_noise, repeats, rng)}
        nu0 = zero.non_unique.loc[common].astype(float).to_numpy()
        nu1 = paths.non_unique.loc[common].astype(float).to_numpy()
        stats["non unique, niveau 0"] = bootstrap_ci(nu0, repeats, rng)
        stats[f"non unique, chemins {top:.0%}"] = bootstrap_ci(nu1, repeats, rng)
        stats["Δ non unique"] = bootstrap_ci(nu1 - nu0, repeats, rng)
        ok = (stats["ΔFid+ chemins"]["high"] < 0 and stats["ΔFid+ chemins − bruit"]["high"] < 0
              and stats["Δ non unique"]["mean"] > 0)
        met |= ok
        result[model] = {**stats, "met": ok}
        for name, stat in stats.items():
            lines.append(f"| {model} | {name} | {fmt(stat['mean'], 3)} "
                         f"| [{fmt(stat['low'], 3)} ; {fmt(stat['high'], 3)}] | {stat['n']} |")
    return result, met, lines


def plot_levels(points, models, levels, path):
    """Fid+ selon le niveau de leurres : une ligne par modèle, chemins puis bruit."""
    fig, axes = plt.subplots(len(models), 2, figsize=(7.0, 2.6 * len(models)), squeeze=False,
                             facecolor=SURFACE, sharey="row")
    x = np.arange(len(levels))
    for i, model in enumerate(models):
        for j, kind in enumerate(("chemins", "bruit")):
            ax = axes[i][j]
            style(ax)
            for strategy in CURVES:
                y = np.array([points.get(f"{model}:{kind}:{lv}:{strategy}", {}).get("fid_plus",
                                                                                     np.nan)
                              for lv in levels], dtype=float)
                if np.isnan(y).all():
                    continue
                ax.plot(x, y, color=COLORS[strategy], linewidth=2, marker=MARKERS[strategy],
                        markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5,
                        solid_capstyle="round", label=strategy)
            ax.axhline(0, color=GRID, linewidth=1)
            ax.set_xticks(x, [f"{lv:.0%}" for lv in levels])
            ax.set_title(f"{model} — leurres : {kind}", fontsize=9, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("Fid+ (log-odds)", fontsize=8, color="#52514e")
            if i == len(models) - 1:
                ax.set_xlabel("leurres (part de la taille du contexte)", fontsize=8,
                              color="#52514e")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False, ncol=2, labelcolor="#52514e")
    fig.suptitle("Nécessité des explications à k = 5 selon les leurres (chemin possible)",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_redundancy(points, models, levels, path):
    """Part d'explications G-structure non uniques : trait plein (chemins), tirets (bruit)."""
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 2.6), squeeze=False,
                             facecolor=SURFACE, sharey=True)
    x = np.arange(len(levels))
    for j, model in enumerate(models):
        ax = axes[0][j]
        style(ax)
        for kind, dash in (("chemins", "-"), ("bruit", "--")):
            y = np.array([points.get(f"{model}:{kind}:{lv}:G-structure", {}).get("non_unique",
                                                                                 np.nan)
                          for lv in levels], dtype=float)
            ax.plot(x, y, color=COLORS["G-structure"], linestyle=dash, linewidth=2,
                    marker=MARKERS["G-structure"], markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1.5, label=f"leurres : {kind}")
            ax.annotate(kind, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7, color="#52514e", va="center")
        ax.set_xticks(x, [f"{lv:.0%}" for lv in levels])
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(model, fontsize=9, color=INK, loc="left")
        ax.set_xlabel("leurres (part de la taille du contexte)", fontsize=8, color="#52514e")
        if j == 0:
            ax.set_ylabel("explications non uniques", fontsize=8, color="#52514e")
            ax.legend(fontsize=7, frameon=False, labelcolor="#52514e")
    fig.suptitle("Redondance de G-structure selon les leurres (chemin possible)", fontsize=10,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def report_6b(config_path):
    config = load_config(config_path)
    out = ROOT / config["output"]
    run = json.loads((out / "run.json").read_text())
    frame = with_e3_mean(pd.read_parquet(out / "explanations.parquet"),
                         ("model", "tx_id", "budget", "kind", "level"))
    models = list(config["models"])
    levels = [0.0, *config["decoys"]["levels"]]
    main = frame[frame.path_possible]
    points, level_lines = level_rows(main, models)
    others, other_lines = level_rows(frame[~frame.path_possible], models)
    shift, shift_lines = prediction_shift(frame, models)
    milestone, met, j6_lines = j6(frame, models, max(levels), config["explanation"]["bootstrap"],
                                  config["seed"])
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plot_levels(points, models, levels, figures / "fid_plus_decoys.png")
    plot_redundancy(points, models, levels, figures / "redundancy_decoys.png")
    cost = {name: {key: level[key] for key in ("decoys", "neighbourhood_transactions",
                                               "units_seconds", "cypher_seconds",
                                               "explanation_seconds", "context_edges_max")}
            for name, level in run["levels"].items()}
    report = {"cohort": run["cohort"], "possible": run["targets_with_possible_decoys"],
              "levels": points, "levels_without_path": others, "prediction_shift": shift,
              "milestone_j6": {"met": met, "models": milestone}, "cost": cost,
              "checks": run["checks"]}
    write_json(out / "structure.json", clean(report))
    cost_lines = ["| Graphe | Leurres | Transactions de la petite base | E1 (s) | E2 (s) "
                  "| Unités (s) | Contexte max | Explication (s) |", "|---|---|---|---|---|---|---|---|"]
    for name, c in cost.items():
        cy = c["cypher_seconds"]["5"]
        cost_lines.append(f"| {name} | {c['decoys']} | {c['neighbourhood_transactions']} "
                          f"| {cy['E1']:.3f} | {cy['E2']:.3f} | {c['units_seconds']:.3f} "
                          f"| {c['context_edges_max']} | {c['explanation_seconds']:.0f} |")
    n_paths = int(frame[frame.kind == "aucun"].drop_duplicates(["model", "tx_id"])
                  .groupby("model").path_possible.sum().iloc[0])
    text = [
        f"Cohorte de l'itération 5 : {run['cohort']['targets']} cibles. Chemin alternatif "
        f"possible pour {n_paths} d'entre elles (u a un passé entrant). Cibles où chaque sorte "
        f"de leurre est possible : {run['targets_with_possible_decoys']}.", "",
        "## Score des modèles figés selon les leurres", "", *shift_lines, "",
        "## À k = 5, cibles où un chemin alternatif est possible", "",
        "Fid+ et J en log-odds ; E3 : moyenne des deux graines ; « non unique » : la seconde "
        "explication disjointe de G-structure atteint 90 % de l'amélioration de la première.",
        "", *level_lines, "",
        f"## Jalon J6 (H3) : {'atteint' if met else 'non atteint'}", "", *j6_lines, "",
        "## À k = 5, cibles sans chemin alternatif possible", "", *other_lines, "",
        "## Coût selon le graphe", "", *cost_lines, "",
        "Figures : `figures/fid_plus_decoys.png`, `figures/redundancy_decoys.png`.",
    ]
    (out / "structure.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


# --- 6a : deux fenêtres --------------------------------------------------------------------

GRAPH_QUERY = """
MATCH (t:Transaction {dataset_id: $dataset})
WITH count(t) AS transactions, sum(t.label) AS positives,
     sum(CASE WHEN t.split = 'test' THEN 1 ELSE 0 END) AS test,
     sum(CASE WHEN t.split = 'test' THEN t.label ELSE 0 END) AS test_positives
RETURN transactions, positives, test, test_positives,
       COUNT { (a:Account {dataset_id: $dataset}) } AS accounts
"""


def graph_profile(store, dataset_id, descriptors, explanations, coverage):
    row = store.query(GRAPH_QUERY, dataset=dataset_id)[0]
    cohort = explanations.drop_duplicates("tx_id")
    positives = cohort[cohort.label == 1]
    d = descriptors.loc[positives.tx_id]
    return {**row, "transactions_per_account": row["transactions"] / row["accounts"],
            "prevalence": row["positives"] / row["transactions"],
            "test_prevalence": row["test_positives"] / row["test"],
            "cohort_positives": len(positives),
            "context_median": float(cohort.n_candidates.median()),
            "context_p90": float(cohort.n_candidates.quantile(0.9)),
            "new_relation": float((d.parallel == 0).mean()),
            "new_sender": float((d.src_in + d.src_out == 0).mean()),
            "test_excluded_large_context": coverage["excluded_large_context"] / coverage["requested"],
            "test_positives_excluded": coverage["excluded_positive"]}


def window_explanations(frame, models):
    """À k = 5, blanchiments dont le contexte a plus de 5 candidats."""
    main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]
    out = {}
    for model in models:
        for strategy in STRATEGIES:
            rows = main[(main.model == model) & (main.strategy == strategy)
                        & ((main.budget == 5) | (main.strategy == "G*"))]
            if rows.empty:
                continue
            visible = rows[rows.mates_context.fillna(0) > 0]
            out[f"{model}:{strategy}"] = {
                "n": len(rows), "fid_plus": share(rows.fid_plus_logit),
                "gain_fixed": share(rows.gain_fixed), "gain": share(rows.gain),
                "size": share(rows["size"]), "recall": share(visible.recall.dropna()),
                "precision": share(visible.precision.dropna()), "n_visible": len(visible),
                "median_ms": 1000 * float(rows.seconds.median())}
    return out


def replication(models_json, frame, effect, models, repeats, seed):
    """Critères R1 à R7 pour une fenêtre. `effect` : log-odds avec tout le contexte moins
    log-odds sans contexte, par modèle (négatif : le contexte joue à décharge)."""
    s = models_json["summary"]
    ap = {name: s[name]["AP test"] for name in s}
    r = {}
    floor = max(ap["M0 règles"]["mean"], ap["Aléatoire"]["mean"])
    r["R1"] = all(ap[n]["mean"] - ap[n]["std"] > floor
                  for n in ("M1 attributs + graphe", "M2 Multi-GIN"))
    r["R2"] = ap["M2 cible seule"]["mean"] < ap["M2 Multi-GIN"]["mean"]
    e5 = frame[(frame.strategy == "E5") & (frame.budget == 1) & (frame.cohort == "blanchiment")
               & frame.detected]
    top = {m: share(e5[e5.model == m].attributes.map(lambda a: a[0] == "format")
                    .astype(float)) for m in models}
    r["R3"] = all(v > 0.5 for v in top.values())
    table = window_explanations(frame, models)
    r["R4"] = all(table[f"{m}:E1"]["recall"] >= max(table[f"{m}:{s}"]["recall"]
                                                    for s in ("E2", "E3", "G-structure")
                                                    if f"{m}:{s}" in table)
                  for m in models)
    main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]
    j5, met, _ = j5_milestone(main, models, repeats, seed)
    r["R5"] = met
    r["R6"] = all(table[f"{m}:G-complète"]["recall"] < table[f"{m}:E1"]["recall"]
                  for m in models)
    m2 = next(m for m in models if m == "M2")
    exculpatory = float((effect[m2] < -TOLERANCE).mean())
    r["R7"] = exculpatory > 0.5
    detail = {"ap_test": ap, "format_first": top, "j5": j5,
              "m2_context_exculpatory": exculpatory}
    return r, detail, table


def report_6a(window_path, reference_path):
    windows = {"week-end": load_config(reference_path), "jours ouvrés": load_config(window_path)}
    profiles, criteria, details, tables, fid = {}, {}, {}, {}, {}
    rng = np.random.default_rng(42)
    with Neo4jStore() as store:
        for name, config in windows.items():
            if name == "week-end":
                frame = pd.read_parquet(ROOT / "outputs/iter5/explanations.parquet")
                descriptors = pd.read_parquet(ROOT / "outputs/iter3/descriptors.parquet")
                models_json = json.loads((ROOT / "outputs/iter3/models.json").read_text())
                e5 = pd.read_parquet(ROOT / "outputs/iter4/explanations.parquet")
                e5 = e5[e5.strategy == "E5"]
                effect = {m: e5[e5.model == m].structure_drop_logit.to_numpy()
                          for m in config["models"]}
                m2_run = config["models"]["M2"]["run"]
                dataset = json.loads((ROOT / "outputs/iter5/run.json").read_text())["dataset_id"]
            else:
                out = ROOT / config["output"]
                frame = pd.read_parquet(out / "explanations.parquet")
                descriptors = pd.read_parquet(out / "descriptors.parquet")
                models_json = json.loads((out / "models.json").read_text())
                run = json.loads((out / "run.json").read_text())
                k = frame.drop_duplicates(["model", "tx_id"])
                effect = {m: (k[k.model == m].logit_original
                              - k[k.model == m].logit_target_only).to_numpy()
                          for m in config["models"]}
                m2_run = run["models"]["M2"]["run"]
                dataset = run["dataset_id"]
            coverage = json.loads((ROOT / m2_run / "training.json").read_text())["coverage"]["test"]
            profiles[name] = graph_profile(store, dataset, descriptors.set_index("tx_id"),
                                           frame, coverage)
            frame = with_e3_mean(frame)
            models = list(config["models"])
            criteria[name], details[name], tables[name] = replication(
                models_json, frame, effect, models, 1000, 42)
            main = frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)
                         & (frame.budget == 5)]
            fid[name] = {f"{m}:{s}": bootstrap_ci(
                main[(main.model == m) & (main.strategy == s)].fid_plus_logit.to_numpy(),
                1000, rng) for m in models for s in ("E1", "G-structure")}
    keys = [("transactions", "Transactions", 0), ("accounts", "Comptes", 0),
            ("transactions_per_account", "Transactions par compte", 2),
            ("prevalence", "Prévalence (fenêtre)", 4), ("test_prevalence", "Prévalence (test)", 4),
            ("cohort_positives", "Blanchiments expliqués", 0),
            ("context_median", "Contexte strict médian (cohorte)", 0),
            ("context_p90", "Contexte strict, 9e décile", 0),
            ("test_excluded_large_context", "Cibles de test exclues (> 1 000 arêtes)", 3),
            ("test_positives_excluded", "Blanchiments de test exclus", 0),
            ("new_relation", "Blanchiments : relation nouvelle", 2),
            ("new_sender", "Blanchiments : émetteur sans passé", 2)]
    names = list(windows)
    lines = ["| Caractéristique | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for key, label, digits in keys:
        lines.append(f"| {label} | " + " | ".join(
            f"{profiles[n][key]:,.{digits}f}".replace(",", " ") for n in names) + " |")
    ap_lines = ["| Modèle | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    for model in ("Aléatoire", "M0 règles", "M1 attributs + graphe", "M2 Multi-GIN",
                  "M2 cible seule"):
        cells = []
        for n in names:
            stat = details[n]["ap_test"][model]
            spread = "" if stat["std"] is None else f" ± {stat['std']:.3f}"
            cells.append(f"{stat['mean']:.3f}{spread}")
        ap_lines.append(f"| {model} | " + " | ".join(cells) + " |")
    exp_lines = ["| Fenêtre | Modèle | Stratégie | n | Fid+ | J fixe | J complet | Éléments "
                 "| Rappel | Précision | Temps (ms) |", "|" + "---|" * 11]
    for n in names:
        for key, s in tables[n].items():
            model, strategy = key.split(":")
            exp_lines.append(f"| {n} | {model} | {strategy} | {s['n']} | {fmt(s['fid_plus'], 2)} "
                             f"| {fmt(s['gain_fixed'], 2)} | {fmt(s['gain'], 2)} "
                             f"| {fmt(s['size'], 1)} | {fmt(s['recall'], 2)} "
                             f"| {fmt(s['precision'], 2)} | {fmt(s['median_ms'], 0)} |")
    labels = {"R1": "M1 et M2 battent M0 et l'aléatoire (AP test, moyenne − écart-type)",
              "R2": "M2 utilise son contexte (AP cible seule < AP)",
              "R3": "Le format est le premier groupe de E5 pour la majorité des vraies alertes",
              "R4": "E1 a le meilleur rappel structurel à k = 5",
              "R5": "J5 : G-complète − E1+E5 > 0 (IC), en moins de 1 s",
              "R6": "G-complète retrouve moins le motif que E1",
              "R7": "Le contexte de M2 joue à décharge pour la majorité des cibles"}
    rep_lines = ["| Critère | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label in labels.items():
        rep_lines.append(f"| {key}. {label} | " + " | ".join(
            "oui" if criteria[n][key] else "non" for n in names) + " |")
    fid_lines = ["| Modèle | Stratégie | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for key in fid[names[0]]:
        model, strategy = key.split(":")
        fid_lines.append(f"| {model} | {strategy} | " + " | ".join(ci_text(fid[n][key])
                                                                     for n in names) + " |")
    out = ROOT / windows["jours ouvrés"]["output"]
    write_json(out / "windows.json", clean({"profiles": profiles, "criteria": criteria,
                                            "details": details, "explanations": tables,
                                            "fid_plus": fid}))
    text = ["## Caractéristiques des graphes (Cypher)", "", *lines, "",
            "## Qualité des modèles (AP de test, 3 graines)", "", *ap_lines, "",
            "## Critères de réplication", "", *rep_lines, "",
            "## Explications à k = 5 (blanchiments, contexte > 5)", "", *exp_lines, "",
            "## Fid+ à k = 5 (log-odds, IC non apparié)", "", *fid_lines, "",
            f"Part des vraies alertes dont E5 cite d'abord le format : "
            f"{ {n: {m: round(v, 2) for m, v in details[n]['format_first'].items()} for n in names} }.",
            f"Part des cibles où le contexte de M2 joue à décharge : "
            f"{ {n: round(details[n]['m2_context_exculpatory'], 2) for n in names} }."]
    (out / "windows.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=["6a", "6b"], required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--reference", default="configs/iter5.yaml")
    args = parser.parse_args()
    if args.part == "6b":
        report_6b(args.config or "configs/iter6b.yaml")
    else:
        report_6a(args.config or "configs/iter6a.yaml", args.reference)


if __name__ == "__main__":
    main()
