"""Tableaux et figure de l'itération 7 : les conclusions tiennent-elles ?

Conclusions éprouvées (fixées dans le plan avant tout résultat), sur les blanchiments dont
le contexte a plus de 5 candidats, à k = 5 :
- C1 : Fid+ de E5 > Fid+ de toute stratégie structurelle (H4), pour chaque modèle ;
- C2 : M1, Fid+ de E1 > Fid+ de son témoin (IC > 0) (J4) ;
- C3 : M2, Fid+ de E1 < 0 (contexte à décharge) ;
- C4 : J complet de G-complète − E1+E5 > 0 (IC) (J5) ;
- C5 : rappel de G-complète < rappel de E1 (justesse) ;
- C6 : J6 (H3), sur les leurres.

Variantes :
- 7a : fidélité robuste (C1 à C4, plus le classement des stratégies selon J complet) ;
- 7b : graines des modèles (C1 à C5) ;
- 7c : tirages de leurres (C6).

J7 : chaque variante reproduit ses conclusions, sauf au plus une, et le classement robuste
garde un Spearman ≥ 0,8.
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from budget_report import COLORS, INK, MARKERS, SURFACE, style, with_e3_mean  # noqa: E402
from explanation_report import clean, fmt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from structure_report import j6  # noqa: E402

from xai_aml.common import ROOT, load_config, write_json  # noqa: E402
from xai_aml.explanation_quality import bootstrap_ci  # noqa: E402

STRUCTURAL = ["E1", "E2", "E3", "G-structure"]
RANKED = ["E0", "E1", "E2", "E3", "E5", "E1+E5", "G-structure", "G-complète", "G*"]
COLORS = {**COLORS, "E0": COLORS["E0"], "G*": "#52514e"}
MARKERS = {**MARKERS, "G*": "h"}


def main_stratum(frame):
    return frame[(frame.cohort == "blanchiment") & (frame.n_candidates > 5)]


def conclusions(frame, models, prefix, repeats, rng, with_recall=True):
    """C1 à C5 sur une table d'explications ; `prefix` choisit la mesure (classique, robuste)."""
    main = main_stratum(frame)
    k5 = main[(main.budget == 5) | (main.strategy == "G*")]

    def col(name):
        return f"{prefix}{name}"

    def values(model, strategy, name):
        rows = k5[(k5.model == model) & (k5.strategy == strategy)].set_index("tx_id")
        return rows[col(name)]

    out = {}
    for model in models:
        e5 = values(model, "E5", "fid_plus_logit").mean()
        structural = {s: values(model, s, "fid_plus_logit").mean() for s in STRUCTURAL
                      if not values(model, s, "fid_plus_logit").empty}
        out[f"{model}:C1"] = {"ok": bool(all(e5 > v for v in structural.values())),
                              "E5": e5, **structural}
        e1 = values(model, "E1", "fid_plus_logit")
        witness = values(model, "E1", "random_fid_plus_logit")
        diff = bootstrap_ci((e1 - witness).to_numpy(), repeats, rng)
        if model == "M1":
            out[f"{model}:C2"] = {"ok": diff["low"] > 0, **diff}
        if model == "M2":
            out[f"{model}:C3"] = {"ok": bool(e1.mean() < 0), "mean": float(e1.mean())}
        a, b = values(model, "G-complète", "gain"), values(model, "E1+E5", "gain")
        common = a.index.intersection(b.index)
        j5 = bootstrap_ci((a.loc[common] - b.loc[common]).to_numpy(), repeats, rng)
        out[f"{model}:C4"] = {"ok": j5["low"] > 0, **j5}
        if with_recall:
            visible = k5[(k5.model == model) & (k5.mates_context.fillna(0) > 0)]
            recall = visible.groupby("strategy").recall.mean()
            out[f"{model}:C5"] = {"ok": bool(recall["G-complète"] < recall["E1"]),
                                  "G-complète": float(recall["G-complète"]),
                                  "E1": float(recall["E1"])}
    return out


def ranking(frame, models, prefix):
    """Moyenne de J complet par stratégie, et Spearman entre classique et robuste."""
    k5 = main_stratum(frame)
    out = {}
    for model in models:
        part = k5[k5.model == model]
        means = part.groupby("strategy")[[f"classical_{prefix}", f"robust_{prefix}"]].mean()
        means = means.loc[[s for s in RANKED if s in means.index]]
        rho = spearmanr(means.iloc[:, 0], means.iloc[:, 1]).statistic
        out[model] = {"means": means, "spearman": float(rho)}
    return out


def plot_ranks(ranks, path):
    """J complet classique contre robuste : un point par stratégie, un panneau par modèle."""
    models = list(ranks)
    fig, axes = plt.subplots(1, len(models), figsize=(7.0, 3.0), squeeze=False,
                             facecolor=SURFACE)
    for j, model in enumerate(models):
        ax = axes[0][j]
        style(ax)
        ax.grid(axis="x", color="#e1e0d9", linewidth=1)
        means = ranks[model]["means"]
        for strategy, (x, y) in means.iterrows():
            size = 130 if MARKERS[strategy] in ("*", "P", "X", "+") else 60
            ax.scatter(x, y, s=size, color=COLORS[strategy], marker=MARKERS[strategy],
                       edgecolors=SURFACE, linewidths=1.2, zorder=3, alpha=0.9,
                       label=strategy)
        ax.set_title(f"{model} — Spearman {ranks[model]['spearman']:.2f}", fontsize=9,
                     color=INK, loc="left")
        ax.set_xlabel("J complet, fidélité classique (log-odds)", fontsize=8, color="#52514e")
        if j == 0:
            ax.set_ylabel("J complet, fidélité robuste", fontsize=8, color="#52514e")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7, frameon=False, ncol=5, loc="lower center",
               labelcolor="#52514e", bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Classement des stratégies : fidélité classique et robuste (α₁ = 0,1, "
                 "α₂ = 0,9)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def decoy_draws(paths, models, repeats, seed):
    """J6 par tirage, puis sur les tirages réunis (écarts de Fid+ moyennés par cible)."""
    per_draw, frames = {}, {}
    for name, path in paths.items():
        frame = pd.read_parquet(ROOT / path)
        frames[name] = frame
        result, met, _ = j6(frame, models, 1.0, repeats, seed)
        per_draw[name] = {"met": met, "models": result}
    rng = np.random.default_rng(seed)
    pooled = {}
    for model in models:
        deltas = {"chemins": [], "bruit": [], "nu0": [], "nu1": []}
        for frame in frames.values():
            g = frame[(frame.model == model) & (frame.strategy == "G-structure")
                      & frame.path_possible]
            zero = g[g.kind == "aucun"].set_index("tx_id")
            for kind in ("chemins", "bruit"):
                top = g[(g.kind == kind) & (g.level == 1.0)].set_index("tx_id")
                deltas[kind].append(top.fid_plus_logit - zero.fid_plus_logit.loc[top.index])
            deltas["nu0"].append(zero.non_unique.astype(float))
            deltas["nu1"].append(g[(g.kind == "chemins") & (g.level == 1.0)]
                                 .set_index("tx_id").non_unique.astype(float))
        paths_mean = pd.concat(deltas["chemins"], axis=1).mean(axis=1)
        noise_mean = pd.concat(deltas["bruit"], axis=1).mean(axis=1)
        nu = (pd.concat(deltas["nu1"], axis=1).mean(axis=1)
              - pd.concat(deltas["nu0"], axis=1).mean(axis=1))
        stats = {"ΔFid+ chemins": bootstrap_ci(paths_mean.to_numpy(), repeats, rng),
                 "ΔFid+ chemins − bruit": bootstrap_ci((paths_mean - noise_mean).to_numpy(),
                                                       repeats, rng),
                 "Δ non unique": bootstrap_ci(nu.to_numpy(), repeats, rng)}
        stats["met"] = bool(stats["ΔFid+ chemins"]["high"] < 0
                            and stats["ΔFid+ chemins − bruit"]["high"] < 0
                            and stats["Δ non unique"]["mean"] > 0)
        pooled[model] = stats
    return per_draw, pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/iter7.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    out = ROOT / config["output"]
    repeats, seed = config["explanation"]["bootstrap"], config["seed"]
    models = list(config["models"])
    rng = np.random.default_rng(seed)

    # 7a : fidélité robuste.
    robust = with_e3_mean(pd.read_parquet(out / "robust.parquet"))
    classical = conclusions(robust, models, "classical_", repeats, rng, with_recall=False)
    robust_c = conclusions(robust, models, "robust_", repeats, rng, with_recall=False)
    ranks = ranking(robust, models, "gain")
    fixed_ranks = ranking(robust[robust.strategy.isin(["E0", *STRUCTURAL])], models,
                          "gain_fixed")
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    plot_ranks({m: {"means": r["means"], "spearman": r["spearman"]} for m, r in ranks.items()},
               figures / "robust_vs_classic.png")

    # 7b : graines.
    seeds = {"m2s43-m1s42 (itération 5)": "outputs/iter5/explanations.parquet"}
    for pair in config["seeds"]["pairs"]:
        label = "-".join(f"{n.lower()}s{s}" for n, s in pair.items())
        seeds[label] = f"{config['output']}/seeds/{label}/explanations.parquet"
    seed_results, key_values = {}, {}
    for label, path in seeds.items():
        frame = with_e3_mean(pd.read_parquet(ROOT / path))
        seed_results[label] = conclusions(frame, models, "", repeats, rng)
        main = main_stratum(frame)
        k5 = main[(main.budget == 5) | (main.strategy == "G*")]
        star = frame[frame.strategy == "G*"]
        values = {}
        for model in models:
            part = k5[k5.model == model]
            values[f"{model}:J5"] = seed_results[label][f"{model}:C4"]["mean"]
            values[f"{model}:rappel E1"] = seed_results[label][f"{model}:C5"]["E1"]
            values[f"{model}:rappel G-complète"] = seed_results[label][f"{model}:C5"]["G-complète"]
            values[f"{model}:G* cite le format"] = float(
                star[star.model == model].attributes.map(lambda a: "format" in list(a)).mean())
            gs = part[part.strategy == "G-structure"].set_index("tx_id").gain_fixed
            e1 = part[part.strategy == "E1"].set_index("tx_id").gain_fixed
            values[f"{model}:G-structure − E1 (J fixe)"] = float((gs - e1.loc[gs.index]).mean())
            first = frame[frame.model == model].drop_duplicates("tx_id")
            if "logit_target_only" in first:
                effect = first.logit_original - first.logit_target_only
            else:
                e5 = pd.read_parquet(ROOT / "outputs/iter4/explanations.parquet")
                effect = e5[(e5.strategy == "E5") & (e5.model == model)].structure_drop_logit
            values[f"{model}:contexte à décharge"] = float((effect < -1e-4).mean())
        key_values[label] = values

    # 7c : tirages de leurres.
    draws = {"s42 (6b)": "outputs/iter6b/explanations.parquet",
             "s43": f"{config['output']}/decoys/s43/explanations.parquet",
             "s44": f"{config['output']}/decoys/s44/explanations.parquet"}
    per_draw, pooled = decoy_draws(draws, models, repeats, seed)

    # Jalon J7.
    allowed, threshold = config["milestone"]["allowed_failures"], config["milestone"]["spearman"]
    variants = {"fidélité robuste": robust_c,
                **{f"graines {k}": v for k, v in seed_results.items()
                   if not k.endswith("(itération 5)")}}
    verdict = {}
    for name, result in variants.items():
        for model in models:
            failed = [k.split(":")[1] for k, v in result.items()
                      if k.startswith(model) and not v["ok"]]
            verdict[f"{name} — {model}"] = {"failed": failed, "ok": len(failed) <= allowed}
    # C6 (J6) se juge « pour au moins un modèle » ; un tirage n'éprouve que C6.
    for name, draw in per_draw.items():
        if not name.startswith("s42"):
            failed = [] if draw["met"] else ["C6"]
            verdict[f"tirage {name}"] = {"failed": failed, "ok": len(failed) <= allowed}
    spearman_ok = all(r["spearman"] >= threshold for r in ranks.values())
    met = all(v["ok"] for v in verdict.values()) and spearman_ok

    report = {"robust": {"classical": classical, "robust": robust_c,
                         "spearman_gain": {m: r["spearman"] for m, r in ranks.items()},
                         "spearman_gain_fixed": {m: r["spearman"] for m, r in
                                                 fixed_ranks.items()},
                         "means": {m: r["means"].to_dict() for m, r in ranks.items()}},
              "seeds": seed_results, "key_values": key_values,
              "decoys": {"per_draw": per_draw, "pooled": pooled},
              "milestone_j7": {"met": met, "spearman_ok": spearman_ok, "verdict": verdict}}
    write_json(out / "robustness.json", clean(report))

    names = {"C1": "C1 format le plus fidèle", "C2": "C2 E1 fidèle à M1",
             "C3": "C3 contexte de M2 à décharge", "C4": "C4 J5", "C5": "C5 G-complète moins juste"}
    lines = ["## 7a. Fidélité classique et robuste (blanchiments, contexte > 5, k = 5)", "",
             "| Modèle | Stratégie | Fid+ classique | Fid+ robuste | J complet classique "
             "| J complet robuste | J robuste du témoin |", "|---|---|---|---|---|---|---|"]
    main = main_stratum(robust)
    for model in models:
        part = main[main.model == model]
        for strategy in RANKED:
            rows = part[part.strategy == strategy]
            if rows.empty:
                continue
            lines.append(f"| {model} | {strategy} | {fmt(rows.classical_fid_plus_logit.mean(), 2)} "
                         f"| {fmt(rows.robust_fid_plus_logit.mean(), 3)} "
                         f"| {fmt(rows.classical_gain.mean(), 2)} "
                         f"| {fmt(rows.robust_gain.mean(), 3)} "
                         f"| {fmt(rows.robust_random_gain.mean(), 3)} |")
    lines += ["", "Spearman entre classements (J complet, toutes stratégies) : "
              + ", ".join(f"{m} {r['spearman']:.2f}" for m, r in ranks.items())
              + " ; (J à attributs fixes, stratégies structurelles) : "
              + ", ".join(f"{m} {r['spearman']:.2f}" for m, r in fixed_ranks.items()) + ".", "",
              "| Conclusion | Classique | Robuste |", "|---|---|---|"]
    for key in classical:
        model, c = key.split(":")
        detail = ""
        if "mean" in robust_c[key] and "low" in robust_c[key]:
            detail = (f" ({fmt(robust_c[key]['mean'], 3)} [{fmt(robust_c[key]['low'], 3)} ; "
                      f"{fmt(robust_c[key]['high'], 3)}])")
        lines.append(f"| {model} {names[c]} | {'oui' if classical[key]['ok'] else 'non'} "
                     f"| {'oui' if robust_c[key]['ok'] else 'non'}{detail} |")
    lines += ["", "## 7b. Graines des modèles (fidélité classique)", "",
              "| Conclusion | " + " | ".join(seeds) + " |", "|---|" + "---|" * len(seeds)]
    for key in seed_results[next(iter(seeds))]:
        model, c = key.split(":")
        lines.append(f"| {model} {names[c]} | " + " | ".join(
            "oui" if seed_results[s][key]["ok"] else "non" for s in seeds) + " |")
    lines += ["", "| Grandeur | " + " | ".join(seeds) + " | Moyenne ± écart-type |",
              "|---|" + "---|" * (len(seeds) + 1)]
    for key in key_values[next(iter(seeds))]:
        vals = [key_values[s][key] for s in seeds]
        lines.append(f"| {key} | " + " | ".join(fmt(v, 2) for v in vals)
                     + f" | {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f} |")
    lines += ["", "## 7c. Tirages de leurres (G-structure, k = 5, chemin possible)", "",
              "| Tirage | Modèle | ΔFid+ chemins | ΔFid+ chemins − bruit | Δ non unique | J6 |",
              "|---|---|---|---|---|---|"]

    def ci(stat):
        return f"{fmt(stat['mean'], 3)} [{fmt(stat['low'], 3)} ; {fmt(stat['high'], 3)}]"
    for name, draw in per_draw.items():
        for model in models:
            r = draw["models"][model]
            lines.append(f"| {name} | {model} | {ci(r['ΔFid+ chemins'])} "
                         f"| {ci(r['ΔFid+ chemins − bruit'])} | {ci(r['Δ non unique'])} "
                         f"| {'oui' if r['met'] else 'non'} |")
    for model, r in pooled.items():
        lines.append(f"| réunis | {model} | {ci(r['ΔFid+ chemins'])} "
                     f"| {ci(r['ΔFid+ chemins − bruit'])} | {ci(r['Δ non unique'])} "
                     f"| {'oui' if r['met'] else 'non'} |")
    lines += ["", f"## Jalon J7 : {'atteint' if met else 'non atteint'}", "",
              f"Classement robuste conservé (Spearman ≥ {threshold}) : "
              f"{'oui' if spearman_ok else 'non'}.", "",
              "| Variante | Conclusions non reproduites | Tolérée |", "|---|---|---|"]
    for name, v in verdict.items():
        lines.append(f"| {name} | {', '.join(v['failed']) or '—'} | {'oui' if v['ok'] else 'non'} |")
    lines += ["", "Figure : `figures/robust_vs_classic.png`."]
    (out / "robustness.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
