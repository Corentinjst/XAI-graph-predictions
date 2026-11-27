"""Comparer des fenêtres candidates avant tout entraînement.

Pour chaque fenêtre : volume, positifs par partition et par motif, taux de
rattachement de la vérité terrain et couverture des contextes à L sauts selon
le plafond de taille. Aucune donnée n'est écrite dans Neo4j.
"""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from xai_aml.common import ROOT, file_sha256, load_config, write_json
from xai_aml.data import (ContextIndex, assign_splits, canonical_frame, read_window,
                          window_boundaries)
from xai_aml.patterns import PATTERN_TYPES, match_patterns, pattern_summary, read_patterns

VISIBLE = {"train": ["train"], "validation": ["train", "validation"],
           "test": ["train", "validation", "test"]}


def boundaries_for(window, fractions):
    if "train_end" in window:
        return window_boundaries(window)
    start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
    cuts = np.cumsum(fractions)[:2]
    middle = [(start + (end - start) * c).floor("min") for c in cuts]
    return [start, *middle, end]


def context_sizes(df, split, hops, cap, negatives, rng):
    """Taille exacte du contexte (ou > cap) pour les positifs et des négatifs tirés."""
    part = df[df.split.isin(VISIBLE[split])].reset_index(drop=True)
    codes, accounts = pd.factorize(pd.concat([part.source, part.target], ignore_index=True))
    edges = torch.tensor(np.stack([codes[:len(part)], codes[len(part):]]), dtype=torch.long)
    graph = Data(x=torch.ones(len(accounts), 1), edge_index=edges)
    index = ContextIndex(graph, hops, cap)
    targets = part.index[part.split.eq(split)]
    labels = part.label.to_numpy()
    positive = targets[labels[targets] == 1].to_numpy()
    negative = targets[labels[targets] == 0].to_numpy()
    negative = rng.choice(negative, min(negatives, len(negative)), replace=False)
    sizes = {}
    for name, chosen in (("positive", positive), ("negative", negative)):
        values = []
        for i in chosen:
            ids, _ = index.edge_ids(int(i))
            values.append(np.inf if ids is None else len(ids))
        sizes[name] = np.array(values, dtype=float)
    return sizes


def coverage(sizes, caps):
    out = {}
    for name, values in sizes.items():
        finite = values[np.isfinite(values)]
        out[name] = {
            "n": len(values),
            "median_edges_within_largest_cap": float(np.median(finite)) if len(finite) else None,
            **{f"excluded_above_{c}": float((values > c).mean()) if len(values) else None
               for c in caps},
        }
    return out


def global_match(path, lines, digest):
    """Rattachement sur toute la source : les lignes de motif sont toutes illicites."""
    parts = [chunk[chunk["Is Laundering"] == "1"]
             for chunk in pd.read_csv(path, dtype=str, chunksize=500_000)]
    raw = pd.concat(parts, ignore_index=True)
    frame = canonical_frame(raw)
    frame["tx_id"] = [f"{digest[:16]}:positive{i}" for i in range(len(frame))]
    frame["split"] = "all"
    start = pd.Timestamp(lines.timestamp.min(), unit="s")
    end = pd.Timestamp(lines.timestamp.max() + 60, unit="s")
    _, report = match_patterns(lines, frame, start, end)
    return report


def study(window, config, lines, attempts, digest, rng):
    started = time.perf_counter()
    boundaries = boundaries_for(window, config["split_fractions"])
    df, _ = read_window(ROOT / config["source"], boundaries[0], boundaries[-1], digest)
    df = assign_splits(df, boundaries)
    matches, report = match_patterns(lines, df, boundaries[0], boundaries[-1])
    summary = pattern_summary(df, matches, attempts)
    result = {
        "name": window["name"],
        "boundaries": [str(b) for b in boundaries],
        "transactions": len(df), "positive": int(df.label.sum()),
        "accounts": int(pd.concat([df.source, df.target]).nunique()),
        "patterns": report, "splits": {},
    }
    caps = config["context_caps"]
    for split in ("train", "validation", "test"):
        part = df[df.split == split]
        sizes = context_sizes(df, split, config["hops"], max(caps),
                              config["negatives_per_split"], rng)
        result["splits"][split] = {
            "transactions": len(part), "positive": int(part.label.sum()),
            "prevalence": float(part.label.mean()) if len(part) else None,
            **summary[split], "coverage": coverage(sizes, caps),
        }
    result["seconds"] = time.perf_counter() - started
    return result


def table(results, caps):
    cap = caps[0]
    header = ("| Fenêtre | Transactions | Positifs (train / val / test) | Rattachement | "
              f"Positifs test exclus > {cap} | Négatifs test exclus > {cap} | Motifs en test |")
    rows = [header, "|" + "---|" * 7]
    for r in results:
        s = r["splits"]
        types = s["test"]["by_type"]
        present = sum(types[t] > 0 for t in PATTERN_TYPES)
        rate = r["patterns"]["match_rate"]
        rows.append(
            f"| {r['name']} | {r['transactions']:,} | "
            f"{s['train']['positive']} / {s['validation']['positive']} / {s['test']['positive']} | "
            f"{'—' if rate is None else f'{rate:.1%}'} | "
            f"{s['test']['coverage']['positive'][f'excluded_above_{cap}']:.0%} | "
            f"{s['test']['coverage']['negative'][f'excluded_above_{cap}']:.0%} | "
            f"{present} / {len(PATTERN_TYPES)} |")
    return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/window_study.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    rng = np.random.default_rng(config["seed"])
    digest = file_sha256(ROOT / config["source"])
    lines, attempts = read_patterns(ROOT / config["patterns"])
    overall = global_match(ROOT / config["source"], lines, digest)
    print(f"Rattachement global : {overall['matched']} / {overall['lines_total']} lignes, "
          f"{overall['positives_unclassified']} positifs hors motif sur "
          f"{overall['positives_in_window']}", flush=True)
    results = []
    for window in config["windows"]:
        result = study(window, config, lines, attempts, digest, rng)
        results.append(result)
        print(f"{window['name']}: {result['transactions']:,} transactions, "
              f"{result['positive']} positifs, {result['seconds']:.0f} s", flush=True)
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    markdown = table(results, config["context_caps"])
    write_json(out / "window_study.json", {
        "source_sha256": digest, "patterns_sha256": file_sha256(ROOT / config["patterns"]),
        "config": config, "global_match": overall, "windows": results,
    })
    (out / "window_study.md").write_text(markdown + "\n")
    print(markdown)


if __name__ == "__main__":
    main()
