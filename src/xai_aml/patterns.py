"""Vérité terrain IBM : tentatives de blanchiment regroupées par motif.

Ces informations servent uniquement à évaluer les explications. Elles ne sont jamais
jointes au tableau des transactions qui alimente les modèles.
"""

import re

import pandas as pd

from xai_aml.data import COLUMNS, canonical_frame

PATTERN_TYPES = ("FAN-OUT", "FAN-IN", "CYCLE", "GATHER-SCATTER", "SCATTER-GATHER",
                 "STACK", "BIPARTITE", "RANDOM")
# Toutes les colonnes IBM sauf le label : deux virements identiques restent ambigus.
KEY = ["timestamp", "from_bank", "from_account", "to_bank", "to_account", "amount_received",
       "receiving_currency", "amount_paid", "payment_currency", "payment_format"]
_BEGIN = re.compile(r"^BEGIN LAUNDERING ATTEMPT - ([A-Z-]+)(?::\s*(.*))?$")
_END = re.compile(r"^END LAUNDERING ATTEMPT - ([A-Z-]+)$")


def parse_patterns(text):
    """Une ligne par transaction de motif, avec le numéro de tentative et son type."""
    rows, attempts, current = [], [], None
    for number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        if begin := _BEGIN.match(line):
            if current is not None:
                raise ValueError(f"Ligne {number} : tentative précédente non terminée.")
            if begin.group(1) not in PATTERN_TYPES:
                raise ValueError(f"Ligne {number} : motif inconnu {begin.group(1)}.")
            current = {"attempt": len(attempts), "pattern_type": begin.group(1),
                       "pattern_detail": (begin.group(2) or "").strip()}
            attempts.append(current)
        elif end := _END.match(line):
            if current is None or end.group(1) != current["pattern_type"]:
                raise ValueError(f"Ligne {number} : fin de tentative incohérente.")
            current = None
        else:
            fields = line.split(",")
            if current is None or len(fields) != len(COLUMNS):
                raise ValueError(f"Ligne {number} : transaction hors tentative ou mal formée.")
            rows.append({"attempt": current["attempt"], "line": number,
                         **dict(zip(COLUMNS, fields))})
    if current is not None:
        raise ValueError("Dernière tentative non terminée.")
    raw = pd.DataFrame(rows, columns=["attempt", "line", *COLUMNS])
    lines = pd.concat([raw[["attempt", "line"]], canonical_frame(raw)], axis=1)
    return lines, pd.DataFrame(attempts)


def read_patterns(path):
    return parse_patterns(path.read_text())


def match_patterns(lines, frame, start, end):
    """Rattacher chaque ligne de motif de la fenêtre à exactement une transaction.

    Renvoie une ligne par rattachement (attempt, tx_id, split) et un rapport chiffré.
    Une ligne correspondant à plusieurs transactions identiques est déclarée ambiguë
    et n'est pas rattachée, plutôt que d'être attribuée arbitrairement.
    """
    inside = lines[(lines.timestamp >= int(start.timestamp()))
                   & (lines.timestamp < int(end.timestamp()))]
    candidates = inside.merge(frame[KEY + ["tx_id", "split", "label"]], on=KEY,
                              how="left", suffixes=("", "_frame"), validate="many_to_many")
    counts = candidates.groupby("line").tx_id.count()
    unique_lines = counts.index[counts == 1]
    matches = candidates[candidates.line.isin(unique_lines)]
    if matches.tx_id.duplicated().any():
        raise ValueError("Une transaction est rattachée à plusieurs lignes de motif.")
    positives = frame[frame.label == 1]
    report = {
        "lines_total": len(lines),
        "lines_in_window": len(inside),
        "matched": len(unique_lines),
        "unmatched": int((counts == 0).sum()),
        "ambiguous": int((counts > 1).sum()),
        "matched_with_label_0": int((matches.label_frame != 1).sum()),
        "match_rate": len(unique_lines) / len(inside) if len(inside) else None,
        "positives_in_window": len(positives),
        "positives_unclassified": int((~positives.tx_id.isin(matches.tx_id)).sum()),
    }
    return matches[["attempt", "line", "tx_id", "split"]].reset_index(drop=True), report


def pattern_summary(frame, matches, attempts):
    """Positifs par partition : par motif, et hors motif (« non classés »)."""
    typed = matches.merge(attempts[["attempt", "pattern_type"]], on="attempt")
    summary = {}
    for split in ("train", "validation", "test"):
        part = typed[typed.split == split]
        positives = frame[(frame.split == split) & (frame.label == 1)]
        summary[split] = {
            "positive": len(positives),
            "unclassified": int((~positives.tx_id.isin(part.tx_id)).sum()),
            "by_type": {t: int((part.pattern_type == t).sum()) for t in PATTERN_TYPES},
            "attempts": int(part.attempt.nunique()),
        }
    return summary


def pattern_records(matches, lines, attempts, dataset_id, patterns_sha256):
    """Un nœud :Pattern par tentative présente (au moins en partie) dans la fenêtre."""
    totals = lines.groupby("attempt").size()
    records = []
    for attempt, part in matches.groupby("attempt"):
        info = attempts.loc[attempts.attempt == attempt].iloc[0]
        part = part.sort_values("line")
        records.append({
            "id": f"{patterns_sha256[:16]}:{attempt}", "dataset_id": dataset_id,
            "attempt": int(attempt), "type": info.pattern_type, "detail": info.pattern_detail,
            "tx_ids": part.tx_id.tolist(), "lines": part.line.astype(int).tolist(),
            "lines_total": int(totals[attempt]), "lines_matched": len(part),
            "complete": len(part) == int(totals[attempt]),
        })
    return records
