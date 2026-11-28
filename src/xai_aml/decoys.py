"""Leurres locaux : transactions licites fictives ajoutées autour des cibles (itération 6b).

Régime figé : ni les modèles ni les explicateurs ne sont ré-entraînés. Deux sortes :

- **chemins** : chaque leurre ferme un nouveau chemin temporel vers une cible u→v :
  - chaîne amont alternative x→y, quand y→u existe déjà ; datée dans l'heure qui précède
    y→u, elle crée le chemin x→y→u ;
  - cycle alternatif a→b, quand v→a et b→u existent déjà ; daté entre les deux, il crée
    le cycle v→a→b→u→v ;
  les deux alternent quand un cycle est possible ;
- **bruit** : témoin de même volume. C'est un virement sortant y→z chez un voisin y de u
  ou de v, daté dans l'heure qui précède le contact de y avec la cible. z n'a jamais payé
  un compte de cible, donc aucun chemin ne se ferme.

Règles communes :
- aucun leurre ne touche un compte d'une cible expliquée, donc les attributs, ports,
  degrés et absences des cibles sont inchangés ;
- les attributs sont tirés de transactions licites de train ;
- la date est arrondie à la minute et strictement antérieure à la cible ;
- le label est 0, et aucun leurre n'appartient à un motif.

Niveaux emboîtés : pour chaque cible, on tire ⌈ρ_max · n⌉ leurres ordonnés (n étant la
taille de son contexte strict), et le niveau ρ garde les ⌈ρ · n⌉ premiers.
"""

import math

import numpy as np
import pandas as pd

from xai_aml.data import CANONICAL

ATTRIBUTES = ["amount_received", "receiving_currency", "amount_paid", "payment_currency",
              "payment_format"]
KINDS = ("chemins", "bruit")
PREFIX = "leurre"


def count_at(level, size):
    """Nombre de leurres d'une cible de contexte `size` au niveau `level`."""
    return math.ceil(level * size) if level > 0 else 0


def _minute(rng, low, high):
    """Une minute tirée uniformément dans [low, high] (bornes alignées sur la minute)."""
    return int(60 * rng.integers(low // 60, high // 60 + 1))


def make_decoys(frame, targets, sizes, kind, max_level, chain_window, rng):
    """Leurres de la sorte `kind` pour chaque cible, au niveau maximal.

    `frame` : transactions de la fenêtre ; `targets` : identifiants des cibles ;
    `sizes` : taille du contexte strict de chaque cible. Renvoie les leurres (colonnes
    canoniques, plus `decoy_target`, `decoy_rank` et `decoy_type`) et, pour chaque cible,
    les sortes de leurres possibles.
    """
    if kind not in KINDS:
        raise ValueError(f"Sorte de leurre inconnue : {kind}.")
    source, target = frame.source.to_numpy(), frame.target.to_numpy()
    times = frame.timestamp.to_numpy()
    row_of = {tx: i for i, tx in enumerate(frame.tx_id)}
    protected = {source[row_of[t]] for t in targets} | {target[row_of[t]] for t in targets}
    payers = set(source[np.isin(target, list(protected))])
    accounts = sorted((set(source) | set(target)) - protected)
    quiet = sorted(set(accounts) - payers)
    incoming = frame.groupby("target", sort=False).indices
    outgoing = frame.groupby("source", sort=False).indices
    donors = np.flatnonzero((frame.split == "train").to_numpy() & (frame.label == 0).to_numpy())
    start = int(times.min())
    boundaries = [int(times[(frame.split == split).to_numpy()].min())
                  for split in ("validation", "test")]
    empty = np.array([], dtype=int)

    rows, possible = [], {}
    for tx in targets:
        i = row_of[tx]
        u, v, limit = source[i], target[i], times[i]

        def prior(positions, other, exclude):
            positions = positions[times[positions] < limit]
            return positions[~np.isin(other[positions], list(exclude))]
        chains = prior(incoming.get(u, empty), source, protected)       # y→u
        if kind == "chemins":
            leaving = prior(outgoing.get(v, empty), target, protected)  # v→a
            pairs = [(a, b) for a in leaving for b in chains
                     if times[a] <= times[b] and target[a] != source[b]]
            possible[tx] = {"chaîne amont": len(chains) > 0, "cycle": len(pairs) > 0}
        else:
            contacts = np.concatenate([prior(incoming.get(w, empty), source, protected)
                                       for w in (u, v)]
                                      + [prior(outgoing.get(w, empty), target, protected)
                                         for w in (u, v)])
            possible[tx] = {"bruit": len(contacts) > 0}
        for rank in range(count_at(max_level, sizes[tx])):
            if kind == "chemins":
                use_cycle = pairs and (rank % 2 == 1 or not len(chains))
                if use_cycle:
                    a, b = pairs[rng.integers(len(pairs))]
                    pair = (target[a], source[b])
                    when = _minute(rng, times[a], times[b])
                    shape = "cycle"
                elif len(chains):
                    r = chains[rng.integers(len(chains))]
                    y = source[r]
                    x = y
                    while x == y:
                        x = accounts[rng.integers(len(accounts))]
                    pair = (x, y)
                    when = _minute(rng, max(start, times[r] - chain_window), times[r])
                    shape = "chaîne amont"
                else:
                    break
            else:
                if not len(contacts):
                    break
                c = contacts[rng.integers(len(contacts))]
                y = source[c] if source[c] not in (u, v) else target[c]
                z = y
                while z == y:
                    z = quiet[rng.integers(len(quiet))]
                pair = (y, z)
                when = _minute(rng, max(start, times[c] - chain_window), times[c])
                shape = "bruit"
            donor = frame.iloc[donors[rng.integers(len(donors))]]
            split = ("train" if when < boundaries[0] else
                     "validation" if when < boundaries[1] else "test")
            rows.append({"source": pair[0], "target": pair[1], "timestamp": when,
                         **{column: donor[column] for column in ATTRIBUTES},
                         "label": 0, "split": split, "decoy_target": tx, "decoy_rank": rank,
                         "decoy_type": shape})
    decoys = pd.DataFrame(rows, columns=["source", "target", "timestamp", *ATTRIBUTES, "label",
                                         "split", "decoy_target", "decoy_rank", "decoy_type"])
    decoys.insert(0, "tx_id", [f"{PREFIX}:{kind}:{n}" for n in range(len(decoys))])
    decoys.insert(1, "source_row", -1 - np.arange(len(decoys)))
    for side, column in (("from", "source"), ("to", "target")):
        parts = decoys[column].str.split(":", n=1, expand=True) if len(decoys) else None
        decoys[f"{side}_bank"] = parts[0] if parts is not None else []
        decoys[f"{side}_account"] = parts[1] if parts is not None else []
    return decoys[CANONICAL + ["decoy_target", "decoy_rank", "decoy_type"]], possible


def select(decoys, level, sizes):
    """Leurres gardés au niveau `level` : les ⌈level · n⌉ premiers de chaque cible."""
    keep = [rank < count_at(level, sizes[t])
            for t, rank in zip(decoys.decoy_target, decoys.decoy_rank)]
    return decoys[np.asarray(keep, dtype=bool)]


def perturbed_frame(frame, kept):
    """Transactions de la fenêtre suivies des leurres : les indices d'origine ne bougent pas."""
    return pd.concat([frame, kept[CANONICAL]], ignore_index=True)


def is_decoy(tx_id):
    return str(tx_id).startswith(PREFIX + ":")
