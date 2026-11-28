"""Qualité d'une explication structurelle : fidélité, taille, forme, stabilité.

Une explication E est un ensemble de transactions du contexte G de la cible (la cible
n'en fait jamais partie). Avec f le score illicite du modèle :

- Fid+ = f(G) − f(G \\ E) : E est nécessaire si son retrait fait baisser le score ;
- Fid− = f(G) − f(E ∪ cible) : E est suffisante si elle seule conserve le score.

Fid+ est la `comprehensiveness` du prototype, Fid− son `sufficiency_gap`, mais calculés
ici sur p(illicite) et non sur la classe prédite. Les mêmes écarts sont donnés en
log-odds, car les scores sont très concentrés près de 0 et de 1. Chaque explication est
comparée à des tirages aléatoires de même taille dans le contexte (témoin E0).
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np

from xai_aml.scorers import World


def _candidates(context):
    target = int(context.target_pos)
    return [i for i in range(context.num_edges) if i != target]


def fidelity(scorer, context, selections, repeats, rng, extra_sizes=()):
    """Fidélité de chaque sélection (positions dans le contexte) et témoins aléatoires.

    Renvoie `(reference, metrics, random)` : scores du contexte complet et de la cible
    seule ; métriques par sélection ; pour chaque taille, la moyenne de `repeats` tirages
    aléatoires de cette taille et les tirages eux-mêmes.
    """
    n, target = context.num_edges, int(context.target_pos)
    candidates = _candidates(context)
    masks = [np.ones(n, dtype=bool), np.eye(n, dtype=bool)[target]]

    def keep_remove(positions):
        keep = np.eye(n, dtype=bool)[target]
        keep[list(positions)] = True
        remove = np.ones(n, dtype=bool)
        remove[list(positions)] = False
        return [keep, remove]

    for positions in selections.values():
        if target in positions or len(set(positions)) != len(positions):
            raise ValueError("Une explication exclut la cible et les doublons.")
        masks += keep_remove(positions)
    sizes = sorted({len(p) for p in selections.values()} | set(extra_sizes))
    draws = {size: [rng.choice(candidates, size, replace=False).tolist()
                    for _ in range(repeats)] for size in sizes if 0 < size <= len(candidates)}
    for size in draws:
        for positions in draws[size]:
            masks += keep_remove(positions)
    p, logit = scorer.score(context, np.array(masks))
    reference = {"p_original": float(p[0]), "logit_original": float(logit[0]),
                 "p_empty": float(p[1]), "logit_empty": float(logit[1])}

    def gaps(keep, remove):
        return {"p_keep": float(p[keep]), "p_remove": float(p[remove]),
                "fid_plus": float(p[0] - p[remove]), "fid_minus": float(p[0] - p[keep]),
                "fid_plus_logit": float(logit[0] - logit[remove]),
                "fid_minus_logit": float(logit[0] - logit[keep])}

    metrics, row = {}, 2
    for name in selections:
        metrics[name] = gaps(row, row + 1)
        row += 2
    random = {}
    for size, positions in draws.items():
        rows = [gaps(row + 2 * i, row + 2 * i + 1) for i in range(len(positions))]
        random[size] = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        random[size]["draws"] = positions
        row += 2 * len(positions)
    if 0 in sizes:  # Explication vide : son témoin est elle-même.
        random[0] = {**gaps(1, 0), "draws": [[]]}
    return reference, metrics, random


def decision(p_original, p_keep, p_remove, threshold):
    """Indicateurs au seuil de décision : alerte perdue sans E, conservée avec E seule."""
    detected = p_original >= threshold
    return {"detected": bool(detected),
            "alert_lost_on_removal": bool(detected and p_remove < threshold),
            "alert_kept_alone": bool(detected and p_keep >= threshold)}


def characterization(fid_plus, fid_minus):
    """Moyenne harmonique de Fid+ et 1 − Fid− (GraphFramEx), bornées à [0, 1]."""
    necessity = min(max(fid_plus, 0.0), 1.0)
    sufficiency = 1.0 - min(max(fid_minus, 0.0), 1.0)
    total = necessity + sufficiency
    return 2 * necessity * sufficiency / total if total > 0 else 0.0


def shape(context, positions):
    """Forme de E ∪ cible : comptes, connexité et motif nommé.

    Motifs reconnus, dans cet ordre : `cycle` (E contient un chemin dirigé v⇝u que la
    cible u→v referme) ; `éventail` (au moins trois contreparties distinctes du même
    compte de la cible, dans le sens de la cible) ; `chaîne amont` (une transaction de E
    arrive à l'émetteur u). Sinon `aucun`.
    """
    target = int(context.target_pos)
    u, v = context.edge_index[:, target].tolist()
    edges = [tuple(context.edge_index[:, i].tolist()) for i in positions]
    undirected = nx.Graph([(u, v), *edges])
    directed = nx.DiGraph(edges)
    if u != v and directed.has_node(v) and directed.has_node(u) and nx.has_path(directed, v, u):
        named = "cycle"
    elif (len({b for a, b in edges if a == u} | {v}) >= 3
          or len({a for a, b in edges if b == v} | {u}) >= 3):
        named = "éventail"
    elif any(b == u for _, b in edges):
        named = "chaîne amont"
    else:
        named = "aucun"
    return {"accounts": undirected.number_of_nodes(),
            "connected": nx.is_connected(undirected), "shape": named}


def perturbation(context, protected, fraction, rng):
    """Positions de transactions licites à retirer, hors cible et hors `protected`."""
    target = int(context.target_pos)
    licit = [i for i in range(context.num_edges)
             if i != target and i not in set(protected) and int(context.y[i]) == 0]
    if not licit:
        return None
    count = max(1, int(round(fraction * len(licit))))
    return sorted(rng.choice(licit, count, replace=False).tolist())


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


def bootstrap_ci(values, repeats, rng, level=0.95):
    """Moyenne et intervalle de confiance par bootstrap (percentiles)."""
    values = np.asarray(values, dtype=float)
    means = rng.choice(values, (repeats, len(values)), replace=True).mean(1)
    tail = (1 - level) / 2
    return {"mean": float(values.mean()), "low": float(np.quantile(means, tail)),
            "high": float(np.quantile(means, 1 - tail)), "n": len(values)}


# Explications mixtes (itération 5) : transactions, groupes d'attributs, absences.

@dataclass(frozen=True)
class Elements:
    """Éléments d'une explication : positions de transactions du contexte, groupes
    d'attributs de la cible, propriétés d'absence. Le budget compte tous les éléments."""
    transactions: tuple = ()
    attributes: tuple = ()
    absences: tuple = ()

    @property
    def size(self):
        return len(self.transactions) + len(self.attributes) + len(self.absences)

    def union(self, other):
        def merge(a, b):
            return tuple(sorted(set(a) | set(b)))
        return Elements(merge(self.transactions, other.transactions),
                        merge(self.attributes, other.attributes),
                        merge(self.absences, other.absences))


def _replaced(row, donor, groups, names):
    out = np.array(row, dtype=np.float64, copy=True)
    for name in names:
        out[groups[name]] = donor[groups[name]]
    return out


def explanation_worlds(context, elements, groups, donors, contradict, complete=True):
    """Mondes nécessaires à la fidélité d'une explication, et leurs rôles.

    - `undo` : transactions retirées, groupes cités remplacés par un donneur, absences
      contredites par une transaction fictive (une variante par donneur) ;
    - `keep_fixed` : seules les transactions citées (et la cible), attributs d'origine ;
    - `keep` : idem, groupes d'attributs non cités remplacés par un donneur (`complete`).

    Sans élément aléatoire (ni attribut ni absence), `undo` est un seul monde.
    """
    target = int(context.target_pos)
    row = context.edge_attr[target].numpy()
    remove = np.ones(context.num_edges, dtype=bool)
    remove[list(elements.transactions)] = False
    only = np.eye(context.num_edges, dtype=bool)[target]
    only[list(elements.transactions)] = True
    worlds, roles = [], []
    if elements.attributes or elements.absences:
        for i, donor in enumerate(donors):
            attributes = (_replaced(row, donor, groups, elements.attributes)
                          if elements.attributes else None)
            added = contradict(elements.absences, donor, i) if elements.absences else ()
            worlds.append(World(keep=remove, attributes=attributes, added=tuple(added)))
            roles.append("undo")
    else:
        worlds.append(World(keep=remove))
        roles.append("undo")
    worlds.append(World(keep=only))
    roles.append("keep_fixed")
    if complete:
        others = [g for g in groups if g not in elements.attributes]
        if others:
            for donor in donors:
                worlds.append(World(keep=only, attributes=_replaced(row, donor, groups, others)))
                roles.append("keep")
        else:
            worlds.append(World(keep=only))
            roles.append("keep")
    return worlds, roles


def evaluate_explanations(scorer, context, explanations, groups, donors, contradict,
                          complete=True):
    """Fidélités de plusieurs explications en un seul appel au modèle.

    Fid+ défait tous les éléments ; Fid− (à attributs fixes, ou complète) ne garde
    qu'eux. Le gain combine nécessité et suffisance : J = Fid+ − Fid−, en log-odds.
    """
    worlds, owners, roles = [World()], [None], ["original"]
    for j, elements in enumerate(explanations):
        w, r = explanation_worlds(context, elements, groups, donors, contradict, complete)
        worlds += w
        roles += r
        owners += [j] * len(w)
    p, logit = scorer.score_worlds(context, worlds)
    owners, roles = np.array(owners, dtype=object), np.array(roles)
    p0, l0 = float(p[0]), float(logit[0])
    results = []
    for j in range(len(explanations)):
        def mean(values, role):
            return float(values[(owners == j) & (roles == role)].mean())
        r = {"p_original": p0, "logit_original": l0,
             "p_undo": mean(p, "undo"), "logit_undo": mean(logit, "undo"),
             "p_keep_fixed": mean(p, "keep_fixed"), "logit_keep_fixed": mean(logit, "keep_fixed")}
        r["fid_plus"], r["fid_plus_logit"] = p0 - r["p_undo"], l0 - r["logit_undo"]
        r["fid_minus_fixed"] = p0 - r["p_keep_fixed"]
        r["fid_minus_fixed_logit"] = l0 - r["logit_keep_fixed"]
        r["gain_fixed"] = r["fid_plus_logit"] - r["fid_minus_fixed_logit"]
        if complete:
            r["p_keep"], r["logit_keep"] = mean(p, "keep"), mean(logit, "keep")
            r["fid_minus"], r["fid_minus_logit"] = p0 - r["p_keep"], l0 - r["logit_keep"]
            r["gain"] = r["fid_plus_logit"] - r["fid_minus_logit"]
        r["worlds"] = int((owners == j).sum())
        results.append(r)
    return results


def composite_fidelity(scorer, context, elements, groups, donors, contradict, absences,
                       repeats, rng):
    """Fidélité d'une explication et de son témoin aléatoire de même composition.

    Le témoin tire autant de transactions du contexte, de groupes d'attributs et de
    propriétés d'absence (parmi celles vraies pour la cible) que l'explication.
    """
    candidates = _candidates(context)
    draws = []
    for _ in range(repeats):
        draws.append(Elements(
            tuple(sorted(rng.choice(candidates, len(elements.transactions), replace=False)
                         .tolist())) if elements.transactions else (),
            tuple(sorted(rng.choice(list(groups), len(elements.attributes), replace=False)
                         .tolist())) if elements.attributes else (),
            tuple(sorted(rng.choice(list(absences), len(elements.absences), replace=False)
                         .tolist())) if elements.absences else ()))
    results = evaluate_explanations(scorer, context, [elements, *draws], groups, donors,
                                    contradict)
    out = dict(results[0])
    for key in ("fid_plus", "fid_plus_logit", "fid_minus", "fid_minus_logit", "fid_minus_fixed",
                "fid_minus_fixed_logit", "gain", "gain_fixed"):
        out[f"random_{key}"] = float(np.mean([r[key] for r in results[1:]]))
    return out
