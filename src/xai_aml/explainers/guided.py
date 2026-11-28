"""Explication guidée : choisir, par une recherche gloutonne, des éléments nommés.

Les candidats sont des unités nommées (éventails, virements reçus ou émis, parallèles,
cycles, chaînes amont), les transactions isolées les mieux notées seules et, pour la
variante complète, les groupes d'attributs de la cible et ses propriétés d'absence.
À chaque pas, on ajoute le candidat dont l'ajout augmente le plus le gain
J = Fid+ − Fid− (log-odds) et qui tient dans le budget restant. On s'arrête au budget,
quand plus aucun candidat n'améliore J, ou, pour G*, dès que l'explication seule garde
une part fixée du score initial.

- **G-structure** : transactions et unités nommées ; Fid− à attributs fixes. Mêmes
  éléments que E1 à E3 : c'est l'effet de la recherche qui est mesuré.
- **G-complète** : ajoute attributs et absences ; Fid− complète (attributs non cités
  remplacés). C'est l'effet des éléments plus riches qui est mesuré.
"""

from dataclasses import dataclass

from xai_aml.explanation_quality import Elements, evaluate_explanations
from xai_aml.explainers.units import ABSENCES, GROUP_UNITS

VARIANTS = {"G-structure": {"gain": "gain_fixed", "complete": False},
            "G-complète": {"gain": "gain", "complete": True}}


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    elements: Elements


def candidates(context, units, groups, local, singles, variant):
    """Candidats d'une cible : unités nommées non vides, puis transactions isolées."""
    out = []
    for key, name in GROUP_UNITS.items():
        if units[key]:
            out.append(Candidate(name, "unité", Elements(tuple(sorted(local[t]
                                                                      for t in units[key])))))
    for kind, key in (("cycle", "cycles"), ("chaîne amont", "chains")):
        for i, path in enumerate(units[key]):
            out.append(Candidate(f"{kind} {i + 1}", "chemin",
                                 Elements(tuple(sorted({local[t] for t in path})))))
    if VARIANTS[variant]["complete"]:
        out += [Candidate(group, "attribut", Elements(attributes=(group,))) for group in groups]
        out += [Candidate(name, "absence", Elements(absences=(name,)))
                for key, name in ABSENCES.items() if units[key]]
    out += [Candidate(f"transaction {position}", "transaction", Elements((position,)))
            for position in singles]
    return out


def best_singles(scorer, context, count, groups, donors, contradict):
    """Transactions du contexte les mieux notées seules (gain à attributs fixes)."""
    target = int(context.target_pos)
    positions = [i for i in range(context.num_edges) if i != target]
    if not positions:
        return [], 0
    results = evaluate_explanations(scorer, context, [Elements((i,)) for i in positions],
                                    groups, donors, contradict, complete=False)
    order = sorted(range(len(positions)), key=lambda j: (-results[j]["gain_fixed"], j))
    return [positions[j] for j in order[:count]], sum(r["worlds"] for r in results)


def guided_explanation(scorer, context, options, budget, groups, donors, contradict, variant,
                       sufficiency=None, tolerance=1e-9):
    """Recherche gloutonne ; renvoie l'explication, les noms choisis, ses mesures et le
    nombre de mondes évalués (coût en appels au modèle)."""
    gain, complete = VARIANTS[variant]["gain"], VARIANTS[variant]["complete"]

    def evaluate(explanations):
        return evaluate_explanations(scorer, context, explanations, groups, donors,
                                     contradict, complete)

    chosen, names = Elements(), []
    current = evaluate([chosen])[0]
    calls = current["worlds"] + 1
    while True:
        moves = []
        for candidate in options:
            new = chosen.union(candidate.elements)
            if candidate.name not in names and chosen.size < new.size <= budget:
                moves.append((candidate, new))
        if not moves:
            break
        results = evaluate([new for _, new in moves])
        calls += sum(r["worlds"] for r in results) + 1
        best = max(range(len(moves)), key=lambda i: (results[i][gain], -i))
        if results[best][gain] <= current[gain] + tolerance:
            break
        chosen, current = moves[best][1], results[best]
        names.append(moves[best][0].name)
        if sufficiency is not None and current["p_keep"] >= sufficiency * current["p_original"]:
            break
    return chosen, names, current, calls
