"""E5 : expliquer par les attributs propres de la transaction cible.

Les attributs encodés de la cible forment cinq groupes : heure, montant, ports, devise
et format de paiement. Retirer un groupe, c'est remplacer ses colonnes par celles de
transactions de train tirées une fois pour toutes, puis faire la moyenne des scores
obtenus : on évite ainsi des valeurs jamais vues (un zéro partout, par exemple). Le
contexte reste complet. L'explication est le groupe dont le retrait fait le plus baisser
le score, mesuré en log-odds pour ne pas dépendre de l'échelle des probabilités.
"""

import numpy as np

GROUPS = ("heure", "montant", "ports", "devise", "format")


def _group(name):
    if name == "timestamp_hours":
        return "heure"
    if name == "log_amount_received":
        return "montant"
    if name in ("log_in_port", "log_out_port"):
        return "ports"
    if name.startswith("receiving_currency="):
        return "devise"
    if name.startswith("payment_format="):
        return "format"
    raise ValueError(f"Attribut sans groupe : {name}.")


def attribute_groups(feature_names):
    """Colonnes de chaque groupe ; chaque attribut appartient à un seul groupe."""
    groups = {group: [] for group in GROUPS}
    for i, name in enumerate(feature_names):
        groups[_group(name)].append(i)
    return {group: np.array(columns) for group, columns in groups.items()}


def donor_rows(attributes, draws, rng):
    """Lignes d'attributs de transactions de train, tirées sans remise."""
    attributes = np.asarray(attributes)
    return attributes[np.sort(rng.choice(len(attributes), draws, replace=False))]


def replace_columns(row, donors, columns):
    """Une copie de `row` par donneur, avec les colonnes `columns` du donneur."""
    rows = np.repeat(np.asarray(row)[None], len(donors), axis=0)
    rows[:, columns] = np.asarray(donors)[:, columns]
    return rows


def rank_groups(scorer, context, groups, donors, logit_original):
    """Scores moyens après le retrait de chaque groupe, et groupes classés par baisse."""
    row = context.edge_attr[int(context.target_pos)].numpy()
    blocks = [replace_columns(row, donors, columns) for columns in groups.values()]
    p, logit = scorer.score_attributes(context, np.concatenate(blocks))
    p, logit = p.reshape(len(groups), -1).mean(1), logit.reshape(len(groups), -1).mean(1)
    removed = {group: {"p": float(p[i]), "logit": float(logit[i])}
               for i, group in enumerate(groups)}
    # Égalités départagées par l'ordre de GROUPS (tri stable).
    order = sorted(groups, key=lambda g: -(logit_original - removed[g]["logit"]))
    return order, removed


def keep_only(scorer, context, groups, donors, kept):
    """Scores moyens quand seuls les groupes `kept` restent ; tous retirés si vide."""
    row = context.edge_attr[int(context.target_pos)].numpy()
    columns = np.concatenate([c for g, c in groups.items() if g not in kept])
    p, logit = scorer.score_attributes(context, replace_columns(row, donors, columns))
    return {"p": float(p.mean()), "logit": float(logit.mean())}
