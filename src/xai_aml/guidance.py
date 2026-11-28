"""Règle de guidage : choisir la forme d'une explication d'après le voisinage local (6c).

Deux questions, chacune tranchée par un arbre de décision peu profond, appris sur ce que
voit la prédiction : les 13 descripteurs stricts, la taille du contexte et les drapeaux
d'absence. Ni attributs, ni score, ni label, ni motif.

1. **Citer la structure ?** Le contexte incrimine-t-il la cible : le score baisse-t-il
   quand on retire tout le contexte (log-odds, attributs fixes) ? Sinon, aucune
   explication par transactions ne peut être fidèle : on explique par les attributs et
   les absences, et l'on dit que le contexte joue à décharge.
2. **Voisins ou chemins ?** Si oui, laquelle de E1 (voisinage récent) et E2 (chemins
   temporels) a le meilleur gain J à attributs fixes, à budget fixé (E1 en cas d'égalité).

L'arbre est lui-même la réponse lisible à « quelles caractéristiques du graphe permettent
une explication structurelle ». Il est évalué en validation croisée répétée : chaque
cible reçoit la moyenne de ses résultats hors pli.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from xai_aml.descriptors import DESCRIPTORS

FLAGS = ["new_relation", "new_sender", "new_receiver"]
# Écart minimal (log-odds) pour dire que le contexte incrimine : M2 calcule par lots, et
# deux évaluations d'un même contexte diffèrent jusqu'à 3·10⁻⁶.
TOLERANCE = 1e-4
FEATURES = [*DESCRIPTORS, "n_candidates", *FLAGS]
# Ce que la règle ne doit jamais voir : vérité terrain, sortie du modèle, attributs.
FORBIDDEN = {"label", "cohort", "pattern", "mates_context", "mates_prior", "p_original",
             "logit_original", "logit_target_only", "incriminates", "best_structure",
             "threshold", "detected"}


def rule_features(descriptors, n_candidates):
    """Variables de la règle pour des cibles (index `tx_id`)."""
    table = descriptors.loc[n_candidates.index, DESCRIPTORS].copy()
    table["n_candidates"] = n_candidates
    table["new_relation"] = (table.parallel == 0).astype(int)
    table["new_sender"] = (table.src_in + table.src_out == 0).astype(int)
    table["new_receiver"] = (table.dst_in + table.dst_out == 0).astype(int)
    if FORBIDDEN & set(table.columns):
        raise AssertionError("Une variable interdite est entrée dans la règle.")
    return table[FEATURES]


def case_table(explanations, descriptors, budget, target_only=None):
    """Une ligne par (modèle, cible) : variables, labels des deux questions, J et justesse.

    `target_only` (facultatif) : log-odds sans contexte par (modèle, cible), quand les
    explications ne contiennent pas la colonne `logit_target_only`.
    """
    k = explanations[explanations.budget == budget]
    keys = ["model", "tx_id"]
    base = k.drop_duplicates(keys).set_index(keys)[
        ["label", "cohort", "pattern", "n_candidates", "logit_original", "mates_context"]
        + (["logit_target_only"] if "logit_target_only" in k else [])]
    if target_only is not None:
        base["logit_target_only"] = target_only.reindex(base.index)
    if base.logit_target_only.isna().any():
        raise ValueError("Score sans contexte manquant pour une cible.")
    by_strategy = k.set_index([*keys, "strategy"])
    gains = by_strategy.gain_fixed.unstack()
    recall = by_strategy.recall.unstack()
    seconds = by_strategy.seconds.unstack()
    table = base.join(gains[["E1", "E2", "G-structure"]].add_prefix("J_"))
    table = table.join(recall[["E1", "E2", "G-structure"]].add_prefix("recall_"))
    table["seconds_G-structure"] = seconds["G-structure"]
    table["incriminates"] = (table.logit_original - table.logit_target_only
                             > TOLERANCE).astype(int)
    table["best_structure"] = np.where(table.J_E2 > table.J_E1, "E2", "E1")
    table.loc[table.J_E1.isna(), "best_structure"] = None
    table = table.reset_index()
    sizes = table.drop_duplicates("tx_id").set_index("tx_id").n_candidates
    features = rule_features(descriptors, sizes).drop(columns="n_candidates")
    return table.merge(features, left_on="tx_id", right_index=True, how="left",
                       validate="many_to_one").set_index(keys)


def tree(max_depth, min_samples_leaf, class_weight, seed):
    return DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                                  class_weight=class_weight, random_state=seed)


def out_of_fold(features, labels, cfg, seed):
    """Prédictions hors pli : une colonne par répétition de la validation croisée."""
    features, labels = np.asarray(features, dtype=float), np.asarray(labels)
    predictions = np.empty((len(labels), cfg["repeats"]), dtype=labels.dtype)
    for repeat in range(cfg["repeats"]):
        folds = StratifiedKFold(cfg["folds"], shuffle=True, random_state=seed + repeat)
        for train, test in folds.split(features, labels):
            model = tree(cfg["max_depth"], cfg["min_samples_leaf"], cfg["class_weight"], seed)
            model.fit(features[train], labels[train])
            predictions[test, repeat] = model.predict(features[test])
    return predictions


def balanced_accuracy(labels, correct):
    """Exactitude équilibrée à partir de la justesse moyenne de chaque cible."""
    labels, correct = np.asarray(labels), np.asarray(correct, dtype=float)
    return float(np.mean([correct[labels == c].mean() for c in np.unique(labels)]))


def bootstrap_balanced(labels, correct, repeats, rng, level=0.95):
    """IC de l'exactitude équilibrée par bootstrap stratifié sur les cibles."""
    labels, correct = np.asarray(labels), np.asarray(correct, dtype=float)
    groups = [np.flatnonzero(labels == c) for c in np.unique(labels)]
    draws = [np.mean([correct[rng.choice(g, len(g))].mean() for g in groups])
             for _ in range(repeats)]
    tail = (1 - level) / 2
    return {"mean": balanced_accuracy(labels, correct), "low": float(np.quantile(draws, tail)),
            "high": float(np.quantile(draws, 1 - tail)), "n": len(labels)}


def chosen_values(predictions, values):
    """Valeur moyenne, sur les répétitions, de la stratégie choisie pour chaque cible.

    `values` : tableau (cibles × stratégies) ; `predictions` : noms de colonnes choisis.
    """
    columns = {name: i for i, name in enumerate(values.columns)}
    array = values.to_numpy(dtype=float)
    picked = np.vectorize(columns.get)(predictions)
    return np.take_along_axis(array, picked, axis=1).mean(axis=1)


def describe(model, names):
    return export_text(model, feature_names=list(names), show_weights=True)


def fit_rule(cases, label, cfg, seed):
    model = tree(cfg["max_depth"], cfg["min_samples_leaf"], cfg["class_weight"], seed)
    model.fit(cases[FEATURES].to_numpy(dtype=float), cases[label].to_numpy())
    return model


def learnable(labels, cfg):
    """Assez de cibles par classe pour des plis et des feuilles de la taille demandée."""
    counts = pd.Series(labels).value_counts()
    return len(counts) == 2 and counts.min() >= cfg["folds"] * cfg["min_samples_leaf"] // 2
