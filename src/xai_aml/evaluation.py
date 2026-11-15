"""Mesures distinctes : classer les transactions et expliquer le modèle."""

import numpy as np
import networkx as nx
import torch
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score


def prediction_metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if len(labels) == 0:
        raise ValueError("Aucun exemple à évaluer.")
    predicted = probabilities >= 0.5
    return {
        "n": len(labels), "positive": int(labels.sum()),
        "prevalence": float(labels.mean()),
        "average_precision": float(average_precision_score(labels, probabilities))
        if len(np.unique(labels)) == 2 else None,
        "precision_at_0.5": float(precision_score(labels, predicted, zero_division=0)),
        "recall_at_0.5": float(recall_score(labels, predicted, zero_division=0)),
        "f1_at_0.5": float(f1_score(labels, predicted, zero_division=0)),
    }


def explanation_metrics(p_original, p_keep, p_remove, p_empty, original_class):
    # Tous les écarts portent sur la classe prédite à l'origine, même si elle est licite.
    def class_score(p):
        return p if original_class == 1 else 1 - p
    original, keep, remove = map(class_score, (p_original, p_keep, p_remove))
    return {
        "p_illicit_original": p_original, "p_illicit_keep": p_keep,
        "p_illicit_remove": p_remove, "p_illicit_target_only": p_empty,
        "sufficiency_gap": original - keep,
        "comprehensiveness": original - remove,
        "class_preserved": bool((p_keep >= 0.5) == bool(original_class)),
    }


def evaluate_context(model, context, selected, random_repeats=10, seed=42):
    """Évaluer des masques de messages ; les attributs et ports restent fixes."""
    target = int(context.target_pos)
    selected = list(selected)
    if target in selected or len(set(selected)) != len(selected):
        raise ValueError("Le contexte sélectionné doit exclure la cible et les doublons.")
    device = context.edge_attr.device

    def probability(mask=None):
        with torch.no_grad():
            return float(model(context, mask)[target].softmax(-1)[1])

    def masks(indices):
        keep = torch.zeros(context.num_edges, device=device)
        keep[target] = 1
        keep[indices] = 1
        remove = torch.ones(context.num_edges, device=device)
        remove[indices] = 0
        return keep, remove

    original = probability()
    all_one = probability(torch.ones(context.num_edges, device=device))
    if abs(original - all_one) > 1e-6:
        raise AssertionError("Le masque identité modifie la prédiction.")
    keep, remove = masks(selected)
    empty, _ = masks([])
    result = explanation_metrics(original, probability(keep), probability(remove),
                                 probability(empty), int(original >= 0.5))
    result["identity_error"] = abs(original - all_one)
    result["selected_context_edges"] = len(selected)
    result["available_context_edges"] = context.num_edges - 1
    graph = nx.Graph()
    for i in [target] + selected:
        graph.add_edge(*context.edge_index[:, i].cpu().tolist())
    result["connected_to_target_ignoring_direction"] = nx.is_connected(graph)
    candidates = np.array([i for i in range(context.num_edges) if i != target])
    rng = np.random.default_rng(seed)
    random_scores = []
    for _ in range(random_repeats):
        sampled = rng.choice(candidates, len(selected), replace=False).tolist()
        random_keep, random_remove = masks(sampled)
        random_scores.append(explanation_metrics(
            original, probability(random_keep), probability(random_remove),
            result["p_illicit_target_only"], int(original >= 0.5),
        ))
    for key in ("sufficiency_gap", "comprehensiveness"):
        result[f"random_{key}_mean"] = float(np.mean([r[key] for r in random_scores]))
    return result
