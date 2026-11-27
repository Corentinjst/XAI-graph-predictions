import pytest

from xai_aml.evaluation import (choose_threshold, classification_at, pattern_breakdown,
                                recall_at_precision)

# Courbe calculée à la main : au seuil 0,6, précision 3/4 et rappel 1 (F1 = 6/7, maximal).
LABELS = [1, 1, 0, 1, 0, 0]
SCORES = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1]


def test_threshold_maximizes_f1():
    assert choose_threshold(LABELS, SCORES) == 0.6
    assert classification_at(LABELS, SCORES, 0.6) == pytest.approx(
        {"threshold": 0.6, "alerts": 4, "precision": 0.75, "recall": 1.0, "f1": 6 / 7})
    # À F1 égal, le seuil le plus haut (le moins d'alertes) est retenu.
    assert choose_threshold([1, 0, 1, 0, 0, 1], [0.9, 0.8, 0.7, 0.3, 0.2, 0.1]) == 0.7


def test_recall_at_fixed_precision():
    assert recall_at_precision(LABELS, SCORES, 0.9) == pytest.approx(2 / 3)
    assert recall_at_precision(LABELS, SCORES, 0.7) == 1.0
    assert recall_at_precision(LABELS, SCORES, 1.01) == 0.0


def test_pattern_breakdown_by_type_and_group():
    types = ["FAN-IN", "CYCLE", None, None, None, None]
    out = pattern_breakdown(LABELS, SCORES, 0.85, types)
    assert out["tous"] == pytest.approx({"positive": 3, "recall": 1 / 3,
                                         "average_precision": 11 / 12})
    assert out["locaux"] == {"positive": 1, "recall": 1.0, "average_precision": 1.0}
    assert out["longs"]["recall"] == 0.0 and out["CYCLE"]["positive"] == 1
    # Le positif hors motif (0,6) est classé derrière un négatif (0,7) : AP = 1/2.
    assert out["hors motif"] == {"positive": 1, "recall": 0.0, "average_precision": 0.5}
