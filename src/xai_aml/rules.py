"""M0 : règles de détection lisibles, écrites sur les descripteurs Cypher.

Cinq règles binaires ; le score d'une transaction est le nombre de règles déclenchées
(0 à 5). L'explication est intrinsèque : la liste des règles déclenchées. La même règle
s'écrit comme une seule requête Cypher (`rule_query`), qui réutilise les expressions des
descripteurs.
"""

import pandas as pd

from xai_aml.descriptors import CYCLES, EXPRESSIONS, TARGET

RULES = {
    "fan_out": "éventail sortant : l'émetteur a déjà payé au moins d1 comptes distincts",
    "fan_in": "éventail entrant : le destinataire a déjà reçu d'au moins d2 comptes distincts",
    "new_relation": "relation nouvelle : aucun virement antérieur de u vers v",
    "upstream_chain": "chaîne amont : au moins un chemin w→y→u antérieur",
    "cycle": "cycle : la transaction ferme un cycle de 2 à 4 virements antérieurs",
}


def _conditions(thresholds):
    return {
        "fan_out": f"src_counterparties >= {int(thresholds['fan_out'])}",
        "fan_in": f"dst_counterparties >= {int(thresholds['fan_in'])}",
        "new_relation": "parallel = 0",
        "upstream_chain": "upstream_paths_2 >= 1",
        "cycle": " + ".join(CYCLES) + " >= 1",
    }


def rule_flags(descriptors, thresholds):
    d = descriptors
    return pd.DataFrame({
        "fan_out": d.src_counterparties >= thresholds["fan_out"],
        "fan_in": d.dst_counterparties >= thresholds["fan_in"],
        "new_relation": d.parallel == 0,
        "upstream_chain": d.upstream_paths_2 >= 1,
        "cycle": d[CYCLES].sum(axis=1) >= 1,
    }, index=d.index)[list(RULES)]


def rule_score(descriptors, thresholds):
    return rule_flags(descriptors, thresholds).sum(axis=1).astype(int)


def rule_query(thresholds):
    """Requête Cypher autonome : score M0 de chaque transaction de `$ids`."""
    needed = ["src_counterparties", "dst_counterparties", "parallel", "upstream_paths_2",
              *CYCLES]
    computed = ",\n     ".join(f"{EXPRESSIONS[name]} AS {name}" for name in needed)
    score = " +\n       ".join(f"CASE WHEN {condition} THEN 1 ELSE 0 END"
                               for condition in _conditions(thresholds).values())
    return TARGET + f"WITH t,\n     {computed}\nRETURN t.tx_id AS tx_id,\n       {score} AS score"
