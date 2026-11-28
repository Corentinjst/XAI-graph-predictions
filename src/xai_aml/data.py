"""Les labels et identifiants restent séparés des attributs fournis au GNN.

Protocole temporel (`data.temporal`) :

- `retrospective` (prototype) : le contexte et les ports utilisent tout le graphe visible
  de la partition, transactions postérieures comprises ;
- `strict` : seules les transactions d'une minute strictement antérieure à la cible sont
  connues. L'horodatage IBM est à la minute et l'ordre du CSV n'est pas chronologique :
  les virements de la même minute ne peuvent pas être ordonnés, ils sont donc ignorés.

`inclusive` (minute ≤ cible) n'existe que pour mesurer la sensibilité des contextes.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from vendor.multi_gnn.data_util import GraphData
from xai_aml.common import ROOT, file_sha256

COLUMNS = [
    "Timestamp", "From Bank", "Account", "To Bank", "Account.1", "Amount Received",
    "Receiving Currency", "Amount Paid", "Payment Currency", "Payment Format", "Is Laundering",
]
CANONICAL = [
    "tx_id", "source_row", "source", "target", "from_bank", "from_account", "to_bank",
    "to_account", "timestamp", "amount_received", "receiving_currency", "amount_paid",
    "payment_currency", "payment_format", "label", "split",
]
TEMPORAL_RULES = ("retrospective", "strict")
CONTEXT_RULES = (*TEMPORAL_RULES, "inclusive")
PROTOCOLS = {
    "retrospective": "retrospective; cumulative context through end of each split",
    "strict": "strict; context and ports use only transactions of strictly earlier minutes",
}


def window_boundaries(cfg):
    boundaries = [pd.Timestamp(cfg[k]) for k in ("start", "train_end", "validation_end", "end")]
    if not all(a < b for a, b in zip(boundaries, boundaries[1:])):
        raise ValueError("Les bornes temporelles doivent être strictement croissantes.")
    return boundaries


def parse_timestamps(values):
    """Horodatage IBM (minute) → secondes Unix, identique pour le CSV et les motifs."""
    times = pd.to_datetime(values, format="%Y/%m/%d %H:%M", errors="raise")
    return times, times.astype("int64") // 1_000_000_000


def canonical_frame(raw):
    """Colonnes IBM brutes (chaînes) → colonnes canoniques typées, sans identifiants."""
    return pd.DataFrame({
        "from_bank": raw["From Bank"], "from_account": raw["Account"],
        "to_bank": raw["To Bank"], "to_account": raw["Account.1"],
        "timestamp": parse_timestamps(raw["Timestamp"])[1].astype("int64"),
        "amount_received": pd.to_numeric(raw["Amount Received"], errors="raise"),
        "amount_paid": pd.to_numeric(raw["Amount Paid"], errors="raise"),
        "receiving_currency": raw["Receiving Currency"],
        "payment_currency": raw["Payment Currency"], "payment_format": raw["Payment Format"],
        "label": pd.to_numeric(raw["Is Laundering"], errors="raise").astype("int64"),
    })


def read_window(path, start, end, digest):
    """Lire toute la source : le CSV IBM n'est pas strictement trié par date."""
    parts, offset = [], 0
    for chunk in pd.read_csv(path, dtype=str, chunksize=250_000):
        if list(chunk.columns) != COLUMNS:
            raise ValueError("Schéma CSV IBM inattendu.")
        times, _ = parse_timestamps(chunk["Timestamp"])
        chunk["source_row"] = np.arange(offset, offset + len(chunk))
        offset += len(chunk)
        parts.append(chunk.loc[(times >= start) & (times < end)])
    raw = pd.concat(parts, ignore_index=True)
    if raw.empty:
        raise ValueError("La fenêtre sélectionnée est vide.")
    df = canonical_frame(raw)
    df.insert(0, "source_row", raw.source_row.astype("int64"))
    df["tx_id"] = digest[:16] + ":" + df.source_row.astype(str)
    df["source"] = df.from_bank + ":" + df.from_account
    df["target"] = df.to_bank + ":" + df.to_account
    df["split"] = ""
    df = df[CANONICAL].sort_values(["timestamp", "source_row"]).reset_index(drop=True)
    return df, offset


def assign_splits(df, boundaries):
    df = df.copy()
    df["split"] = np.select(
        [df.timestamp < int(boundaries[1].timestamp()),
         df.timestamp < int(boundaries[2].timestamp())],
        ["train", "validation"], default="test",
    )
    return df


def temporal_rule(config):
    rule = config["data"].get("temporal", "retrospective")
    if rule not in TEMPORAL_RULES:
        raise ValueError(f"Protocole temporel inconnu : {rule}.")
    return rule


def check_temporal(manifest, config):
    """Les données préparées et la configuration doivent suivre le même protocole."""
    expected, found = temporal_rule(config), manifest.get("temporal", "retrospective")
    if found != expected:
        raise ValueError(f"Données préparées en mode {found}, configuration en mode {expected}.")
    return expected


def read_subset(config):
    cfg = config["data"]
    rule = temporal_rule(config)
    path = ROOT / cfg["source"]
    digest = file_sha256(path)
    boundaries = window_boundaries(cfg)
    df, offset = read_window(path, boundaries[0], boundaries[-1], digest)
    df = assign_splits(df, boundaries)
    validate_frame(df)
    # L'identité ne dépend que de la source et de la fenêtre : ajouter les motifs
    # (vérité terrain, stockée à part) ne change pas le dataset_id.
    window = {k: cfg[k] for k in ("source", "start", "train_end", "validation_end", "end",
                                  "processed")}
    identity = {"source_sha256": digest, "window": window, "schema_version": 1}
    if rule != "retrospective":
        # Ajout conditionnel : les identifiants des datasets rétrospectifs ne changent pas.
        identity["temporal"] = rule
    dataset_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    manifest = {**identity, "dataset_id": dataset_id, "source_rows": offset,
                "selected_rows": len(df), "splits": split_summary(df),
                "protocol": PROTOCOLS[rule]}
    return df, manifest


def validate_frame(df):
    if df.empty or df.tx_id.duplicated().any() or df.isna().any().any():
        raise ValueError("Données vides, identifiants dupliqués ou valeurs manquantes.")
    if not set(df.label.unique()) <= {0, 1}:
        raise ValueError("Labels non binaires.")
    amounts = df[["amount_received", "amount_paid"]].to_numpy(float)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Montants invalides.")


def training_selection(labels, max_negatives, rng):
    """Tous les positifs de train et des négatifs tirés : échantillon commun aux modèles.

    Le sous-échantillonnage ne concerne que l'apprentissage ; `rng` est celui de l'appelant,
    pour que la suite de ses tirages reste inchangée.
    """
    labels = np.asarray(labels)
    positive, negative = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    negative = rng.choice(negative, min(len(negative), max_negatives), replace=False)
    return np.sort(np.concatenate([positive, negative]))


def split_summary(df):
    return {name: {"transactions": len(part), "positive": int(part.label.sum())}
            for name, part in df.groupby("split", sort=False)}


def raw_numeric(df, ports):
    return np.column_stack([
        df.timestamp.to_numpy(float) / 3600,
        np.log1p(df.amount_received.to_numpy(float)),
        np.log1p(ports[:, 0]), np.log1p(ports[:, 1]),
    ])


def strict_ports(df):
    """Ports IBM sans dépendance à la même minute ni au futur.

    Port entrant de u→v : nombre de voisins entrants distincts de v apparus strictement
    avant la première minute de u→v (port sortant : symétrique, autour de u). Les voisins
    apparus dans la même minute partagent le même port. Sans égalité de minute, le
    résultat est celui de `GraphData.add_ports()`, dont le tri instable ordonne les
    égalités arbitrairement et en fonction des transactions ajoutées ensuite.
    """
    ports = []
    for node, neighbour in (("target", "source"), ("source", "target")):
        first = (df.groupby([node, neighbour], sort=False).timestamp.min()
                 .rename("first").reset_index())
        first["port"] = first.groupby(node)["first"].rank(method="min") - 1
        ports.append(df[[node, neighbour]].merge(first, on=[node, neighbour], how="left")
                     .port.to_numpy())
    return np.column_stack(ports).astype(np.float32)


def graph_structure(df, temporal="retrospective"):
    """Réutiliser les ports IBM, calculés uniquement sur le contexte autorisé."""
    accounts = sorted(set(df.source) | set(df.target))
    index = {account: i for i, account in enumerate(accounts)}
    edges = torch.tensor([df.source.map(index).tolist(), df.target.map(index).tolist()])
    if temporal == "strict":
        return edges, accounts, strict_ports(df)
    data = GraphData(x=torch.ones(len(accounts), 1), edge_index=edges,
                     edge_attr=torch.empty(len(df), 0),
                     timestamps=torch.tensor(df.timestamp.to_numpy()))
    data.add_ports()
    return edges, accounts, data.edge_attr.numpy()


def fit_encoder(df, ports):
    """Les catégories et statistiques sont apprises sur train uniquement."""
    numeric = raw_numeric(df, ports)
    std = numeric.std(axis=0)
    std[std < 1e-8] = 1.0
    return {
        "mean": numeric.mean(axis=0).tolist(), "std": std.tolist(),
        "categories": {col: sorted(df[col].unique().tolist())
                       for col in ("receiving_currency", "payment_format")},
        "numeric_features": ["timestamp_hours", "log_amount_received", "log_in_port", "log_out_port"],
    }


def encode_features(df, ports, encoder):
    features = [(raw_numeric(df, ports) - encoder["mean"]) / encoder["std"]]
    names = list(encoder["numeric_features"])
    for col, categories in encoder["categories"].items():
        codes = pd.Categorical(df[col], categories=categories).codes + 1
        features.append(np.eye(len(categories) + 1, dtype=np.float32)[codes])
        names.extend([f"{col}=UNKNOWN"] + [f"{col}={x}" for x in categories])
    return torch.tensor(np.column_stack(features), dtype=torch.float32), names


def build_graphs(df, temporal="retrospective"):
    if temporal not in TEMPORAL_RULES:
        raise ValueError(f"Protocole temporel inconnu : {temporal}.")
    graphs, encoder = {}, None
    names = []
    for name, visible in (("train", ["train"]), ("validation", ["train", "validation"]),
                          ("test", ["train", "validation", "test"])):
        part = df[df.split.isin(visible)].reset_index(drop=True)
        edge_index, accounts, ports = graph_structure(part, temporal)
        if encoder is None:
            encoder = fit_encoder(part, ports)
        edge_attr, names = encode_features(part, ports, encoder)
        graphs[name] = Data(
            x=torch.ones(len(accounts), 1), edge_index=edge_index, edge_attr=edge_attr,
            y=torch.tensor(part.label.to_numpy(), dtype=torch.long),
            timestamps=torch.tensor(part.timestamp.to_numpy(), dtype=torch.long),
            target_indices=torch.tensor(np.flatnonzero(part.split.eq(name))),
            tx_ids=part.tx_id.tolist(), account_ids=accounts,
        )
        graphs[name].validate(raise_on_error=True)
    return graphs, {**encoder, "feature_names": names}


def build_test_graph(df, encoder, temporal="strict"):
    """Graphe de test (toutes les transactions) avec un encodeur figé, jamais réajusté.

    Sert au régime « modèle figé » : un graphe perturbé est encodé exactement comme le
    graphe d'origine, ports recalculés selon la même règle temporelle.
    """
    part = df.reset_index(drop=True)
    edge_index, accounts, ports = graph_structure(part, temporal)
    edge_attr, _ = encode_features(part, ports, encoder)
    graph = Data(
        x=torch.ones(len(accounts), 1), edge_index=edge_index, edge_attr=edge_attr,
        y=torch.tensor(part.label.to_numpy(), dtype=torch.long),
        timestamps=torch.tensor(part.timestamp.to_numpy(), dtype=torch.long),
        target_indices=torch.tensor(np.flatnonzero(part.split.eq("test"))),
        tx_ids=part.tx_id.tolist(), account_ids=accounts,
    )
    graph.validate(raise_on_error=True)
    return graph


@dataclass
class ContextIndex:
    """Voisinage exact à L sauts ; les gros cas sont signalés, jamais tronqués.

    Hors mode rétrospectif, le voisinage est pris dans le graphe des transactions
    antérieures à la cible (minute < cible en `strict`, ≤ en `inclusive`), cible ajoutée.
    """
    graph: Data
    hops: int
    max_edges: int
    temporal: str = "retrospective"

    def __post_init__(self):
        if self.temporal not in CONTEXT_RULES:
            raise ValueError(f"Règle de contexte inconnue : {self.temporal}.")
        self.pairs = self.graph.edge_index.T.numpy()
        order = np.arange(len(self.pairs))
        if self.temporal != "retrospective":
            self.times = self.graph.timestamps.numpy()
            # Listes d'incidence triées par (minute, indice) : coupure par recherche binaire.
            order = np.lexsort((order, self.times))
        incident = [[] for _ in range(self.graph.num_nodes)]
        for i in order.tolist():
            u, v = self.pairs[i]
            incident[u].append(i)
            if u != v:
                incident[v].append(i)
        self.incident = incident
        if self.temporal != "retrospective":
            self.incident_times = [self.times[edges] for edges in incident]

    def _visible(self, node, limit):
        edges = self.incident[node]
        if self.temporal == "retrospective":
            return edges
        side = "left" if self.temporal == "strict" else "right"
        return edges[:np.searchsorted(self.incident_times[node], limit, side=side)]

    def edge_ids(self, target_index):
        """Arêtes du contexte exact, ou None au-delà du plafond (sans tronquer)."""
        limit = self.times[target_index] if self.temporal != "retrospective" else None
        vertices = set(self.pairs[target_index].tolist())
        frontier = set(vertices)
        for _ in range(self.hops):
            candidates = {i for u in frontier for i in self._visible(u, limit)}
            candidates.add(target_index)
            # Chaque arête candidate appartient au contexte final : arrêt anticipé exact.
            if len(candidates) > self.max_edges:
                return None, vertices
            discovered = {int(v) for i in candidates for v in self.pairs[i]}
            frontier = discovered - vertices
            vertices.update(discovered)
        edges = {i for u in vertices for i in self._visible(u, limit)
                 if all(int(v) in vertices for v in self.pairs[i])}
        edges = sorted(edges | {target_index})
        if len(edges) > self.max_edges:
            return None, vertices
        return edges, vertices

    def context(self, target_index):
        edges, vertices = self.edge_ids(target_index)
        if edges is None:
            return None
        nodes = sorted(vertices)
        mapping = {node: i for i, node in enumerate(nodes)}
        local_edges = torch.tensor([[mapping[int(u)], mapping[int(v)]]
                                    for u, v in self.pairs[edges]], dtype=torch.long).T
        x = torch.cat([self.graph.x[nodes], torch.zeros(len(nodes), 1)], dim=1)
        for node in self.pairs[target_index]:
            x[mapping[int(node)], 1] = 1.0  # Ego IDs : les deux extrémités de la cible.
        return Data(
            x=x, edge_index=local_edges, edge_attr=self.graph.edge_attr[edges],
            y=self.graph.y[edges], target_pos=torch.tensor([edges.index(target_index)]),
            original_edge_indices=torch.tensor(edges),
            original_node_indices=torch.tensor(nodes),
        )


def collate_contexts(contexts):
    """Graphe disjoint : chaque prédiction possède ses propres repères ego."""
    from torch_geometric.data import Batch

    offsets = np.cumsum([0] + [c.num_edges for c in contexts[:-1]])
    targets = torch.tensor([int(c.target_pos) + int(o) for c, o in zip(contexts, offsets)])
    return Batch.from_data_list(contexts), targets


def drop_edges(context, positions):
    """Contexte sans les transactions `positions` (la cible reste) ; nœuds inchangés."""
    keep = torch.ones(context.num_edges, dtype=torch.bool)
    keep[torch.as_tensor(list(positions), dtype=torch.long)] = False
    target = int(context.target_pos)
    if not keep[target]:
        raise ValueError("La transaction cible ne peut pas être retirée.")
    return Data(
        x=context.x, edge_index=context.edge_index[:, keep], edge_attr=context.edge_attr[keep],
        y=context.y[keep], target_pos=torch.tensor([int(keep[:target].sum())]),
        original_edge_indices=context.original_edge_indices[keep],
        original_node_indices=context.original_node_indices,
    )
