"""Étape 2 : entraîner le Multi-GIN IBM et une référence tabulaire."""

import argparse
import copy
import json
import platform

import numpy as np
import pandas as pd
import torch
import torch_geometric
from sklearn.linear_model import LogisticRegression

from xai_aml.common import ROOT, load_config, seed_everything, state_fingerprint, write_json
from xai_aml.data import ContextIndex, check_temporal, collate_contexts
from xai_aml.evaluation import prediction_metrics
from xai_aml.model import MultiGIN


def build_examples(graph, indices, config, temporal):
    context_index = ContextIndex(graph, config["model"]["layers"],
                                 config["training"]["max_context_edges"], temporal)
    examples, accepted, excluded = [], [], []
    for index in indices:
        context = context_index.context(int(index))
        if context is None:
            excluded.append(int(index))
        else:
            examples.append(context)
            accepted.append(int(index))
    return examples, accepted, excluded


def predict(model, examples, batch_size, device):
    model.eval()
    probabilities = []
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch, targets = collate_contexts(examples[start:start + batch_size])
            logits = model(batch.to(device))[targets.to(device)]
            probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
    return np.array(probabilities)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/prototype.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["training"]
    seed_everything(config["seed"], cfg["threads"])
    device = torch.device(cfg["device"])
    folder = ROOT / config["data"]["processed"]
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "manifest.json").read_text())
    temporal = check_temporal(manifest, config)
    graphs = {split: torch.load(folder / f"{split}.pt", weights_only=False)
              for split in ("train", "validation", "test")}
    # Sous-échantillonner les négatifs UNIQUEMENT pour l'entraînement pédagogique.
    graph = graphs["train"]
    positive = torch.where(graph.y == 1)[0].numpy()
    negative = torch.where(graph.y == 0)[0].numpy()
    rng = np.random.default_rng(config["seed"])
    negative = rng.choice(negative, min(len(negative), cfg["max_train_negatives"]), replace=False)
    selection = {"train": np.sort(np.concatenate([positive, negative])),
                 "validation": graphs["validation"].target_indices.numpy(),
                 "test": graphs["test"].target_indices.numpy()}
    examples, indices, coverage = {}, {}, {}
    for split in graphs:
        examples[split], indices[split], excluded = build_examples(
            graphs[split], selection[split], config, temporal)
        coverage[split] = {
            "requested": len(selection[split]), "evaluated": len(indices[split]),
            "excluded_large_context": len(excluded),
            "excluded_positive": int(graphs[split].y[excluded].sum()),
        }
        print(f"Contextes {split}: {coverage[split]}", flush=True)
    labels = {s: graphs[s].y[indices[s]].numpy() for s in graphs}
    if any(len(np.unique(y)) < 2 for y in labels.values()):
        raise ValueError("Une partition admissible a perdu une classe ; élargir le contexte/fenêtre.")
    model = MultiGIN(graph.edge_attr.shape[1], config["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    weights = torch.tensor([1., (labels["train"] == 0).sum() / labels["train"].sum()],
                           dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    best_score, best_state, best_epoch = -1, None, None
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(len(examples["train"]))
        losses = []
        for start in range(0, len(order), cfg["batch_size"]):
            batch_examples = [examples["train"][i] for i in order[start:start + cfg["batch_size"]]]
            batch, targets = collate_contexts(batch_examples)
            batch, targets = batch.to(device), targets.to(device)
            optimizer.zero_grad()
            logits = model(batch)[targets]
            loss = criterion(logits, batch.y[targets])
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        probs = predict(model, examples["validation"], cfg["batch_size"], device)
        metrics = prediction_metrics(labels["validation"], probs)
        score = metrics["average_precision"]
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)), "validation": metrics})
        print(f"Epoch {epoch + 1:02d}: loss={np.mean(losses):.4f}, val AP={score:.6f}", flush=True)
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    # La référence n'utilise ni ports ni voisinage : attributs propres de la transaction.
    feature_columns = [i for i in range(graph.edge_attr.shape[1]) if i not in (2, 3)]
    baseline = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config["seed"])
    baseline.fit(graph.edge_attr[indices["train"]][:, feature_columns].numpy(), labels["train"])
    report = {"dataset_id": manifest["dataset_id"], "seed": config["seed"],
              "best_epoch": best_epoch, "coverage": coverage, "history": history,
              "metrics": {}, "config": config, "temporal": temporal,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "pyg": torch_geometric.__version__},
              "limitations": ["petite fenêtre synthétique; peu de positifs",
                              "négatifs sous-échantillonnés en train; scores non calibrés",
                              "contextes supérieurs au plafond exclus et comptabilisés"]}
    for split in ("validation", "test"):
        probabilities = predict(model, examples[split], cfg["batch_size"], device)
        reference = baseline.predict_proba(graphs[split].edge_attr[indices[split]][:, feature_columns])[:, 1]
        report["metrics"][split] = {
            "multi_gin": prediction_metrics(labels[split], probabilities),
            "logistic_regression": prediction_metrics(labels[split], reference),
        }
        pd.DataFrame({"edge_index": indices[split],
                      "tx_id": [graphs[split].tx_ids[i] for i in indices[split]],
                      "label": labels[split], "p_illicit": probabilities,
                      "p_baseline": reference}).to_csv(out / f"{split}_predictions.csv", index=False)
    checkpoint = {"state_dict": best_state, "model_config": config["model"],
                  "edge_dim": graph.edge_attr.shape[1], "dataset_id": manifest["dataset_id"],
                  "config": config, "train_indices": indices["train"],
                  "fingerprint": state_fingerprint(model)}
    torch.save(checkpoint, out / "model.pt")
    write_json(out / "training.json", report)
    # Vérification de la sauvegarde sur une vraie prédiction, pas seulement sur les poids.
    restored = copy.deepcopy(model)
    restored.load_state_dict(torch.load(out / "model.pt", weights_only=False)["state_dict"])
    a = predict(model, examples["test"][:8], 8, device)
    b = predict(restored, examples["test"][:8], 8, device)
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-7)
    print(json.dumps(report["metrics"], indent=2), flush=True)
    print("Modèle sauvegardé et rechargement vérifié.")


if __name__ == "__main__":
    main()
