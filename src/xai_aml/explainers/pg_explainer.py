"""PGExplainer PyG adapté à la classification de transactions Multi-GIN.

Réutilisation : MLP, relaxation Concrete, température, perte et régularisations PyG.
Adaptation : embeddings d'arêtes + cible, deux directions couplées, cible conservée.
Ce masque explique les messages à attributs/ports fixes, pas une suppression causale
de transactions dans le monde bancaire.
"""

import torch
from torch_geometric.explain.algorithm import PGExplainer
from torch_geometric.explain.config import ExplainerConfig, ModelConfig


class TransactionPGExplainer(PGExplainer):
    def __init__(self, epochs=15, lr=0.003, edge_size=0.005, edge_entropy=0.1):
        # PyG 2.6.1 stocke les coefficients au niveau classe ; isoler chaque instance.
        self.coeffs = dict(PGExplainer.coeffs)
        super().__init__(epochs=epochs, lr=lr, edge_size=edge_size, edge_ent=edge_entropy)
        self.connect(
            ExplainerConfig(explanation_type="phenomenon", edge_mask_type="object"),
            ModelConfig(mode="multiclass_classification", task_level="graph", return_type="raw"),
        )
        # Le score scalaire de la transaction est traité comme la sortie du contexte.
        # La cible de la perte sera la prédiction du GNN, jamais le label IBM.

    @staticmethod
    def inputs(model, context):
        with torch.no_grad():
            original = model(context)
            z = model.edge_representations.clone()
        target = int(context.target_pos)
        target_z = z[target].expand(len(z), -1)
        # z contient aussi l'embedding propre de l'arête : deux virements parallèles
        # de montants différents ne sont pas forcés à recevoir le même masque.
        return torch.cat([z, target_z], dim=-1), original[target:target + 1].detach()

    @staticmethod
    def protect_target(mask, target):
        keep = torch.ones_like(mask)
        keep[target] = 0
        mandatory = torch.zeros_like(mask)
        mandatory[target] = 1
        return mask * keep + mandatory

    def fit_step(self, epoch, model, context):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Figer les paramètres du détecteur avant d'entraîner PGExplainer.")
        if context.num_edges < 2:
            raise ValueError("Un contexte d'au moins deux transactions est nécessaire.")
        model.eval()
        self.mlp.train()
        inputs, original = self.inputs(model, context)
        target = int(context.target_pos)
        prediction = original.argmax(dim=-1)
        self.optimizer.zero_grad()
        logits = self.mlp(inputs).view(-1)
        relaxed = self._concrete_sample(logits, self._get_temperature(epoch))
        mask = self.protect_target(relaxed.sigmoid(), target)
        masked = model(context, mask)[target:target + 1]
        candidates = torch.arange(context.num_edges, device=mask.device) != target
        loss = self._loss(masked, prediction, relaxed[candidates])
        loss.backward()
        self.optimizer.step()
        self._curr_epoch = epoch
        return float(loss.detach())

    def score(self, model, context, require_trained=True):
        if require_trained and self._curr_epoch < self.epochs - 1:
            raise RuntimeError("L'entraînement PGExplainer n'est pas terminé.")
        model.eval()
        self.mlp.eval()
        with torch.no_grad():
            inputs, _ = self.inputs(model, context)
            scores = self.mlp(inputs).view(-1).sigmoid()
        return self.protect_target(scores, int(context.target_pos))


def topk_context(scores, target, k):
    """Budget de contexte : la transaction cible ne consomme pas le budget k."""
    candidates = [i for i in range(len(scores)) if i != target]
    # Départager les égalités de façon déterministe par l'identifiant local.
    candidates.sort(key=lambda i: (-float(scores[i]), i))
    return candidates[:min(k, len(candidates))]
