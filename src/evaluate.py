"""Evaluation of reconstructed characters and reference-tree congruence."""
from __future__ import annotations

import numpy as np
import torch

from .losses import categorical_reconstruction_loss
from .metrics import categorical_reconstruction_accuracy, latent_distance_spearman, tree_knn_preservation


def extract_latents(model, soft_targets: list[torch.Tensor]) -> dict[str, np.ndarray | None]:
    """Export posterior means; the Standard VAE has only a complete latent space."""
    model.eval()
    with torch.no_grad():
        out = model(soft_targets, sample=False)
    latents = {"full": out["mu"], "phylo": out.get("mu_phylo"), "resid": out.get("mu_resid")}
    return {space: None if values is None else np.asarray(values.detach().cpu().tolist()) for space, values in latents.items()}


def evaluate_predictions(out: dict, soft_targets, ymask, tree_leaf, knn_k: int,
                         phylo_taxon_indices=None) -> dict[str, float]:
    """Compute character-balanced reconstruction and phylogenetic metrics from means."""
    result = {
        "recon": float(categorical_reconstruction_loss(out["logits_list"], ymask, soft_targets).item()),
        "recon_accuracy": categorical_reconstruction_accuracy(out["logits_list"], ymask, soft_targets),
    }
    if phylo_taxon_indices is None:
        phylo_taxon_indices = torch.arange(ymask.shape[0], dtype=torch.long, device=out["mu"].device)
    else:
        phylo_taxon_indices = torch.as_tensor(phylo_taxon_indices, dtype=torch.long, device=out["mu"].device)
    for space, values in (("full", out["mu"]), ("phylo", out.get("mu_phylo")), ("resid", out.get("mu_resid"))):
        values = None if values is None else values.index_select(0, phylo_taxon_indices)
        result[f"rho_{space}"] = latent_distance_spearman(values, tree_leaf)
        result[f"knn_tree_k{knn_k}_{space}"] = tree_knn_preservation(values, tree_leaf, knn_k)
    return result


def evaluate_model(model, soft_targets, ymask, tree_leaf, config: dict, phylo_taxon_indices=None) -> dict[str, float]:
    model.eval()
    with torch.no_grad():
        out = model(soft_targets, sample=False)
        return evaluate_predictions(out, soft_targets, ymask, tree_leaf, config["evaluation"]["knn_k"], phylo_taxon_indices)
