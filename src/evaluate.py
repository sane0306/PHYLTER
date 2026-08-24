"""Notebook-compatible model evaluation and latent extraction."""
from __future__ import annotations

import numpy as np
import torch

from .losses import categorical_reconstruction_loss
from .metrics import (
    categorical_reconstruction_accuracy,
    hsic_gaussian_biased,
    label_knn_accuracy,
    latent_distance_spearman,
    tree_knn_preservation,
)


def extract_latents(model, soft_targets: list[torch.Tensor], sample: bool = False) -> dict[str, np.ndarray | None]:
    model.eval()
    with torch.no_grad():
        out = model(soft_targets, sample=sample)
    return {"full": out["mu"].detach().cpu().numpy(), "phylo": out["mu_phylo"].detach().cpu().numpy(),
            "resid": None if out["mu_resid"] is None else out["mu_resid"].detach().cpu().numpy()}


def evaluate_model(model, soft_targets, ymask, tree_leaf, config: dict, clade_labels, family_labels, phylo_taxon_indices=None) -> dict[str, float]:
    """Compute exactly the L20 reconstruction, agreement, kNN, and HSIC diagnostics."""
    model.eval(); eval_cfg = config["evaluation"]
    with torch.no_grad():
        out = model(soft_targets, sample=not eval_cfg["use_mu_for_eval"])
        recon = categorical_reconstruction_loss(out["logits_list"], ymask, soft_targets)
        recon_accuracy = categorical_reconstruction_accuracy(out["logits_list"], ymask, soft_targets)
        if eval_cfg["use_mu_for_eval"]:
            full, phylo, resid = out["mu"], out["mu_phylo"], out["mu_resid"]
        else:
            full, phylo, resid = out["z"], out["z_phylo"], out["z_resid"]
        if phylo_taxon_indices is None:
            phylo_taxon_indices = torch.arange(ymask.shape[0], dtype=torch.long, device=full.device)
        else:
            phylo_taxon_indices = torch.as_tensor(phylo_taxon_indices, dtype=torch.long, device=full.device)
        full_tree = full.index_select(0, phylo_taxon_indices)
        phylo_tree = phylo.index_select(0, phylo_taxon_indices)
        # A Standard VAE has no residual subspace.  Keep its residual metrics
        # explicitly undefined rather than attempting to index ``None``.
        resid_tree = None if resid is None else resid.index_select(0, phylo_taxon_indices)
        knn_k = eval_cfg["knn_k"]
        label_k = min(5, max(1, ymask.shape[0] - 1))
        hsic, sigma2_phylo, sigma2_resid = hsic_gaussian_biased(phylo, resid)
    return {
        "recon": float(recon.item()), "recon_accuracy": recon_accuracy,
        "rho_phylo": latent_distance_spearman(phylo_tree, tree_leaf), "rho_resid": latent_distance_spearman(resid_tree, tree_leaf),
        "rho_full": latent_distance_spearman(full_tree, tree_leaf),
        f"knn_tree_k{knn_k}_phylo": tree_knn_preservation(phylo_tree, tree_leaf, knn_k),
        f"knn_tree_k{knn_k}_resid": tree_knn_preservation(resid_tree, tree_leaf, knn_k),
        f"knn_tree_k{knn_k}_full": tree_knn_preservation(full_tree, tree_leaf, knn_k),
        "knn_clade_phylo": label_knn_accuracy(phylo, clade_labels, label_k), "knn_clade_resid": label_knn_accuracy(resid, clade_labels, label_k),
        "knn_clade_full": label_knn_accuracy(full, clade_labels, label_k), "knn_family_phylo": label_knn_accuracy(phylo, family_labels, label_k),
        "knn_family_resid": label_knn_accuracy(resid, family_labels, label_k), "knn_family_full": label_knn_accuracy(full, family_labels, label_k),
        "hsic_phylo_resid": hsic, "hsic_sigma2_phylo": sigma2_phylo, "hsic_sigma2_resid": sigma2_resid,
    }
