"""L20 optimization objective and schedules."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def categorical_reconstruction_loss(logits_list, ymask: torch.Tensor, soft_targets: list[torch.Tensor]) -> torch.Tensor:
    """Character-balanced categorical cross entropy used by the Notebook."""
    per_trait = []
    for index, logits in enumerate(logits_list):
        if logits is None:
            continue
        mask = ymask[:, index].bool()
        if not mask.any():
            continue
        target = soft_targets[index].to(device=logits.device, dtype=logits.dtype)
        loss_per_taxon = -(target[mask] * F.log_softmax(logits, dim=1)[mask]).sum(dim=1)
        per_trait.append(loss_per_taxon.mean())
    return torch.stack(per_trait).mean() if per_trait else torch.tensor(0.0, device=ymask.device)


def kl_standard_normal(mu: torch.Tensor | None, logvar: torch.Tensor | None) -> torch.Tensor:
    if mu is None or mu.numel() == 0:
        return torch.tensor(0.0, device=logvar.device if logvar is not None else "cpu")
    return -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1))


def pairwise_dist_loss(z_phylo: torch.Tensor, tree_leaf: torch.Tensor) -> torch.Tensor:
    distances = torch.cdist(z_phylo, z_phylo, p=2)
    upper = torch.triu_indices(distances.shape[0], distances.shape[1], offset=1, device=distances.device)
    latent = distances[upper[0], upper[1]]
    phylogeny = tree_leaf[upper[0], upper[1]]
    if latent.numel() == 0:
        return z_phylo.sum() * 0.0
    latent = latent / latent.mean().clamp_min(1e-8)
    phylogeny = phylogeny / phylogeny.mean().clamp_min(1e-8)
    return F.mse_loss(latent, phylogeny)


def ramp_schedule(epoch: int, epochs: int, start_value: float, end_value: float, warmup_frac: float, anneal_end_frac: float) -> float:
    warmup_end, anneal_end = int(round(float(warmup_frac) * epochs)), int(round(float(anneal_end_frac) * epochs))
    if epoch < warmup_end:
        return float(start_value)
    if anneal_end <= warmup_end or epoch >= anneal_end:
        return float(end_value)
    progress = (epoch - warmup_end) / float(anneal_end - warmup_end)
    return float(start_value + progress * (end_value - start_value))


def objective_terms(out: dict, mask: torch.Tensor, targets: list[torch.Tensor], tree: torch.Tensor,
                    variant: str, loss_cfg: dict, eta: float, epoch: int, epochs: int,
                    phylo_indices: torch.Tensor | None = None) -> dict[str, torch.Tensor | float]:
    """The same manuscript objective is used for CV and full-data training."""
    recon = categorical_reconstruction_loss(out["logits_list"], mask, targets)
    warmup, anneal = loss_cfg["beta_warmup_frac"], loss_cfg["beta_anneal_end_frac"]
    if variant == "standard_vae":
        if eta != 0:
            raise ValueError("Standard VAE must use eta=0.")
        beta = ramp_schedule(epoch, epochs, 0.0, loss_cfg["beta_kl_final"], warmup, anneal)
        kl = kl_standard_normal(out["mu"], out["logvar"])
        return {"loss": recon + beta * kl, "recon": recon, "kl_full": kl, "beta_kl": beta, "eta": 0.0}
    if variant != "phylter":
        raise ValueError(f"Unknown model: {variant}")
    beta_phylo = ramp_schedule(epoch, epochs, 0.0, loss_cfg["beta_phylo_final"], warmup, anneal)
    beta_resid = ramp_schedule(epoch, epochs, 0.0, loss_cfg["beta_resid_final"], warmup, anneal)
    kl_phylo = kl_standard_normal(out["mu_phylo"], out["lv_phylo"])
    kl_resid = kl_standard_normal(out["mu_resid"], out["lv_resid"])
    phylo_means = out["mu_phylo"]
    if phylo_indices is not None:
        phylo_means = phylo_means.index_select(0, phylo_indices)
    distance = pairwise_dist_loss(phylo_means, tree) if eta > 0 else recon.new_zeros(())
    return {"loss": recon + beta_phylo * kl_phylo + beta_resid * kl_resid + eta * distance,
            "recon": recon, "kl_phylo": kl_phylo, "kl_resid": kl_resid, "dist_loss": distance,
            "beta_phylo": beta_phylo, "beta_resid": beta_resid, "eta": float(eta)}
