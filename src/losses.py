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
    latent = distances[upper[0], upper[1]] / distances[upper[0], upper[1]].max().clamp_min(1e-8)
    phylogeny = tree_leaf[upper[0], upper[1]] / tree_leaf[upper[0], upper[1]].max().clamp_min(1e-8)
    return F.mse_loss(latent, phylogeny)


def ramp_schedule(epoch: int, epochs: int, start_value: float, end_value: float, warmup_frac: float, anneal_end_frac: float) -> float:
    warmup_end, anneal_end = int(round(float(warmup_frac) * epochs)), int(round(float(anneal_end_frac) * epochs))
    if epoch < warmup_end:
        return float(start_value)
    if anneal_end <= warmup_end or epoch >= anneal_end:
        return float(end_value)
    progress = (epoch - warmup_end) / float(anneal_end - warmup_end)
    return float(start_value + progress * (end_value - start_value))
