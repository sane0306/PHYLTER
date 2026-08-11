"""Evaluation metrics reproduced from L20, including its biased Gaussian HSIC."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr


def upper_tri_values(matrix: torch.Tensor) -> torch.Tensor:
    indices = torch.triu_indices(matrix.shape[0], matrix.shape[1], offset=1, device=matrix.device)
    return matrix[indices[0], indices[1]]


def latent_distance_spearman(z: torch.Tensor | None, tree_leaf: torch.Tensor) -> float:
    if z is None or z.shape[1] == 0:
        return np.nan
    distances = torch.cdist(z, z, p=2)
    return float(spearmanr(upper_tri_values(distances).detach().cpu().numpy(), upper_tri_values(tree_leaf).detach().cpu().numpy(), nan_policy="omit").statistic)


def tree_knn_preservation(z: torch.Tensor | None, tree_leaf: torch.Tensor, k: int = 10) -> float:
    if z is None or z.shape[0] < 3:
        return np.nan
    n, k = z.shape[0], int(min(k, z.shape[0] - 1))
    dz, dt = torch.cdist(z, z, p=2).detach().cpu().numpy(), tree_leaf.detach().cpu().numpy()
    return float(np.mean([len(set(np.argsort(dz[i])[1:k + 1]) & set(np.argsort(dt[i])[1:k + 1])) / k for i in range(n)]))


def label_knn_accuracy(z: torch.Tensor | None, labels: list[str], k: int = 5) -> float:
    if z is None or len(labels) != z.shape[0] or z.shape[0] < 3:
        return np.nan
    labels = np.asarray(labels, dtype=object); n, k = len(labels), int(min(k, len(labels) - 1))
    distances = torch.cdist(z, z, p=2).detach().cpu().numpy(); predictions = []
    for index in range(n):
        values, counts = np.unique(labels[np.argsort(distances[index])[1:k + 1]], return_counts=True)
        predictions.append(values[np.argmax(counts)])
    return float(np.mean(np.asarray(predictions, dtype=object) == labels))


def categorical_reconstruction_accuracy(logits_list, ymask: torch.Tensor, soft_targets: list[torch.Tensor]) -> float:
    correct, total = 0, 0
    for index, logits in enumerate(logits_list):
        if logits is None:
            continue
        mask = ymask[:, index].bool()
        if not mask.any():
            continue
        prediction = logits.argmax(dim=1); allowed = soft_targets[index].to(device=logits.device)[mask] > 0
        correct += int(allowed.gather(1, prediction[mask].unsqueeze(1)).squeeze(1).sum().item()); total += int(mask.sum().item())
    return np.nan if total == 0 else correct / total


def _median_rbf_bandwidth(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    squared = torch.cdist(x, x, p=2).pow(2); values = upper_tri_values(squared); values = values[values > eps]
    return torch.tensor(1.0, device=x.device, dtype=x.dtype) if values.numel() == 0 else torch.median(values).clamp_min(eps)


def _rbf_kernel(x: torch.Tensor, sigma2: torch.Tensor) -> torch.Tensor:
    return torch.exp(-torch.cdist(x, x, p=2).pow(2) / (2.0 * sigma2))


def hsic_gaussian_biased(x: torch.Tensor | None, y: torch.Tensor | None) -> tuple[float, float, float]:
    """L20 biased empirical HSIC: tr(KHLH)/n², median squared-distance bandwidth."""
    if x is None or y is None or x.shape[0] < 2 or y.shape[0] < 2:
        return np.nan, np.nan, np.nan
    if x.shape[0] != y.shape[0]:
        raise ValueError("X and Y must have the same number of taxa.")
    x, y, n = x.float(), y.float(), x.shape[0]
    sigma2_x, sigma2_y = _median_rbf_bandwidth(x), _median_rbf_bandwidth(y)
    h = torch.eye(n, device=x.device, dtype=x.dtype) - torch.ones(n, n, device=x.device, dtype=x.dtype) / n
    kc, lc = h @ _rbf_kernel(x, sigma2_x) @ h, h @ _rbf_kernel(y, sigma2_y) @ h
    return (
        float((kc * lc).sum().div(float(n * n)).detach().cpu().item()),
        float(sigma2_x.detach().cpu().item()),
        float(sigma2_y.detach().cpu().item()),
    )
