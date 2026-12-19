"""Manuscript evaluation metrics."""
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
    return float(spearmanr(upper_tri_values(distances).detach().cpu().tolist(), upper_tri_values(tree_leaf).detach().cpu().tolist(), nan_policy="omit").statistic)


def tree_knn_preservation(z: torch.Tensor | None, tree_leaf: torch.Tensor, k: int = 10) -> float:
    if z is None or z.shape[0] < 3:
        return np.nan
    k = int(min(k, z.shape[0] - 1))
    dz = np.asarray(torch.cdist(z, z, p=2).detach().cpu().tolist(), dtype=float)
    dt = np.asarray(tree_leaf.detach().cpu().tolist(), dtype=float)
    # The focal taxon is excluded explicitly, including when two taxa have zero distance.
    np.fill_diagonal(dz, np.inf)
    np.fill_diagonal(dt, np.inf)
    latent_neighbours = np.argsort(dz, axis=1, kind="stable")[:, :k]
    tree_neighbours = np.argsort(dt, axis=1, kind="stable")[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(latent_neighbours, tree_neighbours)]))


def categorical_reconstruction_accuracy(logits_list, ymask: torch.Tensor, soft_targets: list[torch.Tensor]) -> float:
    """Average accuracy across characters, excluding missing and polymorphic entries."""
    per_character = []
    for index, logits in enumerate(logits_list):
        if logits is None:
            continue
        observed = soft_targets[index].to(device=logits.device) > 0
        mask = ymask[:, index].bool() & (observed.sum(dim=1) == 1)
        if not mask.any():
            continue
        prediction = logits[mask].argmax(dim=1)
        allowed = observed[mask]
        correct = allowed.gather(1, prediction.unsqueeze(1)).squeeze(1)
        per_character.append(float(correct.float().mean().item()))
    return float(np.mean(per_character)) if per_character else np.nan


def summarize_seed_results(frame: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    """Mean, sample standard deviation, and seed count with no ranking or selection."""
    numeric = frame.select_dtypes(include="number").columns.difference(group_columns + ["seed", "epoch", "inner_fold", "outer_fold"])
    # First average each seed across its inner folds, then describe variability
    # between seeds. This avoids labelling a seed×fold count as ``n_seed``.
    per_seed = frame.groupby(group_columns + ["seed"], dropna=False)[list(numeric)].mean().reset_index()
    grouped = per_seed.groupby(group_columns, dropna=False)[list(numeric)]
    mean = grouped.mean().add_suffix("_mean")
    std = grouped.std(ddof=1).add_suffix("_std")
    variance = grouped.var(ddof=1).add_suffix("_var")
    count = grouped.size().rename("n_seed")
    return pd.concat([mean, std, variance, count], axis=1).reset_index()
