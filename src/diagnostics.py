"""Transparent latent-capacity diagnostics for manual hyperparameter decisions."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def latent_diagnostics(mu: torch.Tensor, logvar: torch.Tensor, active_unit_variance_threshold: float = 0.01, kl_activity_threshold: float = 0.01) -> dict[str, float]:
    """Return conventional posterior-mean variance and per-dimension KL diagnostics.

    A dimension is active if variance of posterior means across taxa exceeds the
    configured threshold. KL-active uses mean dimensionwise KL above its threshold.
    Thresholds are exported with every result rather than hidden in ranking logic.
    """
    if mu is None or logvar is None or mu.numel() == 0:
        return {"active_units": np.nan, "active_unit_fraction": np.nan, "mean_mu_variance": np.nan, "mean_kl_activity": np.nan, "kl_active_units": np.nan, "posterior_collapse": np.nan}
    variance = mu.var(dim=0, unbiased=False)
    kl_by_dim = 0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar).mean(dim=0)
    active = variance > active_unit_variance_threshold
    kl_active = kl_by_dim > kl_activity_threshold
    return {
        "active_units": float(active.sum().item()), "active_unit_fraction": float(active.float().mean().item()),
        "mean_mu_variance": float(variance.mean().item()), "mean_kl_activity": float(kl_by_dim.mean().item()),
        "kl_active_units": float(kl_active.sum().item()), "posterior_collapse": float((active.sum() == 0 or kl_active.sum() == 0).item()),
    }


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
