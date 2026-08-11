"""Reload, summarize, and plot saved PHYLTER experiment outputs."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .utils import ensure_dir, load_json


class ConfigResult:
    """The L20 post-hoc result reader, independent of training runtime state."""
    def __init__(self, experiment_name: str, exp_dir: str | Path, train_df: pd.DataFrame, eval_df: pd.DataFrame, config: dict):
        self.experiment_name, self.exp_dir, self.train, self.eval, self.config = experiment_name, Path(exp_dir), train_df, eval_df, config

    @classmethod
    def from_experiment(cls, experiment_name: str, run_root: str | Path) -> "ConfigResult":
        exp_dir = Path(run_root) / experiment_name
        config_path = exp_dir / "experiment_config.json"
        config = load_json(config_path) if config_path.exists() else {}
        train_path, eval_path = exp_dir / "train_history_all_seeds.csv", exp_dir / "eval_history_all_seeds.csv"
        return cls(experiment_name, exp_dir, pd.read_csv(train_path) if train_path.exists() else pd.DataFrame(),
                   pd.read_csv(eval_path) if eval_path.exists() else pd.DataFrame(), config)

    def summary(self) -> pd.DataFrame:
        if self.eval.empty:
            return pd.DataFrame()
        rows, knn_k = [], self.config.get("evaluation", {}).get("knn_k", self.config.get("knn_k", 10))
        for seed, group in self.eval.groupby("seed"):
            last = group.sort_values("epoch").iloc[-1]
            rows.append({"experiment_name": self.experiment_name, "seed": int(seed), "last_epoch": last.get("epoch", np.nan),
                         "last_recon": last.get("recon", np.nan), "last_recon_accuracy": last.get("recon_accuracy", np.nan),
                         "last_rho_phylo": last.get("rho_phylo", np.nan), "last_rho_resid": last.get("rho_resid", np.nan),
                         "last_rho_full": last.get("rho_full", np.nan), "last_knn_tree_phylo": last.get(f"knn_tree_k{knn_k}_phylo", np.nan),
                         "last_knn_clade_phylo": last.get("knn_clade_phylo", np.nan), "last_knn_family_phylo": last.get("knn_family_phylo", np.nan),
                         "last_hsic_phylo_resid": last.get("hsic_phylo_resid", np.nan), "last_hsic_sigma2_phylo": last.get("hsic_sigma2_phylo", np.nan),
                         "last_hsic_sigma2_resid": last.get("hsic_sigma2_resid", np.nan)})
        table = pd.DataFrame(rows); table.to_csv(self.exp_dir / "summary_table.csv", index=False)
        return table

    def _plot(self, frame: pd.DataFrame, metrics: list[str], subdir: str, prefix: str) -> list[Path]:
        if frame.empty:
            return []
        output_dir, paths = ensure_dir(self.exp_dir / subdir), []
        for metric in metrics:
            if metric not in frame.columns:
                continue
            plt.figure(figsize=(8, 5))
            for seed, group in frame.groupby("seed"):
                group = group.sort_values("epoch")
                plt.plot(group["epoch"], group[metric], label=f"seed{int(seed)}", linewidth=1.5)
            plt.xlabel("epoch"); plt.ylabel(metric); plt.title(f"{self.experiment_name}: {metric}"); plt.legend(fontsize=8); plt.tight_layout()
            path = output_dir / f"{prefix}_{metric}.png"; plt.savefig(path, dpi=220, bbox_inches="tight"); plt.close(); paths.append(path)
        return paths

    def plot_train_curves(self) -> list[Path]:
        return self._plot(self.train, ["loss", "recon", "kl_phylo", "kl_resid", "dist_loss", "grad_norm", "beta_phylo", "beta_resid", "eta_dist", "lr"], "plots_train", "train")

    def plot_eval_curves(self) -> list[Path]:
        knn_k = self.config.get("evaluation", {}).get("knn_k", self.config.get("knn_k", 10))
        return self._plot(self.eval, ["recon", "recon_accuracy", "rho_phylo", "rho_resid", "rho_full", f"knn_tree_k{knn_k}_phylo", f"knn_tree_k{knn_k}_resid", f"knn_tree_k{knn_k}_full", "knn_clade_phylo", "knn_clade_resid", "knn_clade_full", "knn_family_phylo", "knn_family_resid", "knn_family_full", "hsic_phylo_resid"], "plots_eval", "eval")


def combine_config_results(results: dict[str, ConfigResult], run_root: str | Path) -> pd.DataFrame:
    tables = [result.summary() for result in results.values() if not result.summary().empty]
    combined = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()
    if not combined.empty:
        combined.to_csv(Path(run_root) / "config_result_summary_all.csv", index=False)
    return combined
