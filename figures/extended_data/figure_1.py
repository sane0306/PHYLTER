#!/usr/bin/env python3
"""Extended Data Fig. 1b,c: patristic/latent pairwise distance comparisons."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.latent_figures import load_figures_data, pairwise_distances, MODEL_NAMES
from src.config import project_path


def draw_dataset(data, dataset, output):
    tables = [pairwise_distances(data, space, data.seed) for space in ("phylo", "resid", "full")]
    panel = "b" if dataset == "rea" else "c"
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, table in zip(axes, tables):
        rho = spearmanr(table.patristic_distance, table.latent_euclidean_distance).statistic
        ax.scatter(table.patristic_distance, table.latent_euclidean_distance, s=3, alpha=0.55, color="#3c78ad", linewidth=0)
        ax.text(.03,.97,rf"$\rho$ = {rho:.3f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.set(title=table.model.iloc[0], xlabel="Pairwise patristic distance", ylabel="Euclidean distance")
        ax.grid(alpha=.25)
    fig.suptitle(f"{panel}   " + ("Reeder et al. (2015)" if dataset == "rea" else "Simões et al. (2026)"))
    pd.concat(tables, ignore_index=True).to_csv(output / f"extended_data_figure_1{panel}_pairwise.csv", index=False)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(output / f"extended_data_figure_1{panel}.{extension}", dpi=400)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rea","sea","both"], default="both")
    parser.add_argument("--config", default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir", type=Path, default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for dataset in ("rea","sea") if args.dataset == "both" else (args.dataset,):
        draw_dataset(load_figures_data(dataset, args.config), dataset, args.output_dir)


if __name__ == "__main__":
    main()
