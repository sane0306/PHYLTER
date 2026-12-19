#!/usr/bin/env python3
"""Extended Data Fig. 2d,e: per-taxon SRC and TKP across the ten model seeds."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.latent_figures import load_figures_data, taxonwise_metrics, CLADE_ORDER, MODEL_NAMES
from src.config import project_path

MODEL_COLORS = {"VAE":"#83cbbf", "PHYLTER phylogenetic":"#f6c69b", "PHYLTER residual":"#a3cbe0"}


def draw_dataset(data, dataset, output):
    raw = taxonwise_metrics(data, k=5)
    summary = raw.groupby(["model", "taxon", "clade"], as_index=False).agg(rho=("rho","mean"), tkp=("tkp","mean"), n_seeds=("seed","nunique"))
    if not summary.n_seeds.eq(len(data.seeds)).all():
        raise ValueError("Incomplete taxon-wise seed coverage.")
    panel = "d" if dataset == "rea" else "e"
    fig, axes = plt.subplots(1,2, figsize=(12,4.1), layout="constrained")
    clades = [c for c in CLADE_ORDER if c not in {"neosphenodontia","dibamia"} and c in set(summary.clade)]
    rng = np.random.default_rng(1)
    for ax, metric, label in zip(axes, ("rho","tkp"), ("Taxon-wise Spearman correlation","Tree k-NN preservation (k = 5)")):
        for i, clade in enumerate(clades):
            if i % 2:
                ax.axvspan(i-.5, i+.5,color="#eeeeee", zorder=0)
            for j, (model,color) in enumerate(MODEL_COLORS.items()):
                vals = summary.loc[summary.clade.eq(clade) & summary.model.eq(model), metric].dropna().to_numpy()
                if not len(vals):continue
                x = i + (j-1)*.23
                ax.boxplot([vals],positions=[x],widths=.20,patch_artist=True,showfliers=False,
                           boxprops={"facecolor":color,"edgecolor":"#555555"},medianprops={"color":"#333333"})
                ax.scatter(x+rng.uniform(-.065,.065,len(vals)),vals,s=12,color=color,edgecolor="#333333",linewidth=.4,zorder=3)
        ax.set_xticks(range(len(clades)),[c.capitalize() for c in clades],rotation=35,ha="right")
        ax.set(xlim=(-.5,len(clades)-.5),ylabel=label)
        if metric == "tkp":ax.set_ylim(-.03,1.03)
    axes[0].legend(handles=[Patch(facecolor=color,edgecolor="#555555",label=model) for model,color in MODEL_COLORS.items()],loc="lower left",fontsize=7,frameon=False)
    fig.suptitle(f"{panel}   " + ("Reeder et al. (2015)" if dataset == "rea" else "Simões et al. (2026)"))
    raw.to_csv(output/f"extended_data_figure_2{panel}_taxonwise_by_seed.csv",index=False)
    summary.to_csv(output/f"extended_data_figure_2{panel}_taxonwise_means.csv",index=False)
    for extension in ("svg","pdf","png"):
        fig.savefig(output/f"extended_data_figure_2{panel}.{extension}",dpi=400)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=["rea","sea","both"],default="both")
    parser.add_argument("--config",default="configs/latent_figures.yaml")
    parser.add_argument("--output-dir",type=Path,default=project_path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/extended_data"))
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    for dataset in ("rea","sea") if args.dataset=="both" else (args.dataset,):
        draw_dataset(load_figures_data(dataset,args.config),dataset,args.output_dir)


if __name__=="__main__":main()
