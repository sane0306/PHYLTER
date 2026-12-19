#!/usr/bin/env python3
"""Reproduce the manuscript's five-panel model-performance figure from saved results."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config, project_path
from experiments.pseudo_fossil.evaluate import recovery_inputs, input_hashes
from src.utils import load_json

PARTITION_COLORS = {"train": "#e85b59", "test": "#72cbd3"}
METRICS = {"a": "Spearman correlation (ρ)", "b": "Tree k-NN preservation (k = 10)",
           "c": "Reconstruction accuracy"}
GROUPS = {"a": ["PHYLTER z", "PHYLTER y", "VAE", "Random tree"],
          "b": ["PHYLTER z", "PHYLTER y", "VAE", "Random tree"],
          "c": ["PHYLTER", "VAE", "Random tree"]}


def _require_runs(frame, group_keys, expected_groups, label):
    keys = frame[group_keys]
    if keys.duplicated().any():
        raise ValueError(f"{label} contains duplicate run/partition results.")
    actual = set(keys.itertuples(index=False, name=None))
    if actual != expected_groups:
        raise ValueError(f"{label} is incomplete or contains unexpected runs: expected {len(expected_groups)}, found {len(actual)}.")


def aggregate_comparison(phylter, vae, random_tree, cv_config, comparison_config):
    """Compute the five fold means or twenty tree means shown in panels a–c."""
    n_folds = int(cv_config["cv"]["outer_folds"])
    comparison = comparison_config["comparison"]
    seeds = list(map(int, cv_config["cv_training"]["model_seeds"]))
    vae_seeds = list(map(int, comparison["standard_model_seeds"]))
    if seeds != vae_seeds:
        raise ValueError("PHYLTER and Standard VAE must use the same four model seeds.")
    k = int(cv_config["evaluation"]["knn_k"])
    if k != 10 or comparison_config["evaluation"]["knn_k"] != k:
        raise ValueError("Figure 2 requires k=10 for all models.")
    partitions = list(PARTITION_COLORS)
    expected = {(fold, seed, part) for fold in range(n_folds) for seed in seeds for part in partitions}
    phylter = phylter.loc[phylter["seed"].isin(seeds)].copy()
    _require_runs(phylter, ["outer_fold", "seed", "partition"], expected, "PHYLTER")
    _require_runs(vae, ["outer_fold", "model_seed", "partition"], expected, "Standard VAE")
    random_tree = random_tree.loc[random_tree["condition"].eq("permuted_tree")].copy()
    if not random_tree["evaluation_tree"].eq("same_randomized_tree").all():
        raise ValueError("Random tree results must use their corresponding randomized teacher trees.")
    tree_ids = range(int(comparison["n_tree_permutations"]))
    random_expected = {(tree_id, fold, part) for tree_id in tree_ids for fold in range(n_folds) for part in partitions}
    _require_runs(random_tree, ["permutation_id", "outer_fold", "partition"], random_expected, "Random tree")
    if not random_tree["model_seed"].eq(int(comparison["random_tree_model_seed"])).all():
        raise ValueError("Random tree runs do not use the fixed model seed.")
    rows = []
    for frame, group, unit, columns in [
        (phylter, "PHYLTER z", "outer_fold", {"a": "rho_phylo", "b": f"knn_tree_k{k}_phylo"}),
        (phylter, "PHYLTER y", "outer_fold", {"a": "rho_resid", "b": f"knn_tree_k{k}_resid"}),
        (phylter, "PHYLTER", "outer_fold", {"c": "recon_accuracy"}),
        (vae, "VAE", "outer_fold", {"a": "rho_full", "b": f"knn_tree_k{k}_full", "c": "recon_accuracy"}),
        (random_tree, "Random tree", "permutation_id", {"a": "rho_phylo", "b": f"knn_tree_k{k}_phylo", "c": "recon_accuracy"}),
    ]:
        for panel, metric in columns.items():
            if not np.isfinite(frame[metric]).all():
                raise ValueError(f"Non-finite values in {group}, {metric}.")
            means = frame.groupby([unit, "partition"], as_index=False)[metric].mean()
            for row in means.itertuples(index=False, name=None):
                rows.append({"panel": panel, "group": group, "unit_type": unit, "unit": row[0],
                             "partition": row[1], "value": row[2]})
    return pd.DataFrame(rows)



def _box(ax, values, position, width, color):
    ax.boxplot([values], positions=[position], widths=width, patch_artist=True, showfliers=False,
               boxprops={"facecolor": color, "edgecolor": "#333333", "linewidth": 0.7},
               whiskerprops={"color": "#333333", "linewidth": 0.7},
               capprops={"color": "#333333", "linewidth": 0.7},
               medianprops={"color": "#333333", "linewidth": 1.1})


def _comparison_panel(ax, data, panel, rng):
    groups = GROUPS[panel]
    for i, group in enumerate(groups):
        for j, (partition, color) in enumerate(PARTITION_COLORS.items()):
            values = data.loc[data["panel"].eq(panel) & data["group"].eq(group) & data["partition"].eq(partition), "value"].to_numpy()
            pos = i + (-0.17 if j == 0 else 0.17)
            _box(ax, values, pos, 0.25, color)
            ax.scatter(pos + rng.uniform(-0.055, 0.055, len(values)), values, s=13, c=color,
                       edgecolors="#262626", linewidths=0.45, zorder=3)
    labels = {"PHYLTER z": "PHYLTER\n$z$", "PHYLTER y": "PHYLTER\n$y$", "Random tree": "PHYLTER\n(randomized tree)"}
    ax.set_xticks(range(len(groups)), [labels.get(group, group) for group in groups])
    ax.set_xlim(-0.5, len(groups)-0.5)
    ax.set_ylabel(METRICS[panel])
    ax.legend(handles=[Patch(facecolor=color, edgecolor="#333333", label=label.capitalize())
                       for label, color in PARTITION_COLORS.items()], frameon=False, loc="best", fontsize=7)


def _missingness_axis(ax, fractions):
    ticks = [int(round(100*fraction)) for fraction in fractions]
    ax.set_xticks(ticks, ["0*" if tick == 0 else str(tick) for tick in ticks])
    ax.set_xlim(min(ticks)-5, max(ticks)+5)
    ax.set_xlabel("Missingness (%)")


def render_figure(comparison, taxa, recovery, output_dir):
    """Render a–e from the auditable per-point source data."""
    plt.rcParams.update({"font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(11.2, 6.7), layout="constrained")
    grid = fig.add_gridspec(2, 6, height_ratios=[1, 1.2])
    axes = [fig.add_subplot(grid[0, i:i+2]) for i in (0, 2, 4)]
    axes.extend([fig.add_subplot(grid[1, :3]), fig.add_subplot(grid[1, 3:])])
    rng = np.random.default_rng(42)
    for panel, ax in zip("abc", axes[:3]):
        _comparison_panel(ax, comparison, panel, rng)
    fractions = sorted(taxa["missing_fraction"].unique())
    ax = axes[3]
    for fraction in fractions:
        pos = int(round(fraction*100))
        values = taxa.loc[taxa["missing_fraction"].eq(fraction), "normalized_ape"].to_numpy()
        values = values[np.isfinite(values)]
        if len(values) > 1 and np.ptp(values) > 0:
            violin = ax.violinplot([values], positions=[pos], widths=7, showextrema=False)
            body = violin["bodies"][0]
            vertices = body.get_paths()[0].vertices
            vertices[:, 0] = np.minimum(vertices[:, 0], pos)
            body.set_facecolor("#76a9c6"); body.set_edgecolor("none"); body.set_alpha(0.45)
        _box(ax, values, pos, 1.6, "#ffffff")
        ax.scatter(pos+rng.uniform(0.7, 3.1, len(values)), values, s=9, color="#6da7c7", alpha=0.55, linewidth=0)
    _missingness_axis(ax, fractions)
    ax.set_ylabel("Normalized APE")
    ax.set_ylim(bottom=0)
    ax.scatter([], [], color="#6da7c7", s=12, label="Species")
    ax.legend(frameon=False, loc="upper right")
    ax = axes[4]
    for metric, label, color in [("Major clade", "Higher taxonomic group", "#287db5"),
                                 ("Family stem", "Family-stem", "#7845ae")]:
        rows = recovery.loc[recovery["metric"].eq(metric)].sort_values("missingness_percent")
        x = rows["missingness_percent"].to_numpy(dtype=float)
        ax.plot(x, rows["estimate"].to_numpy(dtype=float), "o-", color=color, markersize=3.5, linewidth=1, label=label)
        ax.fill_between(x, rows["ci_low"].to_numpy(dtype=float), rows["ci_high"].to_numpy(dtype=float), color=color, alpha=0.2, linewidth=0)
    _missingness_axis(ax, fractions)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Taxon recovery accuracy")
    ax.legend(loc="lower left", frameon=False)
    for panel, ax in zip("abcde", axes):
        ax.text(-0.13, 1.03, panel, transform=ax.transAxes, fontweight="bold", fontsize=11, va="bottom")
        ax.tick_params(direction="out", length=3, width=0.65)
        for spine in ax.spines.values():
            spine.set_linewidth(0.65)
    fig.supxlabel("* 0%: no additional masking; positive percentages: target total missingness.", fontsize=7)
    for extension in ("svg", "pdf", "png"):
        fig.savefig(output_dir / f"figure_2.{extension}", dpi=600)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-config", default="configs/cv.yaml")
    parser.add_argument("--comparison-config", default="configs/outer_comparison_fixed.yaml")
    parser.add_argument("--pseudo-config", default="configs/pseudo_fossil.yaml")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    cv = load_config(args.cv_config); comparison = load_config(args.comparison_config); pseudo = load_config(args.pseudo_config)
    cv_root = project_path(cv["paths"]["cv_output_root"])
    comparison_root = project_path(comparison["paths"]["cv_output_root"])
    pseudo_root = project_path(pseudo["pseudo_fossil"]["output_root"])
    output = args.output_dir or cv_root.parent / "figures" / "main" / "figure_2"
    output.mkdir(parents=True, exist_ok=True)
    points = aggregate_comparison(pd.read_csv(cv_root / "outer_evaluation" / "outer_train_test_all_runs.csv"),
                                  pd.read_csv(comparison_root / "outer_standard_vae" / "outer_test_all_runs.csv"),
                                  pd.read_csv(comparison_root / "outer_random_tree" / "outer_test_all_runs.csv"), cv, comparison)
    recovery = pseudo_root / "recovery"
    manifest = load_json(recovery / "manifest.json")
    if manifest["inputs_sha256"] != input_hashes(recovery_inputs(pseudo)):
        raise ValueError("Pseudo-fossil inputs changed. Rerun experiments/pseudo_fossil/evaluate.py.")
    runs = pd.read_csv(recovery / "runs.csv")
    taxa = pd.read_csv(recovery / "taxon_means.csv")
    summary = pd.read_csv(recovery / "recovery_summary.csv")
    stems = pd.read_csv(recovery / "family_stems.csv")
    random_baseline = pd.read_csv(recovery / "random_placement_baseline.csv")
    expected_fractions = {0.0, *map(float, pseudo["pseudo_fossil"]["missing_fractions"])}
    if set(taxa["missing_fraction"]) != expected_fractions:
        raise ValueError("Missingness results must match the configured baseline and targets.")
    points.to_csv(output / "figure_2_abc_points.csv", index=False)
    runs.to_csv(output / "figure_2_de_runs.csv", index=False)
    taxa.to_csv(output / "figure_2_de_taxon_means.csv", index=False)
    summary.to_csv(output / "figure_2e_recovery_summary.csv", index=False)
    stems.to_csv(output / "figure_2_family_stems.csv", index=False)
    random_baseline.to_csv(output / "figure_2_random_placement_baseline.csv", index=False)
    render_figure(points, taxa, summary, output)
    print(f"Saved Figure 2 and source data to {output}")


if __name__ == "__main__":
    main()
