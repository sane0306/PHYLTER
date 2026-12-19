#!/usr/bin/env python3
"""Create the two primary PHYLTER pseudo-fossil figures post hoc.

The script never retrains PHYLTER and never recomputes a placement.  It uses
the archived placement rows, their stored true attachment coordinates, the
historical fold assignment, and the molecular Newick tree.

Figure 1
    Taxon-level normalized attachment-point error (nAPE) under artificial
    missingness, with a length-uniform random-attachment comparator.

Figure 2
    (a) major-clade recovery and (b) family-stem recovery.  A family-stem is
    the point where a Family that was entirely absent from an outer-fold
    backbone would attach to that backbone.  Thus Family-stem accuracy asks
    whether a pseudo-fossil was assigned nearest to its own Family's true
    insertion site among the withheld Families in that outer fold.

Input placement files may be passed more than once.  This permits combining
the historical 0/40/60/70% run and an additional 10/20/30/50% run without
changing either archived result directory.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pseudo_fossil_recovery import (
    load_placements, read_scaled_tree, posthoc_metrics, taxon_summary,
    summary_table, add_random_nape,
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


# Display taxonomy only.  It does not alter models, folds, morphology, or
# saved placement estimates.
LACERTOIDEA_TAXA = {
    "Rhineura_floridana", "Bipes_biporus", "Bipes_canaliculatus",
    "Trogonophis_wiegmanni", "Diplometopon_zarudnyi", "Geocalamus_acutus",
    "Amphisbaena_fuliginosa", "Lacerta_viridis", "Takydromus_sexlineatus",
    "Colobosaura_modesta", "Pholidobolus_montium", "Callopistes_maculatus",
    "Tupinambis_teguixin", "Aspidoscelis_tigris", "Teius_teyou",
}


def half_violin(axis, values, position, width, color):
    """A compact left-facing half violin for a raincloud-style plot."""
    violin = axis.violinplot([values], positions=[position], widths=width, showextrema=False)
    body = violin["bodies"][0]
    path = body.get_paths()[0]
    vertices = path.vertices
    vertices[:, 0] = np.minimum(vertices[:, 0], position)
    body.set_facecolor(color)
    body.set_edgecolor("none")
    body.set_alpha(0.42)


def figure_1(taxa: pd.DataFrame, output_dir: Path) -> None:
    """Taxon-level nAPE distribution with a random-placement comparator."""
    fractions = sorted(taxa["missing_fraction"].unique())
    labels = [f"{int(round(value * 100))}%" for value in fractions] + ["Random\nplacement"]
    positions = np.arange(len(labels), dtype=float)
    values = [
        taxa.loc[taxa["missing_fraction"] == fraction, "normalized_ape"].to_numpy(dtype=float)
        for fraction in fractions
    ]
    random_values = taxa.drop_duplicates(["outer_fold", "taxon"])["random_major_clade_accuracy"]
    # nAPE random values are reconstructed from saved true attachment points
    # below; stored in a dedicated taxon column to keep the summary explicit.
    random_nape = taxa.drop_duplicates(["outer_fold", "taxon"])["random_normalized_ape"]
    values.append(random_nape.to_numpy(dtype=float))

    fig, axis = plt.subplots(figsize=(8.4, 5.1), constrained_layout=True)
    rng = np.random.default_rng(20260826)
    for index, current in enumerate(values):
        color = "#76a9c6" if index < len(fractions) else "#aeb7c1"
        half_violin(axis, current, positions[index], 0.72, color)
        box = axis.boxplot(
            [current], positions=[positions[index]], widths=0.18, patch_artist=True,
            showfliers=False, medianprops={"color": "#152536", "linewidth": 1.7},
            boxprops={"edgecolor": "#152536", "linewidth": 1.0},
            whiskerprops={"color": "#152536", "linewidth": 1.0}, capprops={"color": "#152536", "linewidth": 1.0},
        )
        box["boxes"][0].set_facecolor("#fbfbfb")
        jitter = rng.uniform(0.09, 0.31, size=len(current))
        axis.scatter(positions[index] + jitter, current, s=10, color=("#2f6d94" if index < len(fractions) else "#626b73"),
                     alpha=0.25, linewidths=0, zorder=3)

    separator = len(fractions) - 0.5
    axis.axvline(separator, color="#b7c0c8", linestyle="--", linewidth=0.9)
    axis.set(
        xlim=(-0.75, len(labels) - 0.20), xticks=positions, xticklabels=labels,
        xlabel="Artificial missingness", ylabel="Normalized attachment-point error (APE / backbone diameter)",
        title="Pseudo-fossil placement accuracy under random morphological abrasion",
    )
    axis.text(0.015, 0.97, "Half violins and boxes: taxon means across saved seeds and masks\nPoints: individual taxa",
              transform=axis.transAxes, ha="left", va="top", fontsize=8, color="#364152")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#e0e5e9", linewidth=0.7)
    axis.set_axisbelow(True)
    for extension in ("svg", "png", "pdf"):
        fig.savefig(output_dir / f"figure_1_normalized_ape_raincloud.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def figure_2(summary: pd.DataFrame, output_dir: Path) -> None:
    """Major-clade and Family-stem accuracy, each with its own chance line."""
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.25), sharex=True, sharey=True, constrained_layout=True)
    specs = [
        ("Major clade", "#1978b5", "Major-clade recovery"),
        ("Family stem", "#7a3e9d", "Family-stem recovery"),
    ]
    for axis, (metric, color, title) in zip(axes, specs):
        current = summary.loc[summary["metric"] == metric].sort_values("missingness_percent")
        axis.fill_between(current["missingness_percent"], current["ci_low"], current["ci_high"], color=color, alpha=0.17, linewidth=0)
        axis.plot(current["missingness_percent"], current["estimate"], color=color, marker="o", markersize=4.8, linewidth=2.0,
                  label="PHYLTER")
        axis.plot(current["missingness_percent"], current["random_baseline"], color="#66727d", linestyle="--", linewidth=1.1,
                  label="Length-uniform random attachment")
        axis.set(title=title, xlim=(-2, 72), ylim=(0, 1.02), xlabel="Artificial missingness (%)")
        axis.set_xticks(range(0, 71, 10))
        axis.set_yticks(np.arange(0, 1.01, 0.2), [f"{int(value * 100)}%" for value in np.arange(0, 1.01, 0.2)])
        axis.grid(axis="y", color="#d9dfe4", linewidth=0.75)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(frameon=False, fontsize=7.3, loc="lower left")
    axes[0].set_ylabel("Taxon-weighted recovery accuracy")
    axes[0].text(-0.13, 1.03, "a", transform=axes[0].transAxes, fontsize=16, fontweight="bold")
    axes[1].text(-0.13, 1.03, "b", transform=axes[1].transAxes, fontsize=16, fontweight="bold")
    for extension in ("svg", "png", "pdf"):
        fig.savefig(output_dir / f"figure_2_hierarchical_recovery.{extension}", dpi=600, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--placements", type=Path, action="append", required=True,
                        help="Saved pseudo_fossil_placements.csv. Supply once per non-overlapping result directory.")
    parser.add_argument("--fold-assignments", type=Path, required=True,
                        help="Historical outer_taxon_assignments.csv.")
    parser.add_argument("--tree", type=Path, required=True, help="Historical full molecular Newick tree.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--random-draws", type=int, default=2000)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    args = parser.parse_args()
    if args.random_draws < 100:
        raise ValueError("--random-draws must be at least 100.")
    if args.bootstrap_reps < 500:
        raise ValueError("--bootstrap-reps must be at least 500.")

    for path in [*args.placements, args.fold_assignments, args.tree]:
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    placements = load_placements(args.placements)
    assignments = pd.read_csv(args.fold_assignments).rename(columns={"fold": "outer_fold"})
    required_assignment = {"outer_fold", "taxon", "family", "clade"}
    missing_assignment = required_assignment.difference(assignments.columns)
    if missing_assignment:
        raise ValueError(f"Fold assignment lacks columns: {sorted(missing_assignment)}")
    assignments = assignments[["outer_fold", "taxon", "family", "clade"]].copy()
    assignments["major_clade"] = assignments["clade"].astype(str)
    assignments.loc[assignments["taxon"].isin(LACERTOIDEA_TAXA), "major_clade"] = "lacertoidea"
    full_tree = read_scaled_tree(args.tree)

    runs, baseline, sites = posthoc_metrics(placements, assignments, full_tree, args.random_draws)
    taxa = taxon_summary(runs)
    taxa = add_random_nape(taxa, placements, assignments, full_tree, args.random_draws)
    summary = summary_table(taxa, args.bootstrap_reps)

    runs.to_csv(args.output_dir / "family_stem_recovery_runs.csv", index=False)
    taxa.to_csv(args.output_dir / "taxon_family_stem_recovery.csv", index=False)
    baseline.to_csv(args.output_dir / "family_stem_random_baselines.csv", index=False)
    sites.to_csv(args.output_dir / "family_stem_sites.csv", index=False)
    summary.to_csv(args.output_dir / "hierarchical_recovery_summary.csv", index=False)
    figure_1(taxa, args.output_dir)
    figure_2(summary, args.output_dir)
    print(summary.round(3).to_string(index=False))
    print(f"Created post-hoc Figure 1 and Figure 2 in {args.output_dir}")


if __name__ == "__main__":
    main()
