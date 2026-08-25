#!/usr/bin/env python3
"""Create post-hoc figures for archived PHYLTER pseudo-fossil placements.

This script never loads a checkpoint and never reruns model encoding or least-
squares placement.  It uses the saved placements, recreated fold assignments,
and molecular reference tree to express attachment-point error relative to each
outer-backbone diameter and to estimate a length-uniform random-attachment
baseline.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from Bio import Phylo

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.preprocess import patristic_distance
from src.pseudo_fossil import Backbone, Placement, pruned_tree, scaled_tree


# Figure-only taxonomy convention.  This does not alter the archived folds,
# models, morphology, tree, or placement estimates.
LACERTOIDEA_TAXA = {
    "Rhineura_floridana", "Bipes_biporus", "Bipes_canaliculatus",
    "Trogonophis_wiegmanni", "Diplometopon_zarudnyi", "Geocalamus_acutus",
    "Amphisbaena_fuliginosa", "Lacerta_viridis", "Takydromus_sexlineatus",
    "Colobosaura_modesta", "Pholidobolus_montium", "Callopistes_maculatus",
    "Tupinambis_teguixin", "Aspidoscelis_tigris", "Teius_teyou",
}


def _paths(config: dict, args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    pseudo = config["pseudo_fossil"]
    result_root = project_path(pseudo["output_root"])
    placements = Path(args.placements) if args.placements else result_root / "pseudo_fossil_placements.csv"
    fold_dir = Path(args.fold_dir) if args.fold_dir else project_path(pseudo["fold_assignment_dir"])
    tree_path = Path(args.tree) if args.tree else project_path(config["paths"]["tree"])
    output_dir = Path(args.output_dir) if args.output_dir else result_root / "figures"
    return placements, fold_dir, tree_path, output_dir


def _tree_scale(tree_path: Path) -> float:
    """Recover the exact mean-distance scale used by preprocessing."""
    tree = Phylo.read(str(tree_path), "newick")
    tip_names = [str(tip.name) for tip in tree.get_terminals()]
    _, _, _, scale = patristic_distance(tree, tip_names)
    return float(scale)


def _backbone_diameter(backbone: Backbone) -> float:
    leaf_indices = np.asarray(list(backbone.leaves.values()), dtype=int)
    distances = backbone._node_distances[np.ix_(leaf_indices, leaf_indices)]
    return float(np.max(distances))


def _random_attachment_error(
    backbone: Backbone, truth: Placement, draws: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Mean and SD of error from length-uniform random attachment points."""
    lengths = np.asarray([edge[2] for edge in backbone.edges], dtype=float)
    usable = np.flatnonzero(lengths > 1e-12)
    if len(usable) == 0:
        raise ValueError("Cannot sample a random attachment from a zero-length backbone.")
    probabilities = lengths[usable] / lengths[usable].sum()
    edge_indices = rng.choice(usable, size=int(draws), replace=True, p=probabilities)
    positions = rng.random(int(draws)) * lengths[edge_indices]
    errors = np.fromiter(
        (backbone.point_distance(truth, Placement(int(edge), float(position), 0.0, 0.0))
         for edge, position in zip(edge_indices, positions)),
        dtype=float,
        count=int(draws),
    )
    return float(errors.mean()), float(errors.std(ddof=1))


def build_random_baseline(
    placements: pd.DataFrame,
    assignments: pd.DataFrame,
    tree_path: Path,
    random_draws: int,
    random_seed: int,
) -> pd.DataFrame:
    """Calculate diameter and taxon-specific random baseline once per outer test taxon."""
    full_tree = scaled_tree(tree_path, _tree_scale(tree_path))
    rng = np.random.default_rng(int(random_seed))
    rows = []
    for outer_fold, fold_assignments in assignments.groupby("outer_fold", sort=True):
        queries = fold_assignments["taxon"].astype(str).tolist()
        backbone = Backbone(pruned_tree(full_tree, queries))
        diameter = _backbone_diameter(backbone)
        if diameter <= 0:
            raise ValueError(f"Outer fold {outer_fold} has a non-positive backbone diameter.")
        fold_rows = placements.loc[placements["outer_fold"] == outer_fold]
        for taxon, taxon_rows in fold_rows.groupby("taxon", sort=True):
            true_edges = taxon_rows["true_edge"].dropna().astype(int).unique()
            true_positions = taxon_rows["true_position"].dropna().to_numpy(dtype=float)
            if len(true_edges) != 1 or len(true_positions) == 0 or not np.allclose(true_positions, true_positions[0]):
                raise ValueError(f"Stored true placement is not unique for outer={outer_fold}, taxon={taxon}.")
            edge = int(true_edges[0])
            if edge < 0 or edge >= len(backbone.edges):
                raise ValueError(
                    f"Stored true edge {edge} is not valid for reconstructed outer-{outer_fold} backbone. "
                    "Use the same raw tree and fold assignment used for pseudo-fossil placement."
                )
            truth = Placement(edge, float(true_positions[0]), 0.0, 0.0)
            mean_error, sd_error = _random_attachment_error(backbone, truth, random_draws, rng)
            rows.append({
                "outer_fold": int(outer_fold),
                "taxon": str(taxon),
                "backbone_diameter": diameter,
                "random_attachment_error_mean": mean_error,
                "random_attachment_error_sd": sd_error,
                "random_normalized_attachment_error_mean": mean_error / diameter,
            })
    return pd.DataFrame(rows)


def _taxon_condition_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Average nested seed/mask replicates before plotting taxa as units."""
    columns = ["outer_fold", "taxon", "clade", "family", "missing_fraction"]
    return frame.groupby(columns, as_index=False).agg(
        normalized_attachment_point_error=("normalized_attachment_point_error", "mean"),
        attachment_point_error=("attachment_point_error", "mean"),
        random_normalized_attachment_error_mean=("random_normalized_attachment_error_mean", "first"),
        relative_improvement_over_random=("relative_improvement_over_random", "mean"),
    )


def _accuracy_summary(taxon_conditions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for missingness, group in taxon_conditions.groupby("missing_fraction", sort=True):
        error = group["normalized_attachment_point_error"]
        baseline = group["random_normalized_attachment_error_mean"]
        rows.append({
            "missing_fraction": float(missingness),
            "n_taxa": int(len(group)),
            "mean_normalized_attachment_error": float(error.mean()),
            "median_normalized_attachment_error": float(error.median()),
            "p90_normalized_attachment_error": float(error.quantile(0.90)),
            "within_5pct_backbone_diameter": float((error <= 0.05).mean()),
            "within_10pct_backbone_diameter": float((error <= 0.10).mean()),
            "mean_random_normalized_error": float(baseline.mean()),
            "median_random_normalized_error": float(baseline.median()),
            "mean_relative_improvement_over_random": float((1.0 - error / baseline).mean()),
        })
    return pd.DataFrame(rows)


def figure_main(taxon_conditions: pd.DataFrame, output_dir: Path) -> None:
    """Fig. 1: normalized placement error against missingness."""
    fractions = sorted(taxon_conditions["missing_fraction"].unique())
    positions = np.asarray(fractions, dtype=float)
    distributions = [
        taxon_conditions.loc[taxon_conditions["missing_fraction"] == fraction, "normalized_attachment_point_error"].to_numpy()
        for fraction in fractions
    ]
    rng = np.random.default_rng(20260826)

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    boxes = ax.boxplot(
        distributions, positions=positions, widths=0.065, patch_artist=True, showfliers=False,
        medianprops={"color": "#102a43", "linewidth": 1.8},
        boxprops={"edgecolor": "#1f4e79", "linewidth": 1.2},
        whiskerprops={"color": "#1f4e79"}, capprops={"color": "#1f4e79"},
    )
    for box in boxes["boxes"]:
        box.set_facecolor("#7db7d8")
        box.set_alpha(0.90)
    for position, values in zip(positions, distributions):
        jitter = rng.normal(0.0, 0.012, size=len(values))
        ax.scatter(np.full(len(values), position) + jitter, values, s=9, color="#1f4e79", alpha=0.18, linewidths=0)
    ax.set_xlim(-0.07, 1.02)
    ax.set_xticks(np.arange(0.0, 1.01, 0.2), [f"{int(value * 100)}" for value in np.arange(0.0, 1.01, 0.2)])
    ax.set_xlabel("Artificial missingness (%)")
    ax.set_ylabel("Attachment-point error / outer-backbone diameter")
    ax.set_title("Pseudo-fossil placement remains stable under random abrasion")
    ax.text(0.985, 0.02, "Boxes: taxon means across seeds and masks\nPoints: individual taxa", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#374151")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"figure_1_missingness_accuracy.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_random_baseline(taxon_conditions: pd.DataFrame, output_dir: Path) -> None:
    """Fig. 1B: random attachment as a directly comparable box plot."""
    model = taxon_conditions.loc[taxon_conditions["missing_fraction"] == 0.0, "normalized_attachment_point_error"]
    baseline = taxon_conditions.drop_duplicates(["outer_fold", "taxon"])["random_normalized_attachment_error_mean"]
    fig, ax = plt.subplots(figsize=(5.2, 4.8), constrained_layout=True)
    boxes = ax.boxplot([model, baseline], patch_artist=True, showfliers=False,
                       medianprops={"color": "#102a43", "linewidth": 1.8})
    for box, color in zip(boxes["boxes"], ["#7db7d8", "#b8bfc7"]):
        box.set_facecolor(color)
    ax.set(xticklabels=["PHYLTER\n0% missingness", "Length-uniform\nrandom attachment"],
           ylabel="Attachment-point error / outer-backbone diameter",
           title="PHYLTER placement versus a random-attachment baseline")
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"figure_1b_random_baseline.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_taxon_pairs(taxon_conditions: pd.DataFrame, output_dir: Path, label_top: int) -> None:
    """Fig. 2: taxon-specific change from complete to 70% missing data."""
    available = sorted(taxon_conditions["missing_fraction"].unique())
    if 0.0 not in available or 0.7 not in available:
        raise ValueError("The taxon comparison figure requires both 0.0 and 0.7 missingness conditions.")
    pivot = taxon_conditions.pivot(index=["taxon", "clade", "family", "outer_fold"], columns="missing_fraction",
                                   values="normalized_attachment_point_error").reset_index()
    pivot["delta_70_minus_0"] = pivot[0.7] - pivot[0.0]
    clades = sorted(pivot["clade"].unique())
    palette = {clade: plt.get_cmap("tab10")(index % 10) for index, clade in enumerate(clades)}
    maximum = float(np.nanmax(pivot[[0.0, 0.7]].to_numpy())) * 1.06
    fig, ax = plt.subplots(figsize=(6.2, 6.0), constrained_layout=True)
    for clade, group in pivot.groupby("clade", sort=True):
        ax.scatter(group[0.0], group[0.7], s=30, color=palette[clade], alpha=0.78, edgecolor="white", linewidth=0.35,
                   label=clade.replace("_", " "))
    ax.plot([0, maximum], [0, maximum], linestyle="--", color="#4d5358", linewidth=1.1, zorder=0)
    for _, row in pivot.nlargest(int(label_top), "delta_70_minus_0").iterrows():
        ax.annotate(row["taxon"].replace("_", " "), (row[0.0], row[0.7]), xytext=(4, 3), textcoords="offset points", fontsize=7)
    ax.set(xlim=(0, maximum), ylim=(0, maximum), aspect="equal",
           xlabel="Normalized attachment-point error at 0% missingness",
           ylabel="Normalized attachment-point error at 70% missingness",
           title="Taxon-specific sensitivity to random abrasion")
    ax.text(0.98, 0.03, "Above diagonal: worsened at 70% missingness", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#374151")
    ax.legend(title="Clade", frameon=False, bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=7, title_fontsize=8)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"figure_2_taxon_sensitivity.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    pivot.to_csv(output_dir / "pseudo_fossil_taxon_0_vs_70.csv", index=False)


def figure_species_heatmap(taxon_conditions: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fig. 3: species-level difficulty heatmap grouped by display clade."""
    fractions = sorted(taxon_conditions["missing_fraction"].unique())
    species = taxon_conditions.pivot(index=["taxon", "clade"], columns="missing_fraction",
                                     values="normalized_attachment_point_error").reset_index()
    species = species.sort_values(["clade", 0.0, "taxon"]).reset_index(drop=True)
    matrix = species[fractions].to_numpy()
    clade_order = list(dict.fromkeys(species["clade"]))
    colors = {clade: plt.get_cmap("tab20")(index % 20) for index, clade in enumerate(clade_order)}
    fig = plt.figure(figsize=(9.0, max(13.0, 0.16 * len(species) + 2.4)), constrained_layout=True)
    grid = fig.add_gridspec(1, 2, width_ratios=[0.14, 8.0])
    strip, ax = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])
    strip.imshow(np.asarray([[clade_order.index(clade)] for clade in species["clade"]]), aspect="auto",
                 cmap=matplotlib.colors.ListedColormap([colors[c] for c in clade_order]), interpolation="nearest")
    strip.set_axis_off()
    image = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(range(len(fractions)), [f"{int(fraction * 100)}%" for fraction in fractions])
    ax.set_yticks(range(len(species)), [taxon.replace("_", " ") for taxon in species["taxon"]])
    ax.tick_params(axis="y", labelsize=4.6)
    ax.set(xlabel="Artificial missingness", title="Species-level pseudo-fossil placement difficulty")
    changes = np.flatnonzero(species["clade"].to_numpy()[1:] != species["clade"].to_numpy()[:-1]) + 1
    for boundary in changes:
        ax.axhline(boundary - 0.5, color="white", linewidth=1.2)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.5)
    colorbar.set_label("Attachment-point error / outer-backbone diameter")
    handles = [plt.Line2D([0], [0], color=colors[c], linewidth=5, label=c.replace("_", " ")) for c in clade_order]
    ax.legend(handles=handles, title="Clade strip", frameon=False, bbox_to_anchor=(1.27, 1), loc="upper left", fontsize=6, title_fontsize=7)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output_dir / f"figure_3_species_difficulty_heatmap.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    species.to_csv(output_dir / "pseudo_fossil_species_heatmap_values.csv", index=False)
    return species


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pseudo_fossil.yaml")
    parser.add_argument("--placements", help="Saved pseudo_fossil_placements.csv; defaults to the configured output directory.")
    parser.add_argument("--fold-dir", help="Directory containing outer_taxon_assignments.csv.")
    parser.add_argument("--tree", help="Historical molecular Newick tree.")
    parser.add_argument("--output-dir", help="Directory for figures and summaries.")
    parser.add_argument("--random-draws", type=int, default=1000, help="Length-uniform random attachments per true taxon.")
    parser.add_argument("--random-seed", type=int, default=20260826)
    parser.add_argument("--label-top", type=int, default=8, help="Number of largest 70%%-minus-0%% taxon changes to label.")
    args = parser.parse_args()
    if args.random_draws < 10:
        raise ValueError("--random-draws must be at least 10.")
    config = load_config(args.config)
    placements_path, fold_dir, tree_path, output_dir = _paths(config, args)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in (placements_path, fold_dir / "outer_taxon_assignments.csv", tree_path):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")
    placements = pd.read_csv(placements_path)
    required = {"outer_fold", "taxon", "missing_fraction", "attachment_point_error", "true_edge", "true_position"}
    missing = required.difference(placements.columns)
    if missing:
        raise ValueError(f"Placement file is missing columns: {sorted(missing)}")
    assignments = pd.read_csv(fold_dir / "outer_taxon_assignments.csv").rename(columns={"fold": "outer_fold"})
    assignments = assignments[["outer_fold", "taxon", "clade", "family"]].copy()
    found = sorted(set(assignments["taxon"]).intersection(LACERTOIDEA_TAXA))
    assignments.loc[assignments["taxon"].isin(LACERTOIDEA_TAXA), "clade"] = "lacertoidea"
    print(f"Relabelled as Lacertoidea ({len(found)} taxa): {found}")
    random_baseline = build_random_baseline(placements, assignments, tree_path, args.random_draws, args.random_seed)
    frame = placements.merge(assignments, on=["outer_fold", "taxon"], how="left", validate="many_to_one")
    frame = frame.merge(random_baseline, on=["outer_fold", "taxon"], how="left", validate="many_to_one")
    if frame[["clade", "family", "backbone_diameter", "random_attachment_error_mean"]].isna().any().any():
        raise ValueError("Some placement rows could not be linked to an outer-fold taxon or random baseline.")
    frame["normalized_attachment_point_error"] = frame["attachment_point_error"] / frame["backbone_diameter"]
    frame["relative_improvement_over_random"] = 1.0 - frame["attachment_point_error"] / frame["random_attachment_error_mean"]
    taxon_conditions = _taxon_condition_summary(frame)
    accuracy = _accuracy_summary(taxon_conditions)
    frame.to_csv(output_dir / "pseudo_fossil_normalized_placements.csv", index=False)
    random_baseline.to_csv(output_dir / "pseudo_fossil_random_attachment_baseline.csv", index=False)
    taxon_conditions.to_csv(output_dir / "pseudo_fossil_taxon_condition_summary.csv", index=False)
    accuracy.to_csv(output_dir / "pseudo_fossil_normalized_accuracy_summary.csv", index=False)
    figure_main(taxon_conditions, output_dir)
    figure_random_baseline(taxon_conditions, output_dir)
    figure_taxon_pairs(taxon_conditions, output_dir, args.label_top)
    figure_species_heatmap(taxon_conditions, output_dir)
    metadata = {
        "placements": str(placements_path), "fold_dir": str(fold_dir), "tree": str(tree_path),
        "random_draws_per_true_taxon": int(args.random_draws), "random_seed": int(args.random_seed),
        "lacertoidea_display_reassignment": sorted(LACERTOIDEA_TAXA),
        "description": "No model training or placement inference was run; metrics were derived from archived placements.",
    }
    (output_dir / "figure_analysis_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Created figures and summaries in {output_dir}")
    print(accuracy.to_string(index=False))


if __name__ == "__main__":
    main()
