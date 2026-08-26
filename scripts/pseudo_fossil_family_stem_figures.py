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
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from Bio import Phylo


# Display taxonomy only.  It does not alter models, folds, morphology, or
# saved placement estimates.
LACERTOIDEA_TAXA = {
    "Rhineura_floridana", "Bipes_biporus", "Bipes_canaliculatus",
    "Trogonophis_wiegmanni", "Diplometopon_zarudnyi", "Geocalamus_acutus",
    "Amphisbaena_fuliginosa", "Lacerta_viridis", "Takydromus_sexlineatus",
    "Colobosaura_modesta", "Pholidobolus_montium", "Callopistes_maculatus",
    "Tupinambis_teguixin", "Aspidoscelis_tigris", "Teius_teyou",
}


@dataclass(frozen=True)
class Point:
    edge_index: int
    position: float


def read_scaled_tree(path: Path) -> object:
    """Use the same mean-distance scaling convention as preprocessing."""
    tree = Phylo.read(str(path), "newick")
    nodes = list(tree.get_terminals()) + list(tree.get_nonterminals())
    raw = np.asarray(
        [[tree.distance(first, second) for second in nodes] for first in nodes],
        dtype=float,
    )
    scale = float(raw[~np.eye(len(nodes), dtype=bool)].mean() + 1e-8)
    for node in tree.find_clades():
        if node.branch_length is not None:
            node.branch_length = float(node.branch_length) / scale
    return tree


def prune_tree(tree, taxa_to_remove: list[str]) -> object:
    result = deepcopy(tree)
    leaves = {str(node.name): node for node in result.get_terminals()}
    absent = set(map(str, taxa_to_remove)).difference(leaves)
    if absent:
        raise ValueError(f"Taxa absent from Newick tree: {sorted(absent)}")
    for taxon in map(str, taxa_to_remove):
        result.prune(leaves[taxon])
    return result


class Backbone:
    """Tree coordinates compatible with PHYLTER's saved edge numbering."""

    def __init__(self, tree) -> None:
        self.nodes: list[object] = []
        self.node_index: dict[int, int] = {}
        self.edges: list[tuple[int, int, float]] = []
        self._walk(tree.root, None)
        self.distances = self._all_node_distances()
        self.leaves = {
            str(node.name): index
            for index, node in enumerate(self.nodes)
            if node.is_terminal()
        }

    def _walk(self, node, parent: int | None) -> None:
        index = len(self.nodes)
        self.nodes.append(node)
        self.node_index[id(node)] = index
        if parent is not None:
            self.edges.append((parent, index, float(node.branch_length or 0.0)))
        for child in node.clades:
            self._walk(child, index)

    def _all_node_distances(self) -> np.ndarray:
        adjacency = [[] for _ in self.nodes]
        for left, right, length in self.edges:
            adjacency[left].append((right, length))
            adjacency[right].append((left, length))
        result = np.zeros((len(self.nodes), len(self.nodes)), dtype=float)
        for start in range(len(self.nodes)):
            stack = [(start, -1, 0.0)]
            while stack:
                node, parent, distance = stack.pop()
                result[start, node] = distance
                for child, length in adjacency[node]:
                    if child != parent:
                        stack.append((child, node, distance + length))
        return result

    def point_distance(self, first: Point, second: Point) -> float:
        if first.edge_index == second.edge_index:
            return abs(first.position - second.position)
        a0, a1, alen = self.edges[first.edge_index]
        b0, b1, blen = self.edges[second.edge_index]
        a = (first.position, alen - first.position)
        b = (second.position, blen - second.position)
        return float(min(
            a[0] + self.distances[a0, b0] + b[0],
            a[0] + self.distances[a0, b1] + b[1],
            a[1] + self.distances[a1, b0] + b[0],
            a[1] + self.distances[a1, b1] + b[1],
        ))

    def diameter(self) -> float:
        indices = np.asarray(list(self.leaves.values()), dtype=int)
        return float(self.distances[np.ix_(indices, indices)].max())


def make_region(backbone_tree, backbone: Backbone, group: str, labels: dict[str, str]):
    """Crown-plus-stem region for a clade still represented in the backbone."""
    reference = [taxon for taxon in backbone.leaves if labels.get(taxon) == group]
    if not reference:
        return None
    mrca = backbone_tree.common_ancestor(reference)
    descendant_nodes = {backbone.node_index[id(node)] for node in mrca.find_clades()}
    contained = {labels.get(str(node.name)) for node in mrca.get_terminals()}
    if contained != {group}:
        return None
    parent = {
        child: root
        for root, child, _ in backbone.edges
    }
    stem_parent = parent.get(backbone.node_index[id(mrca)])
    if stem_parent is not None:
        descendant_nodes.add(stem_parent)
    descendant_edges = {
        edge_index
        for edge_index, (_, child, _) in enumerate(backbone.edges)
        if child in descendant_nodes
    }
    return {"nodes": descendant_nodes, "edges": descendant_edges}


def point_in_region(point: Point, region, backbone: Backbone, tolerance: float = 1e-8) -> bool:
    left, right, length = backbone.edges[point.edge_index]
    if point.position <= tolerance:
        return left in region["nodes"]
    if length - point.position <= tolerance:
        return right in region["nodes"]
    return point.edge_index in region["edges"]


def medoid(points: list[Point], backbone: Backbone) -> Point:
    """Use an observed true point as the family stem representative."""
    if not points:
        raise ValueError("Cannot find a medoid of zero points.")
    total_distance = [sum(backbone.point_distance(point, other) for other in points) for point in points]
    return points[int(np.argmin(total_distance))]


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, replicates: int) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan
    sampled = rng.choice(values, size=(replicates, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(sampled, 0.025)), float(np.quantile(sampled, 0.975))


def load_placements(paths: list[Path]) -> pd.DataFrame:
    required = {
        "outer_fold", "taxon", "missing_fraction", "seed", "mask_replicate",
        "predicted_edge", "predicted_position", "true_edge", "true_position",
        "attachment_point_error",
    }
    frames = []
    for path in paths:
        current = pd.read_csv(path)
        missing = required.difference(current.columns)
        if missing:
            raise ValueError(f"{path} lacks required columns: {sorted(missing)}")
        frames.append(current)
    result = pd.concat(frames, ignore_index=True)
    identity = ["outer_fold", "taxon", "missing_fraction", "seed", "mask_replicate"]
    duplicate = result.duplicated(identity, keep=False)
    if duplicate.any():
        examples = result.loc[duplicate, identity].head(10).to_dict("records")
        raise ValueError(
            "Placement inputs overlap.  Pass each missingness condition once. "
            f"Examples: {examples}"
        )
    return result


def random_points(backbone: Backbone, draws: int, rng: np.random.Generator) -> list[Point]:
    lengths = np.asarray([length for _, _, length in backbone.edges], dtype=float)
    usable = np.flatnonzero(lengths > 1e-12)
    if not len(usable):
        raise ValueError("Backbone has no positive-length edges for a random baseline.")
    probabilities = lengths[usable] / lengths[usable].sum()
    edges = rng.choice(usable, size=draws, p=probabilities)
    return [Point(int(edge), float(rng.random() * lengths[edge])) for edge in edges]


def choose_family(point: Point, stems: dict[str, Point], backbone: Backbone, tolerance: float = 1e-8) -> set[str]:
    distances = {family: backbone.point_distance(point, stem) for family, stem in stems.items()}
    minimum = min(distances.values())
    return {family for family, distance in distances.items() if distance <= minimum + tolerance}


def posthoc_metrics(placements: pd.DataFrame, assignments: pd.DataFrame, full_tree, random_draws: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Derive nAPE and two recovery outcomes without altering saved placements."""
    merged = placements.merge(
        assignments[["outer_fold", "taxon", "family", "major_clade"]],
        on=["outer_fold", "taxon"], how="left", validate="many_to_one",
    )
    if merged[["family", "major_clade"]].isna().any().any():
        raise ValueError("Some saved placement taxa have no fold-assignment taxonomy.")

    rng = np.random.default_rng(20260826)
    placement_rows, family_sites, baseline_rows = [], [], []
    for fold, fold_assignment in assignments.groupby("outer_fold", sort=True):
        query_taxa = fold_assignment["taxon"].astype(str).tolist()
        tree = prune_tree(full_tree, query_taxa)
        backbone = Backbone(tree)
        diameter = backbone.diameter()
        if diameter <= 0:
            raise ValueError(f"Outer fold {fold} has a non-positive backbone diameter.")
        fold_rows = merged.loc[merged["outer_fold"] == fold].copy()

        # Stored true coordinates were found using only outer-training
        # references.  They therefore represent the true insertion sites on
        # the Family-excluded backbone and need not be recomputed.
        true_points = (
            fold_rows.groupby(["taxon", "family"], as_index=False)
            .agg(true_edge=("true_edge", "first"), true_position=("true_position", "first"))
        )
        per_family = {}
        for family, current in true_points.groupby("family", sort=True):
            points = [Point(int(row.true_edge), float(row.true_position)) for row in current.itertuples()]
            if any(point.edge_index < 0 or point.edge_index >= len(backbone.edges) for point in points):
                raise ValueError(f"Saved true edge is invalid for outer fold {fold}, Family {family}.")
            stem = medoid(points, backbone)
            per_family[str(family)] = stem
            family_sites.append({
                "outer_fold": int(fold), "family": str(family), "n_query_taxa": len(points),
                "stem_edge": stem.edge_index, "stem_position": stem.position,
            })

        major_labels = assignments.set_index("taxon")["major_clade"].astype(str).to_dict()
        major_regions = {
            group: region
            for group in sorted(set(major_labels.values()))
            if (region := make_region(tree, backbone, group, major_labels)) is not None
        }

        # Length-uniform random attachment provides a direct chance comparator
        # for both major-clade and Family-stem classification.
        random_draws_points = random_points(backbone, random_draws, rng)
        for item in true_points.itertuples():
            true_major = str(fold_assignment.loc[fold_assignment["taxon"] == item.taxon, "major_clade"].iloc[0])
            major_region = major_regions.get(true_major)
            random_major = (np.mean([point_in_region(point, major_region, backbone) for point in random_draws_points])
                            if major_region is not None else np.nan)
            random_family = np.mean([
                str(item.family) in choose_family(point, per_family, backbone)
                for point in random_draws_points
            ])
            baseline_rows.append({
                "outer_fold": int(fold), "taxon": str(item.taxon), "family": str(item.family),
                "random_major_clade_accuracy": random_major,
                "random_family_stem_accuracy": random_family,
            })

        for item in fold_rows.itertuples():
            prediction = Point(int(item.predicted_edge), float(item.predicted_position))
            if prediction.edge_index < 0 or prediction.edge_index >= len(backbone.edges):
                raise ValueError(f"Saved predicted edge is invalid for outer fold {fold}, taxon {item.taxon}.")
            region = major_regions.get(str(item.major_clade))
            family_candidates = choose_family(prediction, per_family, backbone)
            placement_rows.append({
                "outer_fold": int(fold), "taxon": str(item.taxon), "family": str(item.family),
                "major_clade": str(item.major_clade), "missing_fraction": float(item.missing_fraction),
                "seed": int(item.seed), "mask_replicate": int(item.mask_replicate),
                "normalized_ape": float(item.attachment_point_error) / diameter,
                "major_clade_recovery": (float(point_in_region(prediction, region, backbone)) if region is not None else np.nan),
                # A tied closest stem is counted as correct when the true Family
                # is among the indistinguishable attachment sites.
                "family_stem_recovery": float(str(item.family) in family_candidates),
                "family_stem_candidate_count": len(family_candidates),
                "backbone_diameter": diameter,
            })

    runs = pd.DataFrame(placement_rows)
    baseline = pd.DataFrame(baseline_rows)
    sites = pd.DataFrame(family_sites)
    runs = runs.merge(baseline, on=["outer_fold", "taxon", "family"], how="left", validate="many_to_one")
    return runs, baseline, sites


def taxon_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Taxa, rather than masks or saved seeds, are the plotted/evaluated units."""
    keys = ["outer_fold", "taxon", "family", "major_clade", "missing_fraction"]
    return runs.groupby(keys, as_index=False).agg(
        normalized_ape=("normalized_ape", "mean"),
        major_clade_recovery=("major_clade_recovery", "mean"),
        family_stem_recovery=("family_stem_recovery", "mean"),
        random_major_clade_accuracy=("random_major_clade_accuracy", "first"),
        random_family_stem_accuracy=("random_family_stem_accuracy", "first"),
    )


def summary_table(taxa: pd.DataFrame, bootstrap_reps: int) -> pd.DataFrame:
    rng = np.random.default_rng(20260826)
    records = []
    metrics = [
        ("Major clade", "major_clade_recovery", "random_major_clade_accuracy"),
        ("Family stem", "family_stem_recovery", "random_family_stem_accuracy"),
    ]
    for missingness, current in taxa.groupby("missing_fraction", sort=True):
        for name, metric, baseline in metrics:
            values = current[metric].to_numpy(dtype=float)
            low, high = bootstrap_ci(values, rng, bootstrap_reps)
            records.append({
                "missingness_percent": int(round(float(missingness) * 100)),
                "metric": name,
                "estimate": float(np.nanmean(values)), "ci_low": low, "ci_high": high,
                "n_taxa": int(np.isfinite(values).sum()),
                "random_baseline": float(np.nanmean(current[baseline].to_numpy(dtype=float))),
            })
    return pd.DataFrame(records)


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


def add_random_nape(taxa: pd.DataFrame, placements: pd.DataFrame, assignments: pd.DataFrame, full_tree, random_draws: int) -> pd.DataFrame:
    """Calculate taxon-specific random nAPE on each historical outer backbone."""
    rng = np.random.default_rng(20260826)
    records = []
    for fold, fold_assignment in assignments.groupby("outer_fold", sort=True):
        tree = prune_tree(full_tree, fold_assignment["taxon"].astype(str).tolist())
        backbone = Backbone(tree)
        diameter = backbone.diameter()
        fold_placements = placements.loc[placements["outer_fold"] == fold]
        points = random_points(backbone, random_draws, rng)
        for taxon, current in fold_placements.groupby("taxon", sort=True):
            truth = Point(int(current["true_edge"].iloc[0]), float(current["true_position"].iloc[0]))
            records.append({
                "outer_fold": int(fold), "taxon": str(taxon),
                "random_normalized_ape": float(np.mean([backbone.point_distance(point, truth) for point in points]) / diameter),
            })
    return taxa.merge(pd.DataFrame(records), on=["outer_fold", "taxon"], how="left", validate="many_to_one")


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
