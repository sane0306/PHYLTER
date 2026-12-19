"""Shared normalized APE and taxonomic recovery metrics for simulated fossils."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from Bio import Phylo
from .pseudo_fossil import Backbone, Placement, pruned_tree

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
    # Compute crown and incoming stem edges before adding the stem-parent
    # vertex. Its own incoming edge lies outside the clade.
    descendant_edges = {
        edge_index
        for edge_index, (_, child, _) in enumerate(backbone.edges)
        if child in descendant_nodes
    }
    if stem_parent is not None:
        descendant_nodes.add(stem_parent)
    return {"nodes": descendant_nodes, "edges": descendant_edges}


def point_in_region(point: Placement, region, backbone: Backbone, tolerance: float = 1e-8) -> bool:
    left, right, length = backbone.edges[point.edge_index]
    if point.position_from_first <= tolerance:
        return left in region["nodes"]
    if length - point.position_from_first <= tolerance:
        return right in region["nodes"]
    return point.edge_index in region["edges"]


def medoid(points: list[Placement], backbone: Backbone) -> Placement:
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


def random_points(backbone: Backbone, draws: int, rng: np.random.Generator) -> list[Placement]:
    lengths = np.asarray([length for _, _, length in backbone.edges], dtype=float)
    usable = np.flatnonzero(lengths > 1e-12)
    if not len(usable):
        raise ValueError("Backbone has no positive-length edges for a random baseline.")
    probabilities = lengths[usable] / lengths[usable].sum()
    edges = rng.choice(usable, size=draws, p=probabilities)
    return [Placement(int(edge), float(rng.random() * lengths[edge])) for edge in edges]


def choose_family(point: Placement, stems: dict[str, Placement], backbone: Backbone, tolerance: float = 1e-8) -> set[str]:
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
        tree = pruned_tree(full_tree, query_taxa)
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
        if set(true_points["taxon"]) != set(query_taxa):
            raise ValueError(f"Fold {fold} must include true attachment points for all held-out taxa; include the unmasked baseline.")
        per_family = {}
        for family, current in true_points.groupby("family", sort=True):
            points = [Placement(int(row.true_edge), float(row.true_position)) for row in current.itertuples()]
            if any(point.edge_index < 0 or point.edge_index >= len(backbone.edges) for point in points):
                raise ValueError(f"Saved true edge is invalid for outer fold {fold}, Family {family}.")
            stem = medoid(points, backbone)
            per_family[str(family)] = stem
            family_sites.append({
                "outer_fold": int(fold), "family": str(family), "n_query_taxa": len(points),
                "stem_edge": stem.edge_index, "stem_position": stem.position_from_first,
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
            prediction = Placement(int(item.predicted_edge), float(item.predicted_position))
            if prediction.edge_index < 0 or prediction.edge_index >= len(backbone.edges):
                raise ValueError(f"Saved predicted edge is invalid for outer fold {fold}, taxon {item.taxon}.")
            truth = Placement(int(item.true_edge), float(item.true_position))
            raw_ape = backbone.point_distance(prediction, truth)
            if not np.isclose(raw_ape, float(item.attachment_point_error), rtol=1e-5, atol=1e-7):
                raise ValueError(f"Saved APE does not match reconstructed backbone in fold {fold}, taxon {item.taxon}.")
            region = major_regions.get(str(item.major_clade))
            family_candidates = choose_family(prediction, per_family, backbone)
            placement_rows.append({
                "outer_fold": int(fold), "taxon": str(item.taxon), "family": str(item.family),
                "major_clade": str(item.major_clade), "missing_fraction": float(item.missing_fraction),
                "seed": int(item.seed), "mask_replicate": int(item.mask_replicate),
                "normalized_ape": raw_ape / diameter,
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


def add_random_nape(taxa: pd.DataFrame, placements: pd.DataFrame, assignments: pd.DataFrame, full_tree, random_draws: int) -> pd.DataFrame:
    """Calculate taxon-specific random nAPE on each historical outer backbone."""
    rng = np.random.default_rng(20260826)
    records = []
    for fold, fold_assignment in assignments.groupby("outer_fold", sort=True):
        tree = pruned_tree(full_tree, fold_assignment["taxon"].astype(str).tolist())
        backbone = Backbone(tree)
        diameter = backbone.diameter()
        fold_placements = placements.loc[placements["outer_fold"] == fold]
        points = random_points(backbone, random_draws, rng)
        for taxon, current in fold_placements.groupby("taxon", sort=True):
            truth = Placement(int(current["true_edge"].iloc[0]), float(current["true_position"].iloc[0]))
            records.append({
                "outer_fold": int(fold), "taxon": str(taxon),
                "random_normalized_ape": float(np.mean([backbone.point_distance(point, truth) for point in points]) / diameter),
            })
    return taxa.merge(pd.DataFrame(records), on=["outer_fold", "taxon"], how="left", validate="many_to_one")



def validate_pseudo_runs(placements, bundle, assignments, config):
    """Check the expected eligible taxa, mask counts and attained missingness."""
    pseudo = config["pseudo_fossil"]
    seeds = list(map(int, pseudo["model_seeds"]))
    fractions = list(map(float, pseudo["missing_fractions"]))
    n_traits = int(bundle["ymask"].shape[1])
    original_counts = bundle["ymask"].sum(dim=1).tolist()
    n_missing = {str(taxon): n_traits - int(count) for taxon, count in zip(bundle["leaf_names"], original_counts)}
    expected = set()
    for row in assignments.itertuples():
        missing = n_missing[str(row.taxon)]
        for seed in seeds:
            expected.add((int(row.outer_fold), str(row.taxon), seed, 0.0, 0))
            for fraction in fractions:
                if missing / n_traits <= fraction:
                    expected.update((int(row.outer_fold), str(row.taxon), seed, fraction, replicate)
                                    for replicate in range(int(pseudo["mask_replicates"])))
    keys = placements[["outer_fold", "taxon", "seed", "missing_fraction", "mask_replicate"]]
    if keys.duplicated().any() or set(keys.itertuples(index=False, name=None)) != expected:
        raise ValueError("Simulated-fossil results do not match the eligible taxa, seeds and mask replicates.")
    original = placements["taxon"].map(n_missing).to_numpy(dtype=float) / n_traits
    target = placements["missing_fraction"].to_numpy(dtype=float)
    attained = np.where(target == 0, original, np.rint(target * n_traits) / n_traits)
    if not np.allclose(placements["original_missing_fraction"], original) or not np.allclose(placements["actual_missing_fraction"], attained):
        raise ValueError("Recorded original or attained missingness is inconsistent with the morphology matrix.")


