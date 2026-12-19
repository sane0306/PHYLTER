#!/usr/bin/env python3
"""Train and evaluate PHYLTER using the same fixed tip-label permutations."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from Bio import Phylo

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import load_config, project_path
from src.cv import load_fold_plan
from src.cv_train import evaluate_partition, train_cv_run
from src.preprocess import load_processed_bundle
from src.seed import set_model_seed
from src.train import resolve_device
from src.utils import ensure_dir, save_json
from src.variants import build_variant


def prepare_random_trees(bundle: dict, config: dict, output_dir: Path):
    """Save one whole-tree label assignment per replicate, shared by every fold."""
    taxa = list(map(str, bundle["leaf_names"]))
    original_tree = Phylo.read(str(project_path(config["paths"]["tree"])), "newick")
    terminal_names = [str(tip.name) for tip in original_tree.get_terminals()]
    if len(set(taxa)) != len(taxa) or set(terminal_names) != set(taxa) or len(terminal_names) != len(taxa):
        raise ValueError("The molecular tree and extant training bundle must have identical unique taxa.")
    if bundle["T_leaf"].shape != (len(taxa), len(taxa)):
        raise ValueError("Random-tree comparison requires an extant-only distance matrix.")
    comparison = config["comparison"]
    tree_dir = ensure_dir(output_dir / "random_trees")
    assignment_dir = ensure_dir(output_dir / "permutation_assignments")
    seen = set()
    for tree_id in range(int(comparison["n_tree_permutations"])):
        seed = int(np.random.SeedSequence([int(comparison["permutation_seed"]), tree_id]).generate_state(1)[0])
        permutation = np.random.default_rng(seed).permutation(len(taxa))
        key = tuple(permutation.tolist())
        if key in seen or key == tuple(range(len(taxa))):
            raise ValueError("Duplicate or identity tip-label permutation; choose another permutation seed.")
        seen.add(key)
        assigned_tips = [taxa[i] for i in permutation]
        assignment = pd.DataFrame({"permutation_id": tree_id, "permutation_seed": seed,
                                   "taxon": taxa, "assigned_tree_tip_taxon": assigned_tips})
        assignment_path = assignment_dir / f"tree_{tree_id:03d}.csv"
        if assignment_path.exists() and not pd.read_csv(assignment_path).equals(assignment):
            raise ValueError(f"Existing permutation differs: {assignment_path}. Use a new output directory.")
        assignment.to_csv(assignment_path, index=False)
        rename = dict(zip(assigned_tips, taxa))
        tree = deepcopy(original_tree)
        for tip in tree.get_terminals():
            tip.name = rename[str(tip.name)]
        tree_path = tree_dir / f"tree_{tree_id:03d}.newick"
        Phylo.write(tree, str(tree_path), "newick", format_branch_length="%0.17g")
        indices = torch.tensor(permutation.tolist(), dtype=torch.long)
        random_bundle = dict(bundle)
        random_bundle["T_leaf"] = bundle["T_leaf"].index_select(0, indices).index_select(1, indices)
        yield tree_id, seed, tree_path, random_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/outer_comparison_fixed.yaml")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Generate the fixed trees without training.")
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    output_dir = ensure_dir(project_path(config["paths"]["cv_output_root"]) / "outer_random_tree")
    trees = list(prepare_random_trees(bundle, config, output_dir))
    save_json(output_dir / "manifest.json", {
        "purpose": "whole-tree tip-label permutation comparison", "n_tree_permutations": len(trees),
        "permutation_seed": config["comparison"]["permutation_seed"],
        "model_seed": config["comparison"]["random_tree_model_seed"],
        "outer_folds": config["cv"]["outer_folds"],
        "training_tree": "permuted full molecular tree", "evaluation_tree": "same permuted tree for train and test",
    })
    print(f"Prepared {len(trees)} randomized molecular trees in {output_dir}")
    if args.prepare_only:
        return
    outer, _ = load_fold_plan(project_path(config["cv"]["fold_assignment_dir"]), bundle["leaf_names"])
    result_path = output_dir / "outer_test_all_runs.csv"
    existing = pd.read_csv(result_path) if args.resume and result_path.exists() else pd.DataFrame()
    if not existing.empty and ("evaluation_tree" not in existing or not existing["evaluation_tree"].eq("same_randomized_tree").all()):
        raise ValueError("Results from the earlier reference-tree evaluation cannot be resumed here.")
    rows = existing.to_dict("records")
    completed = {(int(r.permutation_id), int(r.outer_fold), str(r.partition)) for r in existing.itertuples()}
    device = resolve_device(config["cv_training"]["device"])
    model_seed = int(config["comparison"]["random_tree_model_seed"])
    for tree_id, perm_seed, tree_path, random_bundle in trees:
        for fold in range(outer.n_splits):
            if all((tree_id, fold, part) in completed for part in ("train", "test")):
                continue
            rows = [row for row in rows if not (int(row["permutation_id"]) == tree_id and int(row["outer_fold"]) == fold)]
            train_indices, test_indices = outer.fold_indices(fold)
            set_model_seed(model_seed)
            model = build_variant("phylter", bundle["cardinals"], config["model"]).to(device)
            run_dir = output_dir / "permuted_tree" / f"permutation_{tree_id:03d}" / f"outer{fold}" / f"seed{model_seed}"
            run_config = {**config, "random_tree_id": tree_id, "random_tree_file": str(tree_path),
                          "permutation_seed": perm_seed, "evaluation_tree": "same_randomized_tree"}
            train_cv_run(model, random_bundle, train_indices, test_indices, "phylter", run_config,
                         float(config["cv_final"]["eta_max"]), run_dir, device,
                         persist=True, evaluate_during_training=False)
            for partition, indices in (("train", train_indices), ("test", test_indices)):
                metrics = evaluate_partition(model, random_bundle, indices, config["evaluation"], device)
                rows.append({"condition": "permuted_tree", "permutation_id": tree_id,
                             "permutation_seed": perm_seed, "outer_fold": fold, "model_seed": model_seed,
                             "partition": partition, "variant": "phylter", "eta_max": float(config["cv_final"]["eta_max"]),
                             "evaluation_tree": "same_randomized_tree", "rho_tree_primary": metrics["rho_phylo"],
                             "knn_tree_primary": metrics[f"knn_tree_k{config['evaluation']['knn_k']}_phylo"], **metrics})
            pd.DataFrame(rows).to_csv(result_path, index=False)
            print(f"Completed randomized tree {tree_id + 1}/{len(trees)}, outer fold {fold}", flush=True)
    frame = pd.DataFrame(rows)
    replicate = frame.groupby(["condition", "permutation_id", "partition"], as_index=False).agg(
        n_outer_folds=("outer_fold", "nunique"), recon_mean=("recon", "mean"),
        recon_accuracy_mean=("recon_accuracy", "mean"), rho_tree_primary_mean=("rho_tree_primary", "mean"),
        knn_tree_primary_mean=("knn_tree_primary", "mean"))
    replicate.to_csv(output_dir / "outer_train_test_replicate_means.csv", index=False)
    replicate.loc[replicate["partition"].eq("test")].to_csv(output_dir / "outer_test_replicate_means.csv", index=False)


if __name__ == "__main__":
    main()
