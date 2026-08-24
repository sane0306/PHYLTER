#!/usr/bin/env python3
"""Outer-test random-label tree permutation test for the fixed PHYLTER model."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.cv import load_fold_plan
from src.cv_train import evaluate_partition, train_cv_run
from src.preprocess import load_processed_bundle
from src.seed import set_model_seed
from src.train import resolve_device
from src.utils import ensure_dir, save_json
from src.variants import build_variant


def _primary_metrics(metrics: dict) -> dict[str, float]:
    return {
        "rho_tree_primary": metrics["rho_phylo"],
        "knn_tree_primary": metrics["knn_tree_k10_phylo"],
    }


def _permuted_training_bundle(bundle: dict, train_indices: np.ndarray, permutation: np.ndarray) -> dict:
    """Replace only the training-by-training block of the tree distance matrix.

    Test taxa and their tree distances are intentionally untouched, so every outer
    test metric is evaluated against the original molecular tree.
    """
    result = dict(bundle)
    original = bundle["T_leaf"].float()
    indices = torch.as_tensor(train_indices, dtype=torch.long)
    shuffled_indices = indices[torch.as_tensor(permutation, dtype=torch.long)]
    permuted = original.clone()
    permuted[indices[:, None], indices[None, :]] = (
        original.index_select(0, shuffled_indices).index_select(1, shuffled_indices)
    )
    result["T_leaf"] = permuted
    return result


def _save_assignment(bundle: dict, train_indices: np.ndarray, permutation_id: int, permutation_seed: int, permutation: np.ndarray, path: Path) -> None:
    taxa = [bundle["leaf_names"][int(index)] for index in train_indices]
    pd.DataFrame({
        "permutation_id": permutation_id,
        "permutation_seed": permutation_seed,
        "taxon": taxa,
        "assigned_tree_tip_taxon": [taxa[int(index)] for index in permutation],
    }).to_csv(path, index=False)


def _completed_keys(path: Path) -> set[tuple[str, int, int, str]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    return {
        (str(row.condition), int(row.permutation_id), int(row.outer_fold), str(row.partition))
        for row in frame.itertuples()
    }


def _run_condition(
    bundle: dict,
    training_bundle: dict,
    config: dict,
    outer_fold: int,
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    condition: str,
    permutation_id: int,
    permutation_seed: int | None,
    model_seed: int,
    output_dir: Path,
    device: torch.device,
) -> list[dict]:
    set_model_seed(model_seed)
    model = build_variant("phylter", list(map(int, bundle["cardinals"])), config["model"]).to(device)
    run_dir = output_dir / condition / f"permutation_{permutation_id:03d}" / f"outer{outer_fold}" / f"seed{model_seed}"
    train_cv_run(
        model, training_bundle, train_indices, test_indices, "phylter", config,
        eta_max=float(config["cv_final"]["eta_max"]), out_dir=run_dir,
        device=device, persist=True, evaluate_during_training=False,
    )
    rows = []
    # Evaluation always receives the original, unpermuted tree bundle.
    for partition, indices in (("train", train_indices), ("test", test_indices)):
        metrics = evaluate_partition(
            model, bundle, indices, "phylter", config["evaluation"], config["diagnostics"], device,
        )
        rows.append({
            "condition": condition,
            "permutation_id": permutation_id,
            "permutation_seed": permutation_seed,
            "outer_fold": outer_fold,
            "model_seed": model_seed,
            "partition": partition,
            "variant": "phylter",
            "eta_max": float(config["cv_final"]["eta_max"]),
            **_primary_metrics(metrics),
            **metrics,
        })
    return rows


def _empirical_p(observed: float, null: pd.Series, higher_is_better: bool) -> float:
    exceedances = (null >= observed).sum() if higher_is_better else (null <= observed).sum()
    return float((1 + exceedances) / (1 + len(null)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/outer_comparison_fixed.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    fold_dir = project_path(config["cv"]["fold_assignment_dir"])
    outer, _ = load_fold_plan(fold_dir)
    output_dir = ensure_dir(project_path(config["paths"]["cv_output_root"]) / "outer_random_tree")
    assignments_dir = ensure_dir(output_dir / "permutation_assignments")
    result_path = output_dir / "outer_test_all_runs.csv"
    existing = pd.read_csv(result_path) if args.resume and result_path.exists() else pd.DataFrame()
    completed = _completed_keys(result_path) if args.resume else set()
    rows: list[dict] = [] if existing.empty else existing.to_dict("records")
    device = resolve_device(config["cv_training"]["device"])
    model_seed = int(config["comparison"]["random_tree_model_seed"])
    n_permutations = int(config["comparison"]["n_tree_permutations"])
    base_seed = int(config["comparison"]["permutation_seed"])

    for outer_fold in range(outer.n_splits):
        train_indices, test_indices = outer.fold_indices(outer_fold)

        if ("true_tree", -1, outer_fold, "test") not in completed:
            rows.extend(_run_condition(
                bundle, bundle, config, outer_fold, train_indices, test_indices,
                "true_tree", -1, None, model_seed, output_dir, device,
            ))
            pd.DataFrame(rows).to_csv(result_path, index=False)
            print(f"Completed true-tree outer fold {outer_fold}")

        for permutation_id in range(n_permutations):
            if ("permuted_tree", permutation_id, outer_fold, "test") in completed:
                continue
            permutation_seed = int(np.random.SeedSequence([base_seed, permutation_id, outer_fold]).generate_state(1)[0])
            permutation = np.random.default_rng(permutation_seed).permutation(len(train_indices))
            permuted_bundle = _permuted_training_bundle(bundle, train_indices, permutation)
            _save_assignment(
                bundle, train_indices, permutation_id, permutation_seed, permutation,
                assignments_dir / f"permutation_{permutation_id:03d}_outer{outer_fold}.csv",
            )
            rows.extend(_run_condition(
                bundle, permuted_bundle, config, outer_fold, train_indices, test_indices,
                "permuted_tree", permutation_id, permutation_seed, model_seed, output_dir, device,
            ))
            pd.DataFrame(rows).to_csv(result_path, index=False)
            print(f"Completed permutation {permutation_id + 1}/{n_permutations}, outer fold {outer_fold}")

    frame = pd.DataFrame(rows)
    test = frame.loc[frame["partition"] == "test"].copy()
    replicate = test.groupby(["condition", "permutation_id"], as_index=False).agg(
        n_outer_folds=("outer_fold", "nunique"),
        recon_mean=("recon", "mean"),
        recon_accuracy_mean=("recon_accuracy", "mean"),
        rho_tree_primary_mean=("rho_tree_primary", "mean"),
        knn_tree_primary_mean=("knn_tree_primary", "mean"),
    )
    replicate.to_csv(output_dir / "outer_test_replicate_means.csv", index=False)

    observed = replicate.loc[replicate["condition"] == "true_tree"].iloc[0]
    null = replicate.loc[replicate["condition"] == "permuted_tree"]
    p_values = pd.DataFrame([
        {"metric": "rho_tree_primary", "observed": observed["rho_tree_primary_mean"], "n_permutations": len(null), "empirical_p_one_sided": _empirical_p(observed["rho_tree_primary_mean"], null["rho_tree_primary_mean"], True)},
        {"metric": "knn_tree_primary", "observed": observed["knn_tree_primary_mean"], "n_permutations": len(null), "empirical_p_one_sided": _empirical_p(observed["knn_tree_primary_mean"], null["knn_tree_primary_mean"], True)},
        {"metric": "recon", "observed": observed["recon_mean"], "n_permutations": len(null), "empirical_p_one_sided": _empirical_p(observed["recon_mean"], null["recon_mean"], False)},
    ])
    p_values.to_csv(output_dir / "outer_test_empirical_p.csv", index=False)
    save_json(output_dir / "manifest.json", {
        "purpose": "outer-test tree-label permutation test",
        "outer_folds": outer.n_splits,
        "model_seed": model_seed,
        "n_tree_permutations": n_permutations,
        "permutation_seed": base_seed,
        "epochs": config["cv_training"]["epochs"],
        "evaluation_tree": "original unpermuted molecular tree for both train and test metrics",
        "training_tree": "original for true_tree; training-block taxon-label permutation for permuted_tree",
    })
    print(f"Saved {len(frame)} train/test rows to {output_dir}")
    print(p_values.to_string(index=False))


if __name__ == "__main__":
    main()
