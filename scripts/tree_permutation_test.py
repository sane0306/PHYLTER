#!/usr/bin/env python3
"""Train PHYLTER against random taxon--tree assignments and score the true tree."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys

sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.evaluate import evaluate_model
from src.model import PHYLTER
from src.preprocess import load_processed_bundle
from src.train import resolve_device, run_experiment
from src.utils import ensure_dir, save_json


def _evaluate_checkpoint(
    checkpoint_path: Path,
    bundle: dict,
    config: dict,
    evaluation_tree: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a completed run against the supplied tree-distance matrix."""
    model = PHYLTER(
        cardinals=list(map(int, bundle["cardinals"])), **config["model"]
    ).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))

    mask = bundle["ymask"].bool().to(device)
    targets = [tensor.float().to(device) for tensor in bundle["Y_soft_list"]]
    phylo_indices = torch.as_tensor(
        bundle["phylo_taxon_indices"], dtype=torch.long, device=device
    )
    return evaluate_model(
        model,
        targets,
        mask,
        evaluation_tree.float().to(device),
        config,
        bundle.get("clade_labels", []),
        bundle.get("family_labels", []),
        phylo_indices,
    )


def _permuted_bundle(bundle: dict, permutation: np.ndarray) -> dict:
    """Reassign extant taxa to tree-distance rows/columns without changing the tree."""
    result = dict(bundle)
    tree = bundle["T_leaf"]
    indices = torch.as_tensor(permutation, dtype=torch.long, device=tree.device)
    result["T_leaf"] = tree.index_select(0, indices).index_select(1, indices).clone()
    return result


def _assignment_frame(bundle: dict, permutation_id: int, permutation_seed: int, permutation: np.ndarray) -> pd.DataFrame:
    phylo_indices = torch.as_tensor(bundle["phylo_taxon_indices"], dtype=torch.long).tolist()
    tree_taxa = [bundle["leaf_names"][index] for index in phylo_indices]
    return pd.DataFrame(
        {
            "permutation_id": permutation_id,
            "permutation_seed": permutation_seed,
            "taxon": tree_taxa,
            "assigned_tree_tip_taxon": [tree_taxa[index] for index in permutation],
        }
    )


def _condition_config(config: dict, name: str, model_seed: int) -> dict:
    result = deepcopy(config)
    result["experiment_name"] = name
    result["training"]["model_seeds"] = [int(model_seed)]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/tree_permutation_test.yaml")
    parser.add_argument("--n-permutations", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    test_cfg = config["permutation_test"]
    n_permutations = int(args.n_permutations or test_cfg["n_permutations"])
    if n_permutations < 1:
        raise ValueError("n_permutations must be positive.")

    model_seed = int(test_cfg["model_seed"])
    if config["training"]["model_seeds"] != [model_seed]:
        raise ValueError("training.model_seeds and permutation_test.model_seed must match exactly.")
    if config.get("variant", "phylter") != "phylter":
        raise ValueError("The tree permutation test is defined only for the final PHYLTER variant.")
    if float(config["loss"]["eta_dist_start"]) <= 0 or float(config["loss"]["eta_dist_end"]) <= 0:
        raise ValueError("A positive eta distance constraint is required for this test.")

    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    original_tree = bundle["T_leaf"].float().clone()
    phylo_indices = torch.as_tensor(bundle["phylo_taxon_indices"], dtype=torch.long)
    if original_tree.shape != (len(phylo_indices), len(phylo_indices)):
        raise ValueError("T_leaf and phylo_taxon_indices have incompatible shapes.")

    output_root = ensure_dir(project_path(config["paths"]["output_root"]))
    conditions_root = ensure_dir(output_root / "conditions")
    assignments_root = ensure_dir(output_root / "permutation_assignments")
    device = resolve_device(config["training"]["device"])

    save_json(
        output_root / "test_manifest.json",
        {
            "n_permutations": n_permutations,
            "permutation_seed": int(test_cfg["permutation_seed"]),
            "model_seed": model_seed,
            "n_all_taxa": len(bundle["leaf_names"]),
            "n_molecular_tree_taxa": len(phylo_indices),
            "evaluation_tree": "original_unpermuted_molecular_tree",
        },
    )

    records: list[dict] = []

    true_name = "true_tree"
    true_config = _condition_config(config, true_name, model_seed)
    run_experiment(bundle, true_config, conditions_root, resume=args.resume)
    true_checkpoint = conditions_root / true_name / f"seed{model_seed}" / "final_model.pt"
    true_metrics = _evaluate_checkpoint(true_checkpoint, bundle, true_config, original_tree, device)
    records.append(
        {
            "condition": "true_tree",
            "permutation_id": pd.NA,
            "permutation_seed": pd.NA,
            "model_seed": model_seed,
            **{f"true_tree_{key}": value for key, value in true_metrics.items()},
        }
    )

    base_seed = int(test_cfg["permutation_seed"])
    for permutation_id in range(n_permutations):
        # SeedSequence makes each permutation reproducible independently of resume order.
        permutation_seed = int(np.random.SeedSequence([base_seed, permutation_id]).generate_state(1)[0])
        permutation = np.random.default_rng(permutation_seed).permutation(len(phylo_indices))
        permuted = _permuted_bundle(bundle, permutation)
        assignment_path = assignments_root / f"permutation_{permutation_id:03d}.csv"
        _assignment_frame(bundle, permutation_id, permutation_seed, permutation).to_csv(assignment_path, index=False)

        condition_name = f"permuted_tree_{permutation_id:03d}"
        condition_config = _condition_config(config, condition_name, model_seed)
        run_experiment(permuted, condition_config, conditions_root, resume=args.resume)
        checkpoint = conditions_root / condition_name / f"seed{model_seed}" / "final_model.pt"

        # The primary null statistic is always scored on the real molecular tree.
        metrics_true_tree = _evaluate_checkpoint(checkpoint, bundle, condition_config, original_tree, device)
        # This secondary diagnostic confirms that the model received the shuffled supervision.
        metrics_permuted_tree = _evaluate_checkpoint(checkpoint, bundle, condition_config, permuted["T_leaf"], device)
        records.append(
            {
                "condition": "permuted_tree",
                "permutation_id": permutation_id,
                "permutation_seed": permutation_seed,
                "model_seed": model_seed,
                **{f"true_tree_{key}": value for key, value in metrics_true_tree.items()},
                **{f"permuted_tree_{key}": value for key, value in metrics_permuted_tree.items()},
            }
        )
        print(f"Completed permutation {permutation_id + 1}/{n_permutations}")

    summary = pd.DataFrame(records)
    summary.to_csv(output_root / "tree_permutation_summary.csv", index=False)

    random_rho = summary.loc[summary["condition"] == "permuted_tree", "true_tree_rho_phylo"]
    observed_rho = float(summary.loc[summary["condition"] == "true_tree", "true_tree_rho_phylo"].iloc[0])
    empirical_p = (1 + int((random_rho >= observed_rho).sum())) / (1 + len(random_rho))
    pd.DataFrame(
        [
            {
                "metric": "true_tree_rho_phylo",
                "observed_true_tree": observed_rho,
                "n_permutations": len(random_rho),
                "empirical_p_one_sided": empirical_p,
            }
        ]
    ).to_csv(output_root / "tree_permutation_empirical_p.csv", index=False)
    print(f"Saved {len(summary)} conditions to {output_root}")
    print(f"Observed true-tree rho_phylo: {observed_rho:.4f}")
    print(f"Empirical one-sided p: {empirical_p:.4f}")


if __name__ == "__main__":
    main()
