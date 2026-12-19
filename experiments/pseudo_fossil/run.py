#!/usr/bin/env python3
"""Run conservative, fixed-backbone pseudo-fossil placement from saved outer models."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.cv import build_outer_and_inner_folds, load_fold_plan, save_fold_plan
from src.cv_train import evaluate_partition
from src.model import PHYLTER
from src.preprocess import load_processed_bundle
from src.pseudo_fossil import (
    Backbone,
    encode_masked_taxon,
    encode_phylo_means,
    fit_linear_calibration,
    pruned_tree,
    sample_masked_traits,
    scaled_tree,
)
from src.train import resolve_device


def _pseudo_config(config: dict) -> dict:
    if "pseudo_fossil" not in config:
        raise KeyError("The config requires a pseudo_fossil section.")
    return config["pseudo_fossil"]


def _fold_plan(bundle: dict, config: dict, rebuild: bool) -> tuple[object, Path]:
    pseudo = _pseudo_config(config)
    fold_dir = project_path(pseudo["fold_assignment_dir"])
    plan = fold_dir / "fold_assignments.json"
    if plan.exists() and not rebuild:
        outer, _ = load_fold_plan(fold_dir, bundle["leaf_names"])
        return outer, fold_dir
    if plan.exists() and rebuild:
        raise FileExistsError(f"Refusing to overwrite an existing fold plan: {plan}. Delete it manually only after preserving it.")
    if pseudo.get("require_existing_fold_plan", False):
        raise FileNotFoundError(f"The exact outer-evaluation fold plan is required at {plan}.")
    cv = config["cv"]
    aliases = {str(key): str(value) for key, value in pseudo.get("fold_clade_aliases", {}).items()}
    fold_clades = [aliases.get(str(label), str(label)) for label in bundle["clade_labels"]]
    outer, inner = build_outer_and_inner_folds(
        bundle["family_labels"], fold_clades, cv["outer_folds"], cv["inner_folds"], cv["split_seed"]
    )
    save_fold_plan(fold_dir, outer, inner, bundle["leaf_names"], bundle["family_labels"], fold_clades)
    return outer, fold_dir


def _model(bundle: dict, config: dict, checkpoint: Path, device: torch.device) -> PHYLTER:
    model = PHYLTER(cardinals=list(map(int, bundle["cardinals"])), **config["model"]).to(device)
    try:
        state = torch.load(checkpoint, map_location=device, weights_only=True)
    except TypeError:  # PyTorch < 2.0
        state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    return model


def _checkpoint_path(config: dict, outer_fold: int, seed: int) -> Path:
    root = project_path(_pseudo_config(config)["checkpoint_root"])
    return root / f"outer{outer_fold}" / f"seed{seed}" / "final_model.pt"


def verify_archived_evaluation(bundle: dict, config: dict, outer, device: torch.device, output_dir: Path) -> pd.DataFrame:
    """Confirm that regenerated folds reproduce every saved outer-test metric."""
    pseudo = _pseudo_config(config)
    ignored_metrics = set(map(str, pseudo.get("verification_ignored_metrics", [])))
    historical_path = project_path(pseudo["historical_metrics"])
    historical = pd.read_csv(historical_path)
    expected_eta = float(config["cv_final"]["eta_max"])
    if "eta_max" not in historical or not np.allclose(historical["eta_max"], expected_eta):
        raise ValueError(f"Outer evaluation must use eta={expected_eta:g}; check the checkpoint archive and metrics.")
    rows = []
    for outer_fold in range(outer.n_splits):
        _, test_indices = outer.fold_indices(outer_fold)
        for seed in pseudo["model_seeds"]:
            checkpoint = _checkpoint_path(config, outer_fold, int(seed))
            if not checkpoint.exists():
                raise FileNotFoundError(f"Saved outer checkpoint not found: {checkpoint}")
            model = _model(bundle, config, checkpoint, device)
            observed = evaluate_partition(model, bundle, test_indices, config["evaluation"], device)
            expected_rows = historical.loc[(historical["outer_fold"] == outer_fold) & (historical["seed"] == int(seed))]
            if len(expected_rows) != 1:
                raise ValueError(f"Expected exactly one historic metric row for outer={outer_fold}, seed={seed}.")
            expected = expected_rows.iloc[0]
            differences, ignored_differences = {}, {}
            for key, value in observed.items():
                if key not in expected or pd.isna(expected[key]) or not np.isfinite(value):
                    continue
                difference = abs(float(value) - float(expected[key]))
                (ignored_differences if key in ignored_metrics else differences)[key] = difference
            maximum_difference = max(differences.values(), default=0.0)
            passed = bool(np.isfinite(maximum_difference) and maximum_difference <= float(pseudo["verification_tolerance"]))
            rows.append({
                "outer_fold": outer_fold,
                "seed": int(seed),
                "n_test_taxa": len(test_indices),
                "max_abs_metric_difference": maximum_difference,
                "max_abs_ignored_metric_difference": max(ignored_differences.values(), default=0.0),
                "passed": passed,
            })
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "fold_reconstruction_verification.csv", index=False)
    if not frame["passed"].all():
        raise RuntimeError(
            "The regenerated fold plan did not reproduce the archived placement-relevant outer-test metrics. "
            "Do not interpret pseudo-fossil placements until the original fold assignment or preprocessing state is recovered."
        )
    return frame


def run(bundle: dict, config: dict, outer, device: torch.device, output_dir: Path) -> pd.DataFrame:
    pseudo = _pseudo_config(config)
    full_tree = scaled_tree(project_path(config["paths"]["tree"]), float(bundle["T_scale"]))
    full_graph = Backbone(full_tree)
    rng = np.random.default_rng(int(pseudo["mask_seed"]))
    rows, exclusions = [], []
    conditions = [(float(fraction), pseudo.get("missingness_mode", "total")) for fraction in pseudo["missing_fractions"]]
    if pseudo.get("include_unmasked_baseline", False):
        if any(fraction == 0.0 for fraction, _ in conditions):
            raise ValueError("The unmasked baseline must not also appear in missing_fractions.")
        conditions.insert(0, (0.0, "unmasked_baseline"))
    soft_targets, ymask = bundle["Y_soft_list"], bundle["ymask"]
    leaf_names = list(map(str, bundle["leaf_names"]))
    for outer_fold in range(outer.n_splits):
        train_indices, test_indices = outer.fold_indices(outer_fold)
        references = [leaf_names[int(index)] for index in train_indices]
        queries = [leaf_names[int(index)] for index in test_indices]
        backbone = Backbone(pruned_tree(full_tree, queries))
        reference_tree_distances = np.asarray(bundle["T_leaf"].index_select(0, torch.as_tensor(train_indices.tolist())).index_select(1, torch.as_tensor(train_indices.tolist())).tolist())
        backbone.validate_reference_distances(references, reference_tree_distances)
        for seed in pseudo["model_seeds"]:
            checkpoint = _checkpoint_path(config, outer_fold, int(seed))
            model = _model(bundle, config, checkpoint, device)
            reference_latents = encode_phylo_means(model, soft_targets, train_indices, device)
            calibration = fit_linear_calibration(reference_latents, reference_tree_distances)
            for query_index, query_name in zip(test_indices, queries):
                true_distances = full_graph.leaf_distances(query_name, references)
                true_placement = backbone.place(true_distances, references)
                for missing_fraction, mode in conditions:
                    replicates = 1 if mode == "unmasked_baseline" else int(pseudo["mask_replicates"])
                    for replicate in range(replicates):
                        sampled = sample_masked_traits(
                            ymask, int(query_index), float(missing_fraction), rng,
                            mode="additional_observed" if mode == "unmasked_baseline" else mode,
                        )
                        if sampled is None:
                            exclusions.append({
                                "outer_fold": outer_fold, "seed": int(seed), "taxon": query_name,
                                "missing_fraction": float(missing_fraction),
                                "original_missing_fraction": 1.0 - float(ymask[int(query_index)].sum()) / ymask.shape[1],
                            })
                            break
                        masked_traits, n_observed = sampled
                        query_latent = encode_masked_taxon(model, soft_targets, int(query_index), masked_traits, device)
                        latent_distances = np.linalg.norm(reference_latents - query_latent, axis=1)
                        placement = backbone.place(calibration.predict(latent_distances), references)
                        rows.append({
                            "outer_fold": outer_fold,
                            "seed": int(seed),
                            "taxon": query_name,
                            "missing_fraction": float(missing_fraction),
                            "mask_replicate": replicate,
                            "n_observed_characters": n_observed,
                            "n_masked_characters": len(masked_traits),
                            "n_total_characters": ymask.shape[1],
                            "original_missing_fraction": (ymask.shape[1] - n_observed) / ymask.shape[1],
                            "actual_missing_fraction": (ymask.shape[1] - n_observed + len(masked_traits)) / ymask.shape[1],
                            "missingness_mode": mode,
                            "calibration_slope": calibration.slope,
                            "calibration_r_squared": calibration.r_squared,
                            "calibration_n_pairs": calibration.n_pairs,
                            "predicted_edge": placement.edge_index,
                            "predicted_position": placement.position_from_first,
                            "predicted_terminal_length": placement.terminal_length,
                            "placement_sse": placement.objective,
                            "true_edge": true_placement.edge_index,
                            "true_position": true_placement.position_from_first,
                            "true_terminal_length": true_placement.terminal_length,
                            "attachment_point_error": backbone.point_distance(placement, true_placement),
                            "terminal_length_error": abs(placement.terminal_length - true_placement.terminal_length),
                        })
    columns = ["outer_fold", "seed", "taxon", "missing_fraction", "original_missing_fraction"]
    pd.DataFrame(exclusions, columns=columns).to_csv(output_dir / "pseudo_fossil_excluded_taxa.csv", index=False)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("No taxa met the requested missingness conditions.")
    frame.to_csv(output_dir / "pseudo_fossil_placements.csv", index=False)
    summary = frame.groupby("missing_fraction", as_index=False).agg(
        n_placements=("taxon", "size"),
        n_taxa=("taxon", "nunique"),
        attachment_point_error_mean=("attachment_point_error", "mean"),
        attachment_point_error_median=("attachment_point_error", "median"),
        attachment_point_error_sd=("attachment_point_error", "std"),
        terminal_length_error_mean=("terminal_length_error", "mean"),
        placement_sse_mean=("placement_sse", "mean"),
    )
    summary.to_csv(output_dir / "pseudo_fossil_missingness_summary.csv", index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "verify-folds"])
    parser.add_argument("--config", default="configs/pseudo_fossil.yaml")
    parser.add_argument("--rebuild-folds", action="store_true", help="Build a dedicated pseudo-fossil fold plan only when none exists.")
    parser.add_argument("--skip-verification", action="store_true", help="Skip archived-metric validation. Use only when the original fold assignment is already known.")
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    output_dir = project_path(_pseudo_config(config)["output_root"])
    output_dir.mkdir(parents=True, exist_ok=True)
    outer, fold_dir = _fold_plan(bundle, config, rebuild=args.rebuild_folds)
    print(f"Using fold plan: {fold_dir}")
    device = resolve_device(config["cv_training"]["device"])
    if not args.skip_verification:
        verification = verify_archived_evaluation(bundle, config, outer, device, output_dir)
        print(f"Verified {len(verification)} archived outer-model evaluations.")
    if args.command == "run":
        frame = run(bundle, config, outer, device, output_dir)
        print(f"Saved {len(frame)} pseudo-fossil placements to {output_dir}")


if __name__ == "__main__":
    main()
