#!/usr/bin/env python3
"""Train/test Standard VAE comparison on the fixed PHYLTER fold plan."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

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


def _primary_metrics(metrics: dict, variant: str, k: int) -> dict[str, float]:
    """Put the comparable tree metrics in common columns across model variants."""
    if variant == "standard_vae":
        return {
            "rho_tree_primary": metrics["rho_full"],
            "knn_tree_primary": metrics[f"knn_tree_k{k}_full"],
        }
    return {
        "rho_tree_primary": metrics["rho_phylo"],
        "knn_tree_primary": metrics[f"knn_tree_k{k}_phylo"],
    }


def _completed_keys(path: Path) -> set[tuple[int, int, str]]:
    if not path.exists():
        return set()
    frame = pd.read_csv(path)
    return {
        (int(row.outer_fold), int(row.model_seed), str(row.partition))
        for row in frame.itertuples()
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/outer_comparison_fixed.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    fold_dir = project_path(config["cv"]["fold_assignment_dir"])
    outer, _ = load_fold_plan(fold_dir, bundle["leaf_names"])
    output_dir = ensure_dir(project_path(config["paths"]["cv_output_root"]) / "outer_standard_vae")
    result_path = output_dir / "outer_test_all_runs.csv"
    existing = pd.read_csv(result_path) if args.resume and result_path.exists() else pd.DataFrame()
    completed = _completed_keys(result_path) if args.resume else set()
    device = resolve_device(config["cv_training"]["device"])
    seeds = [int(seed) for seed in config["comparison"]["standard_model_seeds"]]
    rows: list[dict] = [] if existing.empty else existing.to_dict("records")

    for outer_fold in range(outer.n_splits):
        train_indices, test_indices = outer.fold_indices(outer_fold)
        for seed in seeds:
            if all((outer_fold, seed, partition) in completed for partition in ("train", "test")):
                continue
            rows = [row for row in rows if not (int(row["outer_fold"]) == outer_fold and int(row["model_seed"]) == seed)]
            set_model_seed(seed)
            model = build_variant("standard_vae", list(map(int, bundle["cardinals"])), config["model"]).to(device)
            run_dir = output_dir / f"outer{outer_fold}" / f"seed{seed}"
            train_cv_run(
                model, bundle, train_indices, test_indices, "standard_vae", config,
                eta_max=0.0, out_dir=run_dir, device=device, persist=True,
                evaluate_during_training=False,
            )
            for partition, indices in (("train", train_indices), ("test", test_indices)):
                metrics = evaluate_partition(
                    model, bundle, indices, config["evaluation"], device,
                )
                rows.append(
                    {
                        "outer_fold": outer_fold,
                        "model_seed": seed,
                        "partition": partition,
                        "variant": "standard_vae",
                        "eta_max": 0.0,
                        **_primary_metrics(metrics, "standard_vae", int(config["evaluation"]["knn_k"])),
                        **metrics,
                    }
                )
            pd.DataFrame(rows).to_csv(result_path, index=False)
            print(f"Completed Standard VAE outer fold {outer_fold}, seed {seed}")

    frame = pd.DataFrame(rows)
    summary = frame.groupby(["outer_fold", "partition"], as_index=False).agg(
        n_model_seeds=("model_seed", "nunique"),
        recon_mean=("recon", "mean"), recon_sd=("recon", "std"),
        recon_accuracy_mean=("recon_accuracy", "mean"),
        rho_tree_primary_mean=("rho_tree_primary", "mean"), rho_tree_primary_sd=("rho_tree_primary", "std"),
        knn_tree_primary_mean=("knn_tree_primary", "mean"), knn_tree_primary_sd=("knn_tree_primary", "std"),
    )
    summary.to_csv(output_dir / "outer_train_test_fold_seed_mean.csv", index=False)
    summary.loc[summary["partition"].eq("test")].drop(columns="partition").to_csv(output_dir / "outer_test_fold_seed_mean.csv", index=False)
    save_json(output_dir / "manifest.json", {
        "purpose": "train/test capacity-matched Standard VAE comparison",
        "variant": "standard_vae",
        "outer_folds": outer.n_splits,
        "model_seeds": seeds,
        "epochs": config["cv_training"]["epochs"],
        "latent_dim": config["model"]["latent_dim"],
        "beta_kl_final": config["loss"]["beta_kl_final"],
        "eta_max": 0.0,
    })
    print(f"Saved {len(frame)} train/test rows to {output_dir}")


if __name__ == "__main__":
    main()
