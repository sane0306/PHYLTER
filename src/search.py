"""Stage-wise nested-CV search, manual decisions, and outer evaluation."""
from __future__ import annotations

import itertools
import json
import hashlib
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .cv import load_fold_plan
from .cv_train import evaluate_partition, train_cv_run
from .metrics import summarize_seed_results
from .seed import set_model_seed
from .train import resolve_device
from .utils import ensure_dir, load_json, save_json
from .variants import build_variant


def _set_dotted(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    target = mapping
    keys = dotted.split(".")
    for key in keys[:-1]:
        target = target.setdefault(key, {})
    target[keys[-1]] = value


def _apply_dotted(base: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in values.items():
        _set_dotted(result, key, value)
    return result


def stage_candidates(stage: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the complete Cartesian grid; no candidate is ranked or removed."""
    grid = stage.get("grid", {})
    keys, choices = list(grid), [grid[key] for key in grid]
    return [dict(zip(keys, values)) for values in itertools.product(*choices)] if keys else [{}]


def _valid_candidate(config: dict[str, Any], variant: str) -> bool:
    """Skip impossible split allocations while preserving every valid candidate."""
    if variant == "standard_vae":
        return True
    latent_dim, phylo_dim = int(config["model"]["latent_dim"]), int(config["model"]["phylo_dim"])
    return 1 <= phylo_dim < latent_dim


def _decisions_for_outer(decisions: dict[str, Any], outer_fold: int, required_stages: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    fold = decisions.get("outer_folds", {}).get(str(outer_fold), {})
    for stage in required_stages:
        chosen = fold.get(stage)
        if chosen is None:
            raise ValueError(f"Missing manual decision for outer_fold={outer_fold}, {stage}. Record it in configs/decisions.yaml before continuing.")
        result.update(chosen)
    return result


def _stage_order(tuning: dict[str, Any]) -> list[str]:
    return list(tuning["stages"])


def _run_context(base: dict[str, Any], tuning: dict[str, Any], stage_name: str, outer_fold: int, decisions: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    ordered = _stage_order(tuning); position = ordered.index(stage_name)
    inherited = _decisions_for_outer(decisions, outer_fold, ordered[:position]) if position else {}
    stage = tuning["stages"][stage_name]
    fixed = stage.get("fixed", {})
    return _apply_dotted(_apply_dotted(base, inherited), fixed), stage


def _annotations(frame: pd.DataFrame, outer_fold: int, inner_fold: int, seed: int, candidate_id: str, candidate: dict[str, Any], variant: str) -> pd.DataFrame:
    frame = frame.copy()
    frame["outer_fold"], frame["inner_fold"], frame["seed"] = outer_fold, inner_fold, seed
    frame["candidate_id"], frame["candidate_json"], frame["variant"] = candidate_id, json.dumps(candidate, sort_keys=True), variant
    return frame


def _stage_figures(summary: pd.DataFrame, output_dir: Path, stage_name: str) -> list[Path]:
    """Create transparent comparison plots only; no score or automatic winner."""
    figures: list[Path] = []
    if summary.empty:
        return figures
    for metric in ["loss_mean", "recon_mean", "recon_accuracy_mean", "rho_full_mean", "rho_phylo_mean", "rho_resid_mean"]:
        if metric not in summary or summary[metric].isna().all():
            continue
        plot = summary.copy(); labels = [f"{candidate}\nouter={fold}" for candidate, fold in zip(plot["candidate_id"], plot["outer_fold"])]
        plt.figure(figsize=(max(8, len(plot) * 0.35), 5))
        error = plot.get(metric.replace("_mean", "_std"))
        plt.errorbar(range(len(plot)), plot[metric], yerr=error, fmt="o", capsize=3)
        plt.xticks(range(len(plot)), labels, rotation=90); plt.ylabel(metric); plt.title(f"{stage_name}: inner-validation seed summary")
        plt.tight_layout(); path = output_dir / f"{stage_name}_{metric}.png"; plt.savefig(path, dpi=220, bbox_inches="tight"); plt.close(); figures.append(path)
    return figures


def _learning_curve_figures(train_history: pd.DataFrame, validation_history: pd.DataFrame, output_dir: Path, stage_name: str) -> list[Path]:
    """Save descriptive inner-CV training/validation curves for every candidate."""
    paths: list[Path] = []
    if train_history.empty or validation_history.empty:
        return paths
    for metric in ["loss", "recon", "kl_full", "kl_phylo", "kl_resid", "dist_loss"]:
        if metric not in train_history or metric not in validation_history:
            continue
        train_aggregate = train_history.groupby(["candidate_id", "epoch"])[metric].agg(["mean", "std", "count"]).reset_index()
        validation_aggregate = validation_history.groupby(["candidate_id", "epoch"])[metric].agg(["mean", "std", "count"]).reset_index()
        plt.figure(figsize=(9, 5))
        for candidate in sorted(train_aggregate["candidate_id"].unique()):
            train_group = train_aggregate.loc[train_aggregate["candidate_id"] == candidate]
            validation_group = validation_aggregate.loc[validation_aggregate["candidate_id"] == candidate]
            plt.plot(train_group["epoch"], train_group["mean"], label=f"{candidate} train", linewidth=1.2)
            plt.plot(validation_group["epoch"], validation_group["mean"], label=f"{candidate} validation", linewidth=1.2, linestyle="--")
            train_sd = train_group["std"].fillna(0.0)
            validation_sd = validation_group["std"].fillna(0.0)
            plt.fill_between(train_group["epoch"], train_group["mean"] - train_sd, train_group["mean"] + train_sd, alpha=0.12)
            plt.fill_between(validation_group["epoch"], validation_group["mean"] - validation_sd, validation_group["mean"] + validation_sd, alpha=0.12)
        plt.xlabel("epoch"); plt.ylabel(metric); plt.title(f"{stage_name}: inner-CV training and validation {metric}")
        plt.legend(fontsize=6, ncol=2); plt.tight_layout()
        path = output_dir / f"{stage_name}_train_validation_{metric}.png"; plt.savefig(path, dpi=220, bbox_inches="tight"); plt.close(); paths.append(path)
    return paths


def _seed_learning_curve_figures(train_history: pd.DataFrame, validation_history: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Save one train/validation pair per seed, averaged across fixed CV folds."""
    paths: list[Path] = []
    if train_history.empty or validation_history.empty:
        return paths
    for metric in ["loss", "recon", "kl_full", "kl_phylo", "kl_resid", "dist_loss"]:
        if metric not in train_history or metric not in validation_history:
            continue
        train_summary = train_history.groupby(["seed", "epoch"], as_index=False)[metric].mean()
        validation_summary = validation_history.groupby(["seed", "epoch"], as_index=False)[metric].mean()
        plt.figure(figsize=(9, 5))
        for seed in sorted(train_summary["seed"].unique()):
            train_group = train_summary.loc[train_summary["seed"] == seed]
            validation_group = validation_summary.loc[validation_summary["seed"] == seed]
            line, = plt.plot(train_group["epoch"], train_group[metric], label=f"seed {seed} train", linewidth=1.2)
            plt.plot(validation_group["epoch"], validation_group[metric], label=f"seed {seed} validation", linewidth=1.2, linestyle="--", color=line.get_color())
        plt.xlabel("epoch"); plt.ylabel(metric); plt.title(f"inner-CV training and validation {metric}, by seed")
        plt.legend(fontsize=7, ncol=2); plt.tight_layout()
        path = output_dir / f"inner_train_validation_by_seed_{metric}.png"
        plt.savefig(path, dpi=220, bbox_inches="tight"); plt.close(); paths.append(path)
    return paths


def _load_completed_inner_run(run_dir: Path, config: dict, variant: str, eta: float) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Return a complete persisted inner-CV run, never accepting the old empty validation CSVs."""
    train_path, validation_path = run_dir / "train_history.csv", run_dir / "validation_history.csv"
    if not (train_path.exists() and validation_path.exists() and (run_dir / "final_model.pt").exists()):
        return None
    train_history, validation_history = pd.read_csv(train_path), pd.read_csv(validation_path)
    if train_history.empty or validation_history.empty or "epoch" not in validation_history:
        return None
    _verify_cv_run_config(run_dir, config, variant, eta)
    return train_history, validation_history


def _verify_cv_run_config(run_dir: Path, config: dict, variant: str, eta: float) -> None:
    """Avoid reusing a run from a different candidate or selected model."""
    path = run_dir / "run_config.json"
    if not path.exists():
        raise RuntimeError(f"Run configuration missing at {path}; rerun with --no-resume.")
    saved = load_json(path)
    if saved.get("variant") != variant or saved.get("effective_eta") != float(eta):
        raise RuntimeError(f"Incompatible variant or eta at {run_dir}; use a new output root.")
    for section in ("model", "loss"):
        if saved.get(section) != config.get(section):
            raise RuntimeError(f"Incompatible {section} at {run_dir}; use a new output root.")
    for key in ("epochs", "lr", "weight_decay", "grad_clip"):
        if saved["cv_training"][key] != config["cv_training"][key]:
            raise RuntimeError(f"Incompatible cv_training.{key} at {run_dir}; use a new output root.")


def run_stage(
    bundle: dict,
    base: dict[str, Any],
    tuning: dict[str, Any],
    stage_name: str,
    fold_dir: str | Path,
    output_root: str | Path,
    decisions: dict[str, Any],
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate every candidate on fixed nested-CV folds, with no selection step."""
    outer, inner = load_fold_plan(fold_dir, bundle["leaf_names"])
    stage_dir = ensure_dir(Path(output_root) / stage_name)
    raw_rows, train_history_rows, validation_history_rows = [], [], []
    device = resolve_device(base["cv_training"]["device"])
    candidates = stage_candidates(tuning["stages"][stage_name])
    for outer_fold in range(outer.n_splits):
        stage_base, stage = _run_context(base, tuning, stage_name, outer_fold, decisions)
        assignment = inner[outer_fold]
        for candidate_number, candidate in enumerate(candidates):
            candidate_id = f"candidate_{candidate_number:03d}"
            config = _apply_dotted(stage_base, candidate)
            variant = stage["variant"]
            if not _valid_candidate(config, variant):
                continue
            eta_max = float(config.get("cv_final", {}).get("eta_max", stage.get("eta_max", 0.0)))
            for inner_fold in range(assignment.n_splits):
                validation_indices = np.flatnonzero(np.asarray(assignment.fold_by_taxon) == inner_fold)
                train_indices = np.flatnonzero((np.asarray(assignment.fold_by_taxon) >= 0) & (np.asarray(assignment.fold_by_taxon) != inner_fold))
                for seed in config["cv_training"]["model_seeds"]:
                    run_dir = stage_dir / "runs" / candidate_id / f"outer{outer_fold}" / f"inner{inner_fold}" / f"seed{seed}"
                    completed = _load_completed_inner_run(run_dir, config, variant, eta_max) if resume else None
                    if completed is None:
                        set_model_seed(int(seed))
                        model = build_variant(variant, list(map(int, bundle["cardinals"])), config["model"]).to(device)
                        history, validation = train_cv_run(
                            model,
                            bundle,
                            train_indices,
                            validation_indices,
                            variant,
                            config,
                            eta_max,
                            run_dir,
                            device,
                            persist=True,
                        )
                    else:
                        history, validation = completed

                    final = validation.loc[validation["epoch"] == validation["epoch"].max()]

                    # 結果保存用
                    annotated_final = _annotations(
                        final,
                        outer_fold,
                        inner_fold,
                        int(seed),
                        candidate_id,
                        candidate,
                        variant
                    )

                    annotated_train_history = _annotations(
                        history,
                        outer_fold,
                        inner_fold,
                        int(seed),
                        candidate_id,
                        candidate,
                        variant
                    )
                    annotated_validation_history = _annotations(
                        validation,
                        outer_fold,
                        inner_fold,
                        int(seed),
                        candidate_id,
                        candidate,
                        variant,
                    )

                    raw_rows.append(annotated_final)
                    train_history_rows.append(annotated_train_history)
                    validation_history_rows.append(annotated_validation_history)

                    # 途中経過保存
                    progress_file = stage_dir / "progress.csv"

                    pd.DataFrame(
                        [{
                            "outer_fold": outer_fold,
                            "inner_fold": inner_fold,
                            "seed": int(seed),
                            "candidate_id": candidate_id,
                            **candidate,
                        }]
                    ).to_csv(
                        progress_file,
                        mode="a",
                        header=not progress_file.exists(),
                        index=False,
                    )

                    # ---- incremental save ----
                    annotated_final.to_csv(
                        stage_dir / "last_completed_run.csv",
                        index=False
                    )

                    with open(stage_dir / "completed_runs.jsonl", "a") as f:
                        f.write(
                            json.dumps(
                                {
                                    "outer_fold": outer_fold,
                                    "inner_fold": inner_fold,
                                    "seed": int(seed),
                                    "candidate_id": candidate_id,
                                    "candidate": candidate,
                                }
                            )
                            + "\n"
                        )
    raw = pd.concat(raw_rows, ignore_index=True) if raw_rows else pd.DataFrame()
    train_history = pd.concat(train_history_rows, ignore_index=True) if train_history_rows else pd.DataFrame()
    validation_history = pd.concat(validation_history_rows, ignore_index=True) if validation_history_rows else pd.DataFrame()
    raw.to_csv(stage_dir / "inner_validation_all_runs.csv", index=False)
    train_history.to_csv(stage_dir / "learning_curves_all_runs.csv", index=False)
    validation_history.to_csv(stage_dir / "validation_learning_curves_all_runs.csv", index=False)
    summary = summarize_seed_results(raw, ["outer_fold", "candidate_id", "candidate_json", "variant"]) if not raw.empty else pd.DataFrame()
    summary.to_csv(stage_dir / "inner_validation_seed_summary.csv", index=False)
    _stage_figures(summary, stage_dir, stage_name)
    _learning_curve_figures(train_history, validation_history, stage_dir, stage_name)
    fold_plan_path = Path(fold_dir) / "fold_assignments.json"
    fold_plan_sha256 = hashlib.sha256(fold_plan_path.read_bytes()).hexdigest()
    save_json(stage_dir / "stage_manifest.json", {"stage": stage_name, "variant": tuning["stages"][stage_name]["variant"], "n_candidates": len(candidates), "epochs": int(train_history["epoch"].max()), "outer_splits": outer.n_splits, "inner_splits": next(iter(inner.values())).n_splits, "model_seeds": sorted(int(seed) for seed in raw["seed"].unique()), "fold_plan_sha256": fold_plan_sha256})
    return raw, summary


def run_inner_learning_curves(
    bundle: dict,
    base: dict[str, Any],
    tuning: dict[str, Any],
    fold_dir: str | Path,
    output_root: str | Path,
    decisions: dict[str, Any],
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect descriptive inner-CV curves for the already selected PHYLTER setup.

    This command deliberately does not tune or rank candidates and never touches
    outer-test taxa.  It is solely the reproducible source of the supplement's
    train/validation learning curves.
    """
    outer, inner = load_fold_plan(fold_dir, bundle["leaf_names"])
    directory = ensure_dir(Path(output_root) / "inner_learning_curves")
    device = resolve_device(base["cv_training"]["device"])
    train_rows, validation_rows, final_rows = [], [], []
    candidate_id, candidate, variant = "final_phylter", {}, "phylter"

    for outer_fold in range(outer.n_splits):
        config, eta_max = _final_config_for_outer(base, tuning, decisions, outer_fold)
        assignment = inner[outer_fold]
        for inner_fold in range(assignment.n_splits):
            fold_values = np.asarray(assignment.fold_by_taxon)
            validation_indices = np.flatnonzero(fold_values == inner_fold)
            train_indices = np.flatnonzero((fold_values >= 0) & (fold_values != inner_fold))
            for seed in config["cv_training"]["model_seeds"]:
                run_dir = directory / f"outer{outer_fold}" / f"inner{inner_fold}" / f"seed{seed}"
                completed = _load_completed_inner_run(run_dir, config, variant, eta_max) if resume else None
                if completed is None:
                    set_model_seed(int(seed))
                    model = build_variant(variant, list(map(int, bundle["cardinals"])), config["model"]).to(device)
                    history, validation = train_cv_run(
                        model, bundle, train_indices, validation_indices, variant, config, eta_max, run_dir, device, persist=True
                    )
                else:
                    history, validation = completed

                train_rows.append(_annotations(history, outer_fold, inner_fold, int(seed), candidate_id, candidate, variant))
                validation_rows.append(_annotations(validation, outer_fold, inner_fold, int(seed), candidate_id, candidate, variant))
                final = validation.loc[validation["epoch"] == validation["epoch"].max()]
                final_rows.append(_annotations(final, outer_fold, inner_fold, int(seed), candidate_id, candidate, variant))

    train_history = pd.concat(train_rows, ignore_index=True) if train_rows else pd.DataFrame()
    validation_history = pd.concat(validation_rows, ignore_index=True) if validation_rows else pd.DataFrame()
    final_validation = pd.concat(final_rows, ignore_index=True) if final_rows else pd.DataFrame()
    if train_history.empty or validation_history.empty:
        raise RuntimeError("No inner-CV learning curves were produced.")
    train_history.to_csv(directory / "learning_curves_all_runs.csv", index=False)
    validation_history.to_csv(directory / "validation_learning_curves_all_runs.csv", index=False)
    final_validation.to_csv(directory / "inner_validation_final_epoch_all_runs.csv", index=False)
    _learning_curve_figures(train_history, validation_history, directory, "final_phylter")
    _seed_learning_curve_figures(train_history, validation_history, directory)
    save_json(
        directory / "manifest.json",
        {
            "purpose": "descriptive inner-CV train/validation learning curves for the selected PHYLTER configuration",
            "outer_splits": outer.n_splits,
            "inner_splits": next(iter(inner.values())).n_splits,
            "model_seeds": list(base["cv_training"]["model_seeds"]),
            "epochs": base["cv_training"]["epochs"],
            "n_inner_runs": outer.n_splits * next(iter(inner.values())).n_splits * len(base["cv_training"]["model_seeds"]),
        },
    )
    return train_history, validation_history


def _final_config_for_outer(base: dict[str, Any], tuning: dict[str, Any], decisions: dict[str, Any], outer_fold: int) -> tuple[dict[str, Any], float]:
    config = deepcopy(base)
    for stage_name in _stage_order(tuning):
        config = _apply_dotted(config, _decisions_for_outer(decisions, outer_fold, [stage_name]))
    eta_max = float(config.get("cv_final", {}).get("eta_max", 0.0))
    return config, eta_max


def _prior_outer_result(path: Path, outer_fold: int, seed: int, variant: str) -> dict[str, Any] | None:
    """Read one prior final outer-test result so later seed blocks do not overwrite it."""
    if not path.exists():
        return None
    previous = pd.read_csv(path)
    matched = previous.loc[
        (previous["outer_fold"] == outer_fold)
        & (previous["seed"] == seed)
        & (previous["variant"] == variant)
    ]
    return matched.iloc[0].to_dict() if len(matched) == 1 else None


def run_outer_evaluation(
    bundle: dict,
    base: dict[str, Any],
    tuning: dict[str, Any],
    fold_dir: str | Path,
    output_root: str | Path,
    decisions: dict[str, Any],
    resume: bool = True,
) -> pd.DataFrame:
    """Train only on each outer train partition, then use its outer test partition once."""
    outer, _ = load_fold_plan(fold_dir, bundle["leaf_names"]); directory = ensure_dir(Path(output_root) / "outer_evaluation"); device = resolve_device(base["cv_training"]["device"])
    rows, partition_rows = [], []
    test_path = directory / "outer_test_all_runs.csv"
    partition_path = directory / "outer_train_test_all_runs.csv"
    for outer_fold in range(outer.n_splits):
        config, eta_max = _final_config_for_outer(base, tuning, decisions, outer_fold)
        train_indices, test_indices = outer.fold_indices(outer_fold)
        for seed in config["cv_training"]["model_seeds"]:
            seed = int(seed)
            run_dir = directory / f"outer{outer_fold}" / f"seed{seed}"
            prior = _prior_outer_result(test_path, outer_fold, seed, "phylter") if resume else None
            set_model_seed(seed)
            model = build_variant("phylter", list(map(int, bundle["cardinals"])), config["model"]).to(device)
            if prior is not None:
                if float(prior["eta_max"]) != eta_max:
                    raise RuntimeError("Prior outer result has a different eta; use a new output root.")
                _verify_cv_run_config(run_dir, config, "phylter", eta_max)
                model.load_state_dict(torch.load(run_dir / "final_model.pt", map_location=device, weights_only=True))
            else:
                train_cv_run(model, bundle, train_indices, test_indices, "phylter", config,
                             eta_max, run_dir, device, persist=True, evaluate_during_training=False)
            common = {"outer_fold": outer_fold, "seed": seed, "variant": "phylter", "eta_max": eta_max}
            train = {**common, **evaluate_partition(model, bundle, train_indices, config["evaluation"], device)}
            test = {**common, **evaluate_partition(model, bundle, test_indices, config["evaluation"], device)}
            pd.DataFrame([train]).to_csv(run_dir / "outer_train_metrics.csv", index=False)
            pd.DataFrame([test]).to_csv(run_dir / "outer_test_metrics.csv", index=False)
            rows.append(test)
            partition_rows.extend([{**train, "partition": "train"}, {**test, "partition": "test"}])
            # Preserve completed outputs from an earlier seed batch while resuming.
            for path, current in [(test_path, rows), (partition_path, partition_rows)]:
                frame = pd.DataFrame(current)
                if resume and path.exists():
                    frame = pd.concat([pd.read_csv(path), frame], ignore_index=True)
                keys = ["outer_fold", "seed", "variant"] + (["partition"] if "partition" in frame else [])
                frame.drop_duplicates(keys, keep="last").to_csv(path, index=False)
    frame = pd.DataFrame(rows)
    summarize_seed_results(frame, ["outer_fold", "variant", "eta_max"]).to_csv(directory / "outer_test_seed_summary.csv", index=False)
    return frame
