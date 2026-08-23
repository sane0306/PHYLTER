#!/usr/bin/env python3
"""Merge non-overlapping seed batches from one manual-CV stage safely."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.diagnostics import summarize_seed_results
from src.search import _learning_curve_figures, _stage_figures
from src.utils import ensure_dir, save_json


def _read_manifest(stage_dir: Path) -> dict:
    path = stage_dir / "stage_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing stage manifest: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _combine(paths: list[Path], output: Path, keys: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(keys).any():
        duplicates = combined.loc[combined.duplicated(keys, keep=False), keys]
        raise ValueError(f"Overlapping or duplicated records:\n{duplicates.to_string(index=False)}")
    combined = combined.sort_values(keys).reset_index(drop=True)
    combined.to_csv(output, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, help="Stage directory name, e.g. stage6_latent_partition_confirmation")
    parser.add_argument("--batch", action="append", required=True, type=Path, help="One CV output root per seed batch; provide at least twice.")
    parser.add_argument("--output", required=True, type=Path, help="New CV output root for the merged stage.")
    args = parser.parse_args()
    if len(args.batch) < 2:
        raise ValueError("Provide at least two --batch output roots.")

    stage_dirs = [root / args.stage for root in args.batch]
    manifests = [_read_manifest(directory) for directory in stage_dirs]
    fold_hashes = {manifest.get("fold_plan_sha256") for manifest in manifests}
    if None in fold_hashes or len(fold_hashes) != 1:
        raise ValueError(
            "Seed batches do not provide one identical fold_plan_sha256. "
            "Copy the same outputs/cv/folds/fold_assignments.json to both accounts and rerun the affected batch."
        )
    variants = {manifest.get("variant") for manifest in manifests}
    candidates = {manifest.get("n_candidates") for manifest in manifests}
    if len(variants) != 1 or len(candidates) != 1:
        raise ValueError("Seed batches were not run with the same stage definition.")

    output_dir = ensure_dir(args.output / args.stage)
    raw = _combine(
        [directory / "inner_validation_all_runs.csv" for directory in stage_dirs],
        output_dir / "inner_validation_all_runs.csv",
        ["outer_fold", "inner_fold", "seed", "candidate_id", "candidate_json", "variant"],
    )
    train_history = _combine(
        [directory / "learning_curves_all_runs.csv" for directory in stage_dirs],
        output_dir / "learning_curves_all_runs.csv",
        ["outer_fold", "inner_fold", "seed", "candidate_id", "candidate_json", "variant", "epoch"],
    )
    validation_paths = [directory / "validation_learning_curves_all_runs.csv" for directory in stage_dirs]
    if all(path.exists() for path in validation_paths):
        validation_history = _combine(
            validation_paths,
            output_dir / "validation_learning_curves_all_runs.csv",
            ["outer_fold", "inner_fold", "seed", "candidate_id", "candidate_json", "variant", "epoch"],
        )
    else:
        validation_history = pd.DataFrame()

    summary = summarize_seed_results(raw, ["outer_fold", "candidate_id", "candidate_json", "variant"])
    summary.to_csv(output_dir / "inner_validation_seed_summary.csv", index=False)
    _stage_figures(summary, output_dir, args.stage)
    if not validation_history.empty:
        _learning_curve_figures(train_history, validation_history, output_dir, args.stage)

    all_seeds = sorted({int(seed) for manifest in manifests for seed in manifest["model_seeds"]})
    save_json(
        output_dir / "stage_manifest.json",
        {
            **manifests[0],
            "model_seeds": all_seeds,
            "merged_from": [str(directory) for directory in stage_dirs],
            "fold_plan_sha256": next(iter(fold_hashes)),
        },
    )
    print(f"Merged {len(raw)} final validation rows into {output_dir}")


if __name__ == "__main__":
    main()
