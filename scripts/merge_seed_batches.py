#!/usr/bin/env python3
"""Combine non-overlapping parallel seed batches after both workers finish."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import summarize_seed_results
from src.search import _learning_curve_figures, _seed_learning_curve_figures
from src.utils import ensure_dir, save_json


def _combine_csvs(paths: list[Path], output: Path, keys: list[str]) -> pd.DataFrame:
    frames = [pd.read_csv(path) for path in paths]
    combined = pd.concat(frames, ignore_index=True)
    if combined.duplicated(keys).any():
        duplicates = combined.loc[combined.duplicated(keys, keep=False), keys]
        raise ValueError(f"Overlapping seed-batch records for {keys}:\n{duplicates.to_string(index=False)}")
    combined = combined.sort_values(keys).reset_index(drop=True)
    combined.to_csv(output, index=False)
    return combined


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", action="append", required=True, type=Path, help="One batch output root; provide twice.")
    parser.add_argument("--output", type=Path, default=Path("outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv_combined"))
    args = parser.parse_args()
    if len(args.batch) < 2:
        raise ValueError("Provide at least two non-overlapping batch roots with --batch.")

    output = ensure_dir(args.output)
    curve_dirs = [root / "inner_learning_curves" for root in args.batch]
    required_curve_files = [
        "learning_curves_all_runs.csv",
        "validation_learning_curves_all_runs.csv",
        "inner_validation_final_epoch_all_runs.csv",
    ]
    for directory in curve_dirs:
        missing = [name for name in required_curve_files if not (directory / name).exists()]
        if missing:
            raise FileNotFoundError(f"Incomplete curve batch at {directory}: {missing}")

    combined_curves = ensure_dir(output / "inner_learning_curves")
    train_history = _combine_csvs(
        [directory / "learning_curves_all_runs.csv" for directory in curve_dirs],
        combined_curves / "learning_curves_all_runs.csv",
        ["outer_fold", "inner_fold", "seed", "epoch"],
    )
    validation_history = _combine_csvs(
        [directory / "validation_learning_curves_all_runs.csv" for directory in curve_dirs],
        combined_curves / "validation_learning_curves_all_runs.csv",
        ["outer_fold", "inner_fold", "seed", "epoch"],
    )
    _combine_csvs(
        [directory / "inner_validation_final_epoch_all_runs.csv" for directory in curve_dirs],
        combined_curves / "inner_validation_final_epoch_all_runs.csv",
        ["outer_fold", "inner_fold", "seed"],
    )
    _learning_curve_figures(train_history, validation_history, combined_curves, "final_phylter")
    _seed_learning_curve_figures(train_history, validation_history, combined_curves)

    outer_paths = [root / "outer_evaluation" / "outer_test_all_runs.csv" for root in args.batch]
    if all(path.exists() for path in outer_paths):
        outer_dir = ensure_dir(output / "outer_evaluation")
        outer = _combine_csvs(outer_paths, outer_dir / "outer_test_all_runs.csv", ["outer_fold", "seed", "variant"])
        summarize_seed_results(outer, ["outer_fold", "variant", "eta_max"]).to_csv(outer_dir / "outer_test_seed_summary.csv", index=False)

    save_json(
        output / "parallel_batches_manifest.json",
        {"batch_roots": [str(path) for path in args.batch], "n_train_rows": len(train_history), "n_validation_rows": len(validation_history)},
    )
    print(f"Combined {len(args.batch)} seed batches into {output}")


if __name__ == "__main__":
    main()
