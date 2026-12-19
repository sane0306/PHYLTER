#!/usr/bin/env python3
"""Generate fixed folds, run one manual-CV stage, or run final outer evaluation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.cv import build_outer_and_inner_folds, load_fold_plan, save_fold_plan
from src.preprocess import load_processed_bundle
from src.search import run_inner_learning_curves, run_outer_evaluation, run_stage


def _inputs(config: dict):
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    fold_dir = project_path(config["cv"]["fold_assignment_dir"])
    return bundle, fold_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cv.yaml")
    parser.add_argument("--tuning-config", default="configs/tuning.yaml")
    parser.add_argument("--decisions", default="configs/decisions.yaml")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("make-folds")
    stage = commands.add_parser("run-stage")
    stage.add_argument("--stage", required=True)
    stage.add_argument("--no-resume", action="store_true", help="Re-run completed inner-CV seed/fold runs.")
    curves = commands.add_parser("inner-learning-curves", help="Run all inner folds and configured seeds for descriptive train/validation curves.")
    curves.add_argument("--no-resume", action="store_true", help="Re-run completed inner-CV seed/fold runs.")
    outer_evaluate = commands.add_parser("outer-evaluate")
    outer_evaluate.add_argument("--no-resume", action="store_true", help="Re-run outer-fold seed runs already listed in the result CSV.")
    args = parser.parse_args()
    config = load_config(args.config); tuning = load_config(args.tuning_config); bundle, fold_dir = _inputs(config)
    if args.command == "make-folds":
        if (fold_dir / "fold_assignments.json").exists():
            load_fold_plan(fold_dir, bundle["leaf_names"])
            print(f"Using existing fixed fold plan: {fold_dir}")
            return
        outer, inner = build_outer_and_inner_folds(bundle["family_labels"], bundle["clade_labels"], config["cv"]["outer_folds"], config["cv"]["inner_folds"], config["cv"]["split_seed"])
        save_fold_plan(fold_dir, outer, inner, bundle["leaf_names"], bundle["family_labels"], bundle["clade_labels"])
        print(f"Saved fixed fold plan: {fold_dir}")
        return
    if not (fold_dir / "fold_assignments.json").exists():
        raise FileNotFoundError(f"No fixed fold plan at {fold_dir}. Run make-folds once before any CV stage.")
    decisions = load_config(args.decisions)
    output_root = project_path(config["paths"]["cv_output_root"])
    if args.command == "run-stage":
        if args.stage not in tuning["stages"]:
            raise KeyError(f"Unknown stage {args.stage}. Available: {list(tuning['stages'])}")
        _, summary = run_stage(bundle, config, tuning, args.stage, fold_dir, output_root, decisions, resume=not args.no_resume)
        print(f"Saved {args.stage} summary with {len(summary)} rows to {output_root / args.stage}")
    elif args.command == "inner-learning-curves":
        train_history, validation_history = run_inner_learning_curves(
            bundle, config, tuning, fold_dir, output_root, decisions, resume=not args.no_resume
        )
        print(
            f"Saved {len(train_history)} train and {len(validation_history)} validation rows "
            f"to {output_root / 'inner_learning_curves'}"
        )
    else:
        frame = run_outer_evaluation(bundle, config, tuning, fold_dir, output_root, decisions, resume=not args.no_resume)
        print(f"Saved outer-test results with {len(frame)} runs to {output_root / 'outer_evaluation'}")


if __name__ == "__main__":
    main()
