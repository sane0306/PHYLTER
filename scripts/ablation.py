#!/usr/bin/env python3
"""Run Standard VAE / Split VAE / PHYLTER ablation on fixed outer folds."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.preprocess import load_processed_bundle
from src.search import run_ablation
from src.utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/cv.yaml"); parser.add_argument("--tuning-config", default="configs/tuning.yaml"); parser.add_argument("--decisions", default="configs/decisions.yaml")
    args = parser.parse_args(); config, tuning = load_config(args.config), load_config(args.tuning_config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"])); decisions = load_json(project_path(args.decisions))
    frame = run_ablation(bundle, config, tuning, project_path(config["cv"]["fold_assignment_dir"]), project_path(config["paths"]["cv_output_root"]), decisions)
    print(f"Saved ablation results with {len(frame)} runs")


if __name__ == "__main__":
    main()
