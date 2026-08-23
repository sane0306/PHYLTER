#!/usr/bin/env python3
"""Run the complete PHYLTER experiment configured in YAML."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.preprocess import load_processed_bundle
from src.train import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/default.yaml"); parser.add_argument("--output-root"); parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(); config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    output = project_path(args.output_root) if args.output_root else project_path(config["paths"]["output_root"])
    train_history, eval_history = run_experiment(bundle, config, output, resume=args.resume)
    print(f"saved: {output}\ntrain rows: {len(train_history)}\nevaluation rows: {len(eval_history)}")


if __name__ == "__main__":
    main()
