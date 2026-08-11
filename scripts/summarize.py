#!/usr/bin/env python3
"""Generate all L20 diagnostic curve plots and final-seed summary tables."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.visualization import ConfigResult, combine_config_results


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--run-root", default="outputs"); parser.add_argument("--experiment", action="append", default=[])
    args = parser.parse_args(); root = PROJECT_ROOT / args.run_root
    experiments = args.experiment or [path.name for path in root.iterdir() if path.is_dir() and (path / "experiment_config.json").exists()]
    results = {name: ConfigResult.from_experiment(name, root) for name in experiments}
    for result in results.values():
        result.summary(); result.plot_train_curves(); result.plot_eval_curves()
    print(combine_config_results(results, root).to_string(index=False))


if __name__ == "__main__":
    main()
