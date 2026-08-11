#!/usr/bin/env python3
"""Nested-CV entry point reserved for future held-out morphology experiments."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.seed import split_random_state


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/cv.yaml")
    args = parser.parse_args(); config = load_config(args.config); cv = config["cv"]
    split_seed = split_random_state(cv["split_seed"])
    raise NotImplementedError(
        f"Nested CV is intentionally not executed yet (outer={cv['outer_folds']}, inner={cv['inner_folds']}, split_seed={split_seed}). "
        "L20 has no data split; adding one requires an explicitly validated held-out evaluation specification."
    )


if __name__ == "__main__":
    main()
