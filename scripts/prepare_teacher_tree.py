#!/usr/bin/env python3
"""Build and audit the dataset-specific teacher tree before PHYLTER preprocessing."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.teacher_tree import prepare_from_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    prepare_from_config(load_config(args.config))


if __name__ == "__main__":
    main()
