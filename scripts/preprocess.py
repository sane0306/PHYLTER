#!/usr/bin/env python3
"""Create the Notebook-compatible processed data bundle."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.preprocess import preprocess_to_bundle, save_processed_bundle
from src.teacher_tree import prepare_from_config


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--prepare-tree", action="store_true", help="Generate the configured teacher tree before building tensors.")
    args = parser.parse_args(); config = load_config(args.config)
    if args.prepare_tree:
        prepare_from_config(config)
    bundle, taxon_metadata, trait_metadata = preprocess_to_bundle(project_path(config["paths"]["morphology"]), project_path(config["paths"]["tree"]), config["preprocess"])
    output = project_path(config["paths"]["processed_bundle"]); save_processed_bundle(bundle, taxon_metadata, trait_metadata, output)
    print(f"saved: {output}\ntaxa: {len(bundle['leaf_names'])}\ncharacters: {len(bundle['trait_names'])}")


if __name__ == "__main__":
    main()
