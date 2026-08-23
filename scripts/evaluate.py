#!/usr/bin/env python3
"""Re-evaluate a saved final checkpoint using the L20 metric definitions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config, project_path
from src.evaluate import evaluate_model
from src.model import PHYLTER
from src.preprocess import load_processed_bundle
from src.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-root", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    device = resolve_device(config["training"]["device"])
    root = project_path(args.run_root) if args.run_root else project_path(config["paths"]["output_root"])
    checkpoint = root / config["experiment_name"] / f"seed{args.seed}" / "final_model.pt"
    model = PHYLTER(cardinals=list(map(int, bundle["cardinals"])), **config["model"]).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    metrics = evaluate_model(model, [tensor.float().to(device) for tensor in bundle["Y_soft_list"]], bundle["ymask"].bool().to(device), bundle["T_leaf"].float().to(device), config, bundle.get("clade_labels", []), bundle.get("family_labels", []), bundle.get("phylo_taxon_indices"))
    print(json.dumps(metrics, indent=2, allow_nan=True))


if __name__ == "__main__":
    main()
