#!/usr/bin/env python3
"""Traverse a trained model without refitting, using the processed morphology bundle."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config, project_path
from src.decoder_traversal import traverse
from src.preprocess import load_processed_bundle
from src.train import resolve_device
from src.variants import build_variant


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final_all_taxa.yaml")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--mode", choices=["general", "taxonwise", "extant_mean"], default="general")
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    run_dir = args.run_dir or project_path(config["paths"]["output_root"]) / config["experiment_name"] / f"seed{args.seed}"
    device = resolve_device(config["training"]["device"])
    model = build_variant(config.get("variant", "phylter"), bundle["cardinals"], config["model"]).to(device)
    model.load_state_dict(torch.load(run_dir / "final_model.pt", map_location=device, weights_only=True))
    scales, response, probabilities = traverse(model, bundle, device, mode=args.mode)
    output = run_dir / "decoder_traversal" / args.mode
    output.mkdir(parents=True, exist_ok=True)
    scales.to_csv(output / "traversal_scales.csv", index=False)
    response.to_csv(output / "character_hellinger.csv", index=False)
    if not probabilities.empty:
        probabilities.to_csv(output / "state_probabilities.csv", index=False)


if __name__ == "__main__":
    main()
