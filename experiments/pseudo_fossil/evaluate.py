#!/usr/bin/env python3
"""Evaluate saved simulated-fossil placements and persist figure-ready metrics."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config, project_path
from src.latent_analysis import taxon_metadata
from src.preprocess import load_processed_bundle
from src.pseudo_fossil_recovery import (load_placements, posthoc_metrics, taxon_summary,
                                        summary_table, add_random_nape, validate_pseudo_runs)
from src.pseudo_fossil import scaled_tree
from src.utils import save_json


def recovery_inputs(config):
    pseudo = config["pseudo_fossil"]
    return {"placements": project_path(pseudo["output_root"]) / "pseudo_fossil_placements.csv",
            "fold_assignments": project_path(pseudo["fold_assignment_dir"]) / "outer_taxon_assignments.csv",
            "tree": project_path(config["paths"]["tree"]),
            "bundle": project_path(config["paths"]["processed_bundle"])}


def input_hashes(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pseudo_fossil.yaml")
    parser.add_argument("--random-draws", type=int, default=2000)
    parser.add_argument("--bootstrap-reps", type=int, default=5000)
    args = parser.parse_args()
    if args.random_draws < 1 or args.bootstrap_reps < 1:
        raise ValueError("Random draws and bootstrap replicates must be positive.")
    config = load_config(args.config)
    paths = recovery_inputs(config)
    placements = load_placements([paths["placements"]])
    if not placements.loc[placements["missing_fraction"].eq(0), "missingness_mode"].eq("unmasked_baseline").all() or not placements.loc[placements["missing_fraction"].gt(0), "missingness_mode"].eq("total").all():
        raise ValueError("Recovery evaluation requires the original-data baseline and total-missingness masking.")
    assignments = pd.read_csv(paths["fold_assignments"]).rename(columns={"fold": "outer_fold"})
    bundle = load_processed_bundle(paths["bundle"])
    metadata = taxon_metadata(bundle).rename(columns={"plot_clade": "major_clade"})
    assignments = assignments.merge(metadata[["taxon", "major_clade"]], on="taxon", how="left", validate="one_to_one")
    if assignments["major_clade"].isna().any():
        raise ValueError("Missing clade metadata for held-out taxa.")
    validate_pseudo_runs(placements, bundle, assignments, config)
    tree = scaled_tree(paths["tree"], float(bundle["T_scale"]))
    runs, random_baseline, stems = posthoc_metrics(placements, assignments, tree, args.random_draws)
    taxa = taxon_summary(runs)
    taxa = add_random_nape(taxa, placements, assignments, tree, args.random_draws)
    summary = summary_table(taxa, args.bootstrap_reps)
    output = paths["placements"].parent / "recovery"
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in {"runs": runs, "taxon_means": taxa, "recovery_summary": summary,
                        "family_stems": stems, "random_placement_baseline": random_baseline}.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    save_json(output / "manifest.json", {"inputs_sha256": input_hashes(paths),
                                           "random_draws": args.random_draws, "bootstrap_reps": args.bootstrap_reps,
                                           "major_clade_without_reference": "excluded"})
    print(f"Saved normalized APE and recovery metrics to {output}")


if __name__ == "__main__":
    main()
