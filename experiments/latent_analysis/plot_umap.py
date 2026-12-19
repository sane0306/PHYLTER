#!/usr/bin/env python3
"""Create UMAP coordinates and figures from a trained REA, SEA or custom model."""
import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import load_config, project_path
from src.latent_analysis import plot_latent_panel, taxon_metadata, umap_coordinates
from src.preprocess import load_processed_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/final_all_taxa.yaml")
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--labels", choices=["none", "fossil", "all"], default="fossil")
    args = parser.parse_args()
    config = load_config(args.config)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    run_dir = args.run_dir or project_path(config["paths"]["output_root"]) / config["experiment_name"] / f"seed{args.seed}"
    metadata = taxon_metadata(bundle)
    space = "full" if config.get("variant", "phylter") == "standard_vae" else "phylo"
    coords = pd.read_csv(run_dir / f"latent_{space}_final.csv")
    dims = [column for column in coords if column.startswith(f"{space}_dim")]
    frame = metadata.merge(coords[["taxon", *dims]], on="taxon", how="outer", validate="one_to_one", indicator=True)
    if not frame["_merge"].eq("both").all():
        raise ValueError("Latent CSV and processed bundle contain different taxa.")
    frame = frame.drop(columns="_merge")
    frame[["UMAP1", "UMAP2"]] = umap_coordinates(frame[dims].to_numpy())
    output = run_dir / "latent_analysis"
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "umap_coordinates.csv", index=False)
    fig = plot_latent_panel(frame, "UMAP1", "UMAP2", f"{config['experiment_name']} (seed {args.seed})", args.labels)
    for extension in ("svg", "png"):
        fig.savefig(output / f"umap.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
