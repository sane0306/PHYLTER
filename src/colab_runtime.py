"""Build the isolated Colab configs for the REA/SEA paper workflows."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import subprocess
import sys

import pandas as pd
import yaml

from .config import PROJECT_ROOT, load_config, project_path
from .preprocess import load_processed_bundle

EXPECTED = {"rea": (192, 141, 691), "sea": (166, 95, 394)}


def _write(path: Path, config: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def _hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def build_runtime_configs(root, reference_tree, morphology_paths, *, mode="smoke", snapshot_id=None):
    """Resolve identical input files and distinct smoke/paper output directories."""
    if mode not in {"smoke", "paper"}:
        raise ValueError("MODE must be 'smoke' or 'paper'.")
    root = Path(root).resolve()
    reference = Path(reference_tree).resolve()
    morphology = {name: Path(morphology_paths[name]).resolve() for name in EXPECTED}
    for source in (reference, *morphology.values()):
        if not source.is_file():
            raise FileNotFoundError(f"Required input does not exist: {source}")
    output = root / "outputs" / mode
    config_dir = root / "runtime_configs" / mode
    data_dir = root / "data" / mode
    output.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"reference_tree": str(reference), "reference_sha256": _hash(reference),
                "morphology": {name: {"path": str(path), "sha256": _hash(path)} for name, path in morphology.items()},
                "snapshot_id": snapshot_id, "mode": mode}
    manifest_path = output / "input_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Input data or code snapshot changed for {output}. Choose a new test root before reusing saved models.")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    models = {"rea": ("final_all_taxa", "final_standard_vae_all_taxa"),
              "sea": ("sea_all_taxa", "sea_standard_vae_all_taxa")}
    paths = {}
    for dataset, names in models.items():
        for variant, filename in zip(("phylter", "vae"), names):
            config = load_config(f"configs/{filename}.yaml")
            config["paths"].update({
                "reference_tree": str(reference), "morphology": str(morphology[dataset]),
                "tree": str(data_dir / "interim" / f"{dataset}_teacher_tree.newick"),
                "processed_bundle": str(data_dir / "processed" / f"{dataset}_all_taxa.pkl"),
                "output_root": str(output / (dataset if variant == "phylter" else f"{dataset}_standard_vae")),
            })
            config["teacher_tree"]["audit_dir"] = str(data_dir / "interim" / f"{dataset}_tree_audit")
            if mode == "smoke":
                config["training"].update(epochs=1, model_seeds=[0], eval_every=1)
            paths[f"{dataset}_{variant}"] = _write(config_dir / f"{dataset}_{variant}.yaml", config)
    cv = load_config("configs/cv.yaml")
    cv["paths"].update({"reference_tree": str(reference), "morphology": str(morphology["rea"]),
                         "tree": str(data_dir / "interim" / "rea_teacher_tree.newick"),
                         "processed_bundle": str(data_dir / "processed" / "rea_extant_only.pkl"),
                         "cv_output_root": str(output / "cv")})
    cv["teacher_tree"]["audit_dir"] = str(data_dir / "interim" / "rea_tree_audit")
    cv["cv"]["fold_assignment_dir"] = str(output / "cv" / "folds")
    if mode == "smoke":
        cv["cv_training"].update(epochs=1, model_seeds=[0], eval_every=1)
    paths["cv"] = _write(config_dir / "cv.yaml", cv)
    comparison = load_config("configs/outer_comparison_fixed.yaml")
    comparison["paths"].update(cv["paths"])
    comparison["paths"]["cv_output_root"] = str(output / "cv_outer_comparison_same_tree")
    comparison["cv"].update(cv["cv"])
    comparison["cv_training"].update(cv["cv_training"])
    if mode == "smoke":
        comparison["comparison"].update(standard_model_seeds=[0], n_tree_permutations=2)
    paths["comparison"] = _write(config_dir / "comparison.yaml", comparison)
    pseudo = load_config("configs/pseudo_fossil.yaml")
    pseudo["paths"].update(cv["paths"])
    pseudo["cv"].update(cv["cv"])
    pseudo["cv_training"].update(cv["cv_training"])
    pseudo["pseudo_fossil"].update({
        "checkpoint_root": str(output / "cv" / "outer_evaluation"),
        "historical_metrics": str(output / "cv" / "outer_evaluation" / "outer_test_all_runs.csv"),
        "fold_assignment_dir": str(output / "cv" / "folds"),
        "output_root": str(output / "pseudo_fossil"),
        "model_seeds": cv["cv_training"]["model_seeds"],
    })
    if mode == "smoke":
        pseudo["pseudo_fossil"]["mask_replicates"] = 1
    paths["pseudo"] = _write(config_dir / "pseudo.yaml", pseudo)
    latent = load_config("configs/latent_figures.yaml")
    for dataset in EXPECTED:
        latent[dataset].update(phylter_config=str(paths[f"{dataset}_phylter"]),
                               vae_config=str(paths[f"{dataset}_vae"]))
        if mode == "smoke":
            latent[dataset]["representative_seed"] = 0
    paths["latent"] = _write(config_dir / "latent_figures.yaml", latent)
    return paths


def run_cli(script, *args):
    """Execute an existing entry point with the notebook's Python interpreter."""
    command = [sys.executable, str(PROJECT_ROOT / script), *map(str, args)]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def prepare_and_check(dataset, config_path, *, extant_only=False):
    """Construct teacher tree and data bundle, then check the exact matrix coverage."""
    run_cli("scripts/preprocess.py", "--config", config_path, "--prepare-tree")
    config = load_config(config_path)
    bundle = load_processed_bundle(project_path(config["paths"]["processed_bundle"]))
    n_taxa = len(bundle["leaf_names"])
    n_extant = len(bundle["phylo_taxon_indices"])
    n_char = len(bundle["trait_names"])
    total, extant, chars = EXPECTED[dataset]
    expected = (extant if extant_only else total, extant, chars)
    if (n_taxa, n_extant, n_char) != expected:
        raise ValueError(f"{dataset.upper()} dataset count mismatch: {(n_taxa, n_extant, n_char)} != {expected}")
    return {"dataset": dataset.upper(), "total_taxa": n_taxa, "extant_taxa": n_extant,
            "fossil_taxa": n_taxa - n_extant, "characters": n_char}


def final_metrics(config_paths):
    """Export final per-seed performance with explicit model and latent component."""
    rows = []
    for name in ("rea_phylter", "rea_vae", "sea_phylter", "sea_vae"):
        dataset, variant = name.split("_")
        config = load_config(config_paths[name])
        experiment = project_path(config["paths"]["output_root"]) / config["experiment_name"]
        history = pd.read_csv(experiment / "eval_history_all_seeds.csv")
        epochs = config["training"]["epochs"]
        final = history.loc[history.epoch.eq(epochs)].copy()
        required_seeds = set(config["training"]["model_seeds"])
        if set(final.seed) != required_seeds or final.seed.duplicated().any():
            raise ValueError(f"Final training results are incomplete in {experiment}.")
        k = config["evaluation"]["knn_k"]
        for row in final.to_dict("records"):
            for component in (("full", "phylo", "resid") if variant == "phylter" else ("full",)):
                rows.append({"dataset": dataset.upper(), "model": "PHYLTER" if variant == "phylter" else "Standard VAE",
                             "latent_component": component, "seed": int(row["seed"]), "epoch": epochs,
                             "reconstruction_accuracy": row["recon_accuracy"], "spearman": row[f"rho_{component}"],
                             "k": k, "kNN_preservation": row[f"knn_tree_k{k}_{component}"]})
    table = pd.DataFrame(rows)
    if table[["reconstruction_accuracy", "spearman", "kNN_preservation"]].isna().any().any():
        raise ValueError("A final evaluation metric is missing.")
    return table
