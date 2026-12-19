#!/usr/bin/env python3
"""Build self-contained Colab notebooks from the current PHYLTER source files."""
from __future__ import annotations

import base64
import hashlib
import io
from pathlib import Path
import textwrap
import zipfile

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "colab"


def source_archive() -> bytes:
    """Bundle only code and experiment settings; exclude data, credentials and outputs."""
    files = [ROOT / "requirements.txt", ROOT / "README.md"]
    for folder in ("src", "configs", "scripts", "experiments", "figures"):
        files.extend(path for path in (ROOT / folder).rglob("*") if path.is_file()
                     and path.suffix in {".py", ".yaml", ".yml", ".csv", ".txt"}
                     and "__pycache__" not in path.parts)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix())
            info.date_time = (2025, 1, 1, 0, 0, 0)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def code(source: str):
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def md(source: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(source).strip())


def bootstrap(archive: bytes):
    encoded = "\n".join(textwrap.wrap(base64.b64encode(archive).decode(), 100))
    digest = hashlib.sha256(archive).hexdigest()
    return [md('''
        ## 1. Setup
        This notebook embeds the same local PHYLTER code snapshot as the other two notebooks. The archive contains only source files and experiment settings. Select a GPU runtime in Colab if available. The setup installs dependencies and mounts Google Drive. It does not need a GitHub token. If the notebook reports a package version change, restart the session and rerun this setup cell before continuing.
    '''), code(f'''\
import base64
import hashlib
import io
import os
import subprocess
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

SNAPSHOT_ID = "{digest}"
ARCHIVE = base64.b64decode("""{encoded}""")
assert hashlib.sha256(ARCHIVE).hexdigest() == SNAPSHOT_ID
PROJECT_ROOT = Path("/content") / f"phylter_source_{{SNAPSHOT_ID[:12]}}"
PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(ARCHIVE)) as archive:
    archive.extractall(PROJECT_ROOT)
os.chdir(PROJECT_ROOT)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
# Colab already supplies compatible NumPy, pandas and PyTorch builds.
# Avoid downgrading NumPy in the running kernel, including on Python 3.13.
requirements = (PROJECT_ROOT / "requirements.txt").read_text().splitlines()
colab_requirements = PROJECT_ROOT / "requirements-colab.txt"
colab_requirements.write_text("\\n".join(
    [line for line in requirements if not line.startswith("numpy")] +
    ["numpy>=2.1,<3" if sys.version_info >= (3, 13) else "numpy>=1.24,<3"]
) + "\\n")
loaded_numpy = sys.modules.get("numpy")
loaded_version = getattr(loaded_numpy, "__version__", None)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", str(colab_requirements)], check=True)
if loaded_version is not None and loaded_version != version("numpy"):
    raise RuntimeError("NumPy changed during setup. Restart the Colab session, then rerun this cell.")
subprocess.run([sys.executable, "-c", "import numpy, pandas, scipy, torch; print('NumPy:', numpy.__version__)"], check=True)
from google.colab import drive
drive.mount("/content/drive")
print("PHYLTER source snapshot:", SNAPSHOT_ID[:12])
''')]


def paths_cell():
    return [md('''
        ## 2. Data paths and run mode
        `smoke` checks the full data with one model seed and one epoch. `paper` runs the selected manuscript settings (100 epochs, ten seeds for all-taxa training). Results from the two modes are saved separately. The molecular reference is the user-supplied, topology-corrected tree. Existing morphology workbooks are read directly from their current Drive locations.
    '''), code('''
        from src.colab_runtime import build_runtime_configs, run_cli, prepare_and_check, final_metrics
        import pandas as pd
        import torch
        from IPython.display import display

        MODE = "smoke"  #@param ["smoke", "paper"]
        TEST_ROOT = Path("/content/drive/MyDrive/Test_PHYLTER")
        CORRECTED_TREE = TEST_ROOT / "Zheng_Wiens_2016_tree.newick"
        MORPHOLOGY = {
            "rea": Path("/content/drive/MyDrive/PHYLTER/data/Reeder2015_morphology_with_taxonomy_by_species.xlsx"),
            "sea": Path("/content/drive/MyDrive/PHYLTER_Simoes_2/data/Simoes_2026_morphological_matrix.xlsx"),
        }
        CONFIGS = build_runtime_configs(TEST_ROOT, CORRECTED_TREE, MORPHOLOGY, mode=MODE, snapshot_id=SNAPSHOT_ID)
        RESULT_ROOT = TEST_ROOT / "outputs" / MODE
        print("Results:", RESULT_ROOT)
        print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    ''')]


def training(archive, *, setup=None):
    setup = [*bootstrap(archive), *paths_cell()] if setup is None else setup
    cells = [md('''
        # PHYLTER — final all-taxa training (Colab)
        Run this notebook first to check training on the complete REA (192 taxa, including 51 fossils) and SEA (166 taxa, including 71 fossils) matrices. Both PHYLTER and Standard VAE are fitted. Fossils contribute to reconstruction and KL; tree distance loss and phylogenetic evaluation use only extant taxa. The selected PHYLTER model uses beta_z=0.0003, beta_y=0.001, eta=6, and 6+2 latent dimensions. Standard VAE uses beta=0.0001.
    '''), *setup]
    for dataset in ("rea", "sea"):
        cells.extend([md(f'''
            ## Train {dataset.upper()} — all extant and fossil taxa
            The corrected teacher tree is generated from the supplied reference, matched to the morphology matrix, and checked against the expected taxon and character counts. PHYLTER and VAE use the same processed matrix. Completed seeds can be resumed.
        '''), code(f'''
            coverage_{dataset} = prepare_and_check("{dataset}", CONFIGS["{dataset}_phylter"])
            display(pd.DataFrame([coverage_{dataset}]))
            for variant in ("phylter", "vae"):
                run_cli("scripts/train.py", "--config", CONFIGS[f"{dataset}_{{variant}}"], "--resume")
        ''')])
    cells.extend([md('''
        ## Final evaluation and saved results
        Reconstruction accuracy uses observed single-state entries across all taxa. Spearman and tree k-NN preservation (k=10) compare latent distances with the corrected molecular tree among extant taxa. PHYLTER reconstruction accuracy is one full-model metric, repeated on the component rows for convenience. In smoke mode the results are diagnostic values from one epoch, not manuscript performance.
    '''), code('''
        metrics = final_metrics(CONFIGS)
        metrics.to_csv(RESULT_ROOT / "final_metrics_by_seed.csv", index=False)
        display(metrics)
        summary = metrics.groupby(["dataset", "model", "latent_component"], as_index=False).agg(
            n_seeds=("seed", "nunique"),
            reconstruction_accuracy_mean=("reconstruction_accuracy", "mean"),
            reconstruction_accuracy_sd=("reconstruction_accuracy", "std"),
            reconstruction_accuracy_median=("reconstruction_accuracy", "median"),
            spearman_mean=("spearman", "mean"), spearman_sd=("spearman", "std"),
            spearman_median=("spearman", "median"),
            kNN_mean=("kNN_preservation", "mean"), kNN_sd=("kNN_preservation", "std"),
            kNN_median=("kNN_preservation", "median"),
        )
        summary.to_csv(RESULT_ROOT / "final_metrics_summary.csv", index=False)
        display(summary)
        print("Models, latent CSVs, histories and metrics saved in:", RESULT_ROOT)
    ''')])
    return cells


def cross_validation(archive, *, setup=None):
    setup = [*bootstrap(archive), *paths_cell()] if setup is None else setup
    return [md('''
        # PHYLTER — cross-validation and model comparisons (Colab)
        Run independently of final all-taxa training. Family-blocked CV and the Random tree experiment use only REA extant taxa (141 species), so fossil morphology and held-out families cannot enter outer-fold training. Paper mode uses five outer folds, four inner folds, four seeds for PHYLTER/VAE, and 20 whole-tree tip-label permutations.
    '''), *setup, md('''
        ## Prepare the extant-only evaluation data and fold plan
    '''), code('''
        display(pd.DataFrame([prepare_and_check("rea", CONFIGS["cv"], extant_only=True)]))
        run_cli("experiments/cross_validation/run.py", "--config", CONFIGS["cv"], "make-folds")
    '''), md('''
        ## Optional full inner-validation search
        `RUN_TUNING` reproduces the exploratory grids for the manuscript. This can be very computationally intensive. For fixed-setting reproduction, `configs/decisions.yaml` records the selected settings. The additional total-capacity and partition comparisons run separately. `RUN_INNER_CURVES` exports descriptive selected-model learning curves (Extended Data Fig. 8i,j).
    '''), code('''
        RUN_TUNING = False  #@param {type:"boolean"}
        RUN_INNER_CURVES = False  #@param {type:"boolean"}
        if RUN_TUNING:
            if MODE != "paper":
                raise ValueError("Select paper mode before running the full manuscript tuning grids.")
            for stage in ("stage1a_architecture", "stage1b_optimizer", "stage2_total_latent_dimension",
                          "stage3_latent_partition", "stage4_independent_kl", "stage5_eta_max"):
                run_cli("experiments/cross_validation/run.py", "--config", CONFIGS["cv"], "run-stage", "--stage", stage)
            for tuning, stage in (("configs/tuning_total_capacity_confirmation.yaml", "stage6_total_capacity_confirmation"),
                                  ("configs/tuning_latent_partition_confirmation.yaml", "stage6_latent_partition_confirmation")):
                run_cli("experiments/cross_validation/run.py", "--config", CONFIGS["cv"], "--tuning-config", tuning, "run-stage", "--stage", stage)
        if RUN_INNER_CURVES:
            run_cli("experiments/cross_validation/run.py", "--config", CONFIGS["cv"], "inner-learning-curves")
    '''), md('''
        ## Outer-fold PHYLTER training and control models
        Random tree replicates preserve topology and branch lengths while permuting all tip labels. Each replicate uses the same permuted tree for training and both evaluation partitions. Smoke mode uses two randomized trees and one model seed, with outputs isolated from paper mode.
    '''), code('''
        run_cli("experiments/cross_validation/run.py", "--config", CONFIGS["cv"], "outer-evaluate")
    '''), code('''
        run_cli("experiments/model_comparison/standard_vae.py", "--config", CONFIGS["comparison"], "--resume")
    '''), code('''
        run_cli("experiments/model_comparison/random_tree.py", "--config", CONFIGS["comparison"], "--resume")
    '''), md('''
        ## Inspect and save all training/test metrics
    '''), code('''
        cv_results = pd.read_csv(RESULT_ROOT / "cv" / "outer_evaluation" / "outer_train_test_all_runs.csv")
        vae_results = pd.read_csv(RESULT_ROOT / "cv_outer_comparison_same_tree" / "outer_standard_vae" / "outer_test_all_runs.csv")
        random_results = pd.read_csv(RESULT_ROOT / "cv_outer_comparison_same_tree" / "outer_random_tree" / "outer_test_all_runs.csv")
        for label, frame, spaces in [("PHYLTER", cv_results, ["phylo", "resid"]), ("Standard VAE", vae_results, ["full"]), ("Random tree", random_results, ["phylo"])]:
            columns = ["outer_fold", "partition", "recon_accuracy"] + [metric for s in spaces for metric in (f"rho_{s}", f"knn_tree_k10_{s}")]
            print(label)
            display(frame[columns])
        print("Fold plans, models, tree permutations and evaluation CSVs:", RESULT_ROOT)
    ''')]


def figures(archive, *, setup=None):
    setup = [*bootstrap(archive), *paths_cell()] if setup is None else setup
    return [md('''
        # PHYLTER — analysis and manuscript figures (Colab)
        This notebook uses saved training results. For the initial all-taxa smoke check, run the final-training notebook first; the full-model figures can be drawn without running CV. Set `RUN_FIGURE_2=True` after the cross-validation notebook is complete. Paper mode defaults to reproducing all implemented figures. Manually assembled diagrams and Excel tables remain separate.
    '''), *setup, md('''
        ## Optional simulated fossils and Main Fig. 2
        Requires saved CV PHYLTER, Standard VAE and Random tree checkpoints/results. The simulation uses the unmasked reference baseline and positive target total missingness fractions. Results are saved before the figure is drawn.
    '''), code('''
        RUN_FIGURE_2 = (MODE == "paper")
        RUN_ALL_TAXA_FIGURES = True  #@param {type:"boolean"}
        FIGURE_ROOT = RESULT_ROOT / "figures"
        if RUN_FIGURE_2:
            run_cli("experiments/pseudo_fossil/run.py", "--config", CONFIGS["pseudo"], "run")
            options = ["--random-draws", 20, "--bootstrap-reps", 100] if MODE == "smoke" else []
            run_cli("experiments/pseudo_fossil/evaluate.py", "--config", CONFIGS["pseudo"], *options)
            run_cli("figures/main/figure_2.py", "--cv-config", CONFIGS["cv"], "--comparison-config", CONFIGS["comparison"], "--pseudo-config", CONFIGS["pseudo"], "--output-dir", FIGURE_ROOT / "main" / "figure_2")
    '''), md('''
        ## Verify saved all-taxa model results
        The displayed metrics are the same as those saved by the final-training notebook. In smoke mode the single available seed is used for the representative-seed plots.
    '''), code('''
        if RUN_ALL_TAXA_FIGURES:
            metrics = final_metrics(CONFIGS)
            display(metrics)
    '''), md('''
        ## Main Figures 3 and 5; Extended Data 1, 2, 3, 5 and 6
    '''), code('''
        if RUN_ALL_TAXA_FIGURES:
            main = FIGURE_ROOT / "main"
            extended = FIGURE_ROOT / "extended_data"
            latent_config = CONFIGS["latent"]
            run_cli("figures/main/figure_3.py", "--config", latent_config, "--panels", "ab", "c", "d", "--output-dir", main)
            run_cli("figures/main/figure_5.py", "--config", latent_config, "--output-dir", main)
            for script in ("figure_1.py", "figure_2.py", "figure_2a.py", "figure_2bc.py", "figure_3.py"):
                run_cli(f"figures/extended_data/{script}", "--config", latent_config, "--output-dir", extended)
            for dataset in ("rea", "sea"):
                run_cli("figures/extended_data/figure_5.py", "--dataset", dataset, "--config", latent_config, "--output-dir", extended)
    '''), md('''
        ## Character response analysis and Supplementary Fig. 1
        General traversal uses the zero vector and endpoint Hellinger distance. The separately requested supplementary analysis uses the extant posterior mean and maximum pairwise Hellinger across seven positions. Extended Data Fig. 4 and 7 use the fixed comparisons described in the manuscript code.
    '''), code('''
        if RUN_ALL_TAXA_FIGURES:
            for dataset, paper_seed in (("rea", 4), ("sea", 5)):
                seed = 0 if MODE == "smoke" else paper_seed
                for traversal in ("general", "extant_mean"):
                    run_cli("experiments/decoder_traversal/run.py", "--config", CONFIGS[f"{dataset}_phylter"], "--seed", seed, "--mode", traversal)
                if MODE == "paper":
                    run_cli("experiments/decoder_traversal/run.py", "--config", CONFIGS[f"{dataset}_phylter"], "--seed", seed, "--mode", "taxonwise")
            for script in ("figure_4.py", "figure_7.py"):
                run_cli(f"figures/extended_data/{script}", "--config", CONFIGS["latent"], "--output-dir", extended)
            run_cli("figures/supplementary/figure_1.py", "--config", CONFIGS["latent"], "--output-dir", FIGURE_ROOT / "supplementary")
    '''), md('''
        ## Inventory of generated files
    '''), code('''
        files = sorted(str(path.relative_to(RESULT_ROOT)) for path in RESULT_ROOT.rglob("*") if path.is_file() and path.suffix in {".svg", ".pdf", ".png", ".csv"})
        display(pd.DataFrame({"file": files}))
        print("Result directory:", RESULT_ROOT)
    ''')]


def main():
    archive = source_archive()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, cells in [("01_Cross_validation", cross_validation(archive)),
                        ("02_Final_training", training(archive)),
                        ("03_Analysis_and_figures", figures(archive))]:
        notebook = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "colab": {"name": f"{name}.ipynb", "provenance": []}, "accelerator": "GPU"})
        nbf.validate(notebook)
        path = OUTPUT / f"{name}.ipynb"
        nbf.write(notebook, path)
        print(path)


if __name__ == "__main__":
    main()
