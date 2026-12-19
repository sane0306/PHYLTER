#!/usr/bin/env python3
"""Build local notebooks sharing the Colab experiment cells and repository code."""
from pathlib import Path

import nbformat as nbf

from build_colab_notebooks import code, md, training, cross_validation, figures

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "local"


def setup_cells():
    return [md('''
        ## 1. Local environment
        Clone the PHYLTER repository and open this notebook using a Python kernel with the repository dependencies installed. See the repository README for environment setup. The included paper inputs are found automatically, whether Jupyter starts at the repository root or in this notebook's directory.
    '''), code('''
        import os
        import sys
        from pathlib import Path

        PROJECT_ROOT = next(
            (path for path in (Path.cwd(), *Path.cwd().parents)
             if (path / "src" / "colab_runtime.py").is_file()
             and (path / "configs" / "default.yaml").is_file()),
            None,
        )
        if PROJECT_ROOT is None:
            raise RuntimeError("Open Jupyter from the cloned PHYLTER repository.")
        os.chdir(PROJECT_ROOT)
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        print("Repository:", PROJECT_ROOT)
        print("Python:", sys.executable)
    '''), md('''
        ## 2. Data paths and run mode
        Select `smoke` for a one-epoch, one-seed check and `paper` for the manuscript settings. The corrected Zheng & Wiens reference and both morphological matrices are included in the repository. All generated results are written beneath `outputs/local_notebooks/`, separately for the two modes. Use the same mode in each notebook when sharing results.
    '''), code('''
        from src.colab_runtime import build_runtime_configs, run_cli, prepare_and_check, final_metrics
        import pandas as pd
        import torch
        from IPython.display import display

        MODE = "smoke"  # Change to "paper" for the complete manuscript runs.
        TEST_ROOT = PROJECT_ROOT / "outputs" / "local_notebooks"
        CORRECTED_TREE = PROJECT_ROOT / "data/raw/Zheng_Wiens_2016_SerpentesSister.newick"
        MORPHOLOGY = {
            "rea": PROJECT_ROOT / "data/raw/Reeder2015_morphology_with_taxonomy_by_species.xlsx",
            "sea": PROJECT_ROOT / "data/raw/Simoes_2026_morphological_matrix.xlsx",
        }
        CONFIGS = build_runtime_configs(TEST_ROOT, CORRECTED_TREE, MORPHOLOGY, mode=MODE)
        RESULT_ROOT = TEST_ROOT / "outputs" / MODE
        print("Results:", RESULT_ROOT)
        print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    ''')]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, workflow in (("01_Cross_validation", cross_validation),
                           ("02_Final_training", training),
                           ("03_Analysis_and_figures", figures)):
        cells = workflow(None, setup=setup_cells())
        cells[0].source = cells[0].source.replace("(Colab)", "(local)")
        for cell in cells:
            if cell.cell_type == "code":
                cell.source = "\n".join(line.split("  #@param", 1)[0] for line in cell.source.splitlines())
        notebook = nbf.v4.new_notebook(cells=cells, metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        })
        nbf.validate(notebook)
        path = OUTPUT / f"{name}.ipynb"
        nbf.write(notebook, path)
        print(path)


if __name__ == "__main__":
    main()
