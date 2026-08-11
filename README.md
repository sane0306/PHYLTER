# PHYLTER

Research implementation of **PHY**logeny-guided **L**atent **T**rait **E**ncoding and **R**esidualization.

This repository is a functional refactor of `L20.PhyloSplitVAE (4).ipynb`. That Notebook is the specification: PHYLTER preserves its species-level preprocessing, morphology encoding, architecture, objective, schedules, seed setup, and evaluation definitions. In particular, the objective is reconstruction + separated phylo/residual KL + phylogenetic-distance loss. It intentionally does **not** contain score loss or orthogonality loss.

## Environment

```bash
conda env create -f environment.yml
conda activate phylter
```

Alternatively, install `pip install -r requirements.txt` in an existing Python environment. CUDA is selected automatically when PyTorch can use it; set `training.device: cpu` in the YAML for CPU-only reproducibility.

## Data placement

Place the two inputs below in `data/raw/` (they are deliberately excluded from Git):

```text
data/raw/Reeder2015_morphology_with_taxonomy_by_species.xlsx
data/raw/create_ReederZheng_Tree.newick
```

Paths, column names, and filename conventions are configurable in `configs/default.yaml`.

## Preprocess

```bash
python scripts/preprocess.py --config configs/default.yaml
```

This creates `data/processed/reeder2015_species_processed_v1.pkl` plus taxon and trait metadata CSVs. Processing follows the L20 Notebook: extant taxa only, strict morphology/tree matching, molecular-tree tip order, dense per-character state maps, uniform targets for polymorphic observations, and a mean-scaled patristic-distance matrix.

## Train

```bash
python scripts/train.py --config configs/default.yaml
```

The default config is the L20 baseline: latent dimension 8, phylogeny dimension 6, four model seeds (0–3), 200 epochs, AdamW, categorical character-balanced reconstruction, separated KL schedule, and phylogenetic-distance schedule. Results are written to `outputs/phylter_baseline/seed*/` and aggregate histories are written at `outputs/` and experiment level.

`training.model_seeds` controls model initialization/training randomness. `training.split_seed` is stored separately and does not alter the present all-data L20 workflow.

## Evaluate and summarize

```bash
python scripts/evaluate.py --config configs/default.yaml --seed 0
python scripts/summarize.py --run-root outputs --experiment phylter_baseline
```

The evaluation command reloads one final checkpoint and prints its L20 metrics. The metrics match L20: reconstruction and polymorphism-aware reconstruction accuracy; `rho_phylo`, `rho_resid`, and `rho_full`; tree kNN preservation; clade/family kNN accuracy; and biased Gaussian HSIC with per-space median-heuristic bandwidth. Training histories additionally contain KL terms, distance loss, and gradient norm. The summaries create `summary_table.csv` and curve figures in `plots_train/` and `plots_eval/`.

## Figures

Open `notebooks/Analysis.ipynb` for saved-result summaries and `notebooks/Figure_generation.ipynb` for reproducible curve figures. Neither Notebook contains training logic; each calls the reusable `src/` modules.

## Cross-validation

`configs/cv.yaml` reserves independent outer/inner fold counts and a split seed. `scripts/cv.py` intentionally refuses to invent a split protocol: L20 trains on all taxa and does not specify held-out morphology semantics. Once a CV design is defined and validated against the study question, this isolated entry point can add it without changing model-seed behavior or the L20 baseline.

## Project layout

```text
PHYLTER/
├── configs/       # baseline, tuning, and CV settings
├── data/          # raw, interim, and processed data (not tracked)
├── notebooks/     # analysis/figure consumers of src
├── outputs/       # run artifacts (not tracked)
├── scripts/       # command-line workflow entry points
└── src/           # preprocessing, model, losses, metrics, training, export
```
