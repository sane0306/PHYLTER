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

## Google Colab

Use `notebooks/Colab_train.ipynb` for the full Colab workflow: GitHub clone → Google Drive data copy → preprocessing → training → figures → Google Drive result copy. Edit the clearly marked GitHub and Drive path cells before running. `notebooks/Colab_results.ipynb` reloads saved results from Google Drive and regenerates summaries and figures without training.

## Evaluate and summarize

```bash
python scripts/evaluate.py --config configs/default.yaml --seed 0
python scripts/summarize.py --run-root outputs --experiment phylter_baseline
```

The evaluation command reloads one final checkpoint and prints its L20 metrics. The metrics match L20: reconstruction and polymorphism-aware reconstruction accuracy; `rho_phylo`, `rho_resid`, and `rho_full`; tree kNN preservation; clade/family kNN accuracy; and biased Gaussian HSIC with per-space median-heuristic bandwidth. Training histories additionally contain KL terms, distance loss, and gradient norm. The summaries create `summary_table.csv` and curve figures in `plots_train/` and `plots_eval/`.

## Figures

Open `notebooks/Analysis.ipynb` for saved-result summaries and `notebooks/Figure_generation.ipynb` for reproducible curve figures. Neither Notebook contains training logic; each calls the reusable `src/` modules.

## Cross-validation

CV and tuning are isolated from the L20 baseline in `configs/cv.yaml`, `configs/tuning.yaml`, and `scripts/cv.py`. They use 100 epochs, AdamW, fixed model seeds, fixed all-data state vocabulary, fixed folds, KL annealing, and a constant phylogenetic-loss weight. They never alter `scripts/train.py`.

```bash
# Run once: assign whole Families to balanced fixed outer/inner folds.
python scripts/cv.py make-folds

# Stage 1a needs no prior manual decision.
python scripts/cv.py run-stage --stage stage1a_architecture
```

After reviewing `outputs/cv/stage1a_architecture/`, record the selected candidate's dotted settings in `configs/decisions.yaml` for every outer fold. Then run each subsequent stage in order:

```bash
python scripts/cv.py run-stage --stage stage1b_optimizer
python scripts/cv.py run-stage --stage stage2_total_latent_dimension
python scripts/cv.py run-stage --stage stage3_latent_partition
python scripts/cv.py run-stage --stage stage4_beta_max
python scripts/cv.py run-stage --stage stage4b_independent_kl
python scripts/cv.py run-stage --stage stage5_eta_max
python scripts/cv.py outer-evaluate
python scripts/ablation.py
```

No validation score is used to choose a winner automatically. Each stage writes raw per-seed validation data, seed mean/standard deviation tables, learning curves, and comparison figures. `decisions.yaml` is the researcher-controlled audit trail and must be populated per outer fold using inner-CV results only. Outer-test taxa are evaluated only after the outer-train model is complete. Families never cross folds; the greedy fold assignment balances taxon counts and the observed `Clade` composition, and its exact assignments and balance tables are saved under `outputs/cv/folds/`.

### Validation histories and seed batches

The per-epoch train/validation curves belong to an **inner-CV stage**, not to
`outer-evaluate`. Run a stage with `scripts/cv.py run-stage --stage <name>`;
each inner run then writes:

```text
outputs/cv/<stage>/runs/<candidate>/outer<fold>/inner<fold>/seed<seed>/
  train_history.csv
  validation_history.csv
```

`validation_history.csv` contains the held-out inner-fold objective (loss,
reconstruction, KL terms, and distance loss) at each configured evaluation
epoch. By contrast, an outer-evaluation run deliberately has no validation
history: its held-out partition is the outer test set and is evaluated once,
only after training. Old one-byte `validation_history.csv` files in an
`outer_evaluation/` directory are therefore stale artifacts, not usable
validation data.

`configs/cv.yaml` is the phase-1 configuration and runs seeds 0–4. After it
has completed, rerun the same command with `--config configs/cv_seeds_0_9.yaml`
to extend to seeds 5–9. Resume logic reuses complete saved runs and preserves
the fixed fold plan, so the second invocation adds runs rather than repeating
the first five seeds.

Stage 1 and Stage 2 are Standard VAE controls: Stage 1 fixes `latent_dim=8`, `beta_max=0.01`, and `eta=0`; Stage 2 selects total latent capacity before a split allocation exists. Stage 3 introduces the phylo/residual split, Stage 4 searches only `beta_max` using the fixed KL annealing shape, and Stage 5 searches a constant `eta_max` applied for all 100 epochs. Edit Stage 3's allocation list after Stage 2 where necessary; invalid allocations are skipped rather than silently changed.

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
