# PHYLTER

Research implementation of **PHY**logeny-guided **L**atent **T**rait **E**ncoding and **R**esidualization.

This repository implements PHYLTER and its capacity-matched Standard VAE control. Both models share the categorical encoder and decoder. PHYLTER optimizes character-balanced reconstruction, independent KL losses for its two latent components, and a phylogenetic-distance loss using mean pairwise distance normalization.

## Environment

```bash
conda env create -f environment.yml
conda activate phylter
```

Alternatively, install `pip install -r requirements.txt` in an existing Python environment. CUDA is selected automatically when PyTorch can use it; set `training.device: cpu` in the YAML for CPU-only reproducibility.

## Data placement and molecular teacher-tree preparation

The REA and SEA workflows take the previously corrected 4,172-tip molecular reference as an input. Its Toxicofera relationship is `((Anguimorpha, Iguania), Serpentes)` and its branch lengths are those of the original Zheng & Wiens reference. The topology adjustment was performed separately from PHYLTER. Teacher-tree preparation matches taxa, applies the dataset-specific MRCA rules, prunes the tree and validates the supplied clade relationship.

The repository includes the following three input files in `data/raw/`. They are available immediately after cloning the private repository:

```text
Zheng_Wiens_2016_SerpentesSister.newick
Reeder2015_morphology_with_taxonomy_by_species.xlsx
Simoes_2026_morphological_matrix.xlsx
```

### REA (Reeder et al., 2015)

Direct species matches take priority. For unmatched taxa, a monophyletic genus is collapsed to its MRCA or represented by its single available congener. The specified Platysaurus imperator proxy uses the six-species MRCA excluding P. pungweensis.

```bash
python scripts/prepare_teacher_tree.py --config configs/default.yaml
python scripts/preprocess.py --config configs/default.yaml --prepare-tree
python scripts/preprocess.py --config configs/final_all_taxa.yaml
```

This produces `data/interim/REA_teacher_tree_SerpentesSister.newick` (141 extant tips), the extant-only and all-taxa training bundles (141 and 192 taxa, 691 characters), and a mapping audit under `data/interim/rea_teacher_tree/`. The original REA tree can be reproduced separately with `configs/legacy_rea_tree_from_source.yaml`.

### SEA (Simões et al., 2026)

For SEA, exact species and taxonomic-synonym matches are retained. Unmatched species are placed as zero-length tips at the MRCA of their available congeners, with non-monophyletic placement documented in the audit. The Rhinophis melanogaster / Uropeltis melanogaster synonym is explicitly supported.

```bash
python scripts/preprocess.py --config configs/sea_all_taxa.yaml --prepare-tree
```

This produces `data/interim/SEA_teacher_tree_SerpentesSister.newick` (95 extant tips), the all-taxa SEA bundle (166 taxa, 394 characters), and an audit under `data/interim/sea_teacher_tree/`. The SEA tip-order file preserves the order of the earlier corrected `Simoes2026_teacherTree_2.newick`. Sibling ordering preserves the supplied topology and all branch lengths.

The separate `configs/sea_tree_from_source.yaml` reproduces the attached notebook's alternative 4,169-tip time-scaled reference (`Zhena,2016_Tree_Ape_S3.newick`). It uses separate output paths because its molecular distances differ from the training reference above.

### Other datasets

Edit `configs/custom_data.yaml` to specify a CSV, TSV or Excel morphology matrix with a `Taxon` column and numbered `Mor.*` characters, and the user-provided, reconciled Newick tree. Configure living/fossil filtering as needed. Taxa absent from the tree can be retained for reconstruction when `allow_morphology_only_taxa` is true.

```bash
python scripts/preprocess.py --config configs/custom_data.yaml
```

Processed bundles preserve tree-tip order, dense character-state vocabulary, missingness masks, uniform polymorphic targets and mean-scaled patristic distances. Compact `(13)` in REA is encoded as states 1 and 3, with probability 0.5 for each. Legacy configurations retain the archived state interpretation to load historical models. The three listed raw inputs are tracked in Git. Other raw files and all generated datasets are excluded from Git.

## Train

```bash
python scripts/train.py --config configs/default.yaml
```

The default configuration is the selected PHYLTER model (8 latent dimensions, 6 phylogenetic and 2 residual dimensions, 100 epochs, AdamW, final KL weights 0.0003 and 0.001, constant distance weight 6). New results are written under `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/`. The earlier eta=1 checkpoints can be loaded using `configs/legacy_eta1_all_taxa.yaml` and `configs/legacy_eta1_pseudo_fossil.yaml`; reevaluation now uses the current manuscript definitions. Previously calculated metrics belong to prior runs.

For all-taxa training, run preprocessing and training with `configs/final_all_taxa.yaml` (REA) or `configs/sea_all_taxa.yaml` (SEA). SEA uses the shared reference and morphology matrix to generate the corrected teacher tree.

`training.model_seeds` controls model initialization/training randomness. `training.split_seed` is stored separately and does not alter the full-data training workflow.

## Evaluate and summarize

```bash
python scripts/evaluate.py --config configs/default.yaml --seed 0
python scripts/summarize.py --run-root outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/extant --experiment phylter_final_extant
```

The evaluation command reloads a checkpoint and computes character-averaged reconstruction loss and accuracy, Spearman correlations, and tree kNN preservation from posterior means. Reconstruction accuracy excludes entries with multiple observed states, while reconstruction loss retains their uniform categorical targets. Standard VAE uses one unpartitioned eight-dimensional latent space and KL weight 0.0001 in the main comparisons and capacity tuning. Training histories additionally contain KL terms, distance loss, and the scheduled loss weights. The summaries create `summary_table.csv` and curve figures in `plots_train/` and `plots_eval/`.

## Figures

Open `notebooks/Analysis.ipynb` for saved-result summaries and `notebooks/Figure_generation.ipynb` for reproducible curve figures. Neither Notebook contains training logic; each calls the reusable `src/` modules.

## Cross-validation

CV and full-data training use the same model and objective implementations. The CV-specific configuration is in `configs/cv.yaml`, `configs/tuning.yaml`, and `scripts/cv.py`. They use 100 epochs, AdamW, fixed model seeds, fixed all-data state vocabulary, fixed folds, KL annealing, and a constant phylogenetic-loss weight.

```bash
# Run once: assign whole Families to balanced fixed outer/inner folds.
python scripts/cv.py make-folds

# Stage 1a needs no prior manual decision.
python scripts/cv.py run-stage --stage stage1a_architecture
```

After reviewing `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv/stage1a_architecture/`, record the selected candidate's dotted settings in `configs/decisions.yaml` for every outer fold. Then run each subsequent stage in order:

```bash
python scripts/cv.py run-stage --stage stage1b_optimizer
python scripts/cv.py run-stage --stage stage2_total_latent_dimension
python scripts/cv.py run-stage --stage stage3_latent_partition
python scripts/cv.py run-stage --stage stage4_independent_kl
python scripts/cv.py run-stage --stage stage5_eta_max
python experiments/cross_validation/run.py outer-evaluate
python experiments/model_comparison/standard_vae.py
python experiments/model_comparison/random_tree.py --resume
```

No validation score is used to choose a winner automatically. Each stage writes raw per-seed validation data, seed mean/standard deviation tables, learning curves, and comparison figures. `decisions.yaml` is the researcher-controlled audit trail and must be populated per outer fold using inner-CV results only. Outer-test taxa are evaluated only after the outer-train model is complete. Families never cross folds; the greedy fold assignment balances taxon counts and the observed `Clade` composition, and its exact assignments and balance tables are saved under `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister/cv/folds/`.

### Validation histories and seed batches

The per-epoch train/validation curves belong to an **inner-CV stage**, not to
`outer-evaluate`. Run a stage with `scripts/cv.py run-stage --stage <name>`;
each inner run then writes:

```text
outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv/<stage>/runs/<candidate>/outer<fold>/inner<fold>/seed<seed>/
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

If the sole purpose is a supplementary figure showing that the selected final
configuration has similar training and inner-validation trajectories, do not
run the manual tuning stages or `outer-evaluate`. After `decisions.yaml`
contains the already selected settings for all outer folds, run:

```bash
# Phase 1: 5 outer folds × 4 inner folds × 5 seeds = 100 curve runs.
python scripts/cv.py inner-learning-curves

# Optional phase 2: add seeds 5–9, resuming the prior 100 runs.
python scripts/cv.py --config configs/cv_seeds_0_9.yaml inner-learning-curves
```

This writes all individual histories to `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv/inner_learning_curves/`,
plus mean-with-SD plots and plots with a train/validation pair for each seed.
It never evaluates outer-test taxa.

To save final outer-test results for the same seed batches, run `outer-evaluate`
after the learning-curve run. With the phase-2 config this preserves the first
five results and adds seeds 5–9, yielding 5 outer folds × 10 seeds = 50 rows in
`outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv/outer_evaluation/outer_test_all_runs.csv`.

```bash
python experiments/cross_validation/run.py outer-evaluate
```

### Two parallel Colab workers

Do not use `cv_seeds_0_9.yaml` when two Colab accounts run concurrently. It is
for a sequential resume and concurrent writes would race on shared CSV files.
Instead, give each worker an independent output root:

```bash
# Worker A: seeds 0–4
python scripts/cv.py --config configs/cv_seed_batch_0_4.yaml inner-learning-curves
python scripts/cv.py --config configs/cv_seed_batch_0_4.yaml outer-evaluate

# Worker B: seeds 5–9
python scripts/cv.py --config configs/cv_seed_batch_5_9.yaml inner-learning-curves
python scripts/cv.py --config configs/cv_seed_batch_5_9.yaml outer-evaluate
```

Both workers must start with identical copies of `decisions.yaml` and
`outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister/cv/folds/fold_assignments.json`; do not regenerate folds separately.
After both workers finish, put both batch directories in one environment and
merge them without rerunning any model:

```bash
python scripts/merge_seed_batches.py \
  --batch outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv_seed_batch_0_4 \
  --batch outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv_seed_batch_5_9 \
  --output outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/cv_combined
```

The merged outer-test table has 50 rows, one for every outer-fold/seed pair.

The sequential tuning grid covers architecture, optimizer, initial latent dimension, phylogenetic/residual allocation, independent KL and distance weights 1–10. The independent KL grid was evaluated at eta=1. The new selected weights are beta_phylo=0.0003, beta_resid=0.001, eta=6. Rerun tuning and subsequent analyses using the corrected mean-normalized distance loss and character-averaged accuracy. The additional capacity and allocation comparisons use independent tuning files:

```bash
python scripts/cv.py --tuning-config configs/tuning_total_capacity_confirmation.yaml run-stage --stage stage6_total_capacity_confirmation
python scripts/cv.py --tuning-config configs/tuning_latent_partition_confirmation.yaml run-stage --stage stage6_latent_partition_confirmation
```

The allocation sensitivity configuration uses the new selected weights. To reproduce the historical allocation sensitivity figure (beta_phylo=0.001, beta_resid=0.01, eta=1), use `configs/legacy_eta1_latent_partition_confirmation.yaml`. The new refits use a distinct output directory.

## Pseudo-fossil placement from archived outer-fold models

`scripts/pseudo_fossil.py` performs a conservative pseudo-fossil evaluation:
each outer-test taxon is excluded from training, its PHYLTER `mu_phylo` vector
is compared with outer-training taxa, and the taxon is placed onto the pruned
molecular backbone by exhaustive least-squares optimisation. Latent distances
are calibrated to the molecular patristic-distance scale using outer-training
pairs only. Missingness is added to the pseudo-fossil only at inference.
The current experiment includes an unmasked baseline (plotted at 0%) and targets total missingness of 10–70% in 10% increments,
including the originally missing characters. Taxa already exceeding a target
are excluded from that condition. The achieved fraction (rounded to a whole character)
and the original fraction are recorded in placement rows; exclusions are recorded
in `pseudo_fossil_excluded_taxa.csv`. The historical eta=1 configuration explicitly
retains its original additional-observed masking definition.

For the eta=6 refit, complete outer evaluation with the fixed fold plan before running simulated fossils. `configs/pseudo_fossil.yaml` uses those checkpoints and verifies the saved outer-test metrics. For the earlier eta=1 archive, use `configs/legacy_eta1_pseudo_fossil.yaml` with the original archived files.

```bash
python scripts/preprocess.py --config configs/default.yaml
python scripts/pseudo_fossil.py run --config configs/pseudo_fossil.yaml
```

The main outputs under `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/pseudo_fossil/` are `fold_reconstruction_verification.csv`, the per-placement
table `pseudo_fossil_placements.csv`, and the missingness summary
`pseudo_fossil_missingness_summary.csv`.

## Main Figure 2

After preparing the extant morphology bundle and the fixed family-blocked
outer folds, run the selected outer models and the comparison models. The
four PHYLTER and four Standard VAE seeds are averaged within each of the five
outer folds. Each of the 20 randomized trees is made by permuting every tip
label of the same molecular tree while preserving all topology and branch
lengths. The same randomized tree supplies training and held-out reference
patristic distances in every fold. The Random tree model seed is fixed.

```bash
python experiments/cross_validation/run.py outer-evaluate
python experiments/model_comparison/standard_vae.py --resume
python experiments/model_comparison/random_tree.py --resume
python experiments/pseudo_fossil/run.py run --config configs/pseudo_fossil.yaml
python experiments/pseudo_fossil/evaluate.py
python figures/main/figure_2.py
```

For the Random tree experiment, `--prepare-only` writes the 20 Newick trees
and their full taxon-label assignments without model fitting. Saved tree
assignments, checkpoints, and metrics are in `cv_outer_comparison_same_tree/`.
The pseudo-fossil evaluation command validates eligible masking conditions and
saves the recovery source tables. The figure command validates complete model
runs and checks these saved tables against their original inputs before writing the five-panel figure as SVG, PDF and PNG,
with source-data CSVs, to `outputs/paper_beta_z0.0003_beta_y0.001_eta6_serpentes_sister_methods/figures/main/figure_2/`.
Panel d uses APE divided by the backbone diameter. Panel e uses crown-plus-stem
major-clade regions and nearest representative family stems; if a major clade
has no reference taxon in the backbone, its recovery result is excluded from
that metric. Confidence intervals bootstrap taxon-level averages across model
seeds and masking replicates. The zero tick represents unmasked original data;
positive ticks represent target total missingness.

## Latent-space UMAP and decoder traversal

The analysis commands accept the same all-taxa model configuration used to train
REA, SEA, Standard VAE or another compatible morphology matrix.

```bash
python experiments/latent_analysis/plot_umap.py --config configs/final_all_taxa.yaml --seed 4
python experiments/decoder_traversal/run.py --config configs/final_all_taxa.yaml --seed 4
python experiments/decoder_traversal/run.py --config configs/sea_all_taxa.yaml --seed 5
```

UMAP standardizes the latent coordinates before projection (45 neighbors,
minimum distance 0.45, spread 1, random state 0). The shared eight-clade palette
is specified in `src/latent_analysis.py`. The exported `plot_clade` records the
colour assignment, including missing extant labels inferred from uniquely assigned
extant families. Coordinates and SVG/PNG plots are saved
under each seed's `latent_analysis/` directory.

The default general decoder traversal is centred on the zero vector. Each axis
is traversed at seven positions from −3 to +3 extant posterior-mean standard
deviations, with every other coordinate fixed at zero. Character sensitivity
is the Hellinger distance between the endpoints. State probabilities and scales
are saved under `decoder_traversal/general/`. For the separate taxon-specific
Methods analysis, `--mode taxonwise` centres on each posterior mean and outputs
the maximum pairwise Hellinger distance among the seven positions.

## Extended Data latent-space figures

The following commands consume the saved final latent CSVs; they do not train
models. The dataset/model paths and representative seeds (REA 4, SEA 5) are
configured in `configs/latent_figures.yaml`.

```bash
# Extended Data Fig. 1b,c and Fig. 2d,e
python figures/extended_data/figure_1.py
python figures/extended_data/figure_2.py
# SEA Extended Data Fig. 3a–d and REA Main Fig. 3c,d
python figures/extended_data/figure_3.py
python figures/main/figure_3.py
# REA Extended Data Fig. 5a,b (single representative seed)
python figures/extended_data/figure_5.py
```

The pairwise plots use raw patristic and latent Euclidean distances. The
per-taxon SRC and TKP (k=5) points average across the ten seeds. The density
panel uses the representative PHYLTER seed, with the extant sample mean and
standard deviation for each coordinate. Mosasauria distance profiles use the
median across ten seeds for each fossil–extant pair, followed by the median
and range across the seven fossils (SEA includes Tetrapodophis). The Fig. 5
heatmaps use the representative seed's raw Euclidean distances. They preserve
the molecular tree topology and branch lengths and draw extant colour bars
in the plotted tree-tip order.

The supplied UMAP notebooks draw fossils in black. The current default
retains this convention and the shared extant clade palette; heatmaps mark
only the known focal fossil groups and use grey otherwise. A future fossil
reference-group annotation CSV can be supplied with `--annotations` for UMAP
and heatmaps. Optional annotation columns are `reference_clade`,
`fossil_group`, `display_order`, and `label`, keyed by `taxon`.
Representative-seed plots and corresponding CSV source data are saved as
SVG/PDF/PNG in the configured figure-output directories.

## Remaining manuscript figures and source data

These commands consume final PHYLTER checkpoints, latent CSVs and seed histories.
The revised morphology parser and corrected teacher trees are shared by every
analysis. Previously selected fixed body-form labels are stored without old
latent values in `configs/bodyform_taxon_annotations.csv`.

```bash
python figures/main/figure_5.py
python figures/extended_data/figure_2a.py
python figures/extended_data/figure_2bc.py
python figures/extended_data/figure_4.py
python figures/extended_data/figure_7.py
python experiments/decoder_traversal/run.py --config configs/final_all_taxa.yaml --seed 4 --mode extant_mean
python experiments/decoder_traversal/run.py --config configs/sea_all_taxa.yaml --seed 5 --mode extant_mean
python figures/supplementary/figure_1.py
```

- Fig. 5 uses extant-standardized REA R1 and sign-reversed SEA R2, with group
  means, interquartile and 2.5–97.5 percentile ranges. Mosasauria is `#d35f5fff`;
  SEA includes Tetrapodophis among its seven focal fossils.
- Extended Data Fig. 2a uses the illustrated 20 extant taxa, arranged according
  to the corrected pruned tree. Agreement excludes missing and polymorphic
  observations. Observable raw character codes and predictions are exported.
- Extended Data Fig. 2b,c average final-model evaluation histories across all
  ten seeds, with sample SD bands.
- Extended Data Fig. 4 retains the original Gauthier nine and Reeder six
  character sets. For each observed taxon, one dimension is set to its actual
  posterior coordinate while all other dimensions are held at extant means.
  Signed changes and mean absolute responses of the observed state probability
  (state-set probability for polymorphism) are exported.
- Extended Data Fig. 7 uses that extant-mean coordinate baseline. For each
  character, the state maximizing the smaller of the Mosasauria and Serpentes
  mean predicted probabilities is selected, and its change from baseline is
  exported. The default candidate displays use shared probability ≥0.75 and
  change ≥0.15; the historical supporting-state overlays are omitted. SEA uses
  the seven focal fossils as in Fig. 3d and Fig. 5.
- Supplementary Fig. 1 uses the separate extant-mean traversal, with maximum
  pairwise Hellinger across seven positions (−3 to +3 extant SD). Character
  columns follow the original matrix order. The full probabilities and tied
  modal states are saved as CSV. General zero-centred endpoint traversal
  remains available via `--mode general`.

Extended Data Fig. 1a and Fig. 8 are assembled from the existing final-seed
`summary_table.csv` and CV `inner_validation_seed_summary.csv`/run tables in
Excel. Main Fig. 4's hand-assembled panels are retained as authored artwork.

## Project layout

```text
PHYLTER/
├── configs/       # baseline, tuning, and CV settings
├── data/          # tracked paper inputs and local generated datasets
├── experiments/   # CV, model comparisons, pseudo-fossils and latent analyses
├── figures/       # paper figure-generation scripts
├── notebooks/     # analysis/figure consumers of src
├── outputs/       # run artifacts (not tracked)
├── scripts/       # command-line workflow entry points
└── src/           # preprocessing, model, losses, metrics, training, export
```

## Local notebooks for collaborators

Clone the repository after accepting the GitHub collaborator invitation:

```bash
git clone https://github.com/sane0306/PHYLTER.git
cd PHYLTER
conda env create -f environment.yml
conda activate phylter
python -m pip install jupyterlab ipykernel
python -m ipykernel install --user --name phylter --display-name "Python (PHYLTER)"
jupyter lab
```

Alternatively, create a Python 3.10–3.12 virtual environment and install
`requirements.txt`, `jupyterlab` and `ipykernel` with pip. Select the PHYLTER
kernel in JupyterLab. The three paper input files are included in `data/raw/`.
The two teacher trees are regenerated from the corrected reference and the
morphology matrices during preprocessing.

Open the notebooks under `notebooks/local/`:

1. `02_Final_training.ipynb` — both complete matrices, PHYLTER and Standard VAE,
   saved checkpoints, latent coordinates, reconstruction accuracy, Spearman
   correlation and tree k-NN preservation.
2. `01_Cross_validation.ipynb` — independent REA extant-only family-blocked CV,
   optional inner tuning, and the VAE and Random tree controls.
3. `03_Analysis_and_figures.ipynb` — consumes saved results to perform the
   simulated-fossil analysis, latent and traversal analyses, and implemented
   manuscript figures. Set `RUN_FIGURE_2 = True` after the CV workflow has
   finished if running in smoke mode.

The initial `MODE = "smoke"` tests the real datasets with one epoch and one
model seed. The CV test uses two randomized trees. Change `MODE` to `"paper"`
inside each notebook to run the selected manuscript settings. Paper mode uses
100 epochs, ten final-training seeds and twenty randomized tree replicates.
All generated input bundles, configs, models, tables and plots are isolated
under `outputs/local_notebooks/`, with separate directories for smoke and
paper mode. Use the same mode in all three notebooks when sharing results.

The submitted morphology workbooks are stored under their canonical filenames.
The submitted corrected reference is stored as
`Zheng_Wiens_2016_SerpentesSister.newick`. The generated REA and SEA teachers
were checked against `REA_teacher_tree.newick` and `SEA_teacher_tree.newick`
from the submission Source Data, respectively, and both matched byte for byte.

To regenerate the local notebooks after changing workflow cells, run
`python scripts/build_local_notebooks.py` with `nbformat` installed.

## Colab notebooks

Use `notebooks/colab/02_Final_training.ipynb` first to test all-taxa training.
`01_Cross_validation.ipynb` independently runs REA cross-validation and model
comparisons. `03_Analysis_and_figures.ipynb` consumes the saved results.
All three embed the same source snapshot and use the corrected reference tree
and existing morphology workbooks in Google Drive. Select `smoke` to test one
epoch and one model seed, or `paper` to reproduce the manuscript settings.
Outputs are isolated under `Test_PHYLTER/outputs/<mode>`. Run all notebooks with
the same mode and source snapshot when sharing results. No GitHub token is
required. To regenerate the notebooks after changing source code, run
`python scripts/build_colab_notebooks.py` with `nbformat` installed.
