# On the Effectiveness of Resampling for Supervised Graph Anomaly Detection

Code, per-trial results and analysis scripts for the paper

> Cyril Perosino, Rino Di Chiara and Hamida Seba. *On the Effectiveness of
> Resampling for Supervised Graph Anomaly Detection.* arXiv preprint, 2026.

The paper version corresponds to the tag `arxiv-v1` of this repository.

The study measures resampling (ROS, ROSE, SMOTE, MGS, ADASYN, island views,
GODM) under scarce labels on **8 organic and 9 injected node-anomaly
benchmarks**, across three detector families: default and tuned tree ensembles
on graph-aggregated features Φ = [X | PX | P²X], graph neural networks, and
in-context tabular models (TabPFN-v2, TFM4GAD). All methods share the same
labelled splits. The code separates allocation, transformation and training
weight. The local GraphSMOTE-inspired and GOSS-inspired controls are not
implementations of the original published methods.

`IMPLEMENTATION.md` holds the implementation details that Appendix C of the
paper refers to, the table of anchors to published numbers (Appendix D.8) and
the paired comparisons against both references.

## Layout

```
data/          dataset preparation (converters) and dataset statistics
engine/        launcher.py  experiment engine: splits, caches, scheduling, storage
               runners.py   registries of arms (samplers), learners and detectors
               plan.py      dataset panels, label protocols, (learner, arm) cells
               dataset.py   loading of the prepared graphs
models/        detectors: trees, GNNs, reference methods, GODM, LightGAD
samplers/      row and graph samplers (SMOTE family, SFFS islands, MRQ stars)
experiments/   one script per experiment family; each declares its training orders
analysis/      scripts that recompute the paper's numbers from results/
results/       archived per-trial results of every campaign of the paper
tables/        analysis outputs: CSVs, LaTeX tables, figure
```

Every script runs from the repository root as a module, for example
`python -m analysis.reproduce`. The data scripts run as files
(`python data/convert_mat_datasets.py`).

Paths:

- `data/`: prepared graphs (`GGDA_DATA_DIR` overrides it).
- `cache/`: feature, split and generation caches.
- `runs/`: new training runs. `GGDA_RESULTS_DIR` overrides it.
- `results/`: archived results, which are never written to.

## Installation

| Use | Environment |
|---|---|
| Recompute the tables from the archived results (no GPU, no dataset) | `environment.yml`, or `requirements-analysis.txt` for `analysis.reproduce` and `analysis.appendix_tables` alone |
| Train (CUDA) | `environment.yml`: exact export of the environment the experiments ran in (Python 3.10.20, PyTorch 2.7.0+cu128, DGL 2.4.0+cu124, PyG 2.6.1, XGBoost 1.7.6, scikit-learn 1.7.2) |
| TabPFN-v2 and TFM4GAD | `requirements-tabpfn.txt` (tabpfn 6.0.6), in a virtual environment layered on the conda one |

```bash
conda env create -f environment.yml          # creates the environment "ggda"
conda activate ggda
# TabPFN detectors only:
python -m venv --system-site-packages .venv-tabpfn
.venv-tabpfn/bin/pip install -r requirements-tabpfn.txt
```

## Recompute the paper's numbers without training

```bash
python -m analysis.reproduce
python -m analysis.cross_family table variance bandwidth
python -m analysis.appendix_tables
```

These commands read only `results/` and rewrite `tables/`:

- `analysis.reproduce` writes `tables/reproduce/` and `tables/references/`.
  It also checks, from the audits, that the mass-matched controls share their
  allocations and generated rows with the runs they are paired with.
- `analysis.cross_family` writes `tables/cross_family/` and the LaTeX tables of
  `tables/latex/`. Its parts `types`, `extras`, `recipe` and `ladder` also read
  the graphs and the per-node predictions, which training produces and which
  are not versioned. Their outputs are included.
- `analysis.appendix_tables` writes `tables/appendix/`. It was written after
  the paper's tables, to recompute values that had been computed without a
  script. In Table 31, the "Full" column pairs the archived ROSE runs in
  archive row order, which is how the printed intervals were obtained.

Intervals are 95% hierarchical paired bootstrap intervals (20,000 replicates,
seed 3407; `analysis/stats.py`): datasets are resampled, then seeds within
each dataset. Gains are averaged over seeds, then over datasets.

## Paper-to-code map

| Paper | Content | Command (`python -m …`) | Output in `tables/` | Archived runs in `results/` |
|---|---|---|---|---|
| Table 1 | Summary of the findings | summarises Tables 3–6, 22 and 30 | — | — |
| Table 2 | Detector configurations and strategies | `experiments.detector_families --census`; `engine/runners.py` | — | — |
| Table 3 | Resampling across detector families | `analysis.cross_family table` | `latex/table_cross_family.tex`, `cross_family/contrasts.csv` | all folders |
| Table 4 | Organic panel, per dataset | `analysis.cross_family table` | `latex/table_organic_datasets.tex`, `cross_family/organic_per_dataset.csv` | as Table 3 |
| Figure 1 | Where ROSE helps | `analysis.cross_family table types` (needs predictions) | `latex/cross_family_rose.pdf`, `cross_family/by_type*.csv` | as Table 3 |
| Table 5 | Injection recipe | `analysis.cross_family recipe ladder` (needs graphs and predictions) | `latex/table_recipe.tex`, `cross_family/recipe*.csv` | `results_rebuttal_inject_*`, `results_rebuttal_bwgnn_recipe`, `results_rebuttal_tabpfn_phi_recipe*` |
| Table 6 | Matched controls | `analysis.appendix_tables` (RFGraph); `analysis.reproduce` (XGBoost) | `appendix/matched_rf_adaptive.csv`, `reproduce/mass_contrasts.csv`, `reproduce/mechanism_summary.csv` | `results_rebuttal_rf_adaptive`, `results_w3_final`, `results_mechanism_reference`, `results_iclr_additions` |
| Table 7 | ROSE's kernel on the normal class | `analysis.appendix_tables` | `appendix/rose_sym.csv` | `results_rebuttal_rose_sym` |
| Table 8 | Static ROSE controls | `analysis.reproduce` | `reproduce/mechanism_summary.csv` (family `static`) | `results_rose_ablation`, `results_iclr_static_mass` |
| Table 9 | MGS | `analysis.cross_family table types` | `latex/table_mgs.tex` | `results_rebuttal_mgs*`, `results_rebuttal_tabpfn_phi_mgs` |
| Table 10 | ROSE bandwidth | `analysis.cross_family bandwidth` | `latex/table_bandwidth.tex`, `cross_family/bandwidth.csv` | `results_rebuttal_rose_bandwidth*` |
| Table 11 | Validation-based selection | `analysis.cross_family table` | `latex/table_selection.tex`, `cross_family/selection.csv` | as Table 3 |
| Table 12 | Dataset statistics | `python data/dataset_stats.py` (needs datasets) | `dataset_stats.csv` | — |
| Table 13 | (k, n) grid | `analysis.appendix_tables` | `appendix/budget_grid.csv` | `results_rebuttal_budget_grid` |
| Tables 14–15 | Detector leaderboards | `analysis.appendix_tables` | `appendix/leaderboard.csv` | `results`, `results_rebuttal_tuned_trees`, `results_rebuttal_gnn_baselines`, `results_rebuttal_consisgad`, `results_rebuttal_tfm4gad` |
| Tables 16–17 | Full supervision, XGBGraph / RFGraph | `analysis.appendix_tables` (mean ± SD); `analysis.reproduce` (means) | `appendix/fullsup.csv`, `reproduce/appendix_per_dataset.csv` (protocol `Pfull`) | `results` |
| Table 18 | Remaining samplers across detectors | `analysis.cross_family table` | `latex/table_cross_family_other.tex` | as Table 3 |
| Table 19 | Gains by anomaly type | `analysis.cross_family table types` (needs predictions) | `latex/table_types_detectors.tex`, `cross_family/by_type*.csv` | as Table 3 |
| Table 20 | Variance decomposition | `analysis.cross_family variance` | `latex/table_variance_detectors.tex`, `cross_family/variance.csv` | as Table 3 |
| Table 21 | Tree-minus-GNN margins | `analysis.cross_family extras` | `latex/table_margins.tex`, `cross_family/margins.csv` | as Tables 14–15 |
| Table 22 | Effect of tuning | `analysis.cross_family table` | `latex/table_tuning.tex`, `cross_family/tuning.csv` | `results`, `results_rebuttal_tuned_trees*` |
| Table 23 | Explicit degree and norm columns | `analysis.cross_family extras` | `latex/table_leak_columns.tex`, `cross_family/leak_columns.csv` | `results`, `results_rebuttal_leak_columns` |
| Table 24 | Frozen GNN encoders | `analysis.cross_family extras` | `latex/table_frozen_heads.tex`, `cross_family/frozen_heads.csv` | `results_rebuttal_bridge_*` |
| Tables 25–26 | Recipe, details and per graph | `analysis.cross_family recipe` (needs graphs and predictions) | `latex/table_recipe_appendix.tex`, `latex/table_recipe_graphs.tex` | as Table 5 |
| Table 27 | Candidate ladder | `analysis.cross_family ladder` (needs graphs and predictions) | `latex/table_ladder.tex`, `cross_family/ladder*.csv` | `results_rebuttal_inject_kladder`, `results_rebuttal_bwgnn_kladder` |
| Table 28 | Label-free scorers | no command (needs datasets and split masks): degree and ‖x‖ scored on the test nodes of the ten Scarce-20 splits, type masks from `analysis.cross_family.type_masks` | — | — |
| Table 29 | Same recipe on organic graphs | `analysis.appendix_tables` (All, AUROC, Rec@K, organic task); the type and leak columns need predictions and datasets | `appendix/samegraph.csv` | `results_rebuttal_inject_organic`, `results` |
| Table 30 | Adaptive controls with RFGraph | `analysis.appendix_tables` | `appendix/matched_rf_adaptive.csv` | `results_rebuttal_rf_adaptive`, `results` |
| Table 31 | ROSE on one feature block | `analysis.appendix_tables` | `appendix/rose_blocks.csv` | `results_rebuttal_rose_blocks`, `results` |

## Results

Each campaign has its own folder under `results/`. The folder names are the
identifiers the campaigns were recorded under, and they are kept for
provenance. `results/results` holds the default-tree campaign. A folder holds:

- `trials.csv`: one row per fit, with dataset, split, label budget, strategy,
  effective method and fallback reason, validation and test AUROC, AUPRC,
  Recall@K and Brier score, and timings;
- `failures*.csv`: failed fits with their exception. Out-of-memory failures
  that were rerun are kept in `failures_oom_*.csv`;
- `MANIFEST.json` (or `CAMPAIGN.json` for the samplers inside GNNs): the
  declared orders, resolved configurations, library versions and source hashes
  of the campaign;
- `DESIGN.json` (mechanism controls only): the pre-declared design of the
  campaign;
- `audits/`: one JSON record per fit, with the resolved configuration, rows
  before and after resampling, class weight totals, hashes of the splits and
  of the generated rows, and the boosting trace. `analysis.reproduce` reads
  them.

`results/trunk_control_archive.csv` holds the 80 organic ROSE results at 200
trees of a historical trunk-control campaign. `experiments.rose200_organic`
reruns that configuration.

The manifests record the code paths and `git_commit` of the development
repository the campaigns ran from, which is not public. Absolute paths in error
traces are written relative to the repository, or as `$CONDA_PREFIX` for the
Python environment. Order names (`rb_*`, `iclr_*`, `p0_*`) differ between the
archived manifests and the current scripts. Trial keys do not contain the
order name, so new runs remain paired with the archived ones.

## Train

Training needs CUDA and the prepared datasets (see Datasets).

| Script (`python -m …`) | What it trains | Archived in `results/` |
|---|---|---|
| `experiments.default_trees` | default XGBGraph / RFGraph: static resampling, ADASYN, GODM, end-to-end detectors, raw features, label budgets, full supervision, adaptive mechanism controls | `results`, `results_adasyn`, `results_v3`, `results_w3_final` |
| `experiments.detector_families` | tuned trees, reference GNNs, TFM4GAD, TabPFN-v2 on Φ, frozen encoders, (k, n) grid, ROSE variants, injection recipes, MGS, MRQ | `results_rebuttal_*` |
| `experiments.gnn_hidden_samplers --learner {bwgnn,gatv2,ghrn,spacegnn}` | samplers at the hidden layer or input of a GNN | `results_bwgnn_rq1`, `results_gatv2_rq1`, `results_rebuttal_{ghrn,spacegnn}_resampling`, `results_rebuttal_{input_rose,mgs,mrq}_*` |
| `experiments.rose_ablation` | static ROSE mechanism controls | `results_rose_ablation` |
| `experiments.static_mass` | ROSE rows with full source weights | `results_iclr_static_mass` |
| `experiments.mechanism_additions` | ROSE at 200 trees on the injected panel, local GraphSMOTE/GOSS, class-mass control | `results_iclr_additions` |
| `experiments.mechanism_reference` | unit-weight reference of the adaptive controls | `results_mechanism_reference` |
| `experiments.matched_trunk` | adaptive samplers on the 100-tree static trunk | `results_table1_matched` |
| `experiments.no_trust_gate` | adaptive samplers on the canonical Φ | `results_no_trust_gate_20260831` |
| `experiments.rose_sym` | ROSE with noise on the normal class too | `results_rebuttal_rose_sym` |
| `experiments.rose200_organic` | historical organic ROSE control at 200 trees | `trunk_control_archive.csv` |

`experiments/static_ablation.py` holds the shared scheduler of the three
static-control scripts (`rose_ablation`, `static_mass`, `rose_sym`).

### Running a batch of trials

The engine expands each order into trials: datasets × cells × label budgets ×
seeds. It draws the label masks once per (dataset, protocol, budget, seed) and
reuses them for every method. It also skips trials already recorded in the
output folder, so an interrupted run resumes where it stopped.

```bash
python -m experiments.default_trees --census              # planned trials, nothing run
python -m experiments.default_trees --priority 1 --workers 8 --graph-workers 2
python -m experiments.default_trees --order static --dataset cora --seeds 0 --limit 1
python -m experiments.default_trees --retry_failed        # rerun the failed trials
```

The filters `--order`, `--priority`, `--protocol`, `--dataset`, `--learner`,
`--arm` and `--seeds` select a subset. `--workers` sets the processes of the
row path (tree learners on cached Φ). `--graph-workers` sets the processes of
the graph path (one dataset resident per worker). The TabPFN orders of
`experiments.detector_families` (`tfm4gad*`, `tabpfn_phi*`) run with the
interpreter of `.venv-tabpfn`.

Static resampling uses 100 trees at learning rate 0.3. The adaptive mechanism
controls use 200 trees at 0.05. GOSS adds a separate 30-tree pilot to its
100-tree refit.

Rerunning an archived trial gives back its AUPRC exactly for the tree
detectors, the default GNNs, GHRN, LightGAD+, TFM4GAD and the samplers inside
GNNs. Three methods are not deterministic on GPU from one run to the next:
GODM generation, SpaceGNN and TabPFN-v2 on Φ. On one Cora trial, they differed
from the archived value by up to 0.03 AUPRC.

## Extending

A new experiment is a script that declares orders and hands them to the engine:

```python
import os
os.environ.setdefault("GGDA_RESULTS_DIR", "runs/my_experiment")

from engine import launcher, plan

ORDERS = [launcher.Order("my_samplers", 1, plan.P0, plan.CORE,
                         plan.cells(("xgb_graph", "rose"), ("rf_graph", "my_sampler")))]

if __name__ == "__main__":
    launcher.main(ORDERS)
```

Methods are registered by name in `engine/runners.py`. `plan.cells` refuses
any (learner, arm) pair that the registries do not declare.

**A sampler on Φ rows** is a function that returns the augmented rows and an
audit dict. Register it in `ROW_AUGMENTERS`, then declare an arm in `ARMS`:

```python
def _my_rows(spec, Xtr, ytr, tr_idx, target, d):
    """Xtr, ytr: training rows of Φ; tr_idx: their node ids;
    d = n_neg - n_pos rows to add for a 1:1 target."""
    X_new = ...                                  # d synthetic anomaly rows
    return _append(Xtr, ytr, X_new, {"my_param": 1})

ROW_AUGMENTERS["my_rows"] = _my_rows
ARMS["my_sampler"] = Arm("my_rows", takes_alpha=True, note="what it does")
```

An arm either adds rows (`pos_weight="none"`, the default) or reweights
(`"auto"`), never both: the engine sets every sample weight in
`_apply_weights`.

**A learner on Φ rows** is any object with `fit(X, y, sample_weight=...)` and
`predict_proba`. Return it from `make_row_learner` and declare it in
`LEARNERS` as `Learner("row", "tree")`.

**A graph detector** subclasses `models.detector.BaseDetector`. It receives
`(train_config, model_config, data)` and implements:
- the classmethod `resolve_config(dataset) -> (config, source)`;
- `train() -> {"AUROC", "AUPRC", "RecK"}`, which sets `val_score`,
  `test_probs` (test-mask scores) and a JSON-serialisable `audit`.

Register it in `GRAPH_DETECTORS` as `GraphDetector("models.my_module:MyDetector")`
and in `LEARNERS` as `Learner("graph", "gnn")`. `models/gadbench_baselines.py`
is a short example.

## Datasets

No dataset is redistributed. Prepared DGL graphs go in `data/` (or in
`GGDA_DATA_DIR`). Experiment keys use underscores, while some file names use
hyphens; see `engine.launcher.DS_FILE`.

| Datasets | Source | Preparation |
|---|---|---|
| Reddit, Weibo, Amazon, YelpChi, T-Finance, Tolokers, Questions | GADBench archive: [Google Drive](https://drive.google.com/file/d/1txzXrzwBBAOEATXmfKzMUUKaXh6PJeR1/view?usp=sharing), see the [GADBench README](https://github.com/squareRoot3/GADBench) | files placed in `data/` as distributed |
| FDCompCN | [Split-GNN/SplitGNN](https://github.com/Split-GNN/SplitGNN) (`data/FDCompCN.zip`) | `python data/convert_organic_datasets.py` (downloads it) |
| Cora, CiteSeer, PubMed (injected) | `dataset/{cora,citeseer,pubmed}.mat` of [TrustAGI-Lab/ANEMONE](https://github.com/TrustAGI-Lab/ANEMONE) | `python data/convert_mat_datasets.py`, from `data/raw_mat/` |
| BlogCatalog, Flickr (injected) | `dataset/{BlogCatalog,Flickr}.mat` of [yixinliu233/SL-GAD](https://github.com/yixinliu233/SL-GAD) | `python data/convert_mat_datasets.py` |
| ACM (injected) | `dataset/ACM.mat` of [TrustAGI-Lab/CoLA](https://github.com/TrustAGI-Lab/CoLA) | `python data/convert_mat_datasets.py` |
| Amazon-Photo, Amazon-Computers, Coauthor-CS (injected here) | [shchur/gnn-benchmark](https://github.com/shchur/gnn-benchmark) `.npz` files | `python data/convert_injection_supports.py` (downloads them and injects anomalies) |

The six `.mat` files at these locations are byte-identical (md5) to the ones
used in the paper. `tables/dataset_stats.csv` (Table 12) can be used to check
the prepared graphs.

**Seeds.**
- Anomaly injection (`data/convert_injection_supports.py`) is deterministic,
  with seed 3407. The same-recipe-on-organic-graphs and second-recipe
  experiments use the three realisations 3407, 3408 and 3409.
- Scarce-label splits (`engine/launcher.py`): trial `s` = 0…9 uses
  `seed_value = 3407 + 10·s`. The masks are drawn from
  `numpy.random.default_rng(SeedSequence([seed_value, 0x5A11]))`.
  - The primary protocol reveals 20 anomalies and 80 normal nodes, with nested
    budgets 5, 10, 20 and 50 (longer prefixes of the same permutation).
  - Validation and test reservoirs do not change with the budget.
- Converter masks (`data/convert_mat_datasets.py`, 40/20/40 stratified):
  column `t` uses `random_state = 3407 + 10·t`. Full supervision uses the
  official GADBench masks, columns 0…9.

## TabPFN

TFM4GAD and TabPFN-v2 on Φ use the TabPFN-v2 classifier checkpoint
`tabpfn-v2-classifier.ckpt`, pinned in `models/tfm4gad.py`. Its sha256 is
`f65a35685aeef42e31b796d9bfa34e68d6fc780bc98e7bff7763802964cf435f`, and the
audits record it. The `tabpfn` package downloads it from
[Prior-Labs/TabPFN-v2-clf](https://huggingface.co/Prior-Labs/TabPFN-v2-clf).
The weights are not redistributed here; they are licensed under the Prior Labs
License 1.1. Built with PriorLabs-TabPFN.

## Licence

- The code written by the authors is under the MIT licence (`LICENSE`).
- The per-trial results and analysis outputs (`results/`, `tables/`) are under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Third-party code keeps its own terms (`THIRD_PARTY_NOTICES.md`). The ports of
  GADBench, SpaceGNN and LightGAD come from repositories that ship no licence:
  they are not covered by the MIT licence, all rights in them remain with their
  authors, and they will be removed at their request. The APF port is not
  included; its per-trial results are.

## Not included

Datasets, feature and split caches, GODM checkpoints, per-node prediction
arrays, manuscript sources and development tests are not part of this
repository. Training regenerates the caches and predictions. GODM has 169 of 170
successful primary trials per learner: Flickr seed 2 is excluded from both
sides of its contrasts. Historical failures remain recorded in the
`failures*.csv` files.
