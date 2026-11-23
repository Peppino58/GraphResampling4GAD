# Implementation details

This file holds the implementation details that the paper's Appendix C points
to, with the file that implements each part, followed by two supplementary
tables: the anchors to published numbers (paper, Appendix D.8) and the paired
comparisons against both references. Throughout, Scarce-20 denotes the primary protocol: 20 labelled
anomalies and 80 labelled normals for training, a disjoint 20 + 80 for
validation, and the remaining nodes for testing. Φ is the fixed tabular
representation `[X | AX | A²X]` (two hops, mean aggregation).

| Part | Code |
|---|---|
| C.1 Detector configurations | `models/detector.py`, `models/new_residual.py` |
| C.2 Structural views | `samplers/sffs.py`, `samplers/dynamic.py` |
| C.3 Residual-guided mechanism controls | `models/new_residual.py` |
| C.4 Other operators | `samplers/smote.py`, `models/godm/` |
| C.5 Tuning protocol of the tree detectors | `models/tuned_trees.py` |
| C.6 Reference detectors | `models/gadbench_baselines.py`, `models/consisgad.py`, `models/spacegnn.py`, `models/tfm4gad.py`, `models/bwgnn_resampling.py`, `models/gatv2_resampling.py`, `models/frozen_encoder.py` |

The orders that run these detectors are declared in the scripts of
`experiments/`, from the panels and cells of `engine/plan.py`.

## C.1 Detector configurations

The two XGBGraph configurations use depth six and row and column subsampling
ratios of one:

| Trees | Learning rate | Tree method | Warm-up trees | Refresh blocks |
|---:|---:|---|---:|---|
| 100 | 0.3 | `gpu_hist` | 25 | 5 × 15 trees |
| 200 | 0.05 | `hist` | 50 | 5 × 30 trees |

The refresh schedules apply to residual-guided resampling. The mechanism
controls use the 200-tree configuration, whose unit-weight reference follows
the same block schedule without generating rows; blockwise training with 100
trees reproduces the static reference predictions exactly. Each contrast uses
its own configuration's reference, so the comparison between the two
configurations does not isolate any single hyperparameter.

## C.2 Structural views

Static island views select labelled anomalies uniformly and use the unbounded
sampler (paper, Appendix A). The bounded residual-guided sampler uses at most
20 nodes, acceptance probability 0.6, depth cap two and fan-out four. In the
mechanism controls an exhausted frontier restarts from a sampled node with
unexplored neighbours, and expansion draws from unvisited neighbours.

## C.3 Residual-guided mechanism controls

Warm-up hardness scores are winsorized at the 5th and 95th percentiles within
each class, then rescaled to [0, 1]. The generation budget is
round(0.5 · |V_L|), where V_L is the set of labelled training nodes. It is
distributed across refreshes with class-proportional quotas, exploration share
0.3, anomaly exploitation share 0.5, a one-refresh cooldown, and at most two
uses per source. Residual-guided SMOTE-Φ draws neighbours only from the
original labelled rows, with pools fixed across refreshes.

The fixed-mass rule transfers 10% of each represented class's weight from
original to generated rows in proportion to source weights; a class with no
generated rows retains its original weights. Direct reweighting and physical
duplication differ by at most 3.1 × 10⁻⁵ AUPRC points over 170 paired trials at
the default setting.

## C.4 Other operators

ADASYN-Φ and SMOTE-Φ use `imbalanced-learn` with five neighbours and class
parity. ADASYN's per-anchor rounding misses the 60-row ROS budget in 290 of 340
Scarce-20 trials, by 0.2 rows on average; its rows are then trimmed or
repeated. GODM uses the published implementation and default hyperparameters,
with the same generated rows for both learners and the positive-row budget of
ROS. A missing pre-trained checkpoint prevents its evaluation on Flickr seed 2,
which paired GODM contrasts exclude (169 trials per learner).

## C.5 Tuning protocol of the tree detectors

The tuned detectors reproduce the random search of GADBench (Tang et al.,
NeurIPS 2023 Datasets and Benchmarks): its search spaces for XGBGraph and
RFGraph, verbatim, and its rule of keeping the candidate with the highest
validation AUPRC. Two keys of each space, the number of aggregation hops L and
the aggregator, define the representation `[X | AX | … | A^L X]`, so the search
changes Φ as well as the learner; the default representation (L = 2, mean
aggregation) is the Φ of the main text.

**Search.** Each search evaluates 100 candidates: candidate 0, the default
detector, and 99 random draws. It is run separately for every split and every
arm. The draws depend on the split seed only, so all arms of a split evaluate
the same candidates and differ only in the training rows: unit weights (no
correction), positive rows weighted by n₋/n₊ = 4 (class weighting, as in
GADBench), or one-to-one oversampling by ROS, ROSE or SMOTE with unit weights.
Each arm selects its own candidate on the validation AUPRC of the split (20
anomalies and 80 normals, never resampled; ties go to the lowest candidate
index), so a configuration is never selected under class weighting and reused
for ROSE. Test labels are read only to score the selected candidate.

**Deviations from GADBench.** The budget is a fixed 100 candidates instead of a
wall-clock cap, so that it does not depend on hardware or differ across arms,
and draws use one seeded generator per split instead of one per dataset. The
learning rate and λ are mapped explicitly to the estimator's arguments. XGBoost
uses the CPU `hist` method, whereas the default detectors of the main text use
`gpu_hist`, so candidate 0 of the tuned XGBGraph is not bit-identical to the
default detector (for RFGraph it is). GADBench passes a bootstrap fraction of 1
to scikit-learn as the integer 1, which draws a single row per tree; we use the
whole training set, the evident intent.

**What the search selects, and its cost.** Over the 680 searches per learner of
the first four arms (17 datasets, 10 splits; the SMOTE arm was searched later
with the same candidates), the default representation is selected in 7.9%
(XGBGraph) and 8.8% (RFGraph) of cases, and candidate 0 in at most 3.5% of the
searches of any arm. The median time of a search on four CPU threads is 76 s
for XGBGraph with class weighting and 90 s with ROSE, and 27 s and 51 s for
RFGraph.

**The comparison is asymmetric.** Only the tree detectors were tuned. The graph
neural networks and TFM4GAD ran at their published configuration where one
exists and at a declared transfer configuration elsewhere (C.6).

## C.6 Reference detectors: sources, configurations and deviations

All detectors run on the same Scarce-20 splits, read only the training labels
for fitting, and select any checkpoint on validation AUPRC. A *published*
configuration is the one the authors ship for that dataset; a *declared
transfer* configuration is the fallback the authors' own code applies to
unlisted datasets or, where it has none, the choice stated in the table, made
before the results of that detector were read. No detector in this table was
tuned on our splits.

"Published" gives the datasets of our 17 for which the authors ship a
configuration ("one default": GADBench's semi-supervised setting uses a single
configuration for every dataset); the others use the transfer configuration.
"Imbalance" is the detector's own correction, kept in every row. All ports pin
an upstream commit and take splits and seeds from our protocol.

| Detector | Source | Published | Transfer configuration | Imbalance |
|---|---|---|---|---|
| BWGNN (Tang et al., ICML 2022) | GADBench | one default | n/a | CE weight n₋/n₊ |
| GraphSAGE (Hamilton et al., NeurIPS 2017) | GADBench | one default (a) | n/a | CE weight n₋/n₊ |
| GHRN (Gao et al., WWW 2023) | GADBench | one default | n/a | CE weight n₋/n₊ |
| GATv2 (Brody et al., ICLR 2022) | ours (text below) | n/a | one configuration | CE weight n₋/n₊ |
| PC-GNN (Liu et al., WWW 2021) | GADBench (b) | one default | n/a | CE weight n₋/n₊, kNN edges |
| ConsisGAD (Chen et al., ICLR 2024) | official (MIT) | 3/17 | T-Finance config | none (consistency loss) |
| SpaceGNN (Dong et al., ICLR 2025) | official | 7/17 | argparse defaults (c) | none |
| TFM4GAD (Liu et al., WWW 2026), TabPFNv2 | official | 6/17 | authors' `default` block | none (in-context) |
| TabPFNv2 (Hollmann et al., Nature 2025) on Φ | ours (paper, Appendix B) | n/a | default checkpoint | none (in-context) |

(a) GADBench's default on the organic datasets; on the nine injected datasets a
fixed configuration (64 hidden units, two layers, mean aggregation, dropout
0.3).
(b) GADBench's full-batch simplification of PC-GNN, not the original mini-batch
pick-and-choose samplers.
(c) Curvature standard deviation set to 0.015, the midpoint of the range the
authors draw from; upstream code does not run on unlisted datasets.

Pinned upstream commits, also recorded in the header of each port:

| Port | File | Upstream commit |
|---|---|---|
| GADBench detectors and search spaces | `models/gadbench_baselines.py`, `models/tuned_trees.py` | `f9aa021ce9b6c6580427fb633b596843be76ddc6` |
| ConsisGAD | `models/consisgad.py` | `36811c5bc79be49c9740f25a1f260496bb4736af` |
| SpaceGNN | `models/spacegnn.py` | `921c03ff879b239dab9b319b296fef3bc3bda2d2` |
| TFM4GAD | `models/tfm4gad.py` | `4bb8a5147a8589fe775ea8aa610d0e5a18ab0614` |

**GADBench detectors.** BWGNN, GraphSAGE, GHRN and PC-GNN use GADBench's
semi-supervised setting: one default configuration for every dataset, 200
epochs, patience 50, checkpoint on validation AUPRC, and a cross-entropy whose
positive class is weighted by n₋/n₊ = 4. GHRN is BWGNN on a graph from which
the 1.5% of edges with the smallest high-pass inner product are removed. The
GHRN and PC-GNN ports change memory use only (edge scores computed in blocks;
an exact CPU kNN instead of a CUDA kernel that fails on 12,047-dimensional
features); PC-GNN also computes edge distances in edge-id order, which equals
upstream's order on GADBench files and avoids deleting unrelated edges on our
files with appended self-loops.

**ConsisGAD.** The authors ship configurations for Amazon, YelpChi and
T-Finance; the other 14 datasets use the T-Finance configuration, the only
shipped one tuned for a single-relation graph at about 1% labels. Amazon and
YelpChi run on their homogeneous graph, as for every other detector, instead of
the three relations of the original. Validation nodes are excluded from the
unlabelled pool, the labelled batch is capped at the 100 training nodes
(upstream's loader would be empty), and the epoch is selected on validation
AUPRC instead of AUROC; all 100 epochs run, as upstream.

**SpaceGNN.** The authors' per-dataset parameters cover seven of our datasets;
FDCompCN and the nine injected datasets use the argparse defaults. The port
keeps the authors' 25 epochs and selects the epoch on validation AUPRC at every
epoch, whereas upstream selects on validation AUROC and macro-F1 at a tuned
threshold, checked every 25 epochs (with the shipped defaults, once, at the
last epoch). With 100 training nodes and batches of 50, training takes 50
optimiser steps against 25 upstream. Upstream also swaps the two mixing weights
in its validation call; we score validation and test with the same weights.

**TFM4GAD.** The graph is flattened, without labels, into a table of
Beta-wavelet (or mean-aggregation) features, log degree, log PageRank and a
16-dimensional Laplacian encoding (with a fixed eigensolver start vector, for
reproducibility); TabPFNv2 reads the 100 labelled rows as its context and
scores the test rows with no gradient step and no validation use. The authors'
configuration covers six of our datasets; Weibo, FDCompCN and the nine injected
datasets use its `default` block. TabPFNv2 refuses tables wider than 500
columns, so the published code fails on Weibo, Questions and the nine injected
datasets; there we enable TabPFN's own wide-table mode, in which each of the
eight ensemble members sees a random subset of 500 columns. These eleven cells
lie outside the method's published domain. In the context-resampling arms, only
the 100 context rows are oversampled, to 80 anomalies and 80 normals; with more
than 100 context rows TabPFN's preprocessing starts typing low-cardinality
columns as categorical, which the published method never does.

**Samplers inside BWGNN and GATv2.** The end-to-end arms resample the hidden
representation H that enters the classification head, at every epoch: ROS and
ROSE draw sources and noise with the same seed at each epoch, SMOTE and ADASYN
recompute neighbours in the current H, and synthetic rows keep the gradient of
their source rows. Neighbour search and bandwidth are detached; validation and
test nodes are never resampled. When no labelled anomaly has a normal among its
five nearest neighbours in H, ADASYN has no density signal and reverts to SMOTE
for that epoch. This occurs in 15% of the training epochs of BWGNN and of GHRN,
which shares this code, and in 23% of those of GATv2, almost all on the
injected benchmarks (33%, 32% and 47% of their epochs, against 0%, 0% and 3% on
the organic ones); the SpaceGNN runs do not record it. Island views and GODM
add the anomaly rows of their generated graphs, encoded by the same network.
Class weighting is applied only in its own arm. BWGNN uses GADBench's
architecture (two 32-unit layers, 96-dimensional H); GATv2 uses two layers of
four 8-channel heads with residual connections and a two-layer head. Both train
with Adam (learning rate 0.01) for up to 200 epochs with patience 50 and
validation-AUPRC selection, from an initialisation shared by all arms of a
split.

**Frozen-encoder bridge.** BWGNN and GraphSAGE are trained as in their
end-to-end rows and restored at the validation-selected checkpoint. The input
of their classification head, cached per split, is the representation on which
the XGBoost, Random Forest and MLP heads are fitted, with the same arms as on
Φ. GraphSAGE training is not bit-deterministic on GPU, so its own scores serve
as its end-to-end reference.

## Anchors to published numbers

This section completes Appendix D.8 of the paper. It checks our implementations
against published numbers on the seven GADBench datasets of our organic panel
(Reddit, Weibo, Amazon, YelpChi, T-Finance, Tolokers, Questions); no published
number exists at this budget for the nine injected datasets. All values are
test metrics × 100, mean over ten trials.

**(a) Official GADBench semi-supervised masks.** The default tree detectors run
on GADBench's official masks, which makes the comparison with GADBench's
Table 11 exact up to seeds: the largest AUPRC gap is 0.15 points (XGBGraph on
YelpChi), and the largest Recall@K gap 0.28 points (RFGraph on YelpChi). The
first seven columns are AUPRC per dataset; the last three are means over the
seven datasets.

| | Reddit | Weibo | Amazon | YelpChi | T-Fin. | Tolokers | Questions | AUPRC | AUROC | Rec@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBGraph, ours | 4.09 | 75.96 | 84.38 | 24.95 | 78.30 | 34.08 | 7.73 | 44.2 | 76.9 | 42.6 |
| XGB-Graph, GADBench T11 | 4.1 | 75.9 | 84.4 | 24.8 | 78.3 | 34.1 | 7.7 | 44.2 | 76.9 | 42.6 |
| RFGraph, ours | 4.46 | 73.78 | 70.72 | 23.65 | 81.13 | 35.77 | 10.07 | 42.8 | 77.4 | 40.7 |
| RF-Graph, GADBench T11 | 4.5 | 73.8 | 70.7 | 23.6 | 81.1 | 35.8 | 10.1 | 42.8 | 77.4 | 40.6 |

**(b) Scarce-20 splits against published results at the same 20/80 budget.**
Mean over the seven datasets. The draws differ, so only the level is
comparable. Our XGBGraph and RFGraph rows use class weighting, as GADBench
does.

| Method | AUPRC ours | AUPRC publ. | AUROC ours | AUROC publ. | Rec@K ours | Rec@K publ. | Source of the published row |
|---|---:|---:|---:|---:|---:|---:|---|
| XGBGraph, default | 44.5 | 44.2 | 77.0 | 76.9 | 42.9 | 42.6 | GADBench T11 |
| RFGraph, default | 43.7 | 42.8 | 77.9 | 77.4 | 41.9 | 40.6 | GADBench T11 |
| BWGNN | 41.7 | 41.8 | 76.4 | 75.5 | 42.9 | 42.4 | GADBench T11 |
| GHRN | 41.8 | 41.6 | 75.7 | 75.2 | 42.5 | 42.6 | GADBench T11 |
| PC-GNN | 38.5 | 39.7 | 73.2 | 73.3 | 39.3 | 40.3 | GADBench T11 |
| GraphSAGE | 25.8 | 25.4 | 69.2 | 68.6 | 29.0 | 28.9 | GADBench T11 |
| SpaceGNN | 44.1 | 44.7 | 77.2 | 77.6 | 43.2 | 43.9 | APF T1/T7/T8 (re-run by the APF authors) |
| ConsisGAD | 41.6 | 42.1 | 74.7 | 75.9 | 41.3 | 42.2 | APF T1/T7/T8 (re-run by the APF authors) |
| TFM4GAD (TabPFNv2) (d) | 65.8 | 66.7 | 86.3 | 87.4 | 62.4 | n/a | TFM4GAD T2 |

(d) Mean over the three datasets of the published table that are in our panel.
AUPRC per dataset, ours against published: Amazon 87.1/86.8, YelpChi 28.2/30.7,
T-Finance 82.1/82.8.

For SpaceGNN and ConsisGAD the published rows are baseline re-runs reported in
the APF paper (for SpaceGNN with a fixed configuration, like ours), so they
show agreement in level only. SpaceGNN's own random-search results (its
Table 13) give a mean AUPRC of 48.1 on the same seven datasets, 4.0 points
above our run.

## Paired comparisons against both references

Scarce-20, test AUPRC and paired gains (all × 100) with 95% intervals; starred
gains have intervals excluding zero. CW: class weighting; NR: unweighted
training without resampling. Each contrast uses its own configuration's
references (C.1).

| Method | Organic (8): AUPRC | Δ vs CW | Δ vs NR | Injected (9): AUPRC | Δ vs CW | Δ vs NR |
|---|---:|---:|---:|---:|---:|---:|
| **XGBGraph, 100 trees, learning rate 0.3** | | | | | | |
| No resampling | 41.78 | −0.16 [−0.80, +0.41] | n/a | 21.54 | +0.80 [−0.27, +1.87] | n/a |
| ROSE | 42.88 | +0.94 [−0.34, +2.45] | +1.10 [−0.14, +2.54] | 25.96 | +5.22* [+2.68, +7.43] | +4.42* [+2.41, +6.31] |
| **RFGraph** | | | | | | |
| No resampling | 42.76 | +1.24 [−0.54, +3.66] | n/a | 26.86 | +1.02 [−1.18, +3.05] | n/a |
| ROSE | 42.51 | +0.99 [−1.06, +3.47] | −0.25 [−1.63, +1.43] | 30.24 | +4.40* [+0.48, +8.55] | +3.38* [+0.41, +6.80] |
| **XGBGraph, 200 trees, learning rate 0.05** | | | | | | |
| No resampling | 42.26 | +0.19 [−0.39, +0.78] | n/a | 22.00 | +0.93* [+0.12, +1.80] | n/a |
| ROSE | 43.39 | +1.32 [−0.06, +2.86] | +1.13 [−0.06, +2.47] | 26.59 | +5.53* [+2.72, +7.91] | +4.60* [+2.15, +6.80] |
