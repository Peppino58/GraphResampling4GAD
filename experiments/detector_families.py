"""Resampling across detector families, on the shared P0 masks.

Every order reuses the P0 / Scarce-20 splits (20 anomalies + 80 normals for
training, a disjoint 20 + 80 for validation, seed ``3407 + 10 * trial``), so
each new row is paired with the archived ones by ``split_key``.

    tuned_trees        XGBGraph / RFGraph with GADBench's random search, selected
                       on validation, with and without resampling arms
    gnn_baselines      PC-GNN, GHRN (GADBench), ConsisGAD, SpaceGNN (official
                       code), each as published
    tfm4gad            TFM4GAD (TabPFN-v2 in-context on a label-free graph table)
    tfm4gad_resampling the same, with ROS / ROSE on the in-context rows only
    tabpfn_phi         TabPFN-v2 in-context on Φ with the samplers of the trees
    bridge_*           frozen BWGNN / GraphSAGE encoder; its embedding H is the
                       new Φ for the resampling arms and a retrained head
    budget_grid_n*     (k, n) in {5,10,20} x {20,40,80} labelled anomalies x
                       normals on PANEL_6, default trees, none / CW / ROSE
    rose_blocks        ROSE noise restricted to the X, PX or P²X block of Φ
    rose_bandwidth     ROSE with its window multiplied by 0.1, 0.25, 0.5 or 2
    rf_adaptive        adaptive mechanism controls with RFGraph as the final
                       learner, on the frozen XGBoost residual allocation
    leak_columns*      Φ plus explicit in-degree and ||x||2 columns (`phi_dn`)
    inject_*           the injection recipe on organic graphs, a second recipe,
                       and the ladder of swap candidates
                       (graphs built by data/convert_injection_supports.py)
    mgs, mrq           Multivariate Gaussian SMOTE; UniGAD's MRQ star as a view
    tabpfn_phi_*       the same arms on TabPFN-v2's Φ context

The samplers inside GNNs are in experiments/gnn_hidden_samplers.py.

    python -m experiments.detector_families --census
    python -m experiments.detector_families --order gnn_baselines --seeds 0 --dataset cora
    python -m experiments.detector_families --order tuned_trees --graph-workers 8

Each order writes to runs/detector_families/<order>/ unless GGDA_RESULTS_DIR is
set; the archived rows are in the matching results/results_rebuttal_* folder.
The TabPFN orders (tfm4gad*, tabpfn_phi*) need the interpreter of the TabPFN
environment (requirements-tabpfn.txt).
"""
from __future__ import annotations

import os
import sys


def _order_from_argv() -> str | None:
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--order" and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith("--order="):
            return arg.split("=", 1)[1]
    return None


os.environ.setdefault("GGDA_RESULTS_DIR",
                      f"runs/detector_families/{_order_from_argv() or 'all'}")

from engine.launcher import Order, Protocol, main     # noqa: E402  (env first)
from engine.plan import CORE, P0, PANEL_6, cells       # noqa: E402

TUNED_TREES = cells(*[(learner, arm)
                      for learner in ("xgb_graph_tuned", "rf_graph_tuned")
                      for arm in ("none", "weight_only", "ros", "rose")])
TUNED_TREES_SMOTE = cells(("xgb_graph_tuned", "smote_phi"),
                          ("rf_graph_tuned", "smote_phi"))
GNN_BASELINES = cells(*[(learner, "as_published")
                        for learner in ("pcgnn", "ghrn", "consisgad",
                                        "spacegnn")])
TFM = cells(("tfm4gad", "as_published"))
TFM_RESAMPLING = cells(("tfm4gad", "ros"), ("tfm4gad", "rose"))
TABPFN_PHI = cells(*[("tabpfn_phi", arm) for arm in (
    "none", "ros", "rose", "smote_phi", "godm", "sffs_island_view")])
BRIDGE_ARMS = ("none", "weight_only", "ros", "rose", "smote_phi", "adasyn_phi")
BRIDGE = cells(*[(head, arm) for head in ("xgb_graph", "rf_graph", "mlp_head")
                 for arm in BRIDGE_ARMS])

# E7 panel (its own, never part of CORE): the DOMINANT/CoLA recipe injected into
# organic graphs with the organic anomalies masked out of the labelled pool
# (`python data/convert_injection_supports.py organic`). inj = primary, 3 injection
# realisations (tolokers = declared extra); injdeg = degree-adapted clique;
# injsym = host symmetrised first (the two directed hosts).
INJECT_ORGANIC = (
    tuple(f"{host}_inj{seed}"
          for host in ("weibo", "yelp", "questions", "reddit", "fdcompcn", "tolokers")
          for seed in (3407, 3408, 3409))
    + tuple(f"{host}_injdeg3407"
            for host in ("weibo", "yelp", "questions", "reddit", "fdcompcn"))
    + ("weibo_injsym3407", "questions_injsym3407"))
INJECT_ORGANIC_PRIMARY = tuple(
    f"{host}_inj{seed}"
    for host in ("weibo", "yelp", "questions", "reddit", "fdcompcn")
    for seed in (3407, 3408, 3409))
INJECT_CELLS = cells(*[(learner, arm) for learner in ("xgb_graph", "rf_graph")
                       for arm in ("none", "weight_only", "ros", "rose")])
# Second injection recipe on the same supports :
# dn = degree- and norm-preserving, dom = the DOMINANT/CoLA recipe at two more
# seeds; dom3407 is the archived benchmark file itself (p0_factorial rows).
# `python data/convert_injection_supports.py recipes`.
RECIPE_SUPPORTS = ("amazon-photo", "amazon-computers", "coauthor-cs")
# Both recipes on the six organic hosts, symmetrised first (the edge swaps of
# dn need an undirected graph): `python data/convert_injection_supports.py organic-recipes`.
INJECT_RECIPE_HOSTS = tuple(
    f"{host}_{tag}{seed}"
    for host in ("weibo", "yelp", "questions", "reddit", "fdcompcn", "tolokers")
    for tag in ("injsym", "injsymdn") for seed in (3407, 3408, 3409)
    if f"{host}_{tag}{seed}" not in INJECT_ORGANIC)   # 2 archived inject_organic sets
INJECT_RECIPE = (tuple(f"{base}_dn{seed}" for base in RECIPE_SUPPORTS
                       for seed in (3407, 3408, 3409))
                 + tuple(f"{base}_dom{seed}" for base in RECIPE_SUPPORTS
                         for seed in (3408, 3409)))
# The DOMINANT/CoLA recipe with k swap candidates instead of 50, same seeds (hence
# same cliques and swap targets) as the standard realisations 3408/3409:
# `python data/convert_injection_supports.py k-ladder`.
LADDER_K = (1, 2, 5, 15)
INJECT_LADDER = tuple(
    name for k in LADDER_K for seed in (3408, 3409)
    for name in ([f"{base}_domk{k}s{seed}" for base in RECIPE_SUPPORTS]
                 + [f"{host}_injsymk{k}s{seed}" for host in
                    ("weibo", "yelp", "questions", "reddit", "fdcompcn", "tolokers")]))
LADDER_CELLS = cells(*[(learner, arm) for learner in ("xgb_graph", "rf_graph")
                       for arm in ("none", "weight_only", "rose")])
BUDGET_GRID = cells(*[(learner, arm) for learner in ("xgb_graph", "rf_graph")
                      for arm in ("none", "weight_only", "rose")])
ROSE_BLOCKS = cells(*[(learner, arm) for learner in ("xgb_graph", "rf_graph")
                      for arm in ("rose_x", "rose_px", "rose_p2x",
                                  "rose_all_blocks")])
ROSE_BANDWIDTH = cells(*[(learner, f"rose_{tag}")
                         for learner in ("xgb_graph", "rf_graph")
                         for tag in ("s010", "s025", "s050", "s200")])
MGS = cells(*[(learner, arm) for learner in ("xgb_graph", "rf_graph")
              for arm in ("mgs_phi", "mgs_k5_phi")])
MRQ = cells(("xgb_graph", "mrq_star_view"), ("rf_graph", "mrq_star_view"))
RF_ADAPTIVE = cells(*[("new_residual_rf", arm) for arm in (
    "rf_class_weight", "rf_residual_weights", "rf_residual_copies",
    "rf_residual_smote_phi", "rf_residual_views",
    "rf_residual_views_added_mass")])

ORDERS = [
    Order("tuned_trees", 1, P0, CORE, TUNED_TREES,
          note="GADBench random search (default config + 99 draws) on the 100 "
               "validation labels of each split. The "
               "GADBench-faithful cell is weight_only (GADBench always weights "
               "positives by n_neg/n_pos)"),
    Order("tuned_trees_smote", 1, P0, CORE, TUNED_TREES_SMOTE,
          note="same search with SMOTE-Φ as the row resampler, so every detector "
               "of the cross-family table has a SMOTE cell; reference = archived "
               "tuned_trees rows"),
    Order("gnn_baselines", 1, P0, CORE, GNN_BASELINES,
          note="recent supervised GAD GNNs at their published configuration; "
               "checkpoint selected on validation AUPRC"),
    Order("tfm4gad", 2, P0, CORE, TFM,
          note="TFM4GAD (TabPFN-v2) as published: the 100 train rows are the "
               "in-context set, no validation use. Requires `tabpfn` (run with "
               "an interpreter that has it, TABPFN_DISABLE_TELEMETRY=1)"),
    Order("tfm4gad_resampling", 2, P0, CORE, TFM_RESAMPLING,
          note="TFM4GAD with the 20 context anomalies oversampled to parity "
               "(80/80, +60 rows) by ROS or ROSE on the flattened table; table, "
               "TabPFN and test rows unchanged. Reference = archived tfm4gad "
               "rows"),
    Order("tabpfn_phi", 2, P0, CORE, TABPFN_PHI,
          note="TabPFN-v2 in-context on Φ, the trees' samplers on its 100-row "
               "context (≤160 rows); GODM rows and island draws are the archived "
               "ones, nothing regenerated (flickr s2 GODM = the trees' recorded "
               "generator failure). No CW arm: TabPFN takes no weights. Columns "
               "typed numeric; >500-column cells flagged wide_table_subsampling. "
               "Declared primary contrast: ROSE − NR on the injected panel. Run "
               "with the tabpfn interpreter, TABPFN_DISABLE_TELEMETRY=1"),
    Order("bridge_bwgnn", 2, P0, CORE, BRIDGE, representation="bwgnn_frozen",
          note="Φ := frozen BWGNN H (96-d), arms + retrained heads. "
               "mlp_head x weight_only is the like-for-like retrain of the "
               "end-to-end head; the end-to-end reference is the encoder twin "
               "score stored beside H"),
    Order("bridge_graphsage", 2, P0, CORE, BRIDGE,
          representation="graphsage_frozen",
          note="Φ := frozen GraphSAGE H, arms + retrained heads"),
    Order("inject_organic", 2, P0, INJECT_ORGANIC, INJECT_CELLS,
          note="E7: same graph, injected task. The organic "
               "task on the same graphs is read from results/results/trials.csv"),
    Order("inject_recipe", 2, P0, INJECT_RECIPE, INJECT_CELLS,
          note="second injection recipe (degree- and norm-preserving) vs the "
               "DOMINANT/CoLA recipe, 3 realisations each, same 3 support "
               "graphs; primary = dn - dom difference of ROSE - CW"),
    Order("inject_recipe_hosts", 2, P0, INJECT_RECIPE_HOSTS, INJECT_CELLS,
          note="inject_recipe on real-valued features: DOMINANT/CoLA (injsym) "
               "vs degree- and norm-preserving (injsymdn) on the six organic "
               "hosts, 3 realisations each; primary = ROSE - CW on contextual "
               "anomalies per recipe"),
    Order("inject_kladder", 2, P0, INJECT_LADDER, LADDER_CELLS,
          note="dose-response of the norm leak: the standard recipe with "
               "k = 1, 2, 5, 15 candidates per attribute swap (k = 50 = the "
               "standard realisations of inject_recipe / _hosts), nine graphs, "
               "two realisations; ROSE - CW on attribute swaps against the norm "
               "lift"),
    Order("tabpfn_phi_recipe", 3, P0, INJECT_RECIPE, cells(("tabpfn_phi", "none"), ("tabpfn_phi", "rose")),
          note="the two recipes of inject_recipe read by TabPFN-v2 on Φ: does "
               "the ROSE gain of an in-context model also need the norm leak?"),
    Order("tabpfn_phi_recipe_hosts", 4, P0,
          INJECT_RECIPE_HOSTS + ("weibo_injsym3407", "questions_injsym3407"),
          cells(("tabpfn_phi", "none"), ("tabpfn_phi", "rose")),
          note="same on the six organic hosts"),
    # One protocol per n: the trial key carries the protocol name, not n_neg.
    # The split key carries both, so n=80 reuses the archived P0/Pk masks.
    *[Order(f"budget_grid_n{n}", 3,
            Protocol(f"Pkn{n}", "limited", budgets=(5, 10, 20), n_neg=n),
            PANEL_6, BUDGET_GRID,
            note="k anomalies x n normals, train labels nested "
                 "in both (permutation prefixes), validation and test nodes "
                 "those of P0 in every cell; run the three with --priority 3")
      for n in (20, 40, 80)],
    Order("rose_blocks", 4, P0, CORE, ROSE_BLOCKS,
          note="ROSE noise kept on one block of "
               "Φ = [X | PX | P²X], same source draws and noise as `rose`; "
               "rose_all_blocks is the control that must reproduce `rose`"),
    Order("rose_bandwidth", 10, P0, CORE, ROSE_BANDWIDTH,
          note="ROSE bandwidth sensitivity: imblearn shrinkage 0.1, 0.25, 0.5, 2 "
               "on Φ, same source draws and unit noise as `rose` (shrinkage 1) "
               "and `ros` (0), whose archived p0_factorial rows are the two "
               "other points of the curve. No bandwidth is selected: the whole "
               "curve is reported, with the best-in-hindsight bandwidth as an "
               "upper bound. Exploratory"),
    Order("rf_adaptive", 5, P0, CORE, RF_ADAPTIVE,
          note="E5: the adaptive mechanism controls with "
               "RFGraph as final learner. The XGBoost pipeline of each W3 "
               "config still runs, so residuals, sources and generated rows "
               "are those of Table 2; rf_class_weight must reproduce "
               "rf_graph/weight_only"),
    Order("leak_columns", 6, P0, CORE, INJECT_CELLS, representation="phi_dn",
          note="E3b: Φ plus two explicit columns, in-degree and ||x||2 of the "
               "raw features (launcher._build_phi_dn); the resampling arms see "
               "them like any other column. Reference on Φ = archived "
               "p0_factorial rows"),
    Order("leak_columns_hosts", 7, P0, INJECT_ORGANIC_PRIMARY, INJECT_CELLS,
          representation="phi_dn",
          note="E3b secondary: same cells on the 15 primary injected-organic "
               "variants; reference on Φ = inject_organic rows"),
    Order("mgs", 8, P0, CORE, MGS,
          note="Multivariate Gaussian SMOTE on the rows of Φ, 60 rows to parity, "
               "unit weights, default trees; reference and the other samplers = "
               "archived p0_factorial rows. Declared before any result was read: "
               "primary arm = mgs_phi (K = d, the mgs-grf default, capped at "
               "n_pos - 1 = 19 because the package raises with K + 1 > n_pos; "
               "at that cap MGS is one Gaussian fitted to the 20 anomalies), "
               "sensitivity = mgs_k5_phi (K = 5); primary contrast = MGS - ROSE "
               "on the injected panel. Exploratory"),
    Order("tabpfn_phi_mgs", 8, P0, CORE,
          cells(("tabpfn_phi", "mgs_phi"), ("tabpfn_phi", "mgs_k5_phi")),
          note="mgs on TabPFN-v2's Φ context (same rows and seeds as the "
               "trees); reference and the other samplers = archived "
               "tabpfn_phi rows. Primary arm mgs_phi (K = 19), declared as "
               "in mgs. Exploratory"),
    Order("mrq", 9, P0, CORE, MRQ,
          note="UniGAD MRQSampler as the view of an island arm: each of the 20 "
               "labelled anomalies with the one-hop neighbours the sampler keeps, "
               "Φ re-aggregated inside that star, seed row appended, 60 rows to "
               "parity, unit weights, default trees. The sampler is deterministic "
               "and label-free: the 60 rows are the 20 views three times. "
               "Reference and the other samplers = archived p0_factorial rows. "
               "Declared before any result was read: primary contrast = MRQ view "
               "- ROS (same sources and mass, only the context differs), secondary "
               "= MRQ view - sffs_island_view and - class weighting, organic and "
               "injected panels. Exploratory"),
    Order("tabpfn_phi_mrq", 9, P0, CORE, cells(("tabpfn_phi", "mrq_star_view")),
          note="mrq on TabPFN-v2's Φ context (same rows as the trees); "
               "reference and the other samplers = archived tabpfn_phi rows. "
               "Contrasts declared as in mrq. Exploratory"),
]

if __name__ == "__main__":
    main(ORDERS)
