"""The vocabulary experiments are written in: dataset panels, label protocols
and (learner, arm) cells.

An experiment script declares `engine.launcher.Order`s from these pieces and
hands them to `engine.launcher.main` (see experiments/default_trees.py).
"""

from __future__ import annotations

from engine import runners
from engine.launcher import Cell, Protocol

# ---------------------------------------------------------------------------
# 1. Panels
# ---------------------------------------------------------------------------

# The P0 core: every dataset in the benchmark except tsocial and elliptic (out
# of campaign budget / temporal protocol) and city-reviews.
ORGANIC = ("reddit", "weibo", "amazon", "yelp", "tfinance", "tolokers",
           "questions", "fdcompcn")
INJECTED_LEGACY = ("cora", "citeseer", "blogcatalog", "flickr", "acm", "pubmed")
INJECTED_NEW = ("amazon_photo", "amazon_computers", "coauthor_cs")
CORE = ORGANIC + INJECTED_LEGACY + INJECTED_NEW              # 17 datasets

# Six-dataset provenance-balanced panel carrying the budget curve: two organic,
# two legacy-injected, two recent (one injected support, one organic).
PANEL_6 = ("cora", "flickr", "coauthor_cs", "weibo", "fdcompcn", "tfinance")

assert set(PANEL_6) <= set(CORE)

# ---------------------------------------------------------------------------
# 2. Protocols
# ---------------------------------------------------------------------------
# All three are transductive: structure and attributes are always fully visible,
# only labels are hidden. The engine draws the masks once per (dataset,
# protocol kind, budget, seed) and every learner and arm reuses them, so paired
# methods see exactly the same labels. See launcher.__doc__ for the reservoir
# that keeps val and test identical across budgets.

P0 = Protocol(
    "P0", "limited", budgets=(20,), n_neg=80,
    note="primary — GADBench semi-supervised budget: 20 anomalies + 80 normals "
         "for training, a disjoint 20 + 80 for validation, the rest of the "
         "evaluable nodes for test")
PK = Protocol(
    "Pk", "limited", budgets=(5, 10, 50), n_neg=80,
    note="budget curve on PANEL_6; P0 supplies the k=20 point, and the train "
         "labels nest (k=5 ⊂ 10 ⊂ 20 ⊂ 50) on identical val/test masks")
PFULL = Protocol(
    "Pfull", "official_full",
    note="standard supervised learning on the official GADBench masks, columns "
         "0..9. Its test set differs from P0/Pk by construction — analysed "
         "separately, never pooled")

# ---------------------------------------------------------------------------
# 3. Cells — the studied (learner, arm) matrix
# ---------------------------------------------------------------------------


def cells(*pairs) -> tuple[Cell, ...]:
    """Build and validate cells, so an unknown or incoherent pair raises here."""
    out = []
    for learner, arm in pairs:
        runners.check_cell(learner, arm)
        out.append(Cell(learner, arm))
    return tuple(out)


# The augmentation axis, held against two frozen tree detectors. `none` and
# `weight_only` are the references: no added rows, with and without GADBench's
# automatic positive weighting.
MAIN_ARMS = ("none", "weight_only", "ros", "rose", "smote_phi",
             "sffs_island_view")
FACTORIAL = cells(*[(learner, arm)
                    for learner in ("xgb_graph", "rf_graph")
                    for arm in MAIN_ARMS])                            # 12 cells

# End-to-end detectors: no external augmenter, each brings its own pipeline.
END_TO_END = cells(("iforest_phi", "none"), ("graphsage", "none"),
                   ("bwgnn", "none"), ("balanced_rf_phi", "none"),
                   ("lightgad_plus", "none"), ("new_residual", "none"),
                   ("new_residual_phi", "none"))                      # 7 cells

# Adaptive mechanism controls (residual-guided allocation, Table 6): direct
# hard-row reweighting vs physical duplication vs graph views.
W3_MAIN_CELLS = cells(
    ("new_residual", "w3_no_allocation"),
    ("new_residual", "w3_hard_reweight"),
    ("new_residual", "w3_residual_duplicate"),
    ("new_residual", "w3_graph_views"),
)
