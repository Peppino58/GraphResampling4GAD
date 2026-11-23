"""Model- and arm-specific runners — the only file that knows what a method IS.

`engine/launcher.py` schedules opaque `TrialSpec`s; everything method-specific lives
here, behind two registries and three entry points:

    ARMS / LEARNERS          declared mechanisms; the plan references names only
    run_row_trial(spec)      row path — cached Φ rows, no DGL graph ever loaded
    run_graph_trial(spec, h) graph path — detectors that need the graph itself
    build_generated_rows()   cache-time hook for generative arms

Two lanes, because two costs. The ROW path memory-maps Φ and runs in a spawn
pool, so an arm is just `(X, y) -> (X', y')`. The GRAPH path holds one dataset
resident and runs serially, for methods that do their own message passing.

Weighting policy (the 2026-07-21 double-correction fix, enforced in one place)
-----------------------------------------------------------------------------
`_apply_weights` is the ONLY place a sample weight is set on the row path, and
it reads `Arm.pos_weight` — never the order. Adding rows and re-weighting the
positives are two ways to do the same thing, so an arm does exactly one:

    none / samplers  → 'none'  1.0 everywhere; the rows ARE the correction
    weight_only      → 'auto'  w = n_neg/n_pos on untouched rows (GADBench)
    graph-path arms  → 'repo_default'; the detector's own `_pos_weights`, whose
                       default already flips to 'rebalanced' when the class adds
                       rows, so those arms stay single-corrected too.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from dataclasses import asdict, dataclass

import numpy as np

from engine.launcher import (THREADS_PER_FIT, TrialSpec, csr_path, embedding_path,
                             eval_scores, gen_rows_path, install_split, meta_path,
                             phi_path, save_audit, save_predictions, set_seed,
                             split_path)

BURN_B, BURN_P = 20, 0.6      # SFFS repository defaults (samplers/sffs.py)
# Block-restricted ROSE arms (rose_<name>): the Φ blocks that keep the noise.
# `all_blocks` is the control that must reproduce the `rose` arm row for row.
ROSE_BLOCKS = {"x": (0,), "px": (1,), "p2x": (2,), "all_blocks": (0, 1, 2)}
# Bandwidth ladder (rose_s<tag>): imblearn `shrinkage`, i.e. the multiplier of the
# ROSE window. 0 is `ros`, 1 is `rose`; same source draws and unit noise as both.
ROSE_SHRINKAGES = {"s010": 0.1, "s025": 0.25, "s050": 0.5, "s200": 2.0}


# ---------------------------------------------------------------------------
# 1. Registries — the frozen mechanism taxonomy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    """One augmentation mechanism. `augmenter=None` means the arm is not a row
    transform at all: it is a detector variant, handled on the graph path."""
    augmenter: str | None
    pos_weight: str = "none"
    lane: str | None = None        # None = inherit the learner's lane
    takes_alpha: bool = False      # sampler dose α scales the 1:1 target
    needs_csr: bool = False        # requires the cached adjacency
    generator: bool = False        # synthesises rows at cache time
    implemented: bool = True
    note: str = ""


@dataclass(frozen=True)
class Learner:
    lane: str
    kind: str                      # "tree" | "gnn" | "mlp" (row-path neural head) | "tfm"
    supervised: bool = True        # False → ignores labels, arm must be "none"
    implemented: bool = True
    note: str = ""


# Every sampler is sized by the same d-rule: d = max(0, n_neg - n_pos), i.e. a
# 1:1 target; the engine's optional α field would move it to round(α·n_neg).
ARMS: dict[str, Arm] = {
    "none": Arm("identity", "none",
                note="untouched rows, no weighting — the raw reference"),
    "weight_only": Arm("identity", "auto",
                       note="GADBench's automatic positive weighting, made visible"),
    "ros": Arm("ros", takes_alpha=True,
               note="imblearn RandomOverSampler — naive duplication, the control"),
    "rose": Arm("rose", takes_alpha=True,
                note="ROSE (Menardi & Torelli 2014) = RandomOverSampler smoothed "
                     "bootstrap; synthesises OUTSIDE the minority convex hull"),
    "smote_phi": Arm("smote", takes_alpha=True,
                     note="imblearn SMOTE on Φ, k_neighbors=5 with audited "
                          "k=n_pos-1 reduction"),
    "adasyn_phi": Arm("adasyn", takes_alpha=True,
                      note="imblearn ADASYN on Φ, appendix promoted to P0"),
    "mgs_phi": Arm("mgs", takes_alpha=True,
                   note="Multivariate Gaussian SMOTE on Φ at the mgs-grf default "
                        "K = d, reduced to the n_pos-1 neighbours that exist "
                        "(the package raises there); K_eff is audited"),
    "mgs_k5_phi": Arm("mgs_k5", takes_alpha=True,
                      note="MGS on Φ with K = 5, the smote_phi neighbourhood"),
    "sffs_island_view": Arm("sffs_island_view", takes_alpha=True, needs_csr=True,
                            note="d anomaly-seeded forest-fire islands; the island "
                                 "is message-passing context, only the seed's row "
                                 "is appended"),
    "mrq_star_view": Arm("mrq_star_view", takes_alpha=True, needs_csr=True,
                         note="sffs_island_view with UniGAD's MRQSampler (Lin et "
                              "al. 2024) as the view: d anomaly-seeded one-hop "
                              "stars, Rayleigh-quotient neighbour selection; "
                              "deterministic, so n_pos distinct views are cycled"),
    "godm": Arm("generated_rows", takes_alpha=True, generator=True,
                note="vendored GODM (models/godm/); gen_nodes = the ROS mass"),
    # NewResidual-SFFS-v3 discovery and confirmation arms. Their complete
    # configurations are pinned below; no external campaign/config directory is
    # required to reproduce Tables 2, 14, 15, or 18.
    "residual_identity": Arm(None, "none", lane="graph",
        note="v3 discovery control: residual-hard row duplication, no graph context"),
    "current_fill": Arm(None, "none", lane="graph",
        note="v3 discovery control: historical burn with random shortfall fill"),
    "eligible_first_reignition_d2": Arm(None, "none", lane="graph",
        note="v3 candidate: SFFS p=0.6 d2 f4, eligible-first + connected re-ignition"),
    "matched_reignition_d2_exact": Arm(None, "none", lane="graph",
        note="v3 causal control: exact historical burn, then connected re-ignition"),
    "strict_no_fill": Arm(None, "none", lane="graph",
        note="v3 sampler control: historical SFFS burn, no random shortfall fill"),
    "w3_hard_reweight": Arm(None, "none", lane="graph",
        note="W3: residual allocation collapsed onto source rows"),
    "w3_no_allocation": Arm(None, "none", lane="graph",
        note="W3: blockwise control without residual mass transfer"),
    "w3_residual_duplicate": Arm(None, "none", lane="graph",
        note="W3: same allocation represented by physical identity rows"),
    "w3_graph_views": Arm(None, "none", lane="graph",
        note="W3: same allocation represented by eligible connected graph views"),
    **{
        f"w3_{mechanism}_{setting}": Arm(None, "none", lane="graph",
            note=f"W3 nuisance control: {mechanism}, {setting}")
        for mechanism in ("none", "reweight", "duplicate")
        for setting in ("mcw0", "bin64", "bin1024", "exact")
    },
    # E5: the W3 mechanism controls with a Random Forest as final
    # learner (configurations in NEW_RESIDUAL_RF_ARMS).
    **{
        name: Arm(None, "none", lane="graph", note=f"W3 with RFGraph: {note}")
        for name, note in (
            ("rf_class_weight", "no allocation, class weights"),
            ("rf_residual_weights", "residual allocation as row weights"),
            ("rf_residual_copies", "same allocation as identity rows"),
            ("rf_residual_smote_phi", "same allocation as SMOTE-Φ rows"),
            ("rf_residual_views", "same allocation as graph views, fixed mass"),
            ("rf_residual_views_added_mass", "same views, full source weights"),
        )
    },
    # Reference detectors: the method runs with its own published imbalance
    # handling (loss weights, samplers, ...), declared in its detector class.
    "as_published": Arm(None, "repo_default", lane="graph",
                        note="published method unchanged, including its own "
                             "imbalance handling; see the detector's docstring"),
    # E2: ROSE whose kernel noise is kept on some blocks of
    # Φ = [X ‖ PX ‖ P²X] only (block index 0, 1, 2).
    **{
        f"rose_{name}": Arm(f"rose_{name}", takes_alpha=True,
            note=f"ROSE draws and noise, perturbation kept on Φ blocks {blocks} "
                 "only; the other columns keep the source row's values")
        for name, blocks in ROSE_BLOCKS.items()
    },
    **{
        f"rose_{name}": Arm(f"rose_{name}", takes_alpha=True,
            note=f"ROSE draws and unit noise, window multiplied by {shrinkage} "
                 "(imblearn shrinkage; `rose` is 1, `ros` is 0)")
        for name, shrinkage in ROSE_SHRINKAGES.items()
    },
}

LEARNERS: dict[str, Learner] = {
    "xgb_graph": Learner("row", "tree", note="pinned GADBench XGBGraph defaults"),
    "rf_graph": Learner("row", "tree", note="pinned GADBench RFGraph defaults"),
    "balanced_rf_phi": Learner("row", "tree",
                               note="imblearn BalancedRandomForest, documented defaults"),
    "iforest_phi": Learner("row", "tree", supervised=False,
                           note="sklearn IsolationForest on Φ; uses NO labels, so it "
                                "is fitted on every evaluable node (transductive) "
                                "rather than on the 100 revealed rows"),
    "graphsage": Learner("graph", "gnn", note="GADBench default config"),
    "bwgnn": Learner("graph", "gnn", note="GADBench default config"),
    "lightgad_plus": Learner("graph", "tree", note="official LightGAD+ config"),
    "new_residual": Learner("graph", "tree",
                            note="models/new_residual.py, selected v2 config"),
    "new_residual_phi": Learner("graph", "tree",
                                note="models/new_residual.py NewResidualPhi: SFFS "
                                     "central views replaced by SMOTE-Φ on the "
                                     "difficulty-flagged seeds"),
    "new_residual_rf": Learner("graph", "tree",
                               note="models/new_residual.py NewResidualForest: the "
                                    "XGBoost pipeline supplies the frozen residuals, "
                                    "sources and generated rows; pinned RFGraph is "
                                    "the final learner"),
    # --- Cross-family additions (see GRAPH_DETECTORS / ENCODERS) -------------
    "mlp_head": Learner("row", "mlp",
                        note="models/frozen_encoder.py FrozenHead: fresh copy of the "
                             "encoder's own head, trained like the GNN cell "
                             "(Adam .01, <=200 epochs, val-AUPRC checkpoint)"),
    "xgb_graph_tuned": Learner("graph", "tree",
                               note="XGBGraph, GADBench random search on validation"),
    "rf_graph_tuned": Learner("graph", "tree",
                              note="RFGraph, GADBench random search on validation"),
    "pcgnn": Learner("graph", "gnn", note="PC-GNN, GADBench port"),
    "ghrn": Learner("graph", "gnn", note="GHRN, GADBench port"),
    "consisgad": Learner("graph", "gnn", note="ConsisGAD, official code port"),
    "spacegnn": Learner("graph", "gnn", note="SpaceGNN, official code port"),
    "tfm4gad": Learner("graph", "tfm",
                       note="TFM4GAD (TabPFN-v2), official code port; in-context, "
                            "no training; needs the tabpfn package"),
    "tabpfn_phi": Learner("row", "tfm",
                          note="models/tfm4gad.py TabPFNPhi: TabPFN-v2 in-context on "
                               "Φ, the (resampled) train rows as context; columns "
                               "typed numeric; needs the tabpfn package"),
}


@dataclass(frozen=True)
class GraphDetector:
    """A graph-lane detector implemented in ``models/``.

    ``target`` is ``"module:Class"``. The class owns its published configuration
    through ``resolve_config(dataset) -> (config, source)`` and, after
    ``train()``, exposes ``val_score``, ``test_probs`` (test-mask scores in
    node-id order) and a JSON-serialisable ``audit`` dict. ``arms`` lists the
    arms the detector accepts; a tuned tree receives the arm as a row resampler
    plus a positive-weight mode, a published GNN only takes ``as_published``.
    """
    target: str
    device: str = "cuda"
    arms: tuple[str, ...] = ("as_published",)


_TUNED_TREE_ARMS = ("none", "weight_only", "ros", "rose", "smote_phi")
GRAPH_DETECTORS: dict[str, GraphDetector] = {
    "xgb_graph_tuned": GraphDetector("models.tuned_trees:TunedXGBGraphDetector",
                                     device="cpu", arms=_TUNED_TREE_ARMS),
    "rf_graph_tuned": GraphDetector("models.tuned_trees:TunedRFGraphDetector",
                                    device="cpu", arms=_TUNED_TREE_ARMS),
    "pcgnn": GraphDetector("models.gadbench_baselines:PCGNNDetector"),
    "ghrn": GraphDetector("models.gadbench_baselines:GHRNDetector"),
    "consisgad": GraphDetector("models.consisgad:ConsisGADDetector"),
    "spacegnn": GraphDetector("models.spacegnn:SpaceGNNDetector"),
    # ros / rose: resampling of the in-context rows only (order tfm4gad_resampling)
    "tfm4gad": GraphDetector("models.tfm4gad:TFM4GADDetector",
                             arms=("as_published", "ros", "rose")),
}

# Frozen-encoder bridge: representation name -> graph learner whose P0 training
# (same config, same seed, validation-selected checkpoint) produces the encoder.
# The embedding H = input of the encoder's classification head becomes a new Φ,
# cached per split because the encoder has seen that split's train labels.
ENCODERS: dict[str, str] = {"bwgnn_frozen": "bwgnn", "graphsage_frozen": "graphsage"}


def _load_target(target: str):
    import importlib
    module, name = target.split(":")
    return getattr(importlib.import_module(module), name)

# Datasets whose published GraphSAGE reference configuration differs.
INJECTED_FILES = {"cora", "citeseer", "blogcatalog", "flickr", "acm", "pubmed",
                  "amazon-photo", "amazon-computers", "coauthor-cs"}

# frozen official configs (models/lightgad.py header; README run and
# performance++.py test_one). random_state is the shared protocol seed control.
LIGHTGAD_PLUS_CONFIG = {"n_estimators": 200, "learning_rate": 0.2, "max_depth": 12,
                        "batch_size": 2000, "dims": 200}
LIGHTGAD_OFFICIAL_DATASETS = {"weibo", "reddit", "elliptic", "tolokers",
                              "questions", "tfinance", "tsocial", "yelp", "amazon"}
LIGHTGAD_UPSTREAM = "github.com/lxdgogogo/LIGHTGAD@c727e114"

# NewResidual selected v2 booster configuration. ``random_state`` is added from
# the shared protocol seed; all other defaults live in ``models/new_residual.py``.
NEW_RESIDUAL_CONFIG = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 6,
                       "subsample": 1.0, "colsample_bytree": 1.0,
                       "tree_method": "hist", "n_jobs": 4,
                       "objective": "binary:logistic", "base_score": 0.5}

# Frozen NewResidual-SFFS-v3 sampler configs. NewResidual overlays these on its
# own defaults, so the full dictionary is stored here as the canonical source.
# The validation-only and sealed orders use the same entries, preventing a
# deleted discovery config from becoming a hidden dependency.
_NR_SFFS_BASE = {
    "n_estimators": 200, "learning_rate": 0.05, "warmup_rounds": 50,
    "block_rounds": 30, "tree_method": "hist", "n_jobs": 4, "max_depth": 6,
    "subsample": 1.0, "colsample_bytree": 1.0, "objective": "binary:logistic",
    "base_score": 0.5, "pos_weight": "auto", "representation": "adaptive",
    "adaptive_context_gate": False, "augmentation_ratio": 0.5,
    "augmentation_weighting": "class_mass", "augmentation_mass_fraction": 0.1,
    "feedback_mode": "warmup_frozen", "seed_policy": "class_prob",
    "exploration_frac": 0.3, "anomaly_exploit_share": 0.5, "difficulty_alpha": 1.0,
    "difficulty_clip_low": 0.05, "difficulty_clip_high": 0.95,
    "cooldown_refreshes": 1, "max_seed_reuse": 2, "B": 20, "p": 0.6,
    "view_max_depth": 2, "view_batch_size": 256, "view_sffs_fanout": 4,
    "augment_patience": -1, "context_mode": "sffs",
    "context_shortfall_fill": "none",
}
NEW_RESIDUAL_SAMPLER_ARMS = {
    "residual_identity": {
        **_NR_SFFS_BASE,
        "context_mode": "identity",
        "context_shortfall_fill": "none",
        "sffs_variant": "current",
    },
    "current_fill": {
        **_NR_SFFS_BASE,
        "context_mode": "sffs",
        "context_shortfall_fill": "random",
        "sffs_variant": "current",
    },
    "eligible_first_reignition_d2": {**_NR_SFFS_BASE,
                                     "sffs_variant": "eligible_reignition"},
    "matched_reignition_d2_exact": {**_NR_SFFS_BASE,
                                    "sffs_variant": "matched_reignition"},
    "strict_no_fill": {**_NR_SFFS_BASE, "sffs_variant": "current"},
}


def _w3_config(*, collapse: bool, context: str = "identity", **booster) -> dict:
    config = {
        **_NR_SFFS_BASE,
        "representation": "legacy",
        "context_mode": context,
        "sffs_variant": (
            "eligible_reignition" if context == "sffs" else "current"
        ),
        "collapse_identity_views": collapse,
        "min_child_weight": 1,
        "max_bin": 256,
        **booster,
    }
    if config["tree_method"] == "exact":
        config.pop("max_bin", None)
    return config


NEW_RESIDUAL_W3_ARMS = {
    "w3_no_allocation": _w3_config(collapse=False, augmentation_ratio=0),
    "w3_hard_reweight": _w3_config(collapse=True),
    "w3_residual_duplicate": _w3_config(collapse=False),
    "w3_graph_views": _w3_config(collapse=False, context="sffs"),
}
for _mechanism, _collapse in (("reweight", True), ("duplicate", False)):
    NEW_RESIDUAL_W3_ARMS.update({
        f"w3_{_mechanism}_mcw0": _w3_config(
            collapse=_collapse, min_child_weight=0
        ),
        f"w3_{_mechanism}_bin64": _w3_config(
            collapse=_collapse, max_bin=64
        ),
        f"w3_{_mechanism}_bin1024": _w3_config(
            collapse=_collapse, max_bin=1024
        ),
        f"w3_{_mechanism}_exact": _w3_config(
            collapse=_collapse, tree_method="exact"
        ),
    })
for _setting, _booster in {
    "mcw0": {"min_child_weight": 0},
    "bin64": {"max_bin": 64},
    "bin1024": {"max_bin": 1024},
    "exact": {"tree_method": "exact"},
}.items():
    NEW_RESIDUAL_W3_ARMS[f"w3_none_{_setting}"] = _w3_config(
        collapse=False, augmentation_ratio=0, **_booster
    )

# E5: Random Forest as the final learner of the W3 controls. The
# configurations are the XGBoost ones, so allocation and generated rows match;
# the added-mass views are experiments/mechanism_additions.py's `iclr_views_full`, and
# SMOTE-Φ is the duplication config run by NewResidualPhiForest.
NEW_RESIDUAL_RF_ARMS = {
    "rf_class_weight": NEW_RESIDUAL_W3_ARMS["w3_no_allocation"],
    "rf_residual_weights": NEW_RESIDUAL_W3_ARMS["w3_hard_reweight"],
    "rf_residual_copies": NEW_RESIDUAL_W3_ARMS["w3_residual_duplicate"],
    "rf_residual_smote_phi": NEW_RESIDUAL_W3_ARMS["w3_residual_duplicate"],
    "rf_residual_views": NEW_RESIDUAL_W3_ARMS["w3_graph_views"],
    "rf_residual_views_added_mass": {**NEW_RESIDUAL_W3_ARMS["w3_graph_views"],
                                     "augmentation_weighting": "full"},
}

# vendored GODM generator (models/godm/, upstream + 3 torch2.7/pyg2.6 compat
# patches). Constructor defaults everywhere; the ONLY protocol override is the
# shared sizing rule gen_nodes = round(α·n_neg) − n_pos, the exact ROS mass.
GODM_UPSTREAM = "github.com/kayzliu/godm@bf1e61d9"


def arm_spec(name: str) -> Arm:
    if name not in ARMS:
        raise KeyError(f"unknown arm {name!r}; declared arms: {sorted(ARMS)}")
    return ARMS[name]


def learner_spec(name: str) -> Learner:
    if name not in LEARNERS:
        raise KeyError(f"unknown learner {name!r}; declared: {sorted(LEARNERS)}")
    return LEARNERS[name]


def lane(spec: TrialSpec) -> str:
    return arm_spec(spec.arm).lane or learner_spec(spec.learner).lane


def blocked_reason(spec: TrialSpec) -> str | None:
    if not learner_spec(spec.learner).implemented:
        return f"learner:{spec.learner} not implemented"
    if not arm_spec(spec.arm).implemented:
        return f"arm:{spec.arm} not implemented"
    return None


def check_registries() -> None:
    """Cheap consistency pass over the taxonomy, run by --check_invariants."""
    for name, arm in ARMS.items():
        if arm.augmenter is None:
            assert arm.lane == "graph", f"{name}: detector arm must be graph-lane"
        else:
            assert arm.augmenter in ROW_AUGMENTERS, f"{name}: no augmenter"
        assert arm.pos_weight in ("none", "auto", "repo_default"), name
    for name, learner in LEARNERS.items():
        assert learner.lane in ("row", "graph"), name
        if learner.lane == "graph" and learner.implemented:
            assert name in GRAPH_LEARNER_RUNNERS, f"{name}: graph learner without a runner"
    print(f"[registries] ok — {len(ARMS)} arms, {len(LEARNERS)} learners", flush=True)


def check_cell(learner: str, arm: str) -> None:
    """Called by the plan so a mistyped or incoherent cell fails at import."""
    ls, a = learner_spec(learner), arm_spec(arm)
    if not ls.supervised and arm != "none":
        raise ValueError(f"{learner} ignores labels; arm must be 'none', got {arm!r}")
    if arm in (NEW_RESIDUAL_SAMPLER_ARMS | NEW_RESIDUAL_W3_ARMS) and learner != "new_residual":
        raise ValueError(f"arm {arm!r} is defined only for new_residual")
    if (arm in NEW_RESIDUAL_RF_ARMS) != (learner == "new_residual_rf"):
        raise ValueError(f"new_residual_rf runs exactly the arms "
                         f"{sorted(NEW_RESIDUAL_RF_ARMS)}, got {learner}/{arm}")
    if learner in GRAPH_DETECTORS and arm not in GRAPH_DETECTORS[learner].arms:
        raise ValueError(f"{learner} accepts arms {GRAPH_DETECTORS[learner].arms}, "
                         f"got {arm!r}")
    if arm == "as_published" and learner not in GRAPH_DETECTORS:
        raise ValueError("arm 'as_published' is reserved for GRAPH_DETECTORS")
    if a.lane == "graph" and ls.lane == "row" and ls.kind != "tree":
        raise ValueError(f"arm {arm!r} needs a tree detector, {learner} is {ls.kind}")


def arm_manifest() -> dict:
    return {n: {k: v for k, v in asdict(a).items() if v not in (None, False, "")}
            for n, a in ARMS.items()}


def learner_manifest() -> dict:
    manifest = {n: {k: v for k, v in asdict(x).items() if v not in (None, False, "")}
                for n, x in LEARNERS.items()}
    manifest["xgb_graph"]["resolved"] = _params(make_row_learner("xgb_graph", 0))
    manifest["rf_graph"]["resolved"] = _params(make_row_learner("rf_graph", 0))
    manifest["balanced_rf_phi"]["resolved"] = _params(make_row_learner("balanced_rf_phi", 0))
    manifest["iforest_phi"]["resolved"] = _params(make_row_learner("iforest_phi", 0))
    manifest["graphsage"]["resolved"] = {**GNN_TRAIN_CONFIG, **GNN_MODEL_CONFIG,
                                         "injected_override": GRAPHSAGE_INJECTED}
    manifest["bwgnn"]["resolved"] = {**GNN_TRAIN_CONFIG, **GNN_MODEL_CONFIG}
    manifest["lightgad_plus"]["resolved"] = {**LIGHTGAD_PLUS_CONFIG,
                                             "upstream": LIGHTGAD_UPSTREAM,
                                             "official_datasets":
                                                 sorted(LIGHTGAD_OFFICIAL_DATASETS)}
    manifest["new_residual"]["resolved"] = {
        **NEW_RESIDUAL_CONFIG,
        "other_keys": "models.new_residual.NewResidual._DEFAULTS"}
    manifest["new_residual_phi"]["resolved"] = {
        **NEW_RESIDUAL_CONFIG,
        "other_keys": "models.new_residual.NewResidualPhi._DEFAULTS"}
    manifest["godm_upstream"] = GODM_UPSTREAM
    return manifest


def env_manifest() -> dict:
    import sys

    import imblearn
    import sklearn
    import xgboost
    return {"python": sys.version.split()[0], "numpy": np.__version__,
            "xgboost": xgboost.__version__, "sklearn": sklearn.__version__,
            "imblearn": imblearn.__version__}


def _params(model) -> dict:
    return {k: repr(v) if callable(v) else v for k, v in model.get_params().items()}


# ---------------------------------------------------------------------------
# 2. Row path — augmenters over cached Φ rows
# ---------------------------------------------------------------------------

_MEMO: dict = {}      # per-worker memo: labels / Φ mmaps / CSR arrays


def _memo(kind, path, loader):
    key = (kind, str(path))
    if key not in _MEMO:
        _MEMO[key] = loader(path)
    return _MEMO[key]


def _meta(ds_file):
    return _memo("meta", meta_path(ds_file), lambda p: dict(np.load(p)))


def _phi(ds_file, representation):
    return _memo("phi", phi_path(ds_file, representation),
                 lambda p: np.load(p, mmap_mode="r"))


def _representation(spec):
    """Φ (per dataset) or a frozen-encoder embedding (per split)."""
    if spec.representation in ENCODERS:
        return _memo("emb", embedding_path(spec), lambda p: np.load(p, mmap_mode="r"))
    return _phi(spec.ds_file, spec.representation)


def _identity_rows(spec, Xtr, ytr, tr_idx, target, d):
    return Xtr, ytr, {}


def _imblearn_rows(kind):
    def augment(spec, Xtr, ytr, tr_idx, target, d):
        from samplers.smote import imblearn_resample
        X, y, audit = imblearn_resample(Xtr, ytr, kind, spec.seed_value,
                                        k_neighbors=5, over_ratio={1: target},
                                        return_audit=True)
        return X, y, audit
    return augment


def _mgs_rows(k):
    """MGS (samplers.smote.mgs_rows) on the labelled anomalies. k=None is the
    mgs-grf default K = number of columns; either way K is capped at n_pos - 1.
    At that cap every neighbourhood is the whole anomaly set, so all rows come
    from one Gaussian fitted to the labelled anomalies."""
    def augment(spec, Xtr, ytr, tr_idx, target, d):
        from samplers.smote import mgs_rows
        pos = np.asarray(Xtr[ytr == 1])
        K = min(Xtr.shape[1] if k is None else k, len(pos) - 1)
        X_new = mgs_rows(pos, max(0, target - len(pos)), K,
                         np.random.default_rng(spec.seed_value))
        return _append(Xtr, ytr, X_new.astype(Xtr.dtype),
                       {"k_requested": "d" if k is None else k, "k_eff": K})
    return augment


def _rose_block_rows(blocks, shrinkage=None):
    """ROSE whose Gaussian perturbation is kept on `blocks` of Φ = [X ‖ PX ‖ P²X]
    only; in the other columns a synthetic row carries its source row's exact
    values. The sampler is the one `imblearn_resample(kind='rose')` builds, so
    the source draws and the noise are those of the `rose` arm: with all three
    blocks the rows are `rose`, with none they would be `ros`. No fallback: a
    split where ROSE is not defined raises instead of changing identity.
    `shrinkage` replaces ROSE_SHRINKAGE (the bandwidth ladder)."""
    def augment(spec, Xtr, ytr, tr_idx, target, d):
        from imblearn.over_sampling import RandomOverSampler
        from samplers.smote import ROSE_SHRINKAGE
        h = ROSE_SHRINKAGE if shrinkage is None else shrinkage
        n_pos, width = int((ytr == 1).sum()), Xtr.shape[1] // 3
        if (spec.representation != "phi" or Xtr.shape[1] != 3 * width
                or not 1 < n_pos < target):
            raise ValueError(f"block-restricted ROSE undefined: {spec.representation}, "
                             f"{Xtr.shape[1]} columns, {n_pos} anomalies -> {target}")
        sampler = RandomOverSampler(sampling_strategy={1: target},
                                    shrinkage=h,
                                    random_state=spec.seed_value)
        X, y = sampler.fit_resample(Xtr, ytr)
        source = sampler.sample_indices_[len(ytr):]
        frozen = np.ones(Xtr.shape[1], dtype=bool)
        for block in blocks:
            frozen[block * width:(block + 1) * width] = False
        X[len(ytr):, frozen] = Xtr[source][:, frozen]
        return X, y, {"shrinkage": h, "noise_blocks": list(blocks)}
    return augment


def _generated_rows(spec, Xtr, ytr, tr_idx, target, d):
    """Rows synthesised at cache time by the published GODM arm."""
    out = gen_rows_path(spec)
    if not out.exists():
        err = out.with_suffix(".error.json")
        detail = (json.loads(err.read_text())["error"] if err.exists()
                  else "cache missing (build_caches did not produce it)")
        raise RuntimeError(f"{spec.arm} rows unavailable: {detail}")
    X_new = np.asarray(np.load(out), dtype=np.float32)
    audit = {spec.arm: json.loads(out.with_suffix(".json").read_text())}
    return _append(Xtr, ytr, X_new, audit)


def _sffs_island_rows(spec, Xtr, ytr, tr_idx, target, d):
    """d anomaly-seeded forest-fire islands (repository burn defaults). Outside
    neighbours are omitted; non-seed island nodes act ONLY as message-passing
    context — a two-hop mean re-aggregation restricted to the island — and only
    the seed's local Φ row is appended. Pure numpy on the cached CSR: mirrors
    GIN_noparam (mean over in-neighbours, zero for isolated nodes) without ever
    touching DGL."""
    from samplers.base import CSRAdj
    from samplers.sffs import sffs_np

    csr = _memo("csr", csr_path(spec.ds_file), lambda p: np.load(p, mmap_mode="r"))
    raw = _phi(spec.ds_file, "phi")
    n_feat = raw.shape[1] // 3
    burn_adj = CSRAdj(csr["burn_indptr"], csr["burn_indices"])
    agg_indptr, agg_indices = csr["agg_indptr"], csr["agg_indices"]
    n_nodes = len(agg_indptr) - 1

    seeds = tr_idx[ytr == 1]
    if d <= 0 or seeds.size == 0:
        return Xtr, ytr, {"n_islands": 0, "effective": "identity",
                          "fallback_reason": "no_seed_or_zero_d"}
    rng = np.random.default_rng(np.random.SeedSequence([spec.seed_value, 0x5FF5]))
    visited = np.zeros(n_nodes, dtype=np.int64)
    in_island = np.zeros(n_nodes, dtype=bool)
    rows, sizes = [], []
    stamp = 0
    for i in range(d):
        seed_node = int(seeds[i % seeds.size])
        stamp += 1
        island = np.asarray(
            sffs_np(burn_adj, seed_node, BURN_P, BURN_B, visited, stamp, rng=rng),
            dtype=np.int64)
        sizes.append(island.size)
        rows.append(_island_seed_row(raw, n_feat, agg_indptr, agg_indices,
                                     in_island, island, seed_node))
    audit = {"n_islands": d, "island_size_mean": float(np.mean(sizes)),
             "n_distinct_seeds": int(min(d, seeds.size))}
    return _append(Xtr, ytr, np.stack(rows).astype(np.float32), audit)


def _island_seed_row(raw, n_feat, agg_indptr, agg_indices, in_island, island,
                     seed_node):
    """Φ row of `seed_node` re-aggregated inside `island` (node ids, seed
    included): two-hop mean over in-island in-neighbours only. `in_island` is an
    all-False scratch mask and is returned all-False."""
    in_island[island] = True
    X0 = np.asarray(raw[island, :n_feat], dtype=np.float32)
    order = np.argsort(island)
    island_sorted = island[order]
    H1 = np.zeros_like(X0)
    for j, v in enumerate(island):
        nbrs = agg_indices[agg_indptr[v]:agg_indptr[v + 1]]
        nbrs = nbrs[in_island[nbrs]]
        if nbrs.size:
            pos = order[np.searchsorted(island_sorted, nbrs)]
            H1[j] = X0[pos].mean(axis=0)
    s_nbrs = agg_indices[agg_indptr[seed_node]:agg_indptr[seed_node + 1]]
    s_nbrs = s_nbrs[in_island[s_nbrs]]
    if s_nbrs.size:
        pos = order[np.searchsorted(island_sorted, s_nbrs)]
        h2_seed = H1[pos].mean(axis=0)
    else:
        h2_seed = np.zeros(n_feat, dtype=np.float32)
    seed_row = int(np.where(island == seed_node)[0][0])
    in_island[island] = False
    return np.concatenate([X0[seed_row], H1[seed_row], h2_seed])


def _mrq_star_rows(spec, Xtr, ytr, tr_idx, target, d):
    """`sffs_island_view` with UniGAD's MRQSampler as the view: the island of a
    labelled anomaly is the anomaly plus the one-hop neighbours the sampler
    keeps (samplers.base.mrq_star_np, the rule of models.apf.mrqsample), and
    its Φ row is re-aggregated inside that star. The sampler is deterministic
    and label-free, so the d rows are the n_pos distinct views cycled: the mass
    of ROS, the context of MRQ."""
    from samplers.base import CSRAdj, mrq_norms, mrq_star_np

    csr = _memo("csr", csr_path(spec.ds_file), lambda p: np.load(p, mmap_mode="r"))
    raw = _phi(spec.ds_file, "phi")
    n_feat = raw.shape[1] // 3
    xn = _memo("mrq_norms", phi_path(spec.ds_file),
               lambda _: mrq_norms(raw[:, :n_feat]))
    adj = CSRAdj(csr["burn_indptr"], csr["burn_indices"])
    agg_indptr, agg_indices = csr["agg_indptr"], csr["agg_indices"]

    seeds = tr_idx[ytr == 1]
    if d <= 0 or seeds.size == 0:
        return Xtr, ytr, {"n_islands": 0, "effective": "identity",
                          "fallback_reason": "no_seed_or_zero_d"}
    in_island = np.zeros(len(agg_indptr) - 1, dtype=bool)
    views, sizes, degrees = [], [], []
    for seed_node in map(int, seeds):
        star = mrq_star_np(adj[seed_node], seed_node, xn)
        sizes.append(star.size)
        degrees.append(int((np.unique(adj[seed_node]) != seed_node).sum()))
        island = np.concatenate([[seed_node], star]).astype(np.int64)
        views.append(_island_seed_row(raw, n_feat, agg_indptr, agg_indices,
                                      in_island, island, seed_node))
    rows = np.stack([views[i % seeds.size] for i in range(d)]).astype(np.float32)
    audit = {"n_islands": d, "n_distinct_seeds": int(min(d, seeds.size)),
             "star_size_mean": float(np.mean(sizes)),
             "seed_degree_mean": float(np.mean(degrees)),
             "n_empty_stars": int(np.sum(np.asarray(sizes) == 0))}
    return _append(Xtr, ytr, rows, audit)


def _append(Xtr, ytr, X_new, audit):
    if not len(X_new):
        return Xtr, ytr, {**audit, "effective": "identity", "fallback_reason": "zero_d"}
    return (np.concatenate([Xtr, X_new]),
            np.concatenate([ytr, np.ones(len(X_new), dtype=ytr.dtype)]),
            audit)


ROW_AUGMENTERS = {
    "identity": _identity_rows,
    "ros": _imblearn_rows("random"),
    "rose": _imblearn_rows("rose"),
    "smote": _imblearn_rows("smote"),
    "adasyn": _imblearn_rows("adasyn"),
    "mgs": _mgs_rows(None),
    "mgs_k5": _mgs_rows(5),
    "sffs_island_view": _sffs_island_rows,
    "mrq_star_view": _mrq_star_rows,
    "generated_rows": _generated_rows,
    **{f"rose_{name}": _rose_block_rows(blocks)
       for name, blocks in ROSE_BLOCKS.items()},
    **{f"rose_{name}": _rose_block_rows((0, 1, 2), shrinkage)
       for name, shrinkage in ROSE_SHRINKAGES.items()},
}


def _augment_rows(spec: TrialSpec, Xtr, ytr, tr_idx):
    """Arm dispatch → (X, y, weights, audit). The d-rule sizes everything:
    d = max(0, n_neg − n_pos); an explicit α moves the target off 1:1."""
    arm = arm_spec(spec.arm)
    n_pos0, n_neg0 = int((ytr == 1).sum()), int((ytr == 0).sum())
    d = max(0, n_neg0 - n_pos0)
    alpha = spec.alpha if spec.alpha is not None else 1.0
    target = int(round(alpha * n_neg0))

    audit = {"requested": spec.arm, "effective": spec.arm, "fallback_reason": None,
             "n_train_pos": n_pos0, "n_train_neg": n_neg0, "d": d,
             "target_pos": target, "alpha": alpha}
    Xa, ya, extra = ROW_AUGMENTERS[arm.augmenter](spec, Xtr, ytr, tr_idx, target, d)
    audit.update(extra)

    weights = _apply_weights(arm, ya, n_pos0, n_neg0)
    audit.update(n_rows_pre=len(ytr), n_rows_post=len(ya),
                 rows_added=max(0, len(ya) - len(ytr)),
                 rows_removed=max(0, len(ytr) - len(ya)),
                 n_pos_post=int((ya == 1).sum()), n_neg_post=int((ya == 0).sum()),
                 pos_weight_mode=arm.pos_weight,
                 total_weight_pre=float(len(ytr)),
                 total_weight_post=float(weights.sum()))
    return Xa, ya, weights, audit


def _apply_weights(arm: Arm, ya, n_pos0, n_neg0):
    """The single place a row-path sample weight is set. See the module
    docstring: an arm either adds rows or re-weights, never both."""
    if arm.pos_weight == "auto":
        return np.where(ya == 0, 1.0, n_neg0 / max(n_pos0, 1))
    return np.ones(len(ya), dtype=np.float64)


def make_row_learner(learner: str, seed_value: int, representation: str = "phi"):
    """Pinned defaults; the resolved values are dumped to MANIFEST.json.
    random_state is the explicit trial seed; n_jobs/verbosity do not affect the
    fitted model."""
    if learner == "xgb_graph":
        import xgboost as xgb
        from sklearn.metrics import average_precision_score
        return xgb.XGBClassifier(tree_method="gpu_hist",
                                 eval_metric=average_precision_score,
                                 random_state=seed_value,
                                 n_jobs=THREADS_PER_FIT, verbosity=0)
    if learner == "rf_graph":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, criterion="gini",
                                      max_samples=None, max_features="sqrt",
                                      random_state=seed_value, n_jobs=THREADS_PER_FIT)
    if learner == "balanced_rf_phi":
        from imblearn.ensemble import BalancedRandomForestClassifier
        return BalancedRandomForestClassifier(random_state=seed_value,
                                              n_jobs=THREADS_PER_FIT)
    if learner == "iforest_phi":
        from sklearn.ensemble import IsolationForest
        return IsolationForest(random_state=seed_value, n_jobs=THREADS_PER_FIT)
    if learner == "mlp_head":
        from models.frozen_encoder import FrozenHead
        return FrozenHead(representation, seed_value)
    if learner == "tabpfn_phi":
        from models.tfm4gad import TabPFNPhi
        return TabPFNPhi(seed_value)
    raise ValueError(f"no row-path factory for learner {learner}")


def run_row_trial(spec: TrialSpec) -> dict:
    try:
        return _run_row_trial(spec)
    except Exception as exc:                # routed to failures.csv by the parent
        return {**asdict(spec), "key": spec.key(), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}


def _run_row_trial(spec: TrialSpec) -> dict:
    t0 = time.time()
    meta = _meta(spec.ds_file)
    labels = meta["labels"].astype(np.int64)
    sp = np.load(split_path(spec))
    phi = _representation(spec)
    if not learner_spec(spec.learner).supervised:
        if spec.evaluation_scope != "test":
            raise ValueError("validation-only is not defined for unsupervised cells")
        te_idx = sp["test_node_ids"]
        yte = labels[te_idx]
        Xte = np.asarray(phi[te_idx], dtype=np.float32)
        return _run_unsupervised_trial(spec, meta, phi, Xte, yte, sp, t0)

    tr_idx = np.flatnonzero(sp["train_mask"])
    va_idx = np.flatnonzero(sp["val_mask"])
    eval_idx = va_idx if spec.evaluation_scope == "validation_only" else sp["test_node_ids"]
    yeval = labels[eval_idx]
    Xeval = np.asarray(phi[eval_idx], dtype=np.float32)
    Xtr, ytr = np.asarray(phi[tr_idx], dtype=np.float32), labels[tr_idx]

    gen_t0 = time.time()
    Xa, ya, weights, audit = _augment_rows(spec, Xtr, ytr, tr_idx)
    gen_time = time.time() - gen_t0

    model = make_row_learner(spec.learner, spec.seed_value, spec.representation)
    fit_t0 = time.time()
    if getattr(model, "uses_validation", False):     # epoch selection, never test
        model.fit(Xa, ya, sample_weight=weights,
                  X_val=np.asarray(phi[va_idx], dtype=np.float32), y_val=labels[va_idx])
    else:
        model.fit(Xa, ya, sample_weight=weights)
    fit_time = time.time() - fit_t0

    scores_eval = model.predict_proba(Xeval)[:, 1]
    scored = eval_scores(yeval, scores_eval)
    test = scored if spec.evaluation_scope == "test" else {}
    val = {}
    if spec.evaluation_scope == "validation_only":
        val = {f"val_{k}": v for k, v in scored.items()}
    elif len(va_idx):
        scores_va = model.predict_proba(np.asarray(phi[va_idx], dtype=np.float32))[:, 1]
        val = {f"val_{k}": v for k, v in eval_scores(labels[va_idx], scores_va).items()}

    if spec.evaluation_scope == "test":
        save_predictions(spec, scores_eval)
    if hasattr(model, "audit"):
        audit["learner_audit"] = model.audit
    save_audit(spec, {**audit, "gen_time": gen_time, "fit_time": fit_time,
                      "lane": "row", "seed_value": spec.seed_value})
    return {**asdict(spec), "key": spec.key(), "status": "ok",
            "seed_value": spec.seed_value, **test, **val,
            "n_train_pos": audit["n_train_pos"], "n_train_neg": audit["n_train_neg"],
            "rows_added": audit["rows_added"], "rows_removed": audit["rows_removed"],
            "effective_method": audit["effective"],
            "fallback_reason": audit["fallback_reason"],
            "total_weight_post": audit["total_weight_post"],
            "split_key": spec.split_key(), "gen_time": gen_time,
            "fit_time": fit_time, "total_time": time.time() - t0}


def _run_unsupervised_trial(spec, meta, phi, Xte, yte, sp, t0):
    """IsolationForest reference. It consumes no labels at all, so restricting
    it to the 100 revealed rows would understate it for reasons that have
    nothing to do with the label budget: under a transductive protocol it is
    fitted on every evaluable node, and the test scores stay comparable because
    the test mask is the shared one."""
    fit_idx = meta["evaluable"].astype(np.int64)
    model = make_row_learner(spec.learner, spec.seed_value)
    fit_t0 = time.time()
    model.fit(np.asarray(phi[fit_idx], dtype=np.float32))
    fit_time = time.time() - fit_t0
    scores = -model.score_samples(Xte)          # oriented upward = more anomalous

    # Brier is dropped on purpose: `-score_samples` is an unbounded anomaly score,
    # not a calibrated probability, so the column would be a meaningless number
    # sitting next to comparable ones.
    test = {k: v for k, v in eval_scores(yte, scores).items() if k != "Brier"}
    save_predictions(spec, scores)
    save_audit(spec, {"lane": "row", "seed_value": spec.seed_value,
                      "fit_time": fit_time, "unsupervised": True,
                      "n_fit_rows": int(len(fit_idx)),
                      "fit_pool": "all evaluable nodes (no labels used)",
                      "resolved_config": _params(model)})
    return {**asdict(spec), "key": spec.key(), "status": "ok",
            "seed_value": spec.seed_value, **test,
            "n_train_pos": int(sp["n_train_pos"]), "n_train_neg": int(sp["n_train_neg"]),
            "effective_method": spec.learner, "split_key": spec.split_key(),
            "fit_time": fit_time, "total_time": time.time() - t0}


# ---------------------------------------------------------------------------
# 3. Graph path — detectors that need the DGL graph. Serial by construction:
#    one dataset resident at a time, held by the caller.
# ---------------------------------------------------------------------------

GNN_TRAIN_CONFIG = {"epochs": 200, "patience": 50, "metric": "AUPRC"}
GNN_MODEL_CONFIG = {"lr": 0.01, "drop_rate": 0}
# Published reference configuration for injected datasets (``mean`` is light;
# ``pool`` OOMs on high-dimensional features).
GRAPHSAGE_INJECTED = {"h_feats": 64, "num_layers": 2, "dropout_rate": 0.3,
                      "agg": "mean"}

# graph-path learners that `_build_detector_config` (or a dedicated runner)
# knows how to construct
GRAPH_LEARNER_RUNNERS = {"graphsage", "bwgnn", "lightgad_plus", "new_residual",
                         "new_residual_phi", "new_residual_rf", *GRAPH_DETECTORS}


def run_graph_trial(spec: TrialSpec, holder: dict) -> dict:
    try:
        return _run_graph_trial(spec, holder)
    except Exception as exc:
        return {**asdict(spec), "key": spec.key(), "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()}


def run_graph_group(specs: list[TrialSpec]) -> list[dict]:
    """Run one dataset group in a worker while reusing its resident graph."""
    holder: dict = {}
    return [run_graph_trial(spec, holder) for spec in specs]


def _run_graph_trial(spec: TrialSpec, holder: dict) -> dict:
    t0 = time.time()
    from engine.dataset import Dataset

    if holder.get("name") != spec.ds_file:      # one dataset resident at a time
        holder.clear()
        holder["name"] = spec.ds_file
        holder["data"] = Dataset(spec.ds_file)
    data = holder["data"]
    sp = install_split(data, spec)
    true_test_hash = "sha256:" + hashlib.sha256(
        np.asarray(sp["test_mask"], dtype=bool).tobytes()
    ).hexdigest()[:16]
    if spec.evaluation_scope == "validation_only":
        # Blind discovery: after this point detector-visible evaluation masks
        # contain validation nodes only. The true holdout labels/predictions are
        # never read, while the holdout hash remains available in the audit.
        data.graph.ndata["test_mask"] = data.graph.ndata["val_mask"].clone()
        data.graph.ndata["test_part_mask"] = data.graph.ndata["val_part_mask"].clone()
    set_seed(spec.seed_value)

    if spec.learner == "lightgad_plus":
        return _run_lightgad_plus(spec, data, sp, t0)

    cls, model_config, device = _build_detector_config(spec)
    train_config = {"device": device, "inductive": False, "seed": spec.seed_value,
                    **GNN_TRAIN_CONFIG}
    detector = cls(train_config, model_config, data)
    fit_t0 = time.time()
    test_score = detector.train()
    fit_time = time.time() - fit_t0

    score_fields = (
        {"AUROC": test_score["AUROC"], "AUPRC": test_score["AUPRC"],
         "RecK": test_score["RecK"]}
        if spec.evaluation_scope == "test"
        else {"val_AUROC": test_score["AUROC"], "val_AUPRC": test_score["AUPRC"],
              "val_RecK": test_score["RecK"]}
    )
    row = {**asdict(spec), "key": spec.key(), "status": "ok",
           "seed_value": spec.seed_value, **score_fields,
           "n_train_pos": int(sp["n_train_pos"]), "n_train_neg": int(sp["n_train_neg"]),
           "effective_method": (spec.learner if spec.arm in ("none", "as_published")
                                else spec.arm),
           "split_key": spec.split_key(), "fit_time": fit_time,
           "total_time": time.time() - t0}
    if detector.val_score and spec.evaluation_scope == "test":
        row.update({f"val_{k}": v for k, v in detector.val_score.items()})

    audit = {"lane": "graph", "seed_value": spec.seed_value, "fit_time": fit_time,
             "detector": type(detector).__name__, "model_config": dict(model_config),
             "evaluation_scope": spec.evaluation_scope,
             "true_test_mask_hash": true_test_hash}
    if getattr(detector, "test_probs", None) is not None:
        # detectors that score their own test mask (GNNs, tuned trees): the
        # scores of the validation-selected model, in test-mask node order
        scores = np.asarray(detector.test_probs, dtype=np.float64)
        yte = detector.labels[detector.test_mask].cpu().numpy()
        brier = float(np.mean((scores - yte) ** 2))
        if spec.evaluation_scope == "test":
            row["Brier"] = brier
            save_predictions(spec, scores)
        else:
            row["val_Brier"] = brier
    elif learner_spec(spec.learner).kind == "tree":     # export test predictions
        te_t = detector.test_mask
        test_X = detector.source_graph.ndata["feature"][te_t].cpu().numpy()
        scores = detector.model.predict_proba(test_X)[:, 1]
        yte = detector.source_graph.ndata["label"][te_t].cpu().numpy()
        brier = float(np.mean((scores - yte) ** 2))
        if spec.evaluation_scope == "test":
            row["Brier"] = brier
            save_predictions(spec, scores)
        else:
            row["val_Brier"] = brier
    if hasattr(detector, "audit"):
        audit["detector_audit"] = detector.audit
    if spec.learner in ("new_residual", "new_residual_phi", "new_residual_rf"):
        # NewResidual merges its class defaults in: record what actually ran,
        # plus the fixed-budget invariant the campaign relies on.
        audit.update(resolved_config=detector.model_config,
                     representation_time=detector.representation_time,
                     total_boosted_rounds=detector.total_boosted_rounds)
        if detector.total_boosted_rounds != NEW_RESIDUAL_CONFIG["n_estimators"]:
            raise RuntimeError("NewResidual tree budget drift")
    save_audit(spec, audit)
    del detector
    return row


def _build_detector_config(spec: TrialSpec):
    """(detector class, model_config, device) for one graph-path cell."""
    from models import detector as det

    if spec.learner in ("graphsage", "bwgnn"):
        model_config = {**GNN_MODEL_CONFIG,
                        "model": "GraphSAGE" if spec.learner == "graphsage" else "BWGNN"}
        if spec.learner == "graphsage" and spec.ds_file in INJECTED_FILES:
            model_config.update(GRAPHSAGE_INJECTED)
        return det.BaseGNNDetector, model_config, "cuda"

    if spec.learner in ("new_residual", "new_residual_phi"):
        from models.new_residual import NewResidual, NewResidualPhi
        # full replacement: NewResidual forwards its config to XGBClassifier, so
        # the GNN placeholders (lr / drop_rate) must not be in it. dgl.to_simple
        # (view canonicalization) requires a CPU graph.
        cls = NewResidualPhi if spec.learner == "new_residual_phi" else NewResidual
        base = (NEW_RESIDUAL_SAMPLER_ARMS | NEW_RESIDUAL_W3_ARMS).get(
            spec.arm, NEW_RESIDUAL_CONFIG
        )
        return cls, {**base, "random_state": spec.seed_value}, "cpu"

    if spec.learner == "new_residual_rf":
        from models.new_residual import NewResidualForest, NewResidualPhiForest
        cls = (NewResidualPhiForest if spec.arm == "rf_residual_smote_phi"
               else NewResidualForest)
        return cls, {**NEW_RESIDUAL_RF_ARMS[spec.arm],
                     "random_state": spec.seed_value}, "cpu"

    if spec.learner in GRAPH_DETECTORS:
        entry = GRAPH_DETECTORS[spec.learner]
        cls = _load_target(entry.target)
        config, source = cls.resolve_config(spec.ds_file)
        model_config = {**config, "random_state": spec.seed_value,
                        "config_source": source}
        if spec.arm != "as_published":          # tuned trees: the arm as row ops
            arm = arm_spec(spec.arm)
            model_config.update(resampler=TUNED_RESAMPLER[arm.augmenter],
                                pos_weight=arm.pos_weight)
        return cls, model_config, entry.device

    raise ValueError(f"no detector mapping for {spec.learner}/{spec.arm}")


# row augmenter -> samplers.smote.imblearn_resample kind, for detectors that
# resample their own rows (the tuned trees re-derive Φ per configuration).
TUNED_RESAMPLER = {"identity": None, "ros": "random", "rose": "rose",
                   "smote": "smote"}


def _run_lightgad_plus(spec: TrialSpec, data, sp, t0) -> dict:
    """Faithful LightGAD+ on its own representation — no Φ, and no val usage
    (the method has no early stopping). Port + provenance: lightgad.py."""
    if spec.evaluation_scope != "test":
        raise ValueError("LightGAD+ has no validation-only published cell")
    from models.lightgad import prepare_graph, run_lightgad_plus

    g = prepare_graph(data.graph)
    g.ndata["mask"] = g.ndata["train_mask"]     # upstream train-label mask name
    labels = g.ndata["label"].long()
    train_idx = np.flatnonzero(g.ndata["train_mask"].bool().numpy())
    test_idx = sp["test_node_ids"]

    config = {**LIGHTGAD_PLUS_CONFIG, "random_state": spec.seed_value,
              "device": "cuda", "dataset": spec.dataset}
    fit_t0 = time.time()
    scores, det, dims = run_lightgad_plus(g, train_idx, test_idx, config)
    fit_time = time.time() - fit_t0

    yte = labels.numpy()[test_idx]
    sc = eval_scores(yte, scores)
    save_predictions(spec, scores)
    save_audit(spec, {
        "lane": "graph", "seed_value": spec.seed_value, "fit_time": fit_time,
        "detector": "lightgad_plus", "resolved_config": config,
        "upstream": LIGHTGAD_UPSTREAM,
        "configuration_transfer": spec.dataset not in LIGHTGAD_OFFICIAL_DATASETS,
        "homophily_score": float(det.homo_edge / max(det.all_edge, 1)),
        "selected_dims": dims.tolist()})
    return {**asdict(spec), "key": spec.key(), "status": "ok",
            "seed_value": spec.seed_value, **sc,
            "n_train_pos": int(sp["n_train_pos"]), "n_train_neg": int(sp["n_train_neg"]),
            "effective_method": spec.learner, "split_key": spec.split_key(),
            "fit_time": fit_time, "total_time": time.time() - t0}


# ---------------------------------------------------------------------------
# 4. Frozen-encoder bridge — embeddings built at cache time, per split
# ---------------------------------------------------------------------------

def build_encoder_embeddings(data, spec: TrialSpec) -> None:
    """Train the P0 encoder of ``spec`` as its end-to-end cell (same detector,
    config, seed and seeding order), keep the validation-selected checkpoint and
    cache H = the input of its classification head for every node.

    BWGNN twins reproduce the archived end-to-end rows; GraphSAGE training is not
    bit-deterministic on GPU (atomic scatter), so its twin can select another
    epoch than the archived row. The twin's own validation/test scores are
    stored beside H and are the end-to-end reference of the bridge contrasts.
    A failure writes an .error.json marker (as the GODM generator does): only
    the trials of that split fail, visibly, through failures.csv."""
    from dataclasses import replace

    from models.frozen_encoder import embed_frozen

    encoder = ENCODERS[spec.representation]
    twin = replace(spec, learner=encoder, arm="none", representation="phi")
    install_split(data, twin)
    set_seed(twin.seed_value)
    cls, model_config, device = _build_detector_config(twin)
    train_config = {"device": device, "inductive": False, "seed": twin.seed_value,
                    "keep_best_state": True, **GNN_TRAIN_CONFIG}
    t0 = time.time()
    out = embedding_path(spec)
    try:
        detector = cls(train_config, model_config, data)
        detector.train()
        H, audit = embed_frozen(detector)
    except Exception as exc:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".error.json").write_text(json.dumps(
            {"error": f"{type(exc).__name__}: {exc}",
             "traceback": traceback.format_exc()}, indent=1))
        print(f"[encoder] FAILED {out.stem}: {exc}", flush=True)
        return
    from engine.launcher import _atomic_save
    _atomic_save(out, np.save, np.asarray(H, dtype=np.float32))
    out.with_suffix(".json").write_text(json.dumps(
        {"encoder": encoder, "end_to_end_twin_key": twin.key(),
         "model_config": model_config, "train_config": train_config,
         "val_score": detector.val_score, "encoder_seconds": round(time.time() - t0, 1),
         **audit}, indent=1, default=str))
    print(f"[encoder] {out.stem}: H {H.shape} best_epoch={audit.get('best_epoch')}",
          flush=True)


# ---------------------------------------------------------------------------
# 5. Generative arms — synthesised at cache time, consumed on the row path
# ---------------------------------------------------------------------------

def build_generated_rows(data, spec: TrialSpec) -> None:
    if spec.arm == "godm":
        _build_godm_rows(data, spec)
    else:
        raise NotImplementedError(f"no generator for arm {spec.arm}")


def _build_godm_rows(data, spec: TrialSpec) -> None:
    """One GODM run → the cached Φ rows of the generated component.

    The generated nodes form a component DISJOINT from the real graph (the
    decoder only wires generated nodes to each other), so Φ of the real nodes is
    untouched and Φ of the synthetic ones is computed on the generated subgraph
    alone with the same frozen GIN_noparam. A failure writes an .error.json
    marker instead of aborting the campaign; the affected trials then fail
    visibly through failures.csv.
    """
    import dgl
    import torch
    from models.godm import GODM
    from models.gnn import GIN_noparam
    from torch_geometric.data import Data as PygData

    graph = data.graph
    labels = graph.ndata["label"].cpu().numpy()
    out = gen_rows_path(spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    sp = np.load(split_path(spec))
    n_pos, n_neg = int(sp["n_train_pos"]), int(sp["n_train_neg"])
    alpha = spec.alpha if spec.alpha is not None else 1.0
    gen_nodes = max(0, int(round(alpha * n_neg)) - n_pos)   # d-rule = the ROS mass
    t0 = time.time()
    try:
        u, v = graph.edges()
        pyg = PygData(x=graph.ndata["feature"].float().cpu(),
                      edge_index=torch.stack([u, v]).long().cpu(),
                      y=torch.from_numpy(labels.astype(np.int64)),
                      train_mask=torch.from_numpy(sp["train_mask"]),
                      val_mask=torch.from_numpy(sp["val_mask"]),
                      test_mask=torch.from_numpy(sp["test_mask"]))
        n_real = pyg.num_nodes
        n_zero_std = int((pyg.x.std(0) == 0).sum())     # before GODM normalizes
        torch.manual_seed(spec.seed_value)              # GODM has no seed parameter
        godm = GODM(name=out.stem, gen_nodes=gen_nodes, device=0)
        cwd = os.getcwd()
        os.chdir(out.parent)                # ckpt/<name>_*.pt land beside the rows
        try:
            aug = godm(pyg)                 # mutates pyg; pyg is our throwaway copy
        finally:
            os.chdir(cwd)

        n_gen = aug.num_nodes - n_real
        ei = aug.edge_index
        cross = int(((ei >= n_real).any(0) & (ei < n_real).any(0)).sum())
        keep = (ei[0] >= n_real) & (ei[1] >= n_real)
        gg = dgl.graph((ei[0][keep] - n_real, ei[1][keep] - n_real),
                       num_nodes=n_gen).to("cuda")
        gg.ndata["feature"] = aug.x[n_real:].float().to("cuda")
        gin = GIN_noparam().to("cuda")
        with torch.no_grad():
            rows = gin(gg).cpu().numpy().astype(np.float32)
        if not np.isfinite(rows).all():
            raise RuntimeError("non-finite synthetic Φ rows (zero-variance feature "
                               "→ NaN in GODM's x normalization?)")
        with open(out, "wb") as handle:
            np.save(handle, rows)
        out.with_suffix(".json").write_text(json.dumps(
            {"upstream": GODM_UPSTREAM, "gen_nodes_requested": gen_nodes,
             "n_gen": int(n_gen), "cross_edges_gen_real": cross,
             "gen_subgraph_edges": int(keep.sum()),
             "resolved": {k: getattr(godm, k) for k in
                          ("hid_dim", "diff_dim", "vae_epochs", "diff_epochs",
                           "patience", "lr", "wd", "batch_size", "threshold",
                           "wx", "we", "beta", "wt", "wp", "temporal", "etypes",
                           "sample_steps")},
             "metis_num_parts_floored": n_real // godm.batch_size < 2,
             "zero_std_columns_floored": n_zero_std,
             "generator_seconds": round(time.time() - t0, 1)}, indent=1, default=str))
        print(f"[godm] {out.stem}: {n_gen} nodes in {round(time.time() - t0, 1)}s",
              flush=True)
    except Exception as exc:
        out.with_suffix(".error.json").write_text(json.dumps(
            {"error": f"{type(exc).__name__}: {exc}",
             "traceback": traceback.format_exc(),
             "generator_seconds": round(time.time() - t0, 1)}, indent=1))
        print(f"[godm] FAILED {out.stem}: {exc}", flush=True)
