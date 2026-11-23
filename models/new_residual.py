"""Residual-v2 with fixed budgets, central-node views and safe continuation.

This module is deliberately independent from ``ResidualGuidedXGBGraphDetector``.
The historical detector remains available unchanged for exact reproduction.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import deque
from typing import Dict, Iterable, List, Sequence, Tuple

import dgl
import dgl.function as fn
import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss

from models.detector import BaseDetector
from models.gnn import GIN_noparam
from samplers.base import CSRAdj
from samplers.sffs import sffs_np


_NEW_RESIDUAL_KEYS = {
    "augmentation_ratio",
    "augmentation_mass_fraction",
    "augmentation_weighting",
    "adaptive_context_gate",
    "adaptive_homophily_threshold",
    "adaptive_homophily_score",
    "adaptive_low_trust_context",
    "anomaly_exploit_share",
    "augment_min_delta",
    "augment_patience",
    "block_rounds",
    "B",
    "context_mode",
    "context_shortfall_fill",
    "collapse_identity_views",
    "cooldown_refreshes",
    "difficulty_alpha",
    "difficulty_clip_high",
    "difficulty_clip_low",
    "exploration_frac",
    "feedback_mode",
    "hard_frac",
    "homophily_floor",
    "homophily_mode",
    "homophily_prior",
    "homophily_prior_strength",
    "hybrid_dissimilar_frac",
    "hybrid_random_frac",
    "hybrid_sffs_frac",
    "lightgad_layers",
    "lowcos_pool_factor",
    "max_seed_reuse",
    "num_layers",
    "p",
    "phi_smote_k",
    "phi_smote_lam_max",
    "plan_mode",
    "pos_weight",
    "representation",
    "resampling_trace",
    "seed_policy",
    "sffs_candidate_count",
    "sffs_consistency_threshold",
    "sffs_variant",
    "shap_topk",
    "similarity_candidate_cap",
    "view_max_depth",
    "view_batch_size",
    "view_sffs_fanout",
    "warmup_rounds",
    # Generic graph/GNN keys accepted by the shared detector configuration.
    "agg",
    "drop_rate",
    "in_feats",
    "init_eps",
    "lr",
    "model",
}


def _as_bool(value, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _canonical_graph(graph: dgl.DGLGraph) -> dgl.DGLGraph:
    """Return a loop-free bidirected graph while retaining node data."""
    if len(graph.ntypes) != 1:
        raise NotImplementedError("NewResidual currently requires one node type")
    graph = dgl.remove_self_loop(graph)
    graph = dgl.to_bidirected(graph, copy_ndata=True)
    return dgl.remove_self_loop(graph)


def lightgad_stable_encode(
    graph: dgl.DGLGraph,
    neighbor_trust: float,
    num_layers: int = 2,
) -> torch.Tensor:
    """Correct left-normalized LightGAD-style propagation.

    ``graph`` must not contain explicit self-loops: the identity term is
    incorporated explicitly in the numerator and denominator.
    """
    if num_layers <= 0:
        raise ValueError("lightgad_layers must be positive")
    if not 0.0 <= float(neighbor_trust) <= 1.0:
        raise ValueError("neighbor_trust must be in [0, 1]")

    raw = graph.ndata["feature"]
    h = raw.float()
    propagated = []
    rho = float(neighbor_trust)
    degree = graph.in_degrees().to(device=h.device, dtype=h.dtype).unsqueeze(1)
    with graph.local_scope():
        for _ in range(num_layers):
            graph.ndata["_newres_h"] = h
            graph.update_all(
                fn.copy_u("_newres_h", "_newres_m"),
                fn.sum("_newres_m", "_newres_sum"),
            )
            neighbor_sum = graph.ndata["_newres_sum"]
            h = (h + rho * neighbor_sum) / (1.0 + rho * degree)
            propagated.append(h)
    neighborhood = torch.stack(propagated, dim=0).mean(dim=0)
    return torch.cat([raw, neighborhood.to(raw.dtype)], dim=1)


def distribute_view_budget(
    n_labeled: int,
    augmentation_ratio: float,
    n_refreshes: int,
) -> List[int]:
    """Distribute an exact cumulative number of central views over refreshes."""
    if n_labeled <= 0:
        raise ValueError("n_labeled must be positive")
    if augmentation_ratio < 0 or not np.isfinite(augmentation_ratio):
        raise ValueError("augmentation_ratio must be finite and non-negative")
    if n_refreshes < 0:
        raise ValueError("n_refreshes must be non-negative")
    total = int(round(float(augmentation_ratio) * int(n_labeled)))
    if n_refreshes == 0:
        # ``warmup_rounds == n_estimators`` is the explicit no-refresh control:
        # no rows can be generated, regardless of the otherwise configured
        # augmentation ratio.
        return []
    quotient, remainder = divmod(total, n_refreshes)
    budgets = [quotient + int(i < remainder) for i in range(n_refreshes)]
    if sum(budgets) != total:
        raise RuntimeError("view-budget distribution is inconsistent")
    return budgets


def allocate_context_quotas(
    total: int, fractions: Sequence[float]
) -> np.ndarray:
    """Largest-remainder allocation whose integer quotas sum to ``total``."""
    total = int(total)
    values = np.asarray(fractions, dtype=np.float64)
    if total < 0:
        raise ValueError("context quota total must be non-negative")
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("context fractions must be a non-empty vector")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("context fractions must be finite and non-negative")
    if not np.isclose(values.sum(), 1.0):
        raise ValueError("context fractions must sum to one")
    raw = total * values
    quotas = np.floor(raw).astype(np.int64)
    remainder = total - int(quotas.sum())
    if remainder:
        order = np.argsort(-(raw - quotas), kind="stable")
        quotas[order[:remainder]] += 1
    if int(quotas.sum()) != total:
        raise RuntimeError("integer context quota allocation is inconsistent")
    return quotas


def mass_preserving_block_weights(
    base_weights: np.ndarray,
    train_y: np.ndarray,
    view_source_rows: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return source rows, labels and weights with invariant source mass."""
    base_weights = np.asarray(base_weights, dtype=np.float64)
    train_y = np.asarray(train_y)
    view_source_rows = np.asarray(view_source_rows, dtype=np.int64)
    n_train = len(train_y)
    if base_weights.shape != (n_train,):
        raise ValueError("base_weights must align with train_y")
    if np.any(view_source_rows < 0) or np.any(view_source_rows >= n_train):
        raise ValueError("a view source row is outside the labeled training set")

    source_rows = np.concatenate(
        [np.arange(n_train, dtype=np.int64), view_source_rows]
    )
    multiplicity = np.bincount(source_rows, minlength=n_train)
    block_weights = base_weights[source_rows] / multiplicity[source_rows]
    recovered = np.bincount(
        source_rows, weights=block_weights, minlength=n_train
    )
    np.testing.assert_allclose(recovered, base_weights, rtol=1e-10, atol=1e-10)
    block_y = train_y[source_rows]
    for label in np.unique(train_y):
        expected = base_weights[train_y == label].sum()
        observed = block_weights[block_y == label].sum()
        if not np.isclose(expected, observed, rtol=1e-10, atol=1e-10):
            raise RuntimeError("class-specific supervised mass changed")
    return source_rows, block_y, block_weights


def class_mass_reallocation_weights(
    base_weights: np.ndarray,
    train_y: np.ndarray,
    view_source_rows: np.ndarray,
    mass_fraction: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Move a fixed class-wise mass fraction to hard views without adding mass."""
    base_weights = np.asarray(base_weights, dtype=np.float64)
    train_y = np.asarray(train_y)
    view_source_rows = np.asarray(view_source_rows, dtype=np.int64)
    n_train = len(train_y)
    if base_weights.shape != (n_train,):
        raise ValueError("base_weights must align with train_y")
    if np.any(view_source_rows < 0) or np.any(view_source_rows >= n_train):
        raise ValueError("a view source row is outside the labeled training set")
    if not 0.0 <= float(mass_fraction) < 1.0:
        raise ValueError("mass_fraction must be in [0, 1)")

    source_rows = np.concatenate(
        [np.arange(n_train, dtype=np.int64), view_source_rows]
    )
    block_y = train_y[source_rows]
    block_weights = np.zeros(len(source_rows), dtype=np.float64)
    block_weights[:n_train] = base_weights
    for label in np.unique(train_y):
        original_rows = np.flatnonzero(train_y == label)
        local_view_positions = np.flatnonzero(
            train_y[view_source_rows] == label
        )
        if len(local_view_positions) == 0:
            continue
        class_mass = float(base_weights[original_rows].sum())
        moved_mass = float(mass_fraction) * class_mass
        block_weights[original_rows] *= 1.0 - float(mass_fraction)
        view_base = base_weights[view_source_rows[local_view_positions]]
        view_weights = moved_mass * view_base / view_base.sum()
        block_weights[n_train + local_view_positions] = view_weights
        observed = block_weights[block_y == label].sum()
        if not np.isclose(observed, class_mass, rtol=1e-10, atol=1e-10):
            raise RuntimeError("class-wise supervised mass changed")
    return source_rows, block_y, block_weights


class NewResidual(BaseDetector):
    """Residual-v2 with fixed row/tree budgets and LightGAD-inspired views.

    Important ablations are exposed through configuration:

    - ``augmentation_ratio=0``: representation-only blockwise control;
    - ``context_mode=identity``: hard-example duplication without graph views;
    - ``context_mode=sffs``: bounded forest-fire central views (selected v2);
    - ``context_mode=hybrid``: SFFS/low-cosine/random context ablation;
    - ``representation=legacy``: retain the original GIN feature map.
    """

    _DEFAULTS = {
        # Booster.
        "n_estimators": 200,
        "learning_rate": 0.05,
        "warmup_rounds": 50,
        "block_rounds": 30,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        # Representation.
        "representation": "adaptive",
        # Retain the v2 route by default.  Sampler-only studies disable this
        # switch so the requested context is exercised on every split while the
        # adaptive representation itself remains unchanged.
        "adaptive_context_gate": True,
        "adaptive_homophily_threshold": 0.25,
        "adaptive_homophily_score": "anomaly_excess",
        "adaptive_low_trust_context": "identity",
        "lightgad_layers": 2,
        "homophily_mode": "balanced_excess",
        "homophily_prior": 0.5,
        "homophily_prior_strength": 20.0,
        "homophily_floor": 0.0,
        # View budget and weights.
        "augmentation_ratio": 0.5,
        "augmentation_weighting": "class_mass",
        "augmentation_mass_fraction": 0.10,
        "pos_weight": "auto",
        # Seed policy.
        "seed_policy": "class_prob",
        "feedback_mode": "live",
        "exploration_frac": 0.30,
        "anomaly_exploit_share": 0.50,
        "difficulty_alpha": 1.0,
        "difficulty_clip_low": 0.05,
        "difficulty_clip_high": 0.95,
        "cooldown_refreshes": 1,
        "max_seed_reuse": 2,
        # Bounded context.
        "context_mode": "sffs",
        # W3 control: keep the residual-guided mass allocation but accumulate
        # identity-view weights on their source rows instead of appending rows.
        "collapse_identity_views": False,
        # Selected SFFS view uses bounded random re-ignition when a stochastic
        # burn dies before B.  Set to "none" for the strict variable-size burn.
        "context_shortfall_fill": "random",
        "B": 20,
        "p": 0.60,
        # ``current`` is the historical bounded Bernoulli burn below.
        # ``connected_reignition`` uses the repository SFFS implementation.
        # ``consis_connected`` chooses one of several connected burns with a
        # frozen-warmup consistency/diversity criterion.
        "sffs_variant": "current",
        "sffs_candidate_count": 5,
        "sffs_consistency_threshold": 2.5,
        "view_max_depth": 2,
        "view_batch_size": 256,
        "view_sffs_fanout": 4,
        "hybrid_sffs_frac": 0.50,
        "hybrid_dissimilar_frac": 0.25,
        "hybrid_random_frac": 0.25,
        "similarity_candidate_cap": 256,
        "lowcos_pool_factor": 2,
        "shap_topk": 64,
        # A negative value disables validation-driven augmentation stopping.
        "augment_patience": -1,
        "augment_min_delta": 0.0,
        "resampling_trace": False,
    }

    def __init__(self, train_config, model_config, data):
        raw_mask = data.graph.ndata["train_mask"].bool()
        raw_labels = data.graph.ndata["label"][raw_mask]
        positives = int((raw_labels == 1).sum())
        negatives = int((raw_labels == 0).sum())
        if positives == 0 or negatives == 0:
            raise ValueError("NewResidual requires both classes in the labeled train set")

        full_config = dict(self._DEFAULTS)
        full_config.update(dict(model_config))
        # BaseDetector exposes its graph as ``source_graph`` and NewResidual
        # later installs the frozen representation there for prediction.  The
        # benchmark reuses one Dataset object across trials, so that graph must
        # have a detector-local feature frame; otherwise trial t+1 would encode
        # the already encoded features from trial t.
        private_data = copy.copy(data)
        private_data.graph = data.graph.local_var()
        super().__init__(train_config, full_config, private_data)
        self.model_config = full_config
        self._validate_config()
        self.resampling_trace: List[dict] = []
        self.raw_feature = self.source_graph.ndata["feature"].detach().clone()
        self.model = self._new_classifier(
            min(
                int(self.model_config["warmup_rounds"]),
                int(self.model_config["n_estimators"]),
            )
        )

        started = time.time()
        self._prepare_representations()
        self.representation_time = time.time() - started

    def _validate_config(self) -> None:
        cfg = self.model_config
        total = int(cfg["n_estimators"])
        warmup = int(cfg["warmup_rounds"])
        block = int(cfg["block_rounds"])
        if total <= 0 or warmup <= 0 or warmup > total or block <= 0:
            raise ValueError(
                "require n_estimators > 0, 0 < warmup_rounds <= n_estimators "
                "and block_rounds > 0"
            )
        learning_rate = float(cfg["learning_rate"])
        if learning_rate <= 0 or not np.isfinite(learning_rate):
            raise ValueError("learning_rate must be finite and positive")
        for forbidden in ("early_stopping_rounds", "callbacks", "base_margin"):
            if forbidden in cfg:
                raise ValueError(f"{forbidden} is incompatible with fixed tree budgets")
        if "scale_pos_weight" in cfg and float(cfg["scale_pos_weight"]) != 1.0:
            raise ValueError(
                "scale_pos_weight would double-count NewResidual sample weights"
            )
        if cfg["representation"] not in {"legacy", "lightgad", "adaptive"}:
            raise ValueError(
                "representation must be 'legacy', 'lightgad' or 'adaptive'"
            )
        cfg["adaptive_context_gate"] = _as_bool(
            cfg["adaptive_context_gate"], "adaptive_context_gate"
        )
        threshold = float(cfg["adaptive_homophily_threshold"])
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("adaptive_homophily_threshold must be in [0, 1]")
        if cfg["adaptive_homophily_score"] not in {
            "anomaly_excess",
            "neighbor_trust",
        }:
            raise ValueError(
                "adaptive_homophily_score must be 'anomaly_excess' "
                "or 'neighbor_trust'"
            )
        if cfg["adaptive_low_trust_context"] != "identity":
            raise ValueError(
                "adaptive_low_trust_context currently supports only 'identity'"
            )
        if cfg["context_mode"] not in {
            "identity",
            "sffs",
            "low_cosine",
            "random",
            "hybrid",
        }:
            raise ValueError("unknown NewResidual context_mode")
        cfg["collapse_identity_views"] = _as_bool(
            cfg["collapse_identity_views"], "collapse_identity_views"
        )
        if cfg["collapse_identity_views"] and cfg["context_mode"] != "identity":
            raise ValueError(
                "collapse_identity_views requires context_mode='identity'"
            )
        if cfg["context_shortfall_fill"] not in {"none", "random"}:
            raise ValueError(
                "context_shortfall_fill must be 'none' or 'random'"
            )
        if cfg["sffs_variant"] not in {
            "current",
            "connected_reignition",
            "matched_reignition",
            "eligible_reignition",
            "consis_connected",
        }:
            raise ValueError("unknown NewResidual sffs_variant")
        if (
            cfg["sffs_variant"] != "current"
            and cfg["context_shortfall_fill"] != "none"
        ):
            raise ValueError(
                "connected SFFS variants forbid random shortfall fill"
            )
        if (
            cfg["sffs_variant"] != "current"
            and cfg["context_mode"] != "sffs"
        ):
            raise ValueError(
                "connected SFFS variants require context_mode='sffs'"
            )
        if int(cfg["sffs_candidate_count"]) < 1:
            raise ValueError("sffs_candidate_count must be positive")
        consistency_threshold = float(cfg["sffs_consistency_threshold"])
        if (
            not np.isfinite(consistency_threshold)
            or consistency_threshold <= 0.0
        ):
            raise ValueError(
                "sffs_consistency_threshold must be finite and positive"
            )
        if cfg["seed_policy"] not in {
            "class_prob",
            "global_top",
            "random",
            "class_uniform",
        }:
            raise ValueError("unknown NewResidual seed_policy")
        if cfg["feedback_mode"] not in {"live", "warmup_frozen"}:
            raise ValueError("feedback_mode must be 'live' or 'warmup_frozen'")
        if cfg["augmentation_weighting"] not in {
            "mass_preserving",
            "class_mass",
            "full",
        }:
            raise ValueError("unknown augmentation_weighting")
        mass_fraction = float(cfg["augmentation_mass_fraction"])
        if not 0.0 <= mass_fraction < 1.0:
            raise ValueError("augmentation_mass_fraction must be in [0, 1)")
        if cfg["homophily_mode"] not in {
            "balanced_excess",
            "posterior",
            "fixed",
        }:
            raise ValueError("unknown homophily_mode")
        prior = float(cfg["homophily_prior"])
        prior_strength = float(cfg["homophily_prior_strength"])
        if not np.isfinite(prior) or not 0.0 <= prior <= 1.0:
            raise ValueError("homophily_prior must be finite and in [0, 1]")
        if not np.isfinite(prior_strength) or prior_strength <= 0.0:
            raise ValueError("homophily_prior_strength must be finite and positive")
        difficulty_alpha = float(cfg["difficulty_alpha"])
        if not np.isfinite(difficulty_alpha) or difficulty_alpha < 0.0:
            raise ValueError("difficulty_alpha must be finite and non-negative")
        low = float(cfg["difficulty_clip_low"])
        high = float(cfg["difficulty_clip_high"])
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("difficulty clipping quantiles are invalid")
        for key in (
            "exploration_frac",
            "anomaly_exploit_share",
            "hybrid_sffs_frac",
            "hybrid_dissimilar_frac",
            "hybrid_random_frac",
            "p",
            "homophily_floor",
        ):
            value = float(cfg[key])
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{key} must be in [0, 1]")
        hybrid_sum = sum(
            float(cfg[key])
            for key in (
                "hybrid_sffs_frac",
                "hybrid_dissimilar_frac",
                "hybrid_random_frac",
            )
        )
        if not np.isclose(hybrid_sum, 1.0):
            raise ValueError("hybrid context fractions must sum to one")
        if int(cfg["B"]) < 1:
            raise ValueError("B must include at least the central seed")
        if (
            int(cfg["view_max_depth"]) < 1
            or int(cfg["view_sffs_fanout"]) < 1
            or int(cfg["view_batch_size"]) < 1
        ):
            raise ValueError("context depth and fanout must be positive")
        if int(cfg["similarity_candidate_cap"]) < 1:
            raise ValueError("similarity_candidate_cap must be positive")
        if int(cfg["lowcos_pool_factor"]) < 1:
            raise ValueError("lowcos_pool_factor must be positive")
        if int(cfg["shap_topk"]) < 0:
            raise ValueError("shap_topk must be non-negative")
        if int(cfg["lightgad_layers"]) < 1:
            raise ValueError("lightgad_layers must be positive")
        if int(cfg["augment_patience"]) < -1:
            raise ValueError("augment_patience must be -1 or non-negative")
        if float(cfg["augment_min_delta"]) < 0.0:
            raise ValueError("augment_min_delta must be non-negative")
        if int(cfg["cooldown_refreshes"]) not in (0, 1):
            raise ValueError("this implementation supports cooldown_refreshes 0 or 1")
        if int(cfg["max_seed_reuse"]) < 1:
            raise ValueError("max_seed_reuse must be positive")
        if float(cfg["augmentation_ratio"]) < 0:
            raise ValueError("augmentation_ratio must be non-negative")
        for mask_a, mask_b, name in (
            (self.train_mask, self.val_mask, "train/validation"),
            (self.train_mask, self.test_mask, "train/test"),
        ):
            if bool((mask_a & mask_b).any()):
                raise ValueError(f"{name} masks overlap")

    def _xgb_parameters(self) -> dict:
        cfg = self.model_config
        parameters = {
            key: value
            for key, value in cfg.items()
            if key not in _NEW_RESIDUAL_KEYS
            and key not in {
                "n_estimators",
                "tree_method",
                "eval_metric",
                "scale_pos_weight",
            }
        }
        parameters.setdefault("objective", "binary:logistic")
        parameters.setdefault("base_score", 0.5)
        parameters.setdefault("random_state", int(self.train_config.get("seed", 0)))
        parameters.setdefault("verbosity", 0)
        return parameters

    def _new_classifier(self, rounds: int):
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=int(rounds),
            tree_method=self.model_config.get("tree_method", "hist"),
            eval_metric="logloss",
            **self._xgb_parameters(),
        )

    def _raw_graph_copy(self, graph: dgl.DGLGraph) -> dgl.DGLGraph:
        raw_graph = graph.local_var()
        if graph.num_nodes() == self.source_graph.num_nodes():
            raw = self.raw_feature
        elif dgl.NID in graph.ndata:
            raw = self.raw_feature[graph.ndata[dgl.NID].long()]
        else:
            raw = graph.ndata["feature"]
        raw_graph.ndata["feature"] = raw.detach().clone()
        return raw_graph

    def _estimate_homophily(self, graph: dgl.DGLGraph) -> Dict[str, object]:
        src, dst = graph.edges()
        non_self = src != dst
        src, dst = src[non_self], dst[non_self]
        train_mask = graph.ndata["train_mask"].bool()
        visible_edges = train_mask[src] & train_mask[dst]
        src, dst = src[visible_edges], dst[visible_edges]
        # Canonicalize only the tiny labeled-edge subset, not the full graph.
        # Each unique undirected edge then contributes both endpoint directions,
        # making the class-balanced estimate invariant to source edge orientation.
        if src.numel():
            undirected = torch.stack(
                [torch.minimum(src, dst), torch.maximum(src, dst)], dim=1
            )
            undirected = torch.unique(undirected, dim=0)
            left, right = undirected[:, 0], undirected[:, 1]
            src = torch.cat([left, right])
            dst = torch.cat([right, left])
        labels = graph.ndata["label"]
        src_y = labels[src].long()
        dst_y = labels[dst].long()
        same = src_y == dst_y
        n_edges = int(src.numel())
        same_edges = int(same.sum())
        raw_agreement = float(same_edges / n_edges) if n_edges else None

        strength = float(self.model_config["homophily_prior_strength"])
        prior = float(self.model_config["homophily_prior"])
        class_stats = {}
        class_posteriors = []
        for label in (0, 1):
            starts = src_y == label
            m_c = int(starts.sum())
            s_c = int((starts & same).sum())
            posterior = (s_c + strength * prior) / (m_c + strength)
            class_stats[str(label)] = {
                "edge_starts": m_c,
                "same_class": s_c,
                "posterior": float(posterior),
            }
            class_posteriors.append(float(posterior))
        balanced = float(np.mean(class_posteriors))
        anomaly_excess = float(
            np.clip(2.0 * class_posteriors[1] - 1.0, 0.0, 1.0)
        )
        mode = self.model_config["homophily_mode"]
        if mode == "balanced_excess":
            trust = float(np.clip(2.0 * balanced - 1.0, 0.0, 1.0))
        elif mode == "posterior":
            posterior_all = (
                same_edges + strength * prior
            ) / (n_edges + strength)
            trust = float(np.clip(posterior_all, 0.0, 1.0))
        else:
            trust = float(np.clip(prior, 0.0, 1.0))
        trust = max(trust, float(self.model_config["homophily_floor"]))
        return {
            "visible_directed_edges": n_edges,
            "same_class_directed_edges": same_edges,
            "raw_agreement": raw_agreement,
            "class_stats": class_stats,
            "balanced_posterior": balanced,
            "anomaly_excess": anomaly_excess,
            "neighbor_trust": trust,
            "mode": mode,
        }

    def _encode(self, graph: dgl.DGLGraph) -> torch.Tensor:
        if self.effective_representation == "legacy":
            encoder = GIN_noparam(**self.model_config).to(graph.device)
            return encoder(graph).detach()
        return lightgad_stable_encode(
            graph,
            self.homophily_stats["neighbor_trust"],
            int(self.model_config["lightgad_layers"]),
        ).detach()

    def _prepare_representations(self) -> None:
        full_raw = self._raw_graph_copy(self.source_graph)
        self.homophily_stats = self._estimate_homophily(full_raw)
        requested_representation = self.model_config["representation"]
        if requested_representation == "adaptive":
            adaptive_score_name = self.model_config[
                "adaptive_homophily_score"
            ]
            adaptive_score = (
                self.homophily_stats["anomaly_excess"]
                if adaptive_score_name == "anomaly_excess"
                else self.homophily_stats["neighbor_trust"]
            )
            high_trust = (
                adaptive_score
                >= float(self.model_config["adaptive_homophily_threshold"])
            )
            self.effective_representation = (
                "lightgad" if high_trust else "legacy"
            )
        else:
            self.effective_representation = requested_representation
        self.effective_context_mode = self.model_config["context_mode"]
        if (
            requested_representation == "adaptive"
            and self.effective_representation == "legacy"
            and self.model_config["adaptive_context_gate"]
        ):
            self.effective_context_mode = self.model_config[
                "adaptive_low_trust_context"
            ]
        self.homophily_stats.update(
            {
                "adaptive_threshold": float(
                    self.model_config["adaptive_homophily_threshold"]
                ),
                "adaptive_score_name": self.model_config[
                    "adaptive_homophily_score"
                ],
                "adaptive_score": float(
                    self.homophily_stats["anomaly_excess"]
                    if self.model_config["adaptive_homophily_score"]
                    == "anomaly_excess"
                    else self.homophily_stats["neighbor_trust"]
                ),
                "requested_representation": requested_representation,
                "effective_representation": self.effective_representation,
                "requested_context_mode": self.model_config["context_mode"],
                "effective_context_mode": self.effective_context_mode,
                "adaptive_context_gate": bool(
                    self.model_config["adaptive_context_gate"]
                ),
            }
        )

        full_canonical = None
        if self.effective_representation == "lightgad":
            full_canonical = _canonical_graph(full_raw)
            full_encoding_graph = full_canonical
        else:
            full_encoding_graph = full_raw
        eval_features = self._encode(full_encoding_graph).clone()

        if self.train_config["inductive"]:
            raw_train_graph = self._raw_graph_copy(self.train_graph)
            raw_val_graph = self._raw_graph_copy(self.val_graph)
            train_encoding_graph = (
                _canonical_graph(raw_train_graph)
                if self.effective_representation == "lightgad"
                else raw_train_graph
            )
            val_encoding_graph = (
                _canonical_graph(raw_val_graph)
                if self.effective_representation == "lightgad"
                else raw_val_graph
            )
            train_features_all = self._encode(train_encoding_graph)
            val_features_all = self._encode(val_encoding_graph)
            train_parent = self.train_graph.ndata[dgl.NID].long()
            val_parent = self.val_graph.ndata[dgl.NID].long()
            eval_features[train_parent] = train_features_all
            local_val = self.val_graph.ndata["val_part_mask"].bool()
            eval_features[val_parent[local_val]] = val_features_all[local_val]
            self._raw_train_graph = raw_train_graph
            self._train_encoding_graph = train_encoding_graph
            self._train_features_all = train_features_all
        else:
            self._raw_train_graph = full_raw
            self._train_encoding_graph = full_encoding_graph
            self._train_features_all = eval_features

        # Construct a bidirected sampling graph only when a non-identity view can
        # actually be requested. Adaptive low-trust/no-budget arms avoid this
        # otherwise substantial memory and runtime cost.
        needs_context = (
            self.effective_context_mode != "identity"
            and float(self.model_config["augmentation_ratio"]) > 0
        )
        if needs_context and self.effective_representation == "lightgad":
            self._sampling_graph = self._train_encoding_graph
        elif needs_context:
            self._sampling_graph = _canonical_graph(self._raw_train_graph)
        else:
            self._sampling_graph = None
        # Views use exactly the same canonical adjacency from which their
        # neighbors were sampled.  This matters for explicit legacy+context
        # ablations on directed graphs: every selected neighbor can then send a
        # message to the central node.
        self._view_graph = (
            self._sampling_graph if needs_context else self._raw_train_graph
        )
        self.source_graph.ndata["feature"] = eval_features

        if needs_context:
            graph_cpu = self._sampling_graph.cpu()
            adjacency = (
                graph_cpu.adj_tensors("csr")
                if hasattr(graph_cpu, "adj_tensors")
                else graph_cpu.adj_sparse("csr")
            )
            self._adj_indptr = adjacency[0].numpy()
            self._adj_indices = adjacency[1].numpy()
            self._csr_adjacency = CSRAdj(
                self._adj_indptr, self._adj_indices
            )
            self._sffs_visited = np.zeros(
                self._sampling_graph.num_nodes(), dtype=np.int64
            )
            self._sffs_stamp = 0
        else:
            self._adj_indptr = None
            self._adj_indices = None
            self._csr_adjacency = None
            self._sffs_visited = None
            self._sffs_stamp = 0
        self._raw_train_np = (
            self._raw_train_graph.ndata["feature"].detach().cpu().numpy()
        )

    def _rng(self, block_index: int, stream: int, node_id: int = 0):
        seed = int(self.train_config.get("seed", 0)) % (2**32)
        sequence = np.random.SeedSequence(
            [seed, int(block_index), int(stream), int(node_id)]
        )
        return np.random.default_rng(sequence)

    def _neighbors(self, node: int) -> np.ndarray:
        start, end = self._adj_indptr[node], self._adj_indptr[node + 1]
        return self._adj_indices[start:end]

    @staticmethod
    def _weighted_choice(
        rng: np.random.Generator,
        candidates: np.ndarray,
        size: int,
        weights: np.ndarray | None = None,
    ) -> np.ndarray:
        candidates = np.asarray(candidates, dtype=np.int64)
        size = min(int(size), len(candidates))
        if size <= 0:
            return np.empty(0, dtype=np.int64)
        probability = None
        if weights is not None:
            weights = np.asarray(weights, dtype=np.float64)
            finite = np.isfinite(weights) & (weights > 0)
            weights = np.where(finite, weights, 0.0)
            if weights.sum() > 0:
                probability = weights / weights.sum()
        return np.asarray(
            rng.choice(candidates, size=size, replace=False, p=probability),
            dtype=np.int64,
        )

    def _difficulty_weights(
        self, train_y: np.ndarray, probability: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        difficulty = np.abs(train_y - probability).astype(np.float64)
        normalized = np.zeros_like(difficulty)
        low_q = float(self.model_config["difficulty_clip_low"])
        high_q = float(self.model_config["difficulty_clip_high"])
        for label in (0, 1):
            rows = np.flatnonzero(train_y == label)
            if len(rows) == 0:
                continue
            values = difficulty[rows]
            low, high = np.quantile(values, [low_q, high_q])
            clipped = np.clip(values, low, high)
            if high > low:
                clipped = (clipped - low) / (high - low)
            else:
                clipped = np.ones_like(clipped)
            normalized[rows] = clipped
        alpha = float(self.model_config["difficulty_alpha"])
        return difficulty, np.power(normalized + 1e-6, alpha)

    def _select_seed_rows(
        self,
        train_y: np.ndarray,
        probability: np.ndarray,
        budget: int,
        block_index: int,
    ) -> Tuple[np.ndarray, dict]:
        n_train = len(train_y)
        if budget > n_train:
            raise ValueError(
                "one refresh cannot contain more central views than labeled rows"
            )
        rng = self._rng(block_index, stream=0)
        difficulty, sampling_weight = self._difficulty_weights(
            train_y, probability
        )
        all_rows = np.arange(n_train, dtype=np.int64)
        reuse_ok = self._seed_reuse < int(self.model_config["max_seed_reuse"])
        cooldown = np.zeros(n_train, dtype=bool)
        if int(self.model_config["cooldown_refreshes"]) and self._last_seed_rows.size:
            cooldown[self._last_seed_rows] = True
        primary = all_rows[reuse_ok & ~cooldown]
        relaxed = all_rows[reuse_ok]
        selected: List[int] = []

        def take(candidates: Iterable[int], count: int, weighted: bool) -> None:
            if count <= 0:
                return
            existing = set(selected)
            candidate_array = np.asarray(
                [int(row) for row in candidates if int(row) not in existing],
                dtype=np.int64,
            )
            chosen = self._weighted_choice(
                rng,
                candidate_array,
                count,
                sampling_weight[candidate_array] if weighted else None,
            )
            selected.extend(chosen.tolist())

        policy = self.model_config["seed_policy"]
        n_explore = int(round(float(self.model_config["exploration_frac"]) * budget))
        n_exploit = budget - n_explore
        n_anomaly = int(
            round(
                float(self.model_config["anomaly_exploit_share"])
                * n_exploit
            )
        )
        n_normal = n_exploit - n_anomaly

        if policy == "global_top":
            ranked = primary[np.argsort(-difficulty[primary])]
            selected.extend(ranked[:budget].tolist())
        elif policy == "random":
            take(primary, budget, weighted=False)
        else:
            weighted = policy == "class_prob"
            take(primary[train_y[primary] == 1], n_anomaly, weighted)
            take(primary[train_y[primary] == 0], n_normal, weighted)
            take(primary, n_explore, weighted=False)
            # Reallocate class shortfalls to any still-eligible row.
            take(primary, budget - len(selected), weighted=weighted)

        before_relaxation = len(selected)
        if len(selected) < budget:
            if policy == "global_top":
                existing = set(selected)
                candidates = np.asarray(
                    [row for row in relaxed if int(row) not in existing],
                    dtype=np.int64,
                )
                ranked = candidates[np.argsort(-difficulty[candidates])]
                selected.extend(ranked[: budget - len(selected)].tolist())
            else:
                take(
                    relaxed,
                    budget - len(selected),
                    weighted=policy == "class_prob",
                )
        selected_rows = np.asarray(selected[:budget], dtype=np.int64)
        if len(np.unique(selected_rows)) != len(selected_rows):
            raise RuntimeError("seed selection sampled with replacement")
        if len(selected_rows) != budget:
            raise RuntimeError(
                "the configured reuse/cooldown capacity cannot satisfy the view budget"
            )
        previous = set(self._last_seed_rows.tolist())
        current = set(selected_rows.tolist())
        union = previous | current
        jaccard = len(previous & current) / len(union) if union else 0.0
        self._seed_reuse[selected_rows] += 1
        self._last_seed_rows = selected_rows.copy()
        return selected_rows, {
            "seed_policy": policy,
            "seed_count": int(len(selected_rows)),
            "seed_anomaly_count": int(train_y[selected_rows].sum()),
            "cooldown_relaxed_count": int(
                max(0, len(selected_rows) - before_relaxation)
            ),
            "seed_jaccard_previous": float(jaccard),
            "difficulty_min": float(difficulty[selected_rows].min())
            if len(selected_rows)
            else None,
            "difficulty_mean": float(difficulty[selected_rows].mean())
            if len(selected_rows)
            else None,
            "difficulty_max": float(difficulty[selected_rows].max())
            if len(selected_rows)
            else None,
        }

    def _bfs_pool(
        self, seed_node: int, rng: np.random.Generator
    ) -> Tuple[List[int], List[int]]:
        max_depth = int(self.model_config["view_max_depth"])
        candidate_cap = int(self.model_config["similarity_candidate_cap"])
        direct = np.asarray(self._neighbors(seed_node), dtype=np.int64)
        if len(direct) > candidate_cap:
            direct = self._weighted_choice(rng, direct, candidate_cap)
        seen = {int(seed_node)}
        pool: List[int] = []
        frontier = [int(seed_node)]
        for _ in range(max_depth):
            next_frontier = []
            for node in frontier:
                neighbors = np.asarray(self._neighbors(node), dtype=np.int64)
                if len(neighbors):
                    neighbors = rng.permutation(neighbors)
                for neighbor in neighbors:
                    neighbor = int(neighbor)
                    if neighbor in seen:
                        continue
                    seen.add(neighbor)
                    pool.append(neighbor)
                    next_frontier.append(neighbor)
                    if len(pool) >= candidate_cap:
                        return direct.tolist(), pool
            frontier = next_frontier
            if not frontier:
                break
        return direct.tolist(), pool

    def _sffs_context(
        self,
        seed_node: int,
        quota: int,
        rng: np.random.Generator,
        forbidden: set,
    ) -> List[int]:
        if quota <= 0:
            return []
        probability = float(self.model_config["p"])
        fanout = int(self.model_config["view_sffs_fanout"])
        max_depth = int(self.model_config["view_max_depth"])
        visited = {int(seed_node)}
        frontier = [int(seed_node)]
        chosen: List[int] = []
        for _ in range(max_depth):
            next_frontier = []
            for node in frontier:
                neighbors = np.asarray(self._neighbors(node), dtype=np.int64)
                if len(neighbors):
                    neighbors = rng.permutation(neighbors)[:fanout]
                for neighbor in neighbors:
                    neighbor = int(neighbor)
                    if neighbor in visited:
                        continue
                    visited.add(neighbor)
                    if rng.random() <= probability:
                        next_frontier.append(neighbor)
                        if neighbor not in forbidden:
                            chosen.append(neighbor)
                            forbidden.add(neighbor)
                            if len(chosen) >= quota:
                                return chosen
            frontier = next_frontier
            if not frontier:
                break
        return chosen

    def _connected_sffs_context(
        self,
        seed_node: int,
        block_index: int,
        candidate_id: int = 0,
    ) -> np.ndarray:
        """Repository SFFS with a local RNG and connected re-ignition.

        A fresh integer stamp gives every burn an independent visited set
        without allocating an O(|V|) buffer per seed.  The returned order starts
        with the central seed and every later node was reached through an
        already selected node.
        """
        self._sffs_stamp += 1
        if self._sffs_stamp >= np.iinfo(self._sffs_visited.dtype).max:
            self._sffs_visited.fill(0)
            self._sffs_stamp = 1
        rng = self._rng(
            block_index,
            stream=20 + int(candidate_id),
            node_id=int(seed_node),
        )
        nodes = sffs_np(
            self._csr_adjacency,
            int(seed_node),
            float(self.model_config["p"]),
            int(self.model_config["B"]),
            self._sffs_visited,
            int(self._sffs_stamp),
            enable_reignition=True,
            rng=rng,
        )
        nodes = np.asarray(nodes, dtype=np.int64)
        if not len(nodes) or int(nodes[0]) != int(seed_node):
            raise RuntimeError("connected SFFS lost its central seed")
        if len(nodes) > int(self.model_config["B"]):
            raise RuntimeError("connected SFFS exceeded B")
        if len(np.unique(nodes)) != len(nodes):
            raise RuntimeError("connected SFFS returned duplicate nodes")
        return nodes

    def _matched_reignition_context(
        self,
        seed_node: int,
        quota: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Depth/fanout-matched Bernoulli burn with connected re-ignition.

        This is the causal counterpart of the historical strict burn: it keeps
        the same Bernoulli acceptance, ``view_max_depth`` and
        ``view_sffs_fanout``.  Its only extra operation is to revisit an already
        burned frontier node when the queue dies, drawing another fanout-sized
        batch of still unseen neighbours.  Every selected node therefore stays
        within the encoder's receptive field and connected to the seed.
        """
        if quota <= 0:
            return np.asarray([seed_node], dtype=np.int64)
        probability = float(self.model_config["p"])
        fanout = int(self.model_config["view_sffs_fanout"])
        max_depth = int(self.model_config["view_max_depth"])
        seed_node = int(seed_node)
        visited = {seed_node}
        depth = {seed_node: 0}
        selected = [seed_node]
        # ``is_reignition`` is false on the historical strict prefix.  A true
        # entry is the sole new operation and guarantees that its retry batch
        # contains at least one unseen neighbour.
        queue = deque([(seed_node, False)])

        while len(selected) - 1 < quota:
            if not queue:
                reignition_frontier = [
                    node
                    for node in sorted(selected)
                    if depth[node] < max_depth
                    and any(
                        int(neighbor) not in visited
                        for neighbor in self._neighbors(node)
                    )
                ]
                if not reignition_frontier:
                    break
                queue.append(
                    (
                        int(rng.choice(np.asarray(reignition_frontier))),
                        True,
                    )
                )
            node, is_reignition = queue.popleft()
            node = int(node)
            node_depth = int(depth[node])
            if node_depth >= max_depth:
                continue
            neighbors = np.asarray(
                self._neighbors(node), dtype=np.int64
            )
            if is_reignition:
                # This branch has no strict counterpart.  Restricting only the
                # retry batch to unseen neighbours guarantees progress on
                # high-degree nodes without altering the historical prefix.
                neighbors = np.asarray(
                    [
                        int(neighbor)
                        for neighbor in neighbors
                        if int(neighbor) not in visited
                    ],
                    dtype=np.int64,
                )
            if not len(neighbors):
                continue
            candidates = rng.permutation(neighbors)[:fanout]
            for neighbor in candidates:
                neighbor = int(neighbor)
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                if rng.random() > probability:
                    continue
                selected.append(neighbor)
                depth[neighbor] = node_depth + 1
                queue.append((neighbor, False))
                if len(selected) - 1 >= quota:
                    break
        nodes = np.asarray(selected, dtype=np.int64)
        if len(nodes) > int(self.model_config["B"]):
            raise RuntimeError("matched connected SFFS exceeded B")
        return nodes

    def _eligible_reignition_context(
        self,
        seed_node: int,
        quota: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Collision-aware depth-limited SFFS with connected re-ignition.

        Unlike the historical strict burn, this performance-oriented variant
        removes already visited neighbours before drawing the fanout.  Back
        edges therefore do not consume one of the ``view_sffs_fanout`` slots.
        When the accepted frontier dies it re-ignites from a selected node
        that still has an unseen neighbour.  This is deliberately a distinct
        sampler, not a causal re-ignition-only ablation.
        """
        if quota <= 0:
            return np.asarray([seed_node], dtype=np.int64)
        probability = float(self.model_config["p"])
        fanout = int(self.model_config["view_sffs_fanout"])
        max_depth = int(self.model_config["view_max_depth"])
        seed_node = int(seed_node)
        visited = {seed_node}
        depth = {seed_node: 0}
        selected = [seed_node]
        queue = deque([seed_node])

        while len(selected) - 1 < quota:
            if not queue:
                reignition_frontier = [
                    node
                    for node in sorted(selected)
                    if depth[node] < max_depth
                    and any(
                        int(neighbor) not in visited
                        for neighbor in self._neighbors(node)
                    )
                ]
                if not reignition_frontier:
                    break
                queue.append(
                    int(rng.choice(np.asarray(reignition_frontier)))
                )
            node = int(queue.popleft())
            node_depth = int(depth[node])
            if node_depth >= max_depth:
                continue
            eligible = np.asarray(
                [
                    int(neighbor)
                    for neighbor in self._neighbors(node)
                    if int(neighbor) not in visited
                ],
                dtype=np.int64,
            )
            if not len(eligible):
                continue
            candidates = rng.permutation(eligible)[:fanout]
            for neighbor in candidates:
                neighbor = int(neighbor)
                visited.add(neighbor)
                if rng.random() > probability:
                    continue
                selected.append(neighbor)
                depth[neighbor] = node_depth + 1
                queue.append(neighbor)
                if len(selected) - 1 >= quota:
                    break
        nodes = np.asarray(selected, dtype=np.int64)
        if len(nodes) > int(self.model_config["B"]):
            raise RuntimeError("eligible connected SFFS exceeded B")
        return nodes

    def _low_cosine_context(
        self,
        seed_node: int,
        candidates: Sequence[int],
        quota: int,
        rng: np.random.Generator,
        forbidden: set,
    ) -> List[int]:
        candidates = np.asarray(
            [int(node) for node in candidates if int(node) not in forbidden],
            dtype=np.int64,
        )
        if quota <= 0 or len(candidates) == 0:
            return []
        seed_vector = self._raw_train_np[seed_node, self._similarity_dims]
        candidate_vectors = self._raw_train_np[
            candidates[:, None], self._similarity_dims
        ]
        seed_norm = np.linalg.norm(seed_vector)
        candidate_norm = np.linalg.norm(candidate_vectors, axis=1)
        denominator = candidate_norm * seed_norm
        similarity = np.divide(
            candidate_vectors @ seed_vector,
            denominator,
            out=np.zeros_like(candidate_norm, dtype=np.float64),
            where=denominator > 0,
        )
        pool_size = min(
            len(candidates),
            max(quota, int(self.model_config["lowcos_pool_factor"]) * quota),
        )
        least_similar = candidates[np.argsort(similarity)[:pool_size]]
        chosen = self._weighted_choice(rng, least_similar, quota).tolist()
        forbidden.update(chosen)
        return chosen

    def _sample_context(
        self, seed_node: int, block_index: int
    ) -> Tuple[np.ndarray, dict]:
        mode = self.effective_context_mode
        context_budget = int(self.model_config["B"]) - 1
        if mode == "identity" or context_budget <= 0:
            return np.asarray([seed_node], dtype=np.int64), {
                "sffs": 0,
                "low_cosine": 0,
                "random": 0,
            }
        if (
            mode == "sffs"
            and self.model_config["sffs_variant"]
            in {"matched_reignition", "eligible_reignition"}
        ):
            rng = self._rng(block_index, stream=2, node_id=seed_node)
            # The historical strict path constructs its BFS candidate pool
            # before burning, which advances this same RNG.  Preserve that draw
            # prefix in both depth/fanout-matched variants.
            self._bfs_pool(seed_node, rng)
            if self.model_config["sffs_variant"] == "matched_reignition":
                nodes = self._matched_reignition_context(
                    seed_node, context_budget, rng
                )
            else:
                nodes = self._eligible_reignition_context(
                    seed_node, context_budget, rng
                )
            return nodes, {
                "sffs": int(len(nodes) - 1),
                "low_cosine": 0,
                "random": 0,
            }
        if (
            mode == "sffs"
            and self.model_config["sffs_variant"]
            in {"connected_reignition", "consis_connected"}
        ):
            nodes = self._connected_sffs_context(
                seed_node, block_index, candidate_id=0
            )
            return nodes, {
                "sffs": int(len(nodes) - 1),
                "low_cosine": 0,
                "random": 0,
            }
        rng = self._rng(block_index, stream=2, node_id=seed_node)
        direct, bfs_pool = self._bfs_pool(seed_node, rng)
        forbidden = {int(seed_node)}
        fractions = {
            "sffs": float(self.model_config["hybrid_sffs_frac"]),
            "low_cosine": float(
                self.model_config["hybrid_dissimilar_frac"]
            ),
            "random": float(self.model_config["hybrid_random_frac"]),
        }
        if mode != "hybrid":
            fractions = {
                "sffs": float(mode == "sffs"),
                "low_cosine": float(mode == "low_cosine"),
                "random": float(mode == "random"),
            }
        q_sffs, q_low, q_random = allocate_context_quotas(
            context_budget,
            [
                fractions["sffs"],
                fractions["low_cosine"],
                fractions["random"],
            ],
        ).tolist()

        sffs_nodes = self._sffs_context(
            seed_node, q_sffs, rng, forbidden
        )
        low_nodes = self._low_cosine_context(
            seed_node, direct, q_low, rng, forbidden
        )
        random_candidates = np.asarray(
            [
                node
                for node in list(direct) + list(bfs_pool)
                if int(node) not in forbidden
            ],
            dtype=np.int64,
        )
        random_nodes = self._weighted_choice(
            rng, np.unique(random_candidates), q_random
        ).tolist()
        forbidden.update(random_nodes)

        selected = sffs_nodes + low_nodes + random_nodes
        shortfall = context_budget - len(selected)
        if (
            shortfall > 0
            and self.model_config["context_shortfall_fill"] == "random"
        ):
            fill_candidates = np.asarray(
                [
                    node
                    for node in list(direct) + list(bfs_pool)
                    if int(node) not in forbidden
                ],
                dtype=np.int64,
            )
            fill = self._weighted_choice(
                rng, np.unique(fill_candidates), shortfall
            ).tolist()
            random_nodes.extend(fill)
            selected.extend(fill)
        nodes = np.asarray([seed_node] + selected, dtype=np.int64)
        if len(nodes) > int(self.model_config["B"]):
            raise RuntimeError("a central context exceeded B")
        if len(np.unique(nodes)) != len(nodes):
            raise RuntimeError("a central context contains duplicate nodes")
        return nodes, {
            "sffs": int(len(sffs_nodes)),
            "low_cosine": int(len(low_nodes)),
            "random": int(len(random_nodes)),
        }

    def _select_similarity_dimensions(self, booster, train_X: np.ndarray) -> None:
        raw_dim = self._raw_train_np.shape[1]
        if self.effective_context_mode not in {"low_cosine", "hybrid"}:
            self._similarity_dims = np.arange(raw_dim, dtype=np.int64)
            return
        top_k = min(int(self.model_config["shap_topk"]), raw_dim)
        if top_k <= 0 or top_k >= raw_dim:
            self._similarity_dims = np.arange(raw_dim, dtype=np.int64)
            return
        try:
            import xgboost as xgb

            contributions = booster.get_booster().predict(
                xgb.DMatrix(train_X), pred_contribs=True
            )[:, :-1]
            importance = np.mean(np.abs(contributions), axis=0)
        except Exception:
            importance = np.asarray(booster.feature_importances_)
        raw_importance = np.zeros(raw_dim, dtype=np.float64)
        for column, value in enumerate(importance):
            raw_importance[column % raw_dim] += float(value)
        self._similarity_dims = np.argsort(-raw_importance)[:top_k].astype(
            np.int64
        )

    def _view_subgraph(
        self, nodes: np.ndarray, seed_node: int
    ) -> Tuple[dgl.DGLGraph, int]:
        node_tensor = torch.as_tensor(
            nodes,
            dtype=self._view_graph.idtype,
            device=self._view_graph.device,
        )
        subgraph = dgl.node_subgraph(
            self._view_graph, node_tensor, store_ids=True
        )
        parent_ids = subgraph.ndata[dgl.NID].detach().cpu().numpy()
        matches = np.flatnonzero(parent_ids == int(seed_node))
        if len(matches) != 1 and dgl.NID in self._view_graph.ndata:
            original_seed = int(
                self._view_graph.ndata[dgl.NID][int(seed_node)].item()
            )
            matches = np.flatnonzero(parent_ids == original_seed)
        if len(matches) != 1:
            raise RuntimeError("could not identify the central node in its view")
        return subgraph, int(matches[0])

    def _consistent_connected_views(
        self,
        seed_nodes: np.ndarray,
        seed_rows: np.ndarray,
        train_X: np.ndarray,
        train_y: np.ndarray,
        block_index: int,
    ) -> Tuple[np.ndarray, dict]:
        """Choose a stable, non-trivial connected burn for every fixed seed.

        This is the narrow ConsisGAD-inspired transplant used by the v3 sampler
        study: candidates are graph augmentations, a frozen warm-up booster
        measures label-margin stability, and diversity is measured only on the
        graph-dependent part of Phi.  It neither creates pseudo-labels nor adds
        an auxiliary loss.
        """
        n_seeds = len(seed_rows)
        n_candidates = int(self.model_config["sffs_candidate_count"])
        threshold = float(
            self.model_config["sffs_consistency_threshold"]
        )
        if n_seeds == 0:
            return np.empty((0, train_X.shape[1]), dtype=train_X.dtype), {
                "context_sizes": [],
                "channel_counts": {
                    "sffs": 0,
                    "low_cosine": 0,
                    "random": 0,
                },
                "selection": {
                    "candidate_count": n_candidates,
                    "feasible_candidates": 0,
                    "fallback_views": 0,
                },
            }

        raw_dim = int(self._raw_train_np.shape[1])
        contextual_train = np.asarray(train_X[:, raw_dim:], dtype=np.float64)
        contextual_center = np.median(contextual_train, axis=0)
        contextual_scale = 1.4826 * np.median(
            np.abs(contextual_train - contextual_center), axis=0
        )
        valid_context_dims = (
            np.isfinite(contextual_scale) & (contextual_scale > 1e-9)
        )

        selected_views = []
        context_sizes = []
        selected_consistency = []
        selected_diversity = []
        selected_quality = []
        feasible_total = 0
        fallback_count = 0
        total_sffs_nodes = 0

        for seed_node, seed_row in zip(seed_nodes, seed_rows):
            candidate_nodes = [
                self._connected_sffs_context(
                    int(seed_node), block_index, candidate_id
                )
                for candidate_id in range(n_candidates)
            ]
            subgraphs = []
            central_rows = []
            offset = 0
            for nodes in candidate_nodes:
                subgraph, central_row = self._view_subgraph(
                    nodes, int(seed_node)
                )
                subgraphs.append(subgraph)
                central_rows.append(offset + central_row)
                offset += subgraph.num_nodes()
            batched = dgl.batch(subgraphs)
            encoded = self._encode(batched)
            rows = torch.as_tensor(
                central_rows, dtype=torch.long, device=encoded.device
            )
            candidate_views = (
                encoded[rows].detach().cpu().numpy()
            )
            candidate_probability = (
                self._sampling_reference_booster.predict_proba(
                    candidate_views
                )[:, 1]
            )
            global_probability = float(
                self._sampling_reference_probability[int(seed_row)]
            )
            label_sign = 2.0 * float(train_y[int(seed_row)]) - 1.0
            clipped = np.clip(
                np.concatenate(
                    [[global_probability], candidate_probability]
                ),
                1e-4,
                1.0 - 1e-4,
            )
            margins = label_sign * np.log(clipped / (1.0 - clipped))
            global_margin = float(margins[0])
            candidate_margins = margins[1:]
            margin_center = float(np.median(margins))
            margin_scale = max(
                1.4826 * float(
                    np.median(np.abs(margins - margin_center))
                ),
                0.25,
            )
            r_consistency = (
                np.abs(candidate_margins - margin_center) / margin_scale
            )
            r_drop = (
                np.maximum(0.0, global_margin - candidate_margins)
                / margin_scale
            )
            consistency = np.exp(
                -0.5 * np.square(r_consistency) - r_drop
            )

            diversity = np.zeros(n_candidates, dtype=np.float64)
            if valid_context_dims.any():
                difference = np.abs(
                    candidate_views[:, raw_dim:].astype(np.float64)
                    - train_X[int(seed_row), raw_dim:]
                )
                scaled = np.minimum(
                    difference[:, valid_context_dims]
                    / contextual_scale[valid_context_dims],
                    5.0,
                )
                for candidate_id, values in enumerate(scaled):
                    ordered = np.sort(values)
                    trim = int(math.floor(0.1 * len(ordered)))
                    if trim and 2 * trim < len(ordered):
                        ordered = ordered[trim:-trim]
                    delta = float(ordered.mean()) if len(ordered) else 0.0
                    diversity[candidate_id] = 1.0 - math.exp(-delta)
            quality = np.sqrt(
                consistency * (0.05 + 0.95 * diversity)
            )
            feasible = np.flatnonzero(
                (r_consistency <= threshold) & (r_drop <= threshold)
            )
            feasible_total += int(len(feasible))
            if len(feasible):
                selected = max(
                    feasible.tolist(),
                    key=lambda idx: (
                        float(quality[idx]),
                        float(consistency[idx]),
                        float(diversity[idx]),
                        -int(idx),
                    ),
                )
            else:
                fallback_count += 1
                selected = min(
                    range(n_candidates),
                    key=lambda idx: (
                        float(r_consistency[idx] + r_drop[idx]),
                        -float(diversity[idx]),
                        int(idx),
                    ),
                )

            selected_views.append(candidate_views[selected])
            selected_nodes = candidate_nodes[selected]
            context_sizes.append(int(len(selected_nodes)))
            total_sffs_nodes += int(len(selected_nodes) - 1)
            selected_consistency.append(float(consistency[selected]))
            selected_diversity.append(float(diversity[selected]))
            selected_quality.append(float(quality[selected]))

        views = np.asarray(selected_views, dtype=train_X.dtype)
        if views.shape != (n_seeds, train_X.shape[1]):
            raise RuntimeError(
                "consistent SFFS views do not match the global feature schema"
            )
        return views, {
            "context_sizes": context_sizes,
            "channel_counts": {
                "sffs": total_sffs_nodes,
                "low_cosine": 0,
                "random": 0,
            },
            "selection": {
                "candidate_count": n_candidates,
                "feasible_candidates": int(feasible_total),
                "fallback_views": int(fallback_count),
                "selected_consistency_mean": float(
                    np.mean(selected_consistency)
                ),
                "selected_diversity_mean": float(
                    np.mean(selected_diversity)
                ),
                "selected_quality_mean": float(
                    np.mean(selected_quality)
                ),
            },
        }

    def _central_views(
        self,
        seed_nodes: np.ndarray,
        seed_rows: np.ndarray,
        train_X: np.ndarray,
        train_y: np.ndarray,
        block_index: int,
    ) -> Tuple[np.ndarray, dict]:
        if self.effective_context_mode == "identity":
            views = train_X[seed_rows].copy()
            return views, {
                "context_sizes": [1] * len(seed_rows),
                "channel_counts": {
                    "sffs": 0,
                    "low_cosine": 0,
                    "random": 0,
                },
            }
        if (
            self.effective_context_mode == "sffs"
            and self.model_config["sffs_variant"] == "consis_connected"
        ):
            return self._consistent_connected_views(
                seed_nodes, seed_rows, train_X, train_y, block_index
            )
        subgraphs = []
        central_rows = []
        view_chunks = []
        context_sizes = []
        channel_totals = {"sffs": 0, "low_cosine": 0, "random": 0}
        offset = 0

        def flush_view_batch() -> None:
            nonlocal subgraphs, central_rows, offset
            if not subgraphs:
                return
            batched = dgl.batch(subgraphs)
            encoded = self._encode(batched)
            rows = torch.as_tensor(
                central_rows, dtype=torch.long, device=encoded.device
            )
            view_chunks.append(encoded[rows].detach().cpu().numpy())
            subgraphs = []
            central_rows = []
            offset = 0

        view_batch_size = int(self.model_config["view_batch_size"])
        for seed_node in seed_nodes:
            nodes, counts = self._sample_context(
                int(seed_node), block_index
            )
            subgraph, central_row = self._view_subgraph(
                nodes, int(seed_node)
            )
            central_rows.append(offset + central_row)
            offset += subgraph.num_nodes()
            subgraphs.append(subgraph)
            context_sizes.append(int(subgraph.num_nodes()))
            for key in channel_totals:
                channel_totals[key] += int(counts[key])
            if len(subgraphs) >= view_batch_size:
                flush_view_batch()
        if not subgraphs:
            if not view_chunks:
                return np.empty((0, train_X.shape[1]), dtype=train_X.dtype), {
                    "context_sizes": [],
                    "channel_counts": channel_totals,
                }
        flush_view_batch()
        views = np.concatenate(view_chunks, axis=0)
        if views.shape != (len(seed_rows), train_X.shape[1]):
            raise RuntimeError("central views do not match the global feature schema")
        return views, {
            "context_sizes": context_sizes,
            "channel_counts": channel_totals,
        }

    @staticmethod
    def _booster_hash(booster) -> str:
        raw = booster.get_booster().save_raw()
        return "sha256:" + hashlib.sha256(raw).hexdigest()

    @staticmethod
    def _score_summary(scores: np.ndarray) -> dict:
        quantiles = np.quantile(scores, [0.01, 0.10, 0.50, 0.90, 0.99])
        return {
            "min": float(np.min(scores)),
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
            "max": float(np.max(scores)),
            "q01": float(quantiles[0]),
            "q10": float(quantiles[1]),
            "q50": float(quantiles[2]),
            "q90": float(quantiles[3]),
            "q99": float(quantiles[4]),
        }

    def _model_diagnostics(
        self,
        booster,
        train_X: np.ndarray,
        train_y: np.ndarray,
        val_X: np.ndarray,
        val_y: np.ndarray,
        fit_X: np.ndarray | None = None,
        fit_y: np.ndarray | None = None,
        fit_weights: np.ndarray | None = None,
    ) -> dict:
        train_probability = booster.predict_proba(train_X)[:, 1]
        diagnostics = {
            "train_logloss": float(
                log_loss(train_y, train_probability, labels=[0, 1])
            ),
            "train_score_distribution": self._score_summary(
                train_probability
            ),
        }
        if fit_X is None:
            fit_X, fit_y, fit_weights = train_X, train_y, None
        fit_probability = booster.predict_proba(fit_X)[:, 1]
        diagnostics.update(
            {
                "fit_unweighted_logloss": float(
                    log_loss(fit_y, fit_probability, labels=[0, 1])
                ),
                "fit_weighted_logloss": float(
                    log_loss(
                        fit_y,
                        fit_probability,
                        labels=[0, 1],
                        sample_weight=fit_weights,
                    )
                ),
            }
        )
        if len(val_y) and len(np.unique(val_y)) == 2:
            val_probability = booster.predict_proba(val_X)[:, 1]
            diagnostics.update(
                {
                    "validation_logloss": float(
                        log_loss(val_y, val_probability, labels=[0, 1])
                    ),
                    "validation_auprc": float(
                        average_precision_score(val_y, val_probability)
                    ),
                    "validation_score_distribution": self._score_summary(
                        val_probability
                    ),
                }
            )
        else:
            diagnostics.update(
                {
                    "validation_logloss": None,
                    "validation_auprc": None,
                    "validation_score_distribution": None,
                }
            )
        return diagnostics

    def train(self):
        cfg = self.model_config
        train_idx = (
            self._train_encoding_graph.ndata["train_mask"]
            .bool()
            .nonzero()
            .squeeze(1)
        )
        train_nodes = train_idx.detach().cpu().numpy().astype(np.int64)
        train_X = (
            self._train_features_all[train_idx].detach().cpu().numpy()
        )
        train_y = (
            self._train_encoding_graph.ndata["label"][train_idx]
            .detach()
            .cpu()
            .numpy()
        )
        val_X = self.source_graph.ndata["feature"][self.val_mask].cpu().numpy()
        val_y = self.labels[self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata["feature"][self.test_mask].cpu().numpy()
        test_y = self.labels[self.test_mask].cpu().numpy()
        if not np.isfinite(train_X).all():
            raise ValueError("NewResidual representation contains non-finite values")
        base_weights = self._pos_weights(train_y).astype(np.float64)
        if not np.isfinite(base_weights).all():
            raise ValueError("NewResidual base weights are non-finite")

        total_rounds = int(cfg["n_estimators"])
        warmup_rounds = int(cfg["warmup_rounds"])
        block_rounds = int(cfg["block_rounds"])
        n_refreshes = int(
            math.ceil(max(0, total_rounds - warmup_rounds) / block_rounds)
        )
        event_budgets = distribute_view_budget(
            len(train_y), float(cfg["augmentation_ratio"]), n_refreshes
        )
        total_budget = sum(event_budgets)
        if event_budgets and max(event_budgets) > len(train_y):
            raise ValueError("event view budget exceeds the number of labeled rows")
        if total_budget > len(train_y) * int(cfg["max_seed_reuse"]):
            raise ValueError("total view budget exceeds max_seed_reuse capacity")

        self._seed_reuse = np.zeros(len(train_y), dtype=np.int64)
        self._last_seed_rows = np.empty(0, dtype=np.int64)
        row_of_node = np.full(
            self._train_encoding_graph.num_nodes(), -1, dtype=np.int64
        )
        row_of_node[train_nodes] = np.arange(len(train_nodes), dtype=np.int64)

        booster = self._new_classifier(warmup_rounds)
        booster.fit(train_X, train_y, sample_weight=base_weights, verbose=False)
        actual_rounds = booster.get_booster().num_boosted_rounds()
        if actual_rounds != warmup_rounds:
            raise RuntimeError("warm-up tree count differs from its fixed budget")
        self._select_similarity_dimensions(booster, train_X)
        frozen_probability = booster.predict_proba(train_X)[:, 1].copy()
        # The sampler-only v3 selector must not chase its own continuation
        # predictions.  Keep this warm-up scorer immutable for every refresh.
        self._sampling_reference_booster = booster
        self._sampling_reference_probability = frozen_probability
        cumulative_views = 0
        best_gate_auprc = -np.inf
        gate_bad_count = 0
        augment_active = True

        warmup_trace = {
            "trace_schema_version": 2,
            "phase": "warmup",
            "block_index": 0,
            "round_start": 0,
            "round_end": warmup_rounds,
            "actual_boosted_rounds": actual_rounds,
            "target_total_rounds": total_rounds,
            "learning_rate": float(cfg["learning_rate"]),
            "n_original_rows": int(len(train_y)),
            "n_augmented_rows": 0,
            "weight_sum": float(base_weights.sum()),
            "weight_sum_negative": float(base_weights[train_y == 0].sum()),
            "weight_sum_positive": float(base_weights[train_y == 1].sum()),
            "booster_sha256": self._booster_hash(booster),
            "representation": cfg["representation"],
            "effective_representation": self.effective_representation,
            "effective_context_mode": self.effective_context_mode,
            "representation_time": float(self.representation_time),
            "homophily": self.homophily_stats,
            **self._model_diagnostics(
                booster,
                train_X,
                train_y,
                val_X,
                val_y,
                train_X,
                train_y,
                base_weights,
            ),
        }
        self.resampling_trace.append(warmup_trace)

        rounds_done = warmup_rounds
        for refresh_index, planned_budget in enumerate(event_budgets):
            block_index = refresh_index + 1
            rounds_added = min(block_rounds, total_rounds - rounds_done)

            current_val_auprc = warmup_trace["validation_auprc"]
            if block_index > 1 and len(val_y) and len(np.unique(val_y)) == 2:
                current_val_probability = booster.predict_proba(val_X)[:, 1]
                current_val_auprc = float(
                    average_precision_score(val_y, current_val_probability)
                )
            patience = int(cfg["augment_patience"])
            if patience >= 0 and current_val_auprc is not None:
                if (
                    current_val_auprc
                    > best_gate_auprc + float(cfg["augment_min_delta"])
                ):
                    best_gate_auprc = current_val_auprc
                    gate_bad_count = 0
                else:
                    gate_bad_count += 1
                    if gate_bad_count >= patience:
                        augment_active = False

            event_budget = int(planned_budget if augment_active else 0)
            if cfg["feedback_mode"] == "warmup_frozen":
                selection_probability = frozen_probability
            else:
                selection_probability = booster.predict_proba(train_X)[:, 1]
            seed_rows, seed_trace = self._select_seed_rows(
                train_y,
                selection_probability,
                event_budget,
                block_index,
            )
            seed_nodes = train_nodes[seed_rows]
            views, context_trace = self._central_views(
                seed_nodes, seed_rows, train_X, train_y, block_index
            )

            if cfg["augmentation_weighting"] == "mass_preserving":
                source_rows, block_y, block_weights = (
                    mass_preserving_block_weights(
                        base_weights, train_y, seed_rows
                    )
                )
            elif cfg["augmentation_weighting"] == "class_mass":
                source_rows, block_y, block_weights = (
                    class_mass_reallocation_weights(
                        base_weights,
                        train_y,
                        seed_rows,
                        float(cfg["augmentation_mass_fraction"]),
                    )
                )
            else:
                source_rows = np.concatenate(
                    [
                        np.arange(len(train_y), dtype=np.int64),
                        seed_rows,
                    ]
                )
                block_y = train_y[source_rows]
                block_weights = base_weights[source_rows]
            block_X = np.concatenate([train_X, views], axis=0)
            if len(block_X) != len(source_rows):
                raise RuntimeError("view rows and supervised source rows diverged")
            if not np.array_equal(block_y[len(train_y) :], train_y[seed_rows]):
                raise RuntimeError("a central view did not retain its own label")
            if cfg["collapse_identity_views"]:
                if not np.array_equal(views, train_X[seed_rows]):
                    raise RuntimeError("only exact identity views can be collapsed")
                block_weights = np.bincount(
                    source_rows,
                    weights=block_weights,
                    minlength=len(train_y),
                ).astype(np.float64, copy=False)
                block_X = train_X
                block_y = train_y
                source_rows = np.arange(len(train_y), dtype=np.int64)

            previous_raw_booster = booster.get_booster()
            booster = self._new_classifier(rounds_added)
            booster.fit(
                block_X,
                block_y,
                sample_weight=block_weights,
                xgb_model=previous_raw_booster,
                verbose=False,
            )
            rounds_done += rounds_added
            actual_rounds = booster.get_booster().num_boosted_rounds()
            if actual_rounds != rounds_done:
                raise RuntimeError("continuation did not add the expected trees")

            cumulative_views += len(seed_rows)
            global_rows = train_X[seed_rows]
            l2_shift = (
                np.linalg.norm(views - global_rows, axis=1)
                if len(seed_rows)
                else np.empty(0)
            )
            exact_duplicates = (
                np.all(np.isclose(views, global_rows, rtol=1e-7, atol=1e-9), axis=1)
                if len(seed_rows)
                else np.empty(0, dtype=bool)
            )
            context_sizes = context_trace["context_sizes"]
            trace = {
                "trace_schema_version": 2,
                "phase": "continuation",
                "block_index": block_index,
                "refresh_index": refresh_index,
                "round_start": int(rounds_done - rounds_added),
                "rounds_added": int(rounds_added),
                "round_end": int(rounds_done),
                "actual_boosted_rounds": int(actual_rounds),
                "target_total_rounds": total_rounds,
                "learning_rate": float(cfg["learning_rate"]),
                "feedback_mode": cfg["feedback_mode"],
                "context_mode": cfg["context_mode"],
                "sffs_variant": cfg["sffs_variant"],
                "context_shortfall_fill": cfg["context_shortfall_fill"],
                "view_batch_size": int(cfg["view_batch_size"]),
                "effective_context_mode": self.effective_context_mode,
                "effective_representation": self.effective_representation,
                "augmentation_active": bool(augment_active),
                "planned_event_budget": int(planned_budget),
                "used_event_budget": int(len(seed_rows)),
                "planned_total_budget": int(total_budget),
                "cumulative_used_budget": int(cumulative_views),
                "n_original_rows": int(len(train_y)),
                "n_augmented_rows": int(len(block_y) - len(train_y)),
                "n_supervision_views": int(len(seed_rows)),
                "n_block_rows": int(len(block_y)),
                "weighting": cfg["augmentation_weighting"],
                "weight_sum": float(block_weights.sum()),
                "weight_sum_negative": float(
                    block_weights[block_y == 0].sum()
                ),
                "weight_sum_positive": float(
                    block_weights[block_y == 1].sum()
                ),
                "seed_row_ids": seed_rows.tolist(),
                "seed_node_ids": seed_nodes.tolist(),
                "seed_reuse_max": int(self._seed_reuse.max()),
                "context_sizes": [int(value) for value in context_sizes],
                "context_size_mean": float(np.mean(context_sizes))
                if context_sizes
                else 0.0,
                "context_channel_counts": context_trace["channel_counts"],
                "sffs_selection": context_trace.get("selection"),
                "view_l2_mean": float(l2_shift.mean())
                if len(l2_shift)
                else 0.0,
                "view_l2_max": float(l2_shift.max())
                if len(l2_shift)
                else 0.0,
                "exact_duplicate_views": int(exact_duplicates.sum()),
                "booster_sha256": self._booster_hash(booster),
                **seed_trace,
                **self._model_diagnostics(
                    booster,
                    train_X,
                    train_y,
                    val_X,
                    val_y,
                    block_X,
                    block_y,
                    block_weights,
                ),
            }
            self.resampling_trace.append(trace)

        if rounds_done != total_rounds:
            raise RuntimeError("NewResidual did not consume its exact tree budget")
        if int(cfg["augment_patience"]) < 0 and cumulative_views != total_budget:
            raise RuntimeError("NewResidual did not consume its exact view budget")
        self.model = booster
        self.total_boosted_rounds = int(
            self.model.get_booster().num_boosted_rounds()
        )
        if self.total_boosted_rounds != total_rounds:
            raise RuntimeError("the final booster tree count is incorrect")

        test_probability = self.model.predict_proba(test_X)[:, 1]
        if len(val_y):
            val_probability = self.model.predict_proba(val_X)[:, 1]
            self.val_score = self.eval(val_y, val_probability)
            self.best_score = self.val_score[self.train_config["metric"]]
        return self.eval(test_y, test_probability)


class NewResidualPhi(NewResidual):
    """NewResidual whose per-seed SFFS graph view is replaced by a SMOTE-Φ point.

    The dynamic booster is unchanged: it still flags, every ``block_rounds``
    trees, the rows that are hardest to fit (``_select_seed_rows``) and refreshes
    on them. Only the way a flagged row becomes an augmentation row changes. No
    graph context is sampled at all — the row is interpolated toward one of its
    same-class nearest neighbours in Φ space (classic SMOTE run in the already
    aggregated representation). ``context_mode`` is therefore pinned to
    ``identity`` so the parent builds no SFFS adjacency.
    """

    _DEFAULTS = {
        **NewResidual._DEFAULTS,
        # SMOTE-Φ takes the place of the SFFS central views: no graph context.
        "context_mode": "identity",
        "phi_smote_k": 5,
        "phi_smote_lam_max": 1.0,
    }

    def _validate_config(self) -> None:
        super()._validate_config()
        if self.model_config["context_mode"] != "identity":
            raise ValueError(
                "NewResidualPhi replaces graph views with SMOTE-Φ; "
                "context_mode must stay 'identity'"
            )
        if int(self.model_config["phi_smote_k"]) < 1:
            raise ValueError("phi_smote_k must be positive")
        lam_max = float(self.model_config["phi_smote_lam_max"])
        if not 0.0 < lam_max <= 1.0:
            raise ValueError("phi_smote_lam_max must be in (0, 1]")

    def _ensure_phi_neighbors(self, train_X: np.ndarray) -> None:
        """Fit one same-class nearest-neighbour index per class in Φ space. The
        representation is frozen after ``_prepare_representations`` and the seed
        pool never changes, so this is built once and reused across refreshes."""
        if getattr(self, "_phi_class_nn", None) is not None:
            return
        from sklearn.neighbors import NearestNeighbors

        train_idx = (
            self._train_encoding_graph.ndata["train_mask"]
            .bool()
            .nonzero()
            .squeeze(1)
        )
        self._phi_row_class = (
            self._train_encoding_graph.ndata["label"][train_idx]
            .detach()
            .cpu()
            .numpy()
        )
        k = int(self.model_config["phi_smote_k"])
        self._phi_class_rows: Dict[int, np.ndarray] = {}
        self._phi_class_nn: Dict[int, object] = {}
        for label in (0, 1):
            rows = np.flatnonzero(self._phi_row_class == label)
            self._phi_class_rows[label] = rows
            self._phi_class_nn[label] = (
                NearestNeighbors(n_neighbors=min(k + 1, len(rows))).fit(
                    train_X[rows]
                )
                if len(rows) >= 2
                else None
            )

    def _central_views(
        self,
        seed_nodes: np.ndarray,
        seed_rows: np.ndarray,
        train_X: np.ndarray,
        train_y: np.ndarray,
        block_index: int,
    ) -> Tuple[np.ndarray, dict]:
        channel_totals = {"smote_phi": 0, "duplicate": 0}
        n = len(seed_rows)
        if n == 0:
            return np.empty((0, train_X.shape[1]), dtype=train_X.dtype), {
                "context_sizes": [],
                "channel_counts": channel_totals,
            }
        self._ensure_phi_neighbors(train_X)
        rng = self._rng(block_index, stream=3)
        k = int(self.model_config["phi_smote_k"])
        lam_max = float(self.model_config["phi_smote_lam_max"])
        train_y = self._phi_row_class
        views = np.empty((n, train_X.shape[1]), dtype=train_X.dtype)
        sizes = np.ones(n, dtype=np.int64)
        # Interpolate each flagged seed toward a same-class Φ neighbour; keep the
        # seed's own label, exactly as the SFFS views did.
        for label in (0, 1):
            local = np.flatnonzero(train_y[seed_rows] == label)
            if local.size == 0:
                continue
            rows = seed_rows[local]
            neighbour_index = self._phi_class_nn[label]
            if neighbour_index is None:            # a whole class has < 2 rows
                views[local] = train_X[rows]
                channel_totals["duplicate"] += int(local.size)
                continue
            class_rows = self._phi_class_rows[label]
            _, neigh_local = neighbour_index.kneighbors(train_X[rows])
            for j, out_row in enumerate(local):
                seed_global = int(rows[j])
                candidates = class_rows[neigh_local[j]]
                candidates = candidates[candidates != seed_global]   # drop self
                if candidates.size == 0:                             # k reduced to self
                    views[out_row] = train_X[seed_global]
                    channel_totals["duplicate"] += 1
                    continue
                sibling = int(rng.choice(candidates[:k]))
                lam = float(rng.uniform(0.0, lam_max))
                views[out_row] = train_X[seed_global] + lam * (
                    train_X[sibling] - train_X[seed_global]
                )
                channel_totals["smote_phi"] += 1
                sizes[out_row] = 2
        return views, {
            "context_sizes": sizes.tolist(),
            "channel_counts": channel_totals,
        }


class _ForestFinal:
    """Mixin: Random Forest as the final learner of a residual-guided control.

    The parent's XGBoost pipeline runs unchanged, so the frozen warm-up
    residuals, the sources selected at every refresh and the generated rows are
    those of the XGBoost control with the same configuration and seed. Every
    booster fit is recorded, then two forests with the pinned RFGraph
    configuration are fit on the recorded rows:

    - pooled (``self.model``, the reported score): one forest on the original
      rows plus the generated rows of all refreshes, with the configured weight
      rule (``augmentation_weighting``, ``collapse_identity_views``) applied
      once to the pooled sources;
    - blockwise (``audit["blockwise"]``): the trees follow the booster schedule
      (warm-up, then one group per refresh, in proportion to its rounds) and
      each group is fit on exactly the rows and weights of its booster block.

    Forest trees are exchangeable, so refresh timing has no effect on either.
    """

    # engine.runners.make_row_learner("rf_graph")
    _FOREST = {
        "n_estimators": 100,
        "criterion": "gini",
        "max_samples": None,
        "max_features": "sqrt",
    }

    def _new_classifier(self, rounds: int):
        booster = super()._new_classifier(rounds)
        booster_fit = booster.fit

        def fit(X, y, sample_weight=None, **kwargs):
            self._forest_blocks.append((int(rounds), X, y, sample_weight))
            return booster_fit(X, y, sample_weight=sample_weight, **kwargs)

        booster.fit = fit
        return booster

    def train(self):
        from sklearn.ensemble import RandomForestClassifier

        cfg = self.model_config
        self._forest_blocks = []
        twin_test = super().train()
        twin_val = self.val_score
        blocks = self._forest_blocks
        _, train_X, train_y, base_weights = blocks[0]
        n_train = len(train_y)
        continuation = self.resampling_trace[1:]
        if len(blocks) != len(continuation) + 1:
            raise RuntimeError("recorded booster fits and refreshes diverged")
        forest_config = {
            **self._FOREST,
            "random_state": self._xgb_parameters()["random_state"],
            "n_jobs": cfg.get("n_jobs"),
        }

        blockwise = RandomForestClassifier(**forest_config, warm_start=True)
        total_rounds = sum(rounds for rounds, _, _, _ in blocks)
        rounds_done = 0
        cumulative_trees = []
        for rounds, block_X, block_y, block_weights in blocks:
            rounds_done += rounds
            cumulative_trees.append(
                int(round(self._FOREST["n_estimators"] * rounds_done / total_rounds))
            )
            blockwise.set_params(n_estimators=cumulative_trees[-1])
            blockwise.fit(block_X, block_y, sample_weight=block_weights)

        seed_rows = np.asarray(
            [row for trace in continuation for row in trace["seed_row_ids"]],
            dtype=np.int64,
        )
        if cfg["augmentation_weighting"] == "class_mass":
            source_rows, pooled_y, pooled_weights = (
                class_mass_reallocation_weights(
                    base_weights,
                    train_y,
                    seed_rows,
                    float(cfg["augmentation_mass_fraction"]),
                )
            )
        elif cfg["augmentation_weighting"] == "full":
            source_rows = np.concatenate(
                [np.arange(n_train, dtype=np.int64), seed_rows]
            )
            pooled_y = train_y[source_rows]
            pooled_weights = base_weights[source_rows]
        else:
            raise ValueError(
                "the forest final learner supports class_mass and full weighting"
            )
        if cfg["collapse_identity_views"]:
            pooled_X, pooled_y = train_X, train_y
            pooled_weights = np.bincount(
                source_rows, weights=pooled_weights, minlength=n_train
            )
        else:
            pooled_X = np.concatenate(
                [train_X] + [block_X[n_train:] for _, block_X, _, _ in blocks[1:]],
                axis=0,
            )
            if len(pooled_X) != len(source_rows):
                raise RuntimeError("pooled rows and their sources diverged")
        pooled = RandomForestClassifier(**forest_config)
        pooled.fit(pooled_X, pooled_y, sample_weight=pooled_weights)

        val_X = self.source_graph.ndata["feature"][self.val_mask].cpu().numpy()
        val_y = self.labels[self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata["feature"][self.test_mask].cpu().numpy()
        test_y = self.labels[self.test_mask].cpu().numpy()
        scores = {}
        for name, forest in (("blockwise", blockwise), ("pooled", pooled)):
            scores[name] = {
                "test": self.eval(test_y, forest.predict_proba(test_X)[:, 1])
            }
            if len(val_y):
                scores[name]["val"] = self.eval(
                    val_y, forest.predict_proba(val_X)[:, 1]
                )

        def digest(values) -> str:
            return hashlib.sha256(
                np.ascontiguousarray(values).tobytes()
            ).hexdigest()

        self.model = pooled
        if len(val_y):
            self.val_score = scores["pooled"]["val"]
            self.best_score = self.val_score[self.train_config["metric"]]
        self.audit = {
            "final_learner": forest_config,
            "xgb_twin": {"test": twin_test, "val": twin_val},
            "blockwise": {
                **scores["blockwise"],
                "cumulative_trees": cumulative_trees,
            },
            "pooled": {
                "n_rows": int(len(pooled_y)),
                "weight_sum_negative": float(
                    pooled_weights[pooled_y == 0].sum()
                ),
                "weight_sum_positive": float(
                    pooled_weights[pooled_y == 1].sum()
                ),
            },
            "train_sha256": digest(train_X),
            "frozen_probability_sha256": digest(
                self._sampling_reference_probability
            ),
            "seed_row_ids": [trace["seed_row_ids"] for trace in continuation],
            "generated_sha256": [
                digest(block_X[n_train:]) for _, block_X, _, _ in blocks[1:]
            ],
            "block_weight_sha256": [
                digest(block_weights) for _, _, _, block_weights in blocks
            ],
        }
        return scores["pooled"]["test"]


class NewResidualForest(_ForestFinal, NewResidual):
    """Residual weights, copies or island views; Random Forest final learner."""


class NewResidualPhiForest(_ForestFinal, NewResidualPhi):
    """Residual-guided SMOTE-Φ; Random Forest final learner."""


__all__ = [
    "NewResidual",
    "NewResidualForest",
    "NewResidualPhi",
    "NewResidualPhiForest",
    "allocate_context_quotas",
    "class_mass_reallocation_weights",
    "distribute_view_budget",
    "lightgad_stable_encode",
    "mass_preserving_block_weights",
]
