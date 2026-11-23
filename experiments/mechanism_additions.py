"""Additions to the static and adaptive mechanism controls on the P0 partitions,
without tuning: ROSE at 200 trees on the injected panel, the local
GraphSMOTE-inspired and GOSS-inspired controls, and the class-mass control.

    python -m experiments.mechanism_additions --workers 4 --graph-workers 3

Writes to runs/mechanism_additions/; archived: results/results_iclr_additions.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/mechanism_additions")

import numpy as np                          # noqa: E402  (env first)

from engine import launcher, plan, runners  # noqa: E402

ROSE_LEARNER = "xgb_rose200"
GRAPH_LEARNERS = ("xgb_graphsmote_local", "rf_graphsmote_local", "xgb_goss_local")
MASS_ARMS = ("iclr_views_mass", "iclr_views_full")
runners.LEARNERS[ROSE_LEARNER] = runners.Learner("row", "tree", note="Static ROSE, 200-tree hist sensitivity trunk")
for learner in GRAPH_LEARNERS:
    runners.LEARNERS[learner] = runners.Learner("graph", "tree", note="Existing local detector, cached canonical Phi")
for arm, weighting in zip(MASS_ARMS, ("class_mass", "full")):
    runners.ARMS[arm] = runners.Arm(None, "none", lane="graph", note="W3 structural views; vary only M")
    runners.NEW_RESIDUAL_W3_ARMS[arm] = {
        **runners.NEW_RESIDUAL_W3_ARMS["w3_graph_views"],
        "augmentation_weighting": weighting,
    }

ORDERS = [
    launcher.Order("rose_injected", 1, plan.P0, plan.INJECTED_LEGACY + plan.INJECTED_NEW,
                   (launcher.Cell(ROSE_LEARNER, "rose"),)),
    launcher.Order("local_methods", 2, plan.P0, plan.CORE,
                   tuple(launcher.Cell(name) for name in GRAPH_LEARNERS)),
    launcher.Order("mass_control", 3, plan.P0, plan.CORE,
                   tuple(launcher.Cell("new_residual", arm) for arm in MASS_ARMS)),
]

_ROW_FACTORY = runners.make_row_learner
_BUILD = runners._build_detector_config
_SAVE_AUDIT = runners.save_audit
_EXTRA_AUDIT = {}


def make_row_learner(learner, seed, representation="phi"):
    if learner == ROSE_LEARNER:
        import xgboost as xgb
        return xgb.XGBClassifier(**runners.NEW_RESIDUAL_CONFIG, random_state=seed)
    return _ROW_FACTORY(learner, seed, representation)


def digest(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def build_detector_config(spec):
    global _EXTRA_AUDIT
    _EXTRA_AUDIT = {}
    if spec.learner in GRAPH_LEARNERS:
        import torch
        from models.detector import (BaseDetector, XGBGraphSMOTEDetector,
                                     RFGraphSMOTEDetector, GOSSXGBGraphDetector)
        base = dict(zip(GRAPH_LEARNERS, (XGBGraphSMOTEDetector,
                    RFGraphSMOTEDetector, GOSSXGBGraphDetector)))[spec.learner]
        row_learner = "rf_graph" if spec.learner.startswith("rf_") else "xgb_graph"

        class CachedDetector(base):
            def __init__(self, train_config, model_config, data):
                # The cache is the exact representation used by Table 1. The
                # inherited train/augmentation methods are used without changes.
                BaseDetector.__init__(self, train_config, model_config, data)
                phi = runners._phi(spec.ds_file, "phi")
                self.source_graph.ndata["feature"] = torch.from_numpy(np.array(phi))
                self.model = _ROW_FACTORY(row_learner, spec.seed_value)
                _EXTRA_AUDIT.update(implementation=f"models.detector.{base.__name__}",
                                    resolved_learner=runners._params(self.model),
                                    canonical_phi=True)

        cfg = dict(random_state=spec.seed_value, n_jobs=4, n_estimators=100,
                   learning_rate=.3, max_depth=6, tree_method="gpu_hist")
        if spec.learner == "xgb_goss_local":
            cfg.update(warmup_rounds=30, goss_a=.2, goss_b=.1)
        else:
            cfg.update(smote_k=5, n_synth_per_anchor=5, smote_B=20,
                       smote_p=.6, smote_lam_max=1., pos_weight="rebalanced")
        return CachedDetector, cfg, "cpu"
    if spec.arm in MASS_ARMS:
        cls, cfg, device = _BUILD(spec)

        class AuditedMassDetector(cls):
            def _central_views(self, *args, **kwargs):
                views, trace = super()._central_views(*args, **kwargs)
                _EXTRA_AUDIT.setdefault("view_sha256", []).append(digest(views))
                return views, trace

            def train(self):
                scores = super().train()
                fields = ("phase", "seed_row_ids", "weight_sum", "weight_sum_negative",
                          "weight_sum_positive", "used_event_budget", "round_end")
                _EXTRA_AUDIT["mass_trace"] = [
                    {k: row[k] for k in fields if k in row} for row in self.resampling_trace]
                return scores

        return AuditedMassDetector, cfg, device
    return _BUILD(spec)


def save_audit(spec, audit):
    _SAVE_AUDIT(spec, {**audit, **_EXTRA_AUDIT})


def install_runtime():
    runners.make_row_learner = make_row_learner
    runners._build_detector_config = build_detector_config
    runners.save_audit = save_audit


install_runtime()


def record_design():
    from dataclasses import asdict
    paths = [Path(__file__).resolve(), launcher.ROOT / "engine/runners.py",
             launcher.ROOT / "engine/launcher.py",
             launcher.ROOT / "models/detector.py", launcher.ROOT / "models/new_residual.py",
             launcher.ROOT / "samplers/smote.py"]
    design = dict(orders=[asdict(o) for o in ORDERS],
                  sources={str(p.relative_to(launcher.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in paths},
                  graphsmote="Local topology-anchored interpolation; not a reproduction of published GraphSMOTE",
                  goss="Local normal-only gradient sampling: 30 warm-up trees then independent 100-tree refit",
                  mass="Same frozen allocation/views; class_mass (rho=.1) versus full source weights",
                  graphens="Absent from repository; TBC")
    path = launcher.RESULTS_DIR / "DESIGN.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(design)):
        raise RuntimeError("Campaign design changed; choose a new GGDA_RESULTS_DIR")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(design, indent=2) + "\n")


if __name__ == "__main__":
    record_design()
    launcher.main(ORDERS)
