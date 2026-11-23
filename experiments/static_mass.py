"""Static ROSE mass control: identical rows, full class-balanced source weights.

Ordinary ROSE has positive/negative mass 80/80 under P0. This control keeps
the pre-augmentation positive weight 4 on originals and copies: mass 320/80.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/static_mass")

import numpy as np                                  # noqa: E402  (env first)

from experiments import rose_ablation as rose       # noqa: E402

core = rose.core
launcher, runners, plan = rose.launcher, rose.runners, rose.plan
ARM = "iclr_rose_added_mass"
runners.ARMS[ARM] = runners.Arm("identity", note="ROSE with full class-balanced source weights, without mass normalization")
ORDERS = [launcher.Order("static_mass", 1, plan.P0, plan.CORE,
                        tuple(launcher.Cell(learner, ARM) for learner in ("xgb_graph", "rf_graph")))]


def augment(spec, X, y, node_ids):
    Xa, ya, weights, audit = rose.augment(replace(spec, arm="rose_full"), X, y, node_ids)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if (n_pos, n_neg) != (20, 80) or len(ya) != 160:
        raise ValueError("This control freezes the P0 20/80 design and 60 ROSE rows")
    source_positive_weight = n_neg / n_pos
    weights[ya == 1] *= source_positive_weight
    audit.update(requested=ARM, effective=ARM,
                 mechanism="Same ROSE rows; full pre-augmentation class-balanced source weight",
                 pos_weight_mode="full_source_weight", source_positive_weight=source_positive_weight,
                 base_positive_mass=80., base_negative_mass=80.,
                 ordinary_rose_positive_mass=float((ya == 1).sum()),
                 ordinary_rose_negative_mass=float((ya == 0).sum()))
    np.testing.assert_allclose([weights[ya == 1].sum(), weights[ya == 0].sum()], [320., 80.])
    return Xa, ya, weights, audit


def run_trial(spec):
    with patch.object(core, "augment", augment):
        return core.run_trial(spec, launcher.RESULTS_DIR)


runners.run_row_trial = run_trial


def record_design():
    paths = [Path(__file__).resolve(), Path(rose.__file__).resolve(), Path(core.__file__).resolve(),
             launcher.ROOT / "engine/runners.py", launcher.ROOT / "engine/launcher.py",
             launcher.ROOT / "samplers/smote.py"]
    design = dict(orders=[asdict(o) for o in ORDERS],
                  mass="P0: ordinary ROSE 80/80 versus full source weights 320/80, positive/negative",
                  code_sha256={str(p.relative_to(launcher.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
                  learner_params={name: core.stable_params(runners.make_row_learner(name, launcher.SEED0))
                                  for name in ("xgb_graph", "rf_graph")})
    path = launcher.RESULTS_DIR / "DESIGN.json"
    if path.exists() and json.loads(path.read_text()) != json.loads(json.dumps(design)):
        raise RuntimeError("Design changed; choose a new GGDA_RESULTS_DIR")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(design, indent=2) + "\n")


if __name__ == "__main__":
    record_design()
    launcher.main(ORDERS)
