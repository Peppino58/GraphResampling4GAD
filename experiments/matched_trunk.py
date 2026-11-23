"""P0 adaptive samplers on the static XGBGraph trunk, with a no-sampler control.

100 trees, eta=.3, depth=6, gpu_hist; 25 warm-up trees + five blocks of 15
preserve the original relative schedule (50 + five blocks of 30 out of 200).
Sampler settings, canonical Phi, masks and seeds remain unchanged.
"""
from __future__ import annotations

import os

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/matched_trunk")

from engine import launcher, plan, runners  # noqa: E402  (env first)

TRUNK = dict(n_estimators=100, learning_rate=.3, max_depth=6,
             tree_method="gpu_hist", subsample=1., colsample_bytree=1.,
             objective="binary:logistic", base_score=.5, n_jobs=4,
             warmup_rounds=25, block_rounds=15)
ORDERS = [
    launcher.Order("table1_control", 1, plan.P0, plan.CORE,
                   plan.cells(("new_residual", "w3_no_allocation")),
                   note="Blockwise no-sampler control against historical XGBGraph weight_only"),
    launcher.Order("table1_matched", 2, plan.P0, plan.CORE,
                   plan.cells(("new_residual_phi", "none"),
                              ("new_residual", "strict_no_fill"),
                              ("new_residual", "matched_reignition_d2_exact"),
                              ("new_residual", "eligible_first_reignition_d2")),
                   note="Four adaptive samplers; same 100-tree gpu_hist trunk as static XGBGraph"),
]


def install_runtime():
    from experiments.no_trust_gate import _install_no_gate_runtime
    _install_no_gate_runtime()
    runners.NEW_RESIDUAL_CONFIG.update(TRUNK)
    for config in runners.NEW_RESIDUAL_SAMPLER_ARMS.values():
        config.update(TRUNK)
    runners.NEW_RESIDUAL_W3_ARMS["w3_no_allocation"].update(TRUNK)
    if not hasattr(runners, "_TABLE1_ORIGINAL_GROUP"):
        runners._TABLE1_ORIGINAL_GROUP = runners.run_graph_group


def run_graph_group(specs):
    install_runtime()
    return runners._TABLE1_ORIGINAL_GROUP(specs)


if __name__ == "__main__":
    install_runtime()
    runners.run_graph_group = run_graph_group
    launcher.main(ORDERS)
