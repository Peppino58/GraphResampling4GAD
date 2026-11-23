"""Default XGBGraph / RFGraph campaigns: static resampling, ADASYN, GODM,
end-to-end detectors, raw features, label budgets, full supervision and the
adaptive mechanism controls.

    python -m experiments.default_trees                  # census only
    python -m experiments.default_trees --order static   # run one order

Archived results: results/results, results/results_adasyn, results/results_v3,
results/results_w3_final.
"""
import os
import sys

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/default_trees")

from engine import launcher, plan

ORDERS = [
    launcher.Order("static", 1, plan.P0, plan.CORE, plan.FACTORIAL),
    launcher.Order("adasyn", 1, plan.P0, plan.CORE,
                   plan.cells(("xgb_graph", "adasyn_phi"), ("rf_graph", "adasyn_phi"))),
    launcher.Order("godm", 2, plan.P0, plan.CORE,
                   plan.cells(("xgb_graph", "godm"), ("rf_graph", "godm"))),
    launcher.Order("end_to_end", 3, plan.P0, plan.CORE,
                   tuple(cell for cell in plan.END_TO_END if not cell.learner.startswith("new_residual"))),
    launcher.Order("raw_features", 3, plan.P0, plan.CORE,
                   plan.cells(("xgb_graph", "none"), ("rf_graph", "none")), representation="raw"),
    launcher.Order("budget", 4, plan.PK, plan.PANEL_6, plan.FACTORIAL),
    launcher.Order("full_supervision", 4, plan.PFULL, plan.CORE, plan.FACTORIAL),
    launcher.Order("adaptive_mechanisms", 5, plan.P0, plan.CORE, plan.W3_MAIN_CELLS),
]

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("--census")
    launcher.main(ORDERS)
