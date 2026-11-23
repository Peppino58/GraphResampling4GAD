"""P0 unit-weight reference for the archived adaptive mechanism controls.

Uses the same NewResidual graph path as w3_no_allocation, changing only
pos_weight from auto to none. Dedicated output; no archived campaign edits.
"""
import os

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/mechanism_reference")

from engine import launcher, plan, runners  # noqa: E402  (env first)

ARM = "w3_no_correction"
runners.ARMS[ARM] = runners.Arm(None, "none", lane="graph",
    note="Unit weights; no resampling; archived W3 booster and schedule")
runners.NEW_RESIDUAL_W3_ARMS[ARM] = {
    **runners.NEW_RESIDUAL_W3_ARMS["w3_no_allocation"], "pos_weight": "none"}
ORDERS = [launcher.Order("mechanism_no_correction", 1, plan.P0, plan.CORE,
    plan.cells(("new_residual", ARM)),
    note="Reference only: 200 trees, eta .05, 50 warm-up + five 30-tree blocks")]

if __name__ == "__main__":
    launcher.main(ORDERS)
