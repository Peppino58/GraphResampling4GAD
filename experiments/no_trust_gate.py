"""Run the ReSaBoost/adaptive family with the canonical Phi representation.

This is the no-trust-gate campaign.  It deliberately leaves the
published experiment ledger and its historical result archives untouched.
Every original graph row is replaced by the bit-identical cached Phi row after
NewResidual initialisation; generated island views keep the selected sampler's
normal view construction.  Both the representation gate and the context gate
are disabled.

    python -m experiments.no_trust_gate --census
    python -m experiments.no_trust_gate --order no_gate_p0_auxiliary --graph-workers 8

Writes to runs/no_trust_gate/; archived: results/results_no_trust_gate_20260831.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("GGDA_RESULTS_DIR", "runs/no_trust_gate")


def _install_no_gate_runtime():
    from engine import launcher, runners
    from models.new_residual import NewResidual

    for config in runners.NEW_RESIDUAL_SAMPLER_ARMS.values():
        config["representation"] = "legacy"
        config["adaptive_context_gate"] = False
    runners.NEW_RESIDUAL_CONFIG.update(
        representation="legacy",
        adaptive_context_gate=False,
    )

    current_init = NewResidual.__init__
    if not getattr(current_init, "_ggda_no_trust_gate", False):
        original_init = current_init

        def canonical_init(self, train_config, model_config, data):
            original_init(self, train_config, model_config, data)
            cached = np.load(launcher.phi_path(data.name), mmap_mode="r")
            tensor = self.source_graph.ndata["feature"].new_tensor(
                np.asarray(cached)
            )
            if tuple(tensor.shape) != tuple(self._train_features_all.shape):
                raise RuntimeError(
                    f"cached Phi shape mismatch for {data.name}: "
                    f"{tuple(tensor.shape)} != "
                    f"{tuple(self._train_features_all.shape)}"
                )
            self.source_graph.ndata["feature"] = tensor
            self._train_features_all = tensor
            if not np.array_equal(
                tensor.detach().cpu().numpy(), np.asarray(cached)
            ):
                raise RuntimeError(
                    f"cached Phi installation is not exact for {data.name}"
                )
            self.no_trust_gate_phi_exact = True

        canonical_init._ggda_no_trust_gate = True
        NewResidual.__init__ = canonical_init

    return launcher, runners


def run_graph_group(specs):
    """Spawn-safe graph worker that installs the no-gate runtime locally."""
    _, runners = _install_no_gate_runtime()
    if not hasattr(runners, "_NO_GATE_ORIGINAL_RUN_GRAPH_GROUP"):
        runners._NO_GATE_ORIGINAL_RUN_GRAPH_GROUP = runners.run_graph_group
    return runners._NO_GATE_ORIGINAL_RUN_GRAPH_GROUP(specs)


def _orders(plan, launcher):
    Cell = launcher.Cell
    Order = launcher.Order

    rungs = (
        Cell("new_residual", "strict_no_fill"),
        Cell("new_residual", "matched_reignition_d2_exact"),
        Cell("new_residual", "eligible_first_reignition_d2"),
    )
    discovery = (
        Cell("new_residual", "residual_identity"),
        Cell("new_residual", "current_fill"),
        *rungs,
    )
    auxiliary = (
        Cell("new_residual", "none"),
        Cell("new_residual_phi", "none"),
    )

    return (
        Order(
            "no_gate_discovery",
            1,
            plan.P0,
            plan.ORGANIC,
            discovery,
            save_predictions=False,
            evaluation_scope="validation_only",
            note="R0--R3 plus shortfall control, canonical Phi, no trust gate",
        ),
        Order(
            "no_gate_p0_rungs",
            2,
            plan.P0,
            plan.CORE,
            rungs,
            note="R1--R3 on all 17 P0 datasets, canonical Phi",
        ),
        Order(
            "no_gate_pk_rungs",
            3,
            plan.PK,
            plan.PANEL_6,
            rungs,
            note="R1--R3 at k=5,10,50, canonical Phi",
        ),
        Order(
            "no_gate_pfull_rungs",
            4,
            plan.PFULL,
            plan.CORE,
            rungs,
            note="R1--R3 under official full supervision, canonical Phi",
        ),
        Order(
            "no_gate_p0_auxiliary",
            5,
            plan.P0,
            plan.CORE,
            auxiliary,
            note="residual duplication and residual SMOTE-Phi controls, canonical Phi",
        ),
    )


def _write_design(results_dir: Path, orders) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "NO_TRUST_GATE_DESIGN.json"
    payload = {
        "purpose": "no-trust-gate replacement runs",
        "representation": "bit-identical cached canonical Phi for original rows",
        "representation_gate": False,
        "context_gate": False,
        "orders": {
            order.name: {
                "protocol": order.protocol.name,
                "datasets": list(order.datasets),
                "cells": [
                    {"learner": cell.learner, "arm": cell.arm}
                    for cell in order.cells
                ],
                "fits": order.size(),
                "evaluation_scope": order.evaluation_scope,
            }
            for order in orders
        },
        "total_fits": sum(order.size() for order in orders),
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise RuntimeError(f"incompatible design already exists at {path}")
    path.write_text(encoded, encoding="utf-8")


def main() -> None:
    launcher, runners = _install_no_gate_runtime()
    from engine import plan

    if not hasattr(runners, "_NO_GATE_ORIGINAL_RUN_GRAPH_GROUP"):
        runners._NO_GATE_ORIGINAL_RUN_GRAPH_GROUP = runners.run_graph_group
    runners.run_graph_group = run_graph_group

    orders = _orders(plan, launcher)
    _write_design(launcher.RESULTS_DIR, orders)
    launcher.main(orders)


if __name__ == "__main__":
    main()
