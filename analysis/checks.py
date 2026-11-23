"""Paired-panel and mass-control checks using the archived trial audits."""
import json

import numpy as np

from engine import plan
from engine.launcher import ROOT

ARCHIVE = ROOT / "results"
RESULTS = ARCHIVE / "results_iclr_additions"
STATIC_MASS_RESULTS = ARCHIVE / "results_iclr_static_mass"
PANELS = {"Organic": plan.ORGANIC, "Injected": plan.INJECTED_LEGACY + plan.INJECTED_NEW}


def pair(candidate, reference, datasets):
    candidate = candidate[candidate.dataset.isin(datasets)]
    reference = reference[reference.dataset.isin(datasets)]
    expected = {(ds, seed) for ds in datasets for seed in range(10)}
    for data in (candidate, reference):
        if set(zip(data.dataset, data.seed)) != expected or len(data) != len(expected):
            raise ValueError(f"Incomplete or duplicate paired panel: {len(data)}/{len(expected)}")
    joined = candidate.merge(reference[["dataset", "seed", "split_key", "AUPRC"]],
                             on=["dataset", "seed"], suffixes=("", "_ref"),
                             validate="one_to_one")
    if not joined.split_key.eq(joined.split_key_ref).all():
        raise ValueError("Unpaired test partitions")
    return joined.assign(absolute=joined.AUPRC * 100, baseline=joined.AUPRC_ref * 100,
                         delta=(joined.AUPRC - joined.AUPRC_ref) * 100)


def validate_mass(rows, archived):
    mass = rows[rows.arm.eq("iclr_views_mass")]
    full = rows[rows.arm.eq("iclr_views_full")]
    paired = pair(mass, archived[archived.arm.eq("w3_graph_views")], plan.CORE)
    difference = float(paired.delta.abs().max())
    if difference > 1e-6:
        raise ValueError(f"Mass-preserving rerun differs from Table 2: {difference} points")
    pair(full, mass, plan.CORE)
    masses = []
    for row in mass.itertuples():
        other = full[full.dataset.eq(row.dataset) & full.seed.eq(row.seed)].iloc[0]
        a = json.loads((RESULTS / "audits" / f"{row.key}.json").read_text())
        b = json.loads((RESULTS / "audits" / f"{other.key}.json").read_text())
        ca, cb = a["resolved_config"].copy(), b["resolved_config"].copy()
        assert ca.pop("augmentation_weighting") == "class_mass"
        assert cb.pop("augmentation_weighting") == "full"
        assert ca == cb and ca["feedback_mode"] == "warmup_frozen"
        assert a["view_sha256"] == b["view_sha256"] and len(a["view_sha256"]) == 5
        assert a["total_boosted_rounds"] == b["total_boosted_rounds"] == 200
        assert len(a["mass_trace"]) == len(b["mass_trace"]) == 6
        for ta, tb in zip(a["mass_trace"], b["mass_trace"]):
            assert ta.get("seed_row_ids") == tb.get("seed_row_ids")
            assert ta["round_end"] == tb["round_end"]
            np.testing.assert_allclose([ta["weight_sum_negative"], ta["weight_sum_positive"]], [80., 80.])
            if ta["phase"] == "continuation":
                assert ta["used_event_budget"] == tb["used_event_budget"] == 10
                assert tb["weight_sum"] > ta["weight_sum"]
                masses.append(tb["weight_sum"])
    return dict(paired_trials=len(mass), identical_view_batches=5 * len(mass),
                archive_max_difference_points=difference,
                preserved_class_mass=[80., 80.], full_total_mass_range=[min(masses), max(masses)])


def validate_unit_reference(unit, reference):
    paired = pair(unit, reference, plan.CORE)
    for row in paired.itertuples():
        a = json.loads((ARCHIVE / "results_mechanism_reference/audits" / f"{row.key}.json").read_text())
        ref = reference[reference.dataset.eq(row.dataset) & reference.seed.eq(row.seed)].iloc[0]
        b = json.loads((ARCHIVE / "results_w3_final/audits" / f"{ref.key}.json").read_text())
        ca, cb = a["resolved_config"].copy(), b["resolved_config"].copy()
        assert ca.pop("pos_weight") == "none" and cb.pop("pos_weight") == "auto"
        assert ca == cb and ca["augmentation_ratio"] == 0
        assert ca["n_estimators"] == 200 and ca["representation"] == "legacy"
        assert a["total_boosted_rounds"] == b["total_boosted_rounds"] == 200
    return dict(paired_trials=len(paired), changed_config_only="pos_weight: auto -> none")


def validate_static_mass(rows, archive):
    count = 0
    for learner in ("xgb_graph", "rf_graph"):
        candidate = rows[rows.learner.eq(learner)]
        reference = archive[archive.learner.eq(learner) & archive.arm.eq("rose_full")]
        pair(candidate, reference, plan.CORE)
        for row in candidate.itertuples():
            ref = reference[reference.dataset.eq(row.dataset) & reference.seed.eq(row.seed)].iloc[0]
            a = json.loads((STATIC_MASS_RESULTS / "audits" / f"{row.key}.json").read_text())
            b = json.loads((ARCHIVE / "results_rose_ablation/audits" / f"{ref.key}.json").read_text())
            for key in ("source_sha256", "added_rows_sha256", "fresh_rows_sha256",
                        "train_sha256", "val_sha256", "test_sha256", "copy_counts"):
                assert a[key] == b[key], (row.key, key)
            assert a["rows_added"] == b["rows_added"] == 60
            assert a["positive_weight_mass"] == 320. and b["positive_weight_mass"] == 80.
            assert a["negative_weight_mass"] == b["negative_weight_mass"] == 80.
            for key, value in a["resolved_learner"].items():
                old = b["resolved_learner"][key]
                if key == "eval_metric":
                    assert str(value).split(" at ")[0] == str(old).split(" at ")[0]
                elif isinstance(value, float) and np.isnan(value):
                    assert np.isnan(old)
                else:
                    assert value == old, (row.key, key)
            count += 1
    return dict(paired_trials=count, identical_rose_rows=True,
                fixed_mass_positive_negative=[80., 80.], added_mass_positive_negative=[320., 80.])
