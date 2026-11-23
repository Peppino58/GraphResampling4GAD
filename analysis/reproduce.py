"""Recompute the numerical results of the paper from the archived trials,
without training.

    python -m analysis.reproduce

Requires only requirements-analysis.txt: no datasets, CUDA, prediction files or
feature caches. Writes tables/reproduce/ and tables/references/; the archives in
results/ remain read-only.
"""
import json

import pandas as pd

from analysis import checks, references, stats
from engine.launcher import ROOT

OUT = ROOT / "tables/reproduce"
PANELS = checks.PANELS


def read(folder):
    path = ROOT / "results" / folder / "trials.csv"
    frame = pd.read_csv(path, low_memory=False)
    if frame.key.duplicated().any():
        raise ValueError(f"Duplicate trial keys in {path}")
    if "evaluation_scope" in frame:
        frame = frame[frame.evaluation_scope.fillna("test").eq("test")]
    frame = frame[frame.status.eq("ok") & frame.AUPRC.notna()].copy()
    if not frame.AUPRC.between(0, 1).all():
        raise ValueError(f"Invalid AUPRC in {path}")
    return frame


def mechanism_table():
    rose = read("results_rose_ablation")
    static_mass = read("results_iclr_static_mass")
    adaptive = read("results_w3_final")
    additions = read("results_iclr_additions")
    unit = read("results_mechanism_reference")
    reference = adaptive[adaptive.arm.eq("w3_no_allocation")]
    audit = {
        "adaptive_mass": checks.validate_mass(additions, adaptive),
        "static_mass": checks.validate_static_mass(static_mass, rose),
        "unit_reference": checks.validate_unit_reference(unit, reference),
    }
    definitions = [
        ('static', rose, 'rose_control_none'),
        ('static', rose, 'rose_class_weight'),
        ('static', rose, 'rose_matched_weight'),
        ('static', rose, 'rose_matched_ros'),
        ('static', rose, 'rose_fixed_noise'),
        ('static', rose, 'rose_full'),
        ('static', static_mass, 'iclr_rose_added_mass'),
        ('adaptive', unit, 'w3_no_correction'),
        ('adaptive', adaptive, 'w3_no_allocation'),
        ('adaptive', adaptive, 'w3_hard_reweight'),
        ('adaptive', adaptive, 'w3_residual_duplicate'),
        ('adaptive', adaptive, 'w3_graph_views'),
        ('adaptive', additions, 'iclr_views_full'),
    ]
    records, all_pairs = [], []
    for family, frame, arm in definitions:
        for learner in (("xgb_graph", "rf_graph") if family == "static" else ("new_residual",)):
            candidate = frame[frame.learner.eq(learner) & frame.arm.eq(arm)]
            ref = (rose[rose.learner.eq(learner) & rose.arm.eq("rose_class_weight")]
                   if family == "static" else reference)
            for panel, datasets in PANELS.items():
                pairs = checks.pair(candidate, ref, datasets)
                summary = stats.summarize(pairs)
                records.append(dict(family=family, learner=learner, arm=arm, panel=panel, **summary))
                all_pairs.append(pairs[["dataset", "seed", "split_key", "absolute", "baseline", "delta"]]
                                 .assign(family=family, learner=learner, arm=arm, panel=panel))
    contrasts = []
    for panel, datasets in PANELS.items():
        pairs = checks.pair(additions[additions.arm.eq("iclr_views_full")],
                            additions[additions.arm.eq("iclr_views_mass")], datasets)
        contrasts.append(dict(panel=panel, **stats.summarize(pairs)))
    pd.DataFrame(contrasts).to_csv(OUT / "mass_contrasts.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "mechanism_summary.csv", index=False)
    pd.concat(all_pairs, ignore_index=True).to_csv(OUT / "mechanism_paired_trials.csv", index=False)
    return audit


def budget_evidence(historical):
    """Rebuild ROSE inputs directly from raw trials, including separate FullSup."""
    records, details = [], []
    panels = {"Organic": {"weibo", "fdcompcn", "tfinance"},
              "Synthetic": {"cora", "flickr", "coauthor_cs"}}
    for learner in ("xgb_graph", "rf_graph"):
        for provenance, datasets in panels.items():
            for point, (protocol, k) in enumerate([("Pk", 5), ("Pk", 10), ("P0", 20), ("Pk", 50), ("Pfull", None)]):
                data = historical[historical.protocol.eq(protocol) & historical.learner.eq(learner)
                                  & historical.representation.eq("phi")]
                if k is not None:
                    data = data[data.k_pos.eq(k)]
                pairs = checks.pair(data[data.arm.eq("rose")], data[data.arm.eq("weight_only")], datasets)
                records.append(dict(learner=learner, arm="rose", provenance=provenance, point=point,
                                    availability="complete", **stats.summarize(pairs)))
                details.append(pairs.assign(learner=learner, arm="rose", provenance=provenance, point=point))
    pd.DataFrame(records).to_csv(OUT / "budget_summary.csv", index=False)
    pd.concat(details, ignore_index=True).to_csv(OUT / "budget_paired_trials.csv", index=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    references.main()
    audit = mechanism_table()
    historical = read("results")
    budget_evidence(historical)
    # Dataset-level values behind the contextual, breadth and FullSup appendices.
    frames = [historical.assign(source="results")]
    for folder in ("results_adasyn", "results_v3"):
        frames.append(read(folder).assign(source=folder))
    evidence = pd.concat(frames, ignore_index=True)
    keys = ["source", "protocol", "dataset", "learner", "arm", "representation", "k_pos"]
    evidence.groupby(keys, dropna=False).agg(
        AUPRC=("AUPRC", "mean"), AUROC=("AUROC", "mean"),
        RecK=("RecK", "mean"), trials=("key", "count")
    ).reset_index().to_csv(OUT / "appendix_per_dataset.csv", index=False)
    audit["bootstrap_replicates"] = stats.BOOTSTRAPS
    audit["bootstrap_seed"] = stats.RNG_SEED
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print("Recomputed numerical summaries, paired contrasts, variance and ROSE budget results; verified mass-control audits.")


if __name__ == "__main__":
    main()
