"""Compute paired comparisons against both references; no model fitting.

Run by analysis/reproduce.py. Uses the same 20,000-replicate hierarchical
paired bootstrap as analysis/stats.py, with seed 3407. The output
archive records paired differences and dataset counts.
"""
import json

import numpy as np
import pandas as pd

from engine.launcher import ROOT

OUT = ROOT / "tables/references"
PANELS = {
    "Organic": {"amazon", "yelp", "tfinance", "tolokers", "questions", "weibo", "reddit", "fdcompcn"},
    "Injected": {"cora", "citeseer", "pubmed", "flickr", "blogcatalog", "acm", "amazon_photo", "amazon_computers", "coauthor_cs"},
}
BOOTSTRAPS = 20000


def read(relative):
    path = ROOT / "results" / relative
    frame = pd.read_csv(path, low_memory=False)
    if "protocol" in frame:
        frame = frame[frame.protocol.eq("P0") & frame.representation.eq("phi")]
    if "evaluation_scope" in frame:
        frame = frame[frame.evaluation_scope.fillna("test").eq("test")]
    frame = frame[frame.status.eq("ok") & frame.AUPRC.notna()].copy()
    assert frame.AUPRC.between(0, 1).all()
    frame["source"] = relative
    return frame


def select(frame, learner=None, arm=None):
    if learner is not None:
        frame = frame[frame.learner.eq(learner)]
    if arm is not None:
        frame = frame[frame.arm.eq(arm)]
    return frame.copy()


def bootstrap(pairs):
    values = [g.delta.to_numpy() for _, g in pairs.groupby("dataset", sort=True)]
    rng = np.random.default_rng(3407)
    choices = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
    sample = np.empty(choices.shape)
    for j, values_j in enumerate(values):
        mask = choices == j
        sample[mask] = values_j[rng.integers(len(values_j), size=(mask.sum(), len(values_j)))].mean(axis=1)
    return np.quantile(sample.mean(axis=1), [.025, .975])


def paired(candidate, reference, panel, *, godm=False):
    datasets = PANELS[panel]
    candidate = candidate[candidate.dataset.isin(datasets)].copy()
    reference = reference[reference.dataset.isin(datasets)].copy()
    expected = {(ds, seed) for ds in datasets for seed in range(10)}
    assert set(zip(reference.dataset, reference.seed)) == expected
    assert len(reference) == len(expected)
    if godm and panel == "Injected":
        expected.remove(("flickr", 2))
    assert len(candidate) == len(expected)
    assert set(zip(candidate.dataset, candidate.seed)) == expected
    pairs = candidate.merge(reference[["dataset", "seed", "split_key", "AUPRC", "source"]],
                            on=["dataset", "seed"], suffixes=("", "_ref"), validate="one_to_one")
    assert pairs.split_key.eq(pairs.split_key_ref).all()
    pairs["delta"] = (pairs.AUPRC - pairs.AUPRC_ref) * 100
    return pairs


def variance_shares(historical):
    """Reproduce the descriptive, unreplicated split-by-strategy layout."""
    arms = ["weight_only", "ros", "rose", "smote_phi", "sffs_island_view"]
    records = []
    for learner in ("xgb_graph", "rf_graph"):
        for metric, strategies in [("AUPRC", arms), ("AUPRC", arms + ["none"]), ("AUROC", arms)]:
            for dataset in sorted(PANELS["Organic"]):
                selected = historical[historical.learner.eq(learner) & historical.dataset.eq(dataset)
                                      & historical.arm.isin(strategies)]
                assert selected.groupby("seed").split_key.nunique().eq(1).all()
                values = selected.pivot(index="seed", columns="arm", values=metric).to_numpy()
                assert values.shape == (10, len(strategies)) and np.isfinite(values).all()
                mean = values.mean()
                total = ((values - mean) ** 2).sum()
                split = len(strategies) * ((values.mean(axis=1) - mean) ** 2).sum() / total * 100
                strategy = 10 * ((values.mean(axis=0) - mean) ** 2).sum() / total * 100
                records.append(dict(learner=learner, metric=metric, strategies=len(strategies),
                                    dataset=dataset, split=split, strategy=strategy,
                                    remainder=100 - split - strategy))
    shares = pd.DataFrame(records)
    shares.to_csv(OUT / "variance_shares.csv", index=False)
    sensitivity = []
    for learner in ("xgb_graph", "rf_graph"):
        data = shares[shares.learner.eq(learner)]
        for label, metric, count, excluded in [
                ("Primary", "AUPRC", 5, ""), ("Without Weibo", "AUPRC", 5, "weibo"),
                ("Without FDCompCN", "AUPRC", 5, "fdcompcn"), ("AUROC", "AUROC", 5, ""),
                ("Including unweighted training", "AUPRC", 6, "")]:
            selected = data[data.metric.eq(metric) & data.strategies.eq(count) & data.dataset.ne(excluded)]
            sensitivity.append(dict(learner=learner, variant=label,
                                    **selected[["split", "strategy", "remainder"]].mean().to_dict()))
    sensitivity = pd.DataFrame(sensitivity)
    sensitivity.to_csv(OUT / "variance_sensitivity.csv", index=False)
    print(sensitivity.round(2).to_string(index=False))


def main():
    historical = read("results/trials.csv")
    adasyn = read("results_adasyn/trials.csv")
    godm_rf = read("results_v3/trials.csv")
    additions = read("results_iclr_additions/trials.csv")
    matched = read("results_table1_matched/trials.csv")
    adaptive = read("results_no_trust_gate_20260831/trials.csv")
    controls200 = read("results_w3_final/trials.csv")
    unit200 = read("results_mechanism_reference/trials.csv")
    archive = read("trunk_control_archive.csv")
    cw200 = select(controls200, arm="w3_no_allocation")
    none200 = select(unit200, arm="w3_no_correction")
    rose200 = pd.concat([archive[archive.cell.eq("trunk_matched_rose")],
                         select(additions, learner="xgb_rose200")], ignore_index=True)
    sections = []
    for learner, label in [("xgb_graph", r"XGBGraph: 100 trees, $\eta=0.3$"),
                           ("rf_graph", "RFGraph")]:
        base = select(historical, learner)
        methods = [("No resampling", select(base, arm="none")),
                   ("Class weighting", select(base, arm="weight_only"))]
        for arm, name in [("ros", "ROS"), ("rose", "ROSE"), ("smote_phi", r"SMOTE-$\Phi$")]:
            methods.append((name, select(base, arm=arm)))
        prefix = "xgb" if learner == "xgb_graph" else "rf"
        methods += [("GraphSMOTE-inspired", select(additions, f"{prefix}_graphsmote_local")),
                    (r"ADASYN-$\Phi$", select(adasyn, learner, "adasyn_phi")),
                    ("Island views", select(base, arm="sffs_island_view")),
                    (r"GODM$^{\dagger}$", select(base if learner == "xgb_graph" else godm_rf, learner, "godm"))]
        if learner == "xgb_graph":
            methods += [("GOSS-inspired", select(additions, "xgb_goss_local")),
                        (r"Residual SMOTE-$\Phi$", select(matched, "new_residual_phi", "none"))]
        sections.append((label, methods, select(base, arm="weight_only"), select(base, arm="none")))
    sections.append((r"XGBGraph: 200 trees, $\eta=0.05$", [
        ("No resampling", none200), ("Class weighting", cw200), ("ROSE", rose200),
        (r"Residual SMOTE-$\Phi$", select(adaptive, "new_residual_phi", "none"))], cw200, none200))

    records, all_pairs = [], []
    for section, methods, cw, none in sections:
        for name, candidate in methods:
            for panel in PANELS:
                for ref_name, reference in [("Class weighting", cw), ("No resampling", none)]:
                    pairs = paired(candidate, reference, panel, godm=name.startswith("GODM"))
                    lo, hi = bootstrap(pairs)
                    absolute = pairs.groupby("dataset").AUPRC.mean().mean() * 100
                    delta = pairs.groupby("dataset").delta.mean().mean()
                    records.append(dict(configuration=section, method=name, panel=panel,
                                        reference=ref_name, absolute=absolute, delta=delta,
                                        ci_low=lo, ci_high=hi, datasets=pairs.dataset.nunique(),
                                        trials=len(pairs)))
                    all_pairs.append(pairs[["dataset", "seed", "split_key", "AUPRC", "AUPRC_ref", "delta", "source", "source_ref"]]
                                     .assign(configuration=section, method=name, panel=panel, reference=ref_name))
    OUT.mkdir(parents=True, exist_ok=True)
    variance_shares(historical)
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "summary.csv", index=False)
    pd.concat(all_pairs, ignore_index=True).to_csv(OUT / "paired_trials.csv", index=False)
    (OUT / "audit.json").write_text(json.dumps(dict(bootstrap_replicates=BOOTSTRAPS,
                                                 bootstrap_seed=3407, comparisons=len(records)), indent=2) + "\n")
    print(frame[frame.method.eq("ROSE")].to_string(index=False))


if __name__ == "__main__":
    main()
