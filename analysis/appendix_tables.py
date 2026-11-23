"""Appendix tables whose numbers come straight from the bundled trials.

    python -m analysis.appendix_tables

Reads only `results*/trials.csv` (and the audits of results_rebuttal_rf_adaptive)
and writes long-format CSVs to tables/appendix/:

    matched_rf_adaptive.csv  Tables 6 and 30 (RFGraph pooled / blockwise, XGB twin)
    rose_sym.csv             Table 7  (ROSE's kernel on the normal class)
    budget_grid.csv          Table 13 ((k, n) grid)
    leaderboard.csv          Tables 14-15 (trained detectors; per dataset and panel)
    fullsup.csv              Tables 16-17 (mean and sample SD over seeds)
    samegraph.csv            Table 29 (All / AUROC / Rec@K columns, organic task)
    rose_blocks.csv          Table 31 (ROSE on one feature block)

Gains are x100, averaged over seeds then datasets; intervals are the
hierarchical paired bootstrap of analysis/stats.py (20,000 replicates, seed 3407).
"""
import json

import pandas as pd

from analysis.stats import bootstrap
from engine import plan
from engine.launcher import ROOT

ARCHIVE = ROOT / "results"
OUT = ROOT / "tables/appendix"
ORG = list(plan.ORGANIC)
INJ = list(plan.INJECTED_LEGACY + plan.INJECTED_NEW)
PANELS = {"organic": ORG, "injected": INJ, "all": ORG + INJ}


def read(folder):
    t = pd.read_csv(ARCHIVE / folder / "trials.csv", low_memory=False)
    t = t[t.status.eq("ok")]
    if "evaluation_scope" in t:
        t = t[t.evaluation_scope.fillna("test").eq("test")]
    return t


def p0(t):
    """Primary Scarce-20 rows of the original campaign (default Phi, no alpha)."""
    return t[t.protocol.eq("P0") & t.k_pos.eq(20) & t.representation.eq("phi") & t.alpha.isna()]


def contrast(cand, ref, datasets, metric="AUPRC", sort=True):
    j = cand[cand.dataset.isin(datasets)].merge(
        ref[["dataset", "seed", metric]], on=["dataset", "seed"], suffixes=("", "_ref"),
        validate="one_to_one")
    j["delta"] = (j[metric] - j[metric + "_ref"]) * 100
    if sort:
        j = j.sort_values(["dataset", "seed"])
    lo, hi = bootstrap(j, "delta")
    return dict(metric=metric, gain=j.groupby("dataset").delta.mean().mean(),
                ci_low=lo, ci_high=hi, n_trials=len(j))


def panels(cand, ref, metric="AUPRC", sort=True, which=("organic", "injected", "all")):
    return [dict(panel=p, **contrast(cand, ref, PANELS[p], metric, sort)) for p in which]


def matched_rf_adaptive():
    folder = ARCHIVE / "results_rebuttal_rf_adaptive"
    rows = []
    for r in read("results_rebuttal_rf_adaptive").itertuples():
        audit = json.loads((folder / "audits" / f"{r.key}.json").read_text())["detector_audit"]
        for variant, src in (("pooled", None), ("blockwise", "blockwise"), ("xgb", "xgb_twin")):
            m = {k: getattr(r, k) if src is None else audit[src]["test"][k]
                 for k in ("AUPRC", "AUROC", "RecK")}
            rows.append(dict(variant=variant, arm=r.arm, dataset=r.dataset, seed=r.seed, **m))
    t = pd.DataFrame(rows)
    # The pooled forest's class-weighted reference is the default RFGraph of `results`.
    rf_cw = p0(read("results"))
    rf_cw = rf_cw[rf_cw.learner.eq("rf_graph") & rf_cw.arm.eq("weight_only")]
    out = []
    pairs = [("rf_residual_views", "rf_residual_copies"),
             ("rf_residual_views_added_mass", "rf_residual_views"),
             ("rf_residual_smote_phi", "rf_residual_copies"),
             ("rf_residual_views", "rf_class_weight"),
             ("rf_residual_weights", "rf_class_weight"),
             ("rf_residual_smote_phi", "rf_class_weight")]
    for variant in ("pooled", "blockwise", "xgb"):
        g = t[t.variant.eq(variant)]
        for a, b in pairs:
            ref = rf_cw if (variant == "pooled" and b == "rf_class_weight") else g[g.arm.eq(b)]
            for metric in ("AUPRC", "AUROC", "RecK"):
                out += [dict(variant=variant, arm=a, reference=b, **x)
                        for x in panels(g[g.arm.eq(a)], ref, metric)]
    return pd.DataFrame(out)


def rose_sym():
    t = read("results_rebuttal_rose_sym")
    out = []
    for learner in ("xgb_graph", "rf_graph"):
        g = t[t.learner.eq(learner)]
        ref = g[g.arm.eq("rose_class_weight")]
        for arm in ("rose_full", "rose_sym_copy", "rose_sym_matched", "rose_neg_only"):
            out += [dict(learner=learner, arm=arm, **x)
                    for x in panels(g[g.arm.eq(arm)], ref, which=("organic", "injected"))]
    return pd.DataFrame(out)


def budget_grid():
    t = read("results_rebuttal_budget_grid")
    groups = {"organic": ["weibo", "fdcompcn", "tfinance"],
              "injected": ["cora", "flickr", "coauthor_cs"]}
    groups["all"] = groups["organic"] + groups["injected"]
    out = []
    for learner in ("xgb_graph", "rf_graph"):
        for k in sorted(t.k_pos.unique()):
            for n in (20, 40, 80):
                x = t[t.learner.eq(learner) & t.k_pos.eq(k) & t.protocol.eq(f"Pkn{n}")]
                if x.empty:
                    continue
                cw, rose, none = (x[x.arm.eq(a)] for a in ("weight_only", "rose", "none"))
                for group, ds in groups.items():
                    base = dict(learner=learner, k=k, n=n, group=group,
                                cw_auprc=cw[cw.dataset.isin(ds)].groupby("dataset").AUPRC.mean().mean() * 100)
                    for name, cand, ref in (("rose-cw", rose, cw), ("rose-none", rose, none),
                                            ("none-cw", none, cw)):
                        if len(cand) and len(ref):
                            out.append(dict(base, contrast=name, **contrast(cand, ref, ds)))
    return pd.DataFrame(out)


def leaderboard():
    r = p0(read("results"))
    tuned = read("results_rebuttal_tuned_trees")
    gnn = read("results_rebuttal_gnn_baselines")
    methods = {
        "TFM4GAD": read("results_rebuttal_tfm4gad"),
        "RFGraph tuned + ROSE": tuned[tuned.learner.eq("rf_graph_tuned") & tuned.arm.eq("rose")],
        "RFGraph tuned (CW)": tuned[tuned.learner.eq("rf_graph_tuned") & tuned.arm.eq("weight_only")],
        "XGBGraph tuned + ROSE": tuned[tuned.learner.eq("xgb_graph_tuned") & tuned.arm.eq("rose")],
        "XGBGraph tuned (CW)": tuned[tuned.learner.eq("xgb_graph_tuned") & tuned.arm.eq("weight_only")],
        "RFGraph + ROSE": r[r.learner.eq("rf_graph") & r.arm.eq("rose")],
        "RFGraph (CW)": r[r.learner.eq("rf_graph") & r.arm.eq("weight_only")],
        "XGBGraph + ROSE": r[r.learner.eq("xgb_graph") & r.arm.eq("rose")],
        "XGBGraph (CW)": r[r.learner.eq("xgb_graph") & r.arm.eq("weight_only")],
        "BWGNN": r[r.learner.eq("bwgnn")],
        "GraphSAGE": r[r.learner.eq("graphsage")],
        "GHRN": gnn[gnn.learner.eq("ghrn") & gnn.arm.eq("as_published")],
        "SpaceGNN": gnn[gnn.learner.eq("spacegnn") & gnn.arm.eq("as_published")],
        "PC-GNN": gnn[gnn.learner.eq("pcgnn") & gnn.arm.eq("as_published")],
        "ConsisGAD": read("results_rebuttal_consisgad"),
    }
    out = []
    for name, t in methods.items():
        m = t.groupby("dataset")[["AUPRC", "AUROC", "RecK"]].mean() * 100
        for ds, row in m.iterrows():
            out.append(dict(method=name, dataset=ds, n_trials=int(t.dataset.eq(ds).sum()), **row))
        for panel, ds in PANELS.items():
            out.append(dict(method=name, dataset=f"mean_{panel}",
                            **m.loc[m.index.intersection(ds)].mean()))
    return pd.DataFrame(out)


def fullsup():
    t = read("results")
    t = t[t.protocol.eq("Pfull") & t.representation.eq("phi") & t.alpha.isna()]
    g = t.groupby(["learner", "arm", "dataset"]).AUPRC
    out = (g.mean() * 100).rename("mean").to_frame()
    out["sd"] = g.std(ddof=1) * 100
    out["n_seeds"] = g.size()
    return out.reset_index()


def samegraph():
    f = read("results_rebuttal_inject_organic")
    f = f.assign(host=f.dataset.str.split("_inj").str[0],
                 realisation=f.dataset.str.extract(r"_(inj[a-z]*)\d+")[0])
    r = p0(read("results"))
    out = []
    for learner in ("xgb_graph", "rf_graph"):
        w = f[f.learner.eq(learner)].pivot_table(index=["host", "realisation", "dataset", "seed"],
                                                 columns="arm", values=["AUPRC", "AUROC", "RecK"])
        d = (w.xs("rose", axis=1, level=1) - w.xs("weight_only", axis=1, level=1)) * 100
        for (host, real), row in d.groupby(["host", "realisation"]).mean().iterrows():
            out.append(dict(learner=learner, task="injected", host=host, realisation=real, **row))
        o = r[r.learner.eq(learner)].pivot_table(index=["dataset", "seed"], columns="arm", values="AUPRC")
        for host, gain in ((o.rose - o.weight_only) * 100).groupby("dataset").mean().items():
            if host in set(f.host):
                out.append(dict(learner=learner, task="organic", host=host, AUPRC=gain))
    return pd.DataFrame(out)


def rose_blocks():
    b = read("results_rebuttal_rose_blocks")
    r = p0(read("results"))
    out = []
    for learner in ("xgb_graph", "rf_graph"):
        cw = r[r.learner.eq(learner) & r.arm.eq("weight_only")]
        for arm in ("rose_x", "rose_px", "rose_p2x"):
            cand = b[b.learner.eq(learner) & b.arm.eq(arm)]
            for metric in (("AUPRC", "AUROC", "RecK") if arm == "rose_x" else ("AUPRC",)):
                out += [dict(learner=learner, arm=arm, **x)
                        for x in panels(cand, cw, metric, which=("organic", "injected"))]
        # "Full" column: ROSE of the original campaign, paired in archive row order.
        full = r[r.learner.eq(learner) & r.arm.eq("rose")]
        out += [dict(learner=learner, arm="rose_full", **x)
                for x in panels(full, cw, sort=False, which=("organic", "injected"))]
    return pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (("matched_rf_adaptive", matched_rf_adaptive), ("rose_sym", rose_sym),
                     ("budget_grid", budget_grid), ("leaderboard", leaderboard),
                     ("fullsup", fullsup), ("samegraph", samegraph), ("rose_blocks", rose_blocks)):
        fn().to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")
        print(f"[appendix] {name}.csv")
