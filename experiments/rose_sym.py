"""ROSE with kernel noise on the normal class too (P0, XGBGraph + RFGraph, no tuning).

    python -m experiments.rose_sym

Writes to runs/rose_sym/; archived: results/results_rebuttal_rose_sym.
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import sys
from unittest.mock import patch

import numpy as np

from experiments import static_ablation as core

launcher, runners, plan = core.launcher, core.runners, core.plan
RESULTS = launcher.ROOT / "runs/rose_sym"
ARMS = {
    "rose_class_weight": "originals, positives weighted to parity",
    "rose_full": "ROSE: 60 noisy positives (noise on anomalies only)",
    "rose_sym_copy": "rose_full + 1 noisy copy per normal, normals w=0.5 (noise frac 75% pos / 50% neg)",
    "rose_sym_matched": "rose_full + 3 noisy copies per normal, normals w=0.25 (noise frac 75% both)",
    "rose_neg_only": "positives weighted x4, 3 noisy copies per normal w=0.25 (noise on normals only)",
}
for a, n in ARMS.items():
    runners.ARMS[a] = runners.Arm("identity", note=n)
ORDERS = [launcher.Order(f"rose_sym_{l}", p, plan.P0, plan.CORE,
                         tuple(launcher.Cell(l, a) for a in ARMS), note="quick")
          for p, l in enumerate(("xgb_graph", "rf_graph"), 1)]


def ros(X, y, target, seed, shrink):
    from imblearn.over_sampling import RandomOverSampler
    s = RandomOverSampler(sampling_strategy=target, random_state=seed, shrinkage=shrink)
    Xs, ys = s.fit_resample(X, y)
    return Xs[len(y):], ys[len(y):]


def augment(spec, X, y, node_ids):
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    audit = dict(requested=spec.arm, effective=spec.arm, fallback_reason=None)
    w = np.ones(len(y))
    if spec.arm == "rose_class_weight":
        w[y == 1] = n_neg / n_pos
        return X, y, w, audit
    parts_X, parts_y, parts_w = [X], [y], [w]
    if spec.arm != "rose_neg_only":  # identical positive draws to rose_full
        Xp, yp = ros(X, y, {1: n_neg}, spec.seed_value, 1.0)
        parts_X.append(Xp); parts_y.append(yp); parts_w.append(np.ones(len(yp)))
    else:
        w[y == 1] = n_neg / n_pos
    k = {"rose_full": 0, "rose_sym_copy": 1}.get(spec.arm, 3)
    if k:
        Xn, yn = ros(X, y, {0: n_neg * (k + 1)}, spec.seed_value + 7919, 1.0)
        assert (yn == 0).all()
        w[y == 0] = 1 / (k + 1)
        parts_X.append(Xn); parts_y.append(yn); parts_w.append(np.full(len(yn), 1 / (k + 1)))
    Xa, ya, wa = np.concatenate(parts_X), np.concatenate(parts_y), np.concatenate(parts_w)
    audit.update(pos_mass=float(wa[ya == 1].sum()), neg_mass=float(wa[ya == 0].sum()))
    return Xa.astype(np.float32), ya, wa, audit


def run_trial(spec, results):
    with patch.object(core, "augment", augment):
        return core.run_trial(spec, results)


if __name__ == "__main__":
    RESULTS.mkdir(parents=True, exist_ok=True)
    core.configure_output(RESULTS)
    specs = launcher.expand(ORDERS)
    launcher.build_caches(specs)
    done = {r["key"] for r in core.read_rows(RESULTS / "trials.csv")}
    trials = launcher.RowWriter(RESULTS / "trials.csv", launcher.TRIAL_COLUMNS)
    pending = [s for s in specs if s.key() not in done]
    print(f"{len(pending)} fits", flush=True)
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 24,
                             mp_context=mp.get_context("spawn")) as pool:
        futs = [pool.submit(run_trial, s, str(RESULTS)) for s in pending]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            if r["status"] == "ok":
                trials.write(r)
            else:
                print("FAIL", r["key"], r["error"], flush=True)
            if i % 100 == 0:
                print(i, flush=True)
    trials.close()
    print("done", flush=True)
