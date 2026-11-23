"""Static ROSE mechanism controls, P0; XGBGraph then RFGraph, no tuning."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import inspect
import json
import multiprocessing as mp
from pathlib import Path
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from unittest.mock import patch

import numpy as np

from experiments import static_ablation as core

launcher, runners, plan = core.launcher, core.runners, core.plan
DEFAULT_RESULTS = launcher.ROOT / "runs/rose_ablation"
ARMS = ("rose_control_none", "rose_class_weight", "rose_matched_weight",
        "rose_matched_ros", "rose_fixed_noise", "rose_full")
DESCRIPTIONS = dict(zip(ARMS, (
    "Original rows, unit weights",
    "Original rows, uniform positive class weight to parity",
    "Original rows, exact 1 + multiplicity from ROSE's random source draws",
    "Exact copies of the same sources (historical ROS)",
    "First ROSE perturbation of each source repeated for its later copies",
    "Independent perturbations at every copy (historical ROSE, shrinkage=1)",
)))
CONTRASTS = (
    (ARMS[1], ARMS[0], "class_mass"),
    (ARMS[2], ARMS[1], "random_allocation"),
    (ARMS[3], ARMS[2], "physical_duplication"),
    (ARMS[4], ARMS[3], "fixed_perturbation"),
    (ARMS[5], ARMS[4], "perturbation_diversity"),
    (ARMS[5], ARMS[3], "total_perturbation"),
    (ARMS[5], ARMS[1], "full_vs_class_weight"),
    (ARMS[5], ARMS[0], "full_vs_none"),
)
for arm in ARMS:
    runners.ARMS[arm] = runners.Arm("identity", note=DESCRIPTIONS[arm])
ORDERS = [launcher.Order(
    f"rose_mechanisms_{learner}", priority, plan.P0, plan.CORE,
    tuple(launcher.Cell(learner, arm) for arm in ARMS),
    note="Mass, random allocation, physical copies, perturbation and diversity; no tuning",
) for priority, learner in enumerate(("xgb_graph", "rf_graph"), 1)]


def augment(spec, X, y, node_ids):
    from imblearn.over_sampling import RandomOverSampler
    from samplers.smote import ROSE_SHRINKAGE

    if ROSE_SHRINKAGE != 1.0:
        raise ValueError("This experiment freezes the historical shrinkage at 1.0")
    if spec.arm not in ARMS:
        raise ValueError(spec.arm)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    d = max(0, n_neg - n_pos) if n_pos else 0
    weights = np.ones(len(y), dtype=np.float64)
    # Binary P0: both samplers draw the same source indices before drawing noise.
    noisy = spec.arm in ARMS[4:]
    if d:
        sampler = RandomOverSampler(sampling_strategy={1: n_neg},
            random_state=spec.seed_value, shrinkage=1.0 if noisy else None)
        sampled_X, sampled_y = sampler.fit_resample(X, y)
        sources = sampler.sample_indices_[len(y):]
    else:
        sampled_X, sampled_y = X, y
        sources = np.empty(0, dtype=np.int64)
    counts = np.bincount(sources, minlength=len(y))
    audit = dict(
        mechanism=DESCRIPTIONS[spec.arm], requested=spec.arm, effective=spec.arm,
        fallback_reason=None, d=d, source_node_ids=node_ids[sources].tolist(),
        source_sha256=core.digest(node_ids[sources]), copy_counts=counts.tolist(),
        n_distinct_sources=int(np.count_nonzero(counts)), shrinkage=1.0,
        allocation="random with replacement, imblearn RandomOverSampler",
        pos_weight_mode="matched_counts" if spec.arm == ARMS[2] else
                        "class_balanced" if spec.arm == ARMS[1] else "unit",
    )
    if spec.arm == ARMS[0]:
        return X, y, weights, audit
    if spec.arm == ARMS[1]:
        weights[y == 1] = max(1., n_neg / max(n_pos, 1))
        return X, y, weights, audit
    if spec.arm == ARMS[2]:
        return X, y, weights + counts, audit
    if not d:
        audit.update(effective=ARMS[0], fallback_reason="no_seed_or_no_rows_needed")
        return X, y, weights, audit
    if noisy:
        fresh = sampled_X[len(y):]
        audit["fresh_rows_sha256"] = core.digest(fresh)
        h = (4 / ((X.shape[1] + 2) * len(X))) ** (1 / (X.shape[1] + 4))
        audit["smoothing_constant"] = float(h)
        audit["mean_kernel_sd"] = float((h * X[y == 1].std(axis=0)).mean())
        if spec.arm == ARMS[4]:
            _, first, inverse = np.unique(sources, return_index=True, return_inverse=True)
            new = fresh[first[inverse]]
            sampled_X = np.concatenate([X, new])
            audit["n_noise_draws_used"] = len(first)
        else:
            new = fresh
            audit["n_noise_draws_used"] = len(fresh)
        audit["mean_perturbation_l2"] = float(np.linalg.norm(new - X[sources], axis=1).mean())
    audit["added_rows_sha256"] = core.digest(sampled_X[len(y):])
    return sampled_X, sampled_y, np.ones(len(sampled_y)), audit


def run_trial(spec, results):
    # Reuse the validated fitter without editing the sealed SFFS campaign or
    # persisting a monkeypatch into subsequent calls in this worker.
    with patch.object(core, "augment", augment):
        return core.run_trial(spec, results)


def summarize(results):
    import pandas as pd
    rows = core.read_rows(results / "trials.csv")
    if rows:
        f = pd.DataFrame(rows)
        f["AUPRC"] = f.AUPRC.astype(float)
        f.groupby(["learner", "arm", "dataset"]).agg(
            AUPRC=("AUPRC", "mean"), n_seeds=("seed", "count")).reset_index().to_csv(
                results / "summary.csv", index=False)
        pairs = []
        for high, low, mechanism in CONTRASTS:
            joined = f[f.arm.eq(high)].merge(f[f.arm.eq(low)],
                on=["learner", "dataset", "seed"], suffixes=("_high", "_low"), validate="one_to_one")
            assert joined.split_key_high.eq(joined.split_key_low).all()
            for r in joined.itertuples():
                pairs.append(dict(learner=r.learner, dataset=r.dataset, seed=int(r.seed),
                    mechanism=mechanism, high=high, low=low, delta_AUPRC=r.AUPRC_high-r.AUPRC_low))
        if pairs:
            p = pd.DataFrame(pairs)
            p.to_csv(results / "paired.csv", index=False)
            d = p.groupby(["learner", "mechanism", "dataset"]).agg(
                delta_AUPRC=("delta_AUPRC", "mean"), n_pairs=("seed", "count")).reset_index()
            d.to_csv(results / "paired_by_dataset.csv", index=False)
            d["panel"] = np.where(d.dataset.isin(plan.ORGANIC), "organic", "injected")
            s = d.groupby(["learner", "mechanism", "panel"]).agg(
                delta_AUPRC=("delta_AUPRC", "mean"), n_datasets=("dataset", "count"),
                min_seed_pairs=("n_pairs", "min")).reset_index()
            s["complete"] = (s.min_seed_pairs == 10) & (
                s.n_datasets == s.panel.map({"organic": 8, "injected": 9}))
            s.to_csv(results / "paired_summary.csv", index=False)
    core.write_json(results / "status.json", dict(planned=len(launcher.expand(ORDERS)),
        successful=len(rows), failures=len(core.read_rows(results / "failures.csv")), updated=time.time()))


def validate_splits(specs):
    unique = {s.split_key(): s for s in specs}
    for s in unique.values():
        with np.load(launcher.split_path(s)) as sp:
            tr, va, te = [sp[k] for k in ("train_mask", "val_mask", "test_mask")]
            assert not ((tr & va) | (tr & te) | (va & te)).any()
            assert np.array_equal(np.flatnonzero(te), sp["test_node_ids"])
            labels = runners._meta(s.ds_file)["labels"]
            assert (labels[tr] == 1).sum() == 20 and (labels[tr] == 0).sum() == 80
    print(f"[invariants] {len(unique)} P0 partitions verified", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dataset", choices=plan.CORE)
    parser.add_argument("--learner", choices=("xgb_graph", "rf_graph"))
    parser.add_argument("--seeds")
    parser.add_argument("--census", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    specs = launcher.expand(ORDERS)
    if args.dataset:
        specs = [s for s in specs if s.dataset == args.dataset]
    if args.learner:
        specs = [s for s in specs if s.learner == args.learner]
    if args.seeds:
        seeds = {int(x) for x in args.seeds.split(",")}
        if not seeds <= set(range(10)):
            parser.error("seeds must be in 0..9")
        specs = [s for s in specs if s.seed in seeds]
    if args.census:
        print(json.dumps(dict(fits=len(specs), arms=DESCRIPTIONS, contrasts=CONTRASTS), indent=2))
        return
    results = args.results.resolve()
    if results.is_relative_to(launcher.ROOT / "results") or results == core.DEFAULT_RESULTS.resolve():
        parser.error("Choose a dedicated ROSE results directory outside results/")
    results.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [sys.executable, "-u", "-m", "experiments.rose_ablation",
                   *[a for a in sys.argv[1:] if a != "--detach"]]
        with (results / "run.log").open("a") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True, cwd=launcher.ROOT)
        print(f"Started supervisor PID {child.pid}; log: {results / 'run.log'}")
        return
    with (results / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another campaign is writing to this directory")
        if args.analyze:
            summarize(results)
            return
        from imblearn.over_sampling import RandomOverSampler
        files = [Path(__file__).resolve(), Path(core.__file__).resolve(),
                 launcher.ROOT / "engine/runners.py", launcher.ROOT / "engine/launcher.py",
                 launcher.ROOT / "engine/plan.py", launcher.ROOT / "samplers/smote.py"]
        design = dict(arms=DESCRIPTIONS, contrasts=CONTRASTS, orders=[asdict(o) for o in ORDERS],
            learner_params={name: core.stable_params(runners.make_row_learner(name, launcher.SEED0))
                            for name in ("xgb_graph", "rf_graph")},
            environment=runners.env_manifest(),
            sampler_source_sha256=hashlib.sha256(inspect.getsource(RandomOverSampler).encode()).hexdigest(),
            code_sha256={str(p.relative_to(launcher.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in files})
        manifest = results / "DESIGN.json"
        if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError("Design/code/environment changed; use a fresh results directory")
        core.write_json(manifest, design)
        core.write_json(results / "INVOCATION.json", dict(argv=sys.argv, pid=os.getpid(), time=time.time()))
        (results / "run.pid").write_text(f"{os.getpid()}\n")
        core.configure_output(results)
        launcher.build_caches(specs)
        validate_splits(specs)
        done = {r["key"] for name in ("trials.csv", "failures.csv") for r in core.read_rows(results / name)}
        trials = launcher.RowWriter(results / "trials.csv", launcher.TRIAL_COLUMNS)
        failures = launcher.RowWriter(results / "failures.csv", launcher.FAILURE_COLUMNS)
        try:
            for learner in ("xgb_graph", "rf_graph"):
                pending = [s for s in specs if s.learner == learner and s.key() not in done]
                if not pending:
                    continue
                print(f"[phase] {learner}: {len(pending)} pending fits", flush=True)
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
                    futures = [pool.submit(run_trial, s, str(results)) for s in pending]
                    for i, future in enumerate(as_completed(futures), 1):
                        row = future.result()
                        if row["status"] == "ok":
                            trials.write(row)
                            print(f"[{i}/{len(pending)}] ok {row['key']} AUPRC={row['AUPRC']:.5f}", flush=True)
                        else:
                            failures.write(row)
                            p = results / "audits" / f"{row['key']}.error.txt"
                            p.parent.mkdir(parents=True, exist_ok=True)
                            p.write_text(row["traceback"])
                            print(f"[{i}/{len(pending)}] FAIL {row['key']}: {row['error']}", flush=True)
                        if i % 25 == 0:
                            summarize(results)
                summarize(results)
        finally:
            trials.close()
            failures.close()
        summarize(results)
        print(f"[done] {results}", flush=True)


if __name__ == "__main__":
    main()
