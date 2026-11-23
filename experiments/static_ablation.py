"""Paired static A--E ablation; XGBGraph completes before RFGraph starts.

Uses the published P0 masks, feature caches and learner factories. No GODM.
New results are kept separate from the published campaign.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import numpy as np

from engine import launcher, plan, runners

DEFAULT_RESULTS = launcher.ROOT / "runs/static_ablation"
ARMS = ("static_a_none", "static_b_weight", "static_c_duplicate",
        "static_d_fixed_view", "static_e_fresh_views")
DESCRIPTIONS = dict(zip(ARMS, (
    "Original rows, unit weights",
    "Original rows, exact weight 1 + per-anchor copy count",
    "Canonical rows duplicated with the exact island anchor schedule",
    "First island view of each anchor repeated according to the same schedule",
    "Independent island views, same anchor schedule and first views as D",
)))
for arm in ARMS:
    runners.ARMS[arm] = runners.Arm(
        "identity", needs_csr=arm in ARMS[3:], note=DESCRIPTIONS[arm])

ORDERS = [launcher.Order(
    f"static_ablation_{learner}", priority, plan.P0, plan.CORE,
    tuple(launcher.Cell(learner, arm) for arm in ARMS),
    note="Paired A--E: exact copy counts, static contexts, no extra class weight",
) for priority, learner in enumerate(("xgb_graph", "rf_graph"), 1)]


def digest(array):
    a = np.ascontiguousarray(array)
    return hashlib.sha256(a.tobytes()).hexdigest()


def stable_params(model):
    # repr(function) includes a process-specific memory address, which would
    # incorrectly reject a resume despite identical learner configuration.
    return {k: f"{v.__module__}.{v.__qualname__}" if callable(v) else repr(v)
            for k, v in model.get_params().items()}


def copy_schedule(y):
    """Row indices, matching the historical cyclic SFFS root schedule exactly."""
    positive = np.flatnonzero(y == 1)
    d = max(0, int((y == 0).sum()) - len(positive))
    return positive[np.arange(d) % len(positive)] if len(positive) else positive


def augment(spec, X, y, node_ids):
    copies = copy_schedule(y)
    counts = np.bincount(copies, minlength=len(y))
    weights = np.ones(len(y), dtype=np.float64)
    audit = dict(
        mechanism=DESCRIPTIONS[spec.arm], source_node_ids=node_ids[copies].tolist(),
        source_sha256=digest(node_ids[copies]), copy_counts=counts.tolist(),
        requested=spec.arm, effective=spec.arm, fallback_reason=None,
        d=len(copies), burn_B=runners.BURN_B, burn_p=runners.BURN_P,
        loss_nodes="original labelled rows plus island roots only",
    )
    if spec.arm == ARMS[0]:
        return X, y, weights, audit
    if spec.arm == ARMS[1]:
        return X, y, weights + counts, audit
    if not len(copies):
        audit.update(effective=ARMS[0], fallback_reason="no_seed_or_zero_d")
        return X, y, weights, audit
    if spec.arm == ARMS[2]:
        new = X[copies]
    elif spec.arm in ARMS[3:]:
        # Generate the identical full historical sequence for D and E. D keeps
        # the first view per source; later draws are discarded, not re-seeded.
        all_X, _, island_audit = runners._sffs_island_rows(
            spec, X, y, node_ids, int((y == 0).sum()), len(copies))
        fresh = all_X[len(y):]
        audit.update(island_audit)
        audit["fresh_views_sha256"] = digest(fresh)
        if spec.arm == ARMS[3]:
            _, first, inverse = np.unique(copies, return_index=True, return_inverse=True)
            new = fresh[first[inverse]]
            audit["distinct_view_draws_used"] = len(first)
        else:
            new = fresh
            audit["distinct_view_draws_used"] = len(copies)
        raw_width = X.shape[1] // 3
        if not np.array_equal(new[:, :raw_width], X[copies, :raw_width]):
            raise AssertionError("Island views must preserve each source's raw features")
        audit["mean_context_l2_shift"] = float(np.linalg.norm(
            new[:, raw_width:] - X[copies, raw_width:], axis=1).mean())
    else:
        raise ValueError(spec.arm)
    audit["added_rows_sha256"] = digest(new)
    return (np.concatenate([X, new]), np.r_[y, np.ones(len(new), dtype=y.dtype)],
            np.ones(len(y) + len(new), dtype=np.float64), audit)


def configure_output(results):
    path = Path(results)
    launcher.RESULTS_DIR = path


def run_trial(spec, results):
    configure_output(results)
    start = time.monotonic()
    try:
        meta = runners._meta(spec.ds_file)
        labels = meta["labels"].astype(np.int64)
        with np.load(launcher.split_path(spec)) as split:
            train = np.flatnonzero(split["train_mask"])
            val = np.flatnonzero(split["val_mask"])
            test = split["test_node_ids"].copy()
        phi = runners._phi(spec.ds_file, "phi")
        X, y = np.asarray(phi[train], dtype=np.float32), labels[train]
        t0 = time.monotonic()
        Xa, ya, weights, audit = augment(spec, X, y, train)
        gen_time = time.monotonic() - t0
        model = runners.make_row_learner(spec.learner, spec.seed_value)
        t0 = time.monotonic()
        model.fit(Xa, ya, sample_weight=weights)
        fit_time = time.monotonic() - t0
        scores = model.predict_proba(np.asarray(phi[test], dtype=np.float32))[:, 1]
        metrics = launcher.eval_scores(labels[test], scores)
        val_scores = model.predict_proba(np.asarray(phi[val], dtype=np.float32))[:, 1]
        metrics.update({f"val_{k}": v for k, v in
                        launcher.eval_scores(labels[val], val_scores).items()})
        audit.update(
            train_sha256=digest(train), val_sha256=digest(val), test_sha256=digest(test),
            n_train_pos=int((y == 1).sum()), n_train_neg=int((y == 0).sum()),
            rows_added=len(ya) - len(y), total_weight_post=float(weights.sum()),
            positive_weight_mass=float(weights[ya == 1].sum()),
            negative_weight_mass=float(weights[ya == 0].sum()),
            resolved_learner=runners._params(model), gen_time=gen_time, fit_time=fit_time,
        )
        launcher.save_predictions(spec, scores)
        launcher.save_audit(spec, audit)
        return dict(
            **asdict(spec), key=spec.key(), status="ok", seed_value=spec.seed_value,
            **metrics, n_train_pos=audit["n_train_pos"], n_train_neg=audit["n_train_neg"],
            rows_added=audit["rows_added"], rows_removed=0,
            effective_method=audit["effective"], fallback_reason=audit["fallback_reason"],
            total_weight_post=audit["total_weight_post"], split_key=spec.split_key(),
            gen_time=gen_time, fit_time=fit_time, total_time=time.monotonic() - start,
        )
    except Exception as exc:
        return dict(**asdict(spec), key=spec.key(), status="failed",
                    error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def summarize(results):
    """Paired seed differences; equal dataset weights within each panel."""
    rows = read_rows(results / "trials.csv")
    indexed = {(r["learner"], r["dataset"], r["seed"], r["arm"]): r for r in rows}
    paired = []
    for learner in ("xgb_graph", "rf_graph"):
        for low, high in zip(ARMS[:-1], ARMS[1:]):
            for ds in plan.CORE:
                for seed in range(10):
                    a = indexed.get((learner, ds, str(seed), low))
                    b = indexed.get((learner, ds, str(seed), high))
                    if a is None or b is None:
                        continue
                    if a["split_key"] != b["split_key"]:
                        raise AssertionError("Unpaired partitions")
                    paired.append(dict(learner=learner, dataset=ds, seed=seed,
                                       contrast=f"{high} - {low}",
                                       delta_AUPRC=float(b["AUPRC"]) - float(a["AUPRC"])))
    import pandas as pd
    if paired:
        frame = pd.DataFrame(paired)
        frame.to_csv(results / "paired.csv", index=False)
        per_ds = frame.groupby(["learner", "contrast", "dataset"]).agg(
            delta_AUPRC=("delta_AUPRC", "mean"), n_pairs=("seed", "count")).reset_index()
        per_ds.to_csv(results / "paired_by_dataset.csv", index=False)
        per_ds["panel"] = np.where(per_ds.dataset.isin(plan.ORGANIC), "organic", "injected")
        summary = per_ds.groupby(["learner", "contrast", "panel"]).agg(
            delta_AUPRC=("delta_AUPRC", "mean"), n_datasets=("dataset", "count"),
            min_seed_pairs=("n_pairs", "min")).reset_index()
        summary["complete"] = (summary.min_seed_pairs == 10) & (
            summary.n_datasets == summary.panel.map({"organic": 8, "injected": 9}))
        summary.to_csv(results / "paired_summary.csv", index=False)
    if rows:
        frame = pd.DataFrame(rows)
        frame["AUPRC"] = frame.AUPRC.astype(float)
        frame.groupby(["learner", "arm", "dataset"]).agg(
            AUPRC=("AUPRC", "mean"), n_seeds=("seed", "count")).reset_index().to_csv(
                results / "summary.csv", index=False)
    write_json(results / "status.json", dict(
        planned=len(launcher.expand(ORDERS)), successful=len(rows),
        failures=len(read_rows(results / "failures.csv")), updated=time.time()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--dataset", choices=plan.CORE)
    parser.add_argument("--seeds", help="Comma-separated trial ids, 0..9")
    parser.add_argument("--learner", choices=("xgb_graph", "rf_graph"))
    parser.add_argument("--census", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    specs = launcher.expand(ORDERS)
    if args.dataset:
        specs = [s for s in specs if s.dataset == args.dataset]
    if args.learner:
        specs = [s for s in specs if s.learner == args.learner]
    if args.seeds:
        wanted = {int(s) for s in args.seeds.split(",")}
        if not wanted <= set(range(10)):
            parser.error("seeds must be in 0..9")
        specs = [s for s in specs if s.seed in wanted]
    if args.census:
        print(json.dumps(dict(fits=len(specs), arms=DESCRIPTIONS,
                              learners=sorted({s.learner for s in specs}),
                              datasets=len({s.dataset for s in specs}),
                              seeds=sorted({s.seed for s in specs})), indent=2))
        return
    results = args.results.resolve()
    if results.is_relative_to(launcher.ROOT / "results"):
        parser.error("results/ holds the archived campaigns; choose another directory")
    results.mkdir(parents=True, exist_ok=True)
    if args.detach:
        command = [sys.executable, "-u", "-m", "experiments.static_ablation",
                   *[a for a in sys.argv[1:] if a != "--detach"]]
        with (results / "run.log").open("a") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True,
                                     cwd=launcher.ROOT)
        print(f"Started supervisor PID {child.pid}; log: {results / 'run.log'}")
        return
    with (results / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another campaign is writing to this results directory")
        configure_output(results)
        if args.analyze:
            summarize(results)
            return
        code_files = [Path(__file__).resolve(), launcher.ROOT / "engine/runners.py",
                      launcher.ROOT / "engine/launcher.py", launcher.ROOT / "engine/plan.py",
                      launcher.ROOT / "samplers/sffs.py",
                      launcher.ROOT / "samplers/base.py"]
        design = dict(
            arms=DESCRIPTIONS, orders=[asdict(o) for o in ORDERS],
            learner_params={n: stable_params(runners.make_row_learner(n, launcher.SEED0))
                            for n in ("xgb_graph", "rf_graph")},
            environment=runners.env_manifest(),
            code_sha256={str(p.relative_to(launcher.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in code_files},
        )
        manifest = results / "DESIGN.json"
        if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(design)):
            raise RuntimeError("Design/code/environment changed; use a fresh results directory")
        write_json(manifest, design)
        (results / "run.pid").write_text(str(os.getpid()) + "\n")
        write_json(results / "INVOCATION.json", dict(argv=sys.argv, pid=os.getpid(), time=time.time()))
        launcher.build_caches(specs)
        launcher._check_invariants(specs)
        done = {r["key"] for name in ("trials.csv", "failures.csv")
                for r in read_rows(results / name)}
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
                    from concurrent.futures import as_completed
                    for i, future in enumerate(as_completed(futures), 1):
                        row = future.result()
                        if row["status"] == "ok":
                            trials.write(row)
                            print(f"[{i}/{len(pending)}] ok {row['key']} AUPRC={row['AUPRC']:.5f}", flush=True)
                        else:
                            failures.write(row)
                            error_path = results / "audits" / f"{row['key']}.error.txt"
                            error_path.parent.mkdir(parents=True, exist_ok=True)
                            error_path.write_text(row["traceback"])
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
