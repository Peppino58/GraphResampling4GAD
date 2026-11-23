"""Shared execution engine — knows HOW to run trials, never WHICH.

An experiment script (experiments/*.py) declares `Order`s and calls `main`;
this module turns them into trials and executes them. The split of
responsibilities is:

    engine/plan.py      the vocabulary — panels, protocols, (learner, arm) cells
    engine/launcher.py  the engine     — expansion, splits, caches, resume,
                                         storage, manifest, scheduler   (here)
    engine/runners.py   the methods    — arms (samplers), learners, detectors

Nothing here declares an experimental matrix.

Frozen evaluation protocol
-----------------------------------------
All protocols are TRANSDUCTIVE: every method sees the whole graph structure and
all attributes; only labels are hidden. For each (dataset, protocol, budget,
seed) the label masks are drawn ONCE and shared by every learner and every
augmentation arm, so paired methods receive exactly the same labels.

  P0/Pk (`kind="limited"`) — GADBench semi-supervised protocol, resampled by us
  so that the budget can vary. Per (dataset, seed) one permutation of the
  evaluable anomalies and one of the evaluable normals are drawn, then

      train = pos[:k]                 + neg[:TRAIN_NEG]
      val   = pos[K_MAX:K_MAX+VAL_POS] + neg[TRAIN_NEG:TRAIN_NEG+VAL_NEG]
      test  = evaluable \\ pos[:RESERVE_POS] \\ neg[:RESERVE_NEG]

  Two invariants make the budget curve honest, and `--check_invariants` asserts
  both. (1) train labels are NESTED: k=5 ⊂ k=10 ⊂ k=20 ⊂ k=50, so a larger
  budget only ever adds labels. (2) val and test are drawn from a reservoir
  sized for the LARGEST budget, hence byte-identical across every k — without
  that, the test base rate would shrink as k grows and AUPRC would fall for
  purely arithmetic reasons. P0 is exactly this protocol at k=20, which is what
  lets the analysis reuse it as the k=20 point of Pk.

  Pfull (`kind="official_full"`) — standard supervised learning on the official
  GADBench masks, columns 0..9 (column = trial). Its test set differs from
  P0/Pk by construction, so Pfull is analysed on its own and never pooled.

Design rules enforced here
--------------------------
  - Φ is cached per (dataset, representation); synthetic rows never touch the
    val/test side of Φ. A rerun is a tree fit, not a re-encode.
  - Masks are built ONCE into `cache/splits/` and *installed* into the graph for
    the detector lane — both lanes read the same file, so they cannot drift.
  - Split cache keys are (dataset, kind, k_pos, n_neg, seed) ONLY — never the
    order, learner or arm — which is what makes arms paired by construction.
  - One tidy row + one audit record per trial; a key already in trials.csv (or
    failures.csv, unless --retry_failed) is skipped, so runs are restartable.
"""

from __future__ import annotations

# Set BEFORE numpy/xgboost import (also runs in spawned workers, which re-import
# this module before unpickling TrialSpecs).
import os
# Conservative row-pool defaults. Both values are environment-driven because
# spawned workers re-import this module and must agree with the parent.
THREADS_PER_FIT = int(os.environ.get("GGDA_THREADS_PER_FIT", 4))
DEFAULT_WORKERS = int(os.environ.get("GGDA_WORKERS", 12))
DEFAULT_GRAPH_WORKERS = int(os.environ.get("GGDA_GRAPH_WORKERS", 1))
os.environ.setdefault("OMP_NUM_THREADS", str(THREADS_PER_FIT))
os.environ.setdefault("MKL_NUM_THREADS", str(THREADS_PER_FIT))

import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GGDA_DATA_DIR", "data")).expanduser()   # prepared graphs
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR
CACHE_DIR = ROOT / "cache"      # splits/phi/csr — always shared, so pairing holds
# New trials go to runs/<experiment>/ (each experiment script sets the default)
# or to GGDA_RESULTS_DIR; results/ holds the archived campaigns of the paper.
RESULTS_DIR = Path(os.environ.get("GGDA_RESULTS_DIR", "runs/default")).expanduser()
if not RESULTS_DIR.is_absolute():
    RESULTS_DIR = ROOT / RESULTS_DIR

SEED0 = 3407            # seed_value = SEED0 + 10 * trial (repo convention)
SPLIT_SALT = 0x5A11     # keeps mask draws independent of any other seeded stream

# Frozen limited-label policy of P0/Pk. K_MAX is the largest train budget the
# reservoir supports: raising it invalidates every cached split, which is why it
# is a protocol constant and not an order-level knob.
TRAIN_NEG = 80
VAL_POS, VAL_NEG = 20, 80
K_MAX = 50
RESERVE_POS = K_MAX + VAL_POS       # 70 anomalies withheld from test, on every k
RESERVE_NEG = TRAIN_NEG + VAL_NEG   # 160 normals withheld from test, on every k

OFFICIAL_TRIALS = 10    # GADBench mask columns 0..9 back Pfull


# ---------------------------------------------------------------------------
# 1. Vocabulary — the types the plan is written in
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Cell:
    """One (learner, arm) pair. The plan lists cells; it never takes a product
    of learners and arms, because the studied matrix is not rectangular."""
    learner: str
    arm: str = "none"


@dataclass(frozen=True)
class Protocol:
    name: str
    kind: str                             # "limited" | "official_full"
    budgets: tuple[int | None, ...] = (None,)   # k_pos values
    n_neg: int | None = None                    # revealed normals (limited only)
    note: str = ""


@dataclass(frozen=True)
class Order:
    """One campaign line: run these cells, on these datasets, under this
    protocol, for these seeds. This is the entire unit of planning."""
    name: str
    priority: int                         # 1 = run first
    protocol: Protocol
    datasets: tuple[str, ...]
    cells: tuple[Cell, ...]
    seeds: tuple[int, ...] = tuple(range(10))
    alpha: float | None = None            # sampler dose; None = the 1:1 d-rule
    representation: str = "phi"           # "phi" | "raw"
    save_predictions: bool = True
    evaluation_scope: str = "test"        # "test" | "validation_only"
    note: str = ""

    def size(self) -> int:
        return (len(self.datasets) * len(self.cells)
                * len(self.protocol.budgets) * len(self.seeds))


@dataclass(frozen=True)
class TrialSpec:
    """Unit of work and identity of every result row."""
    order: str
    priority: int
    protocol: str
    protocol_kind: str
    dataset: str
    learner: str
    arm: str
    k_pos: int | None
    n_neg: int | None
    seed: int
    alpha: float | None = None
    pos_weight: str = "none"
    representation: str = "phi"
    save_predictions: bool = True
    evaluation_scope: str = "test"

    def key(self) -> str:
        parts = [self.protocol, self.dataset, self.learner, self.arm,
                 f"k{self.k_pos}", f"a{self.alpha}", self.representation,
                 f"s{self.seed}"]
        # Preserve all historical test keys. Validation-only discovery gets a
        # distinct suffix, so it can safely share one tidy result archive with
        # the later sealed confirmation.
        if self.evaluation_scope != "test":
            parts.append(self.evaluation_scope)
        return "__".join(str(p) for p in parts)

    def split_key(self) -> str:
        """Shared by every order/learner/arm at the same labels — this is the
        mechanism that makes contrasts paired."""
        return (f"{_san(self.ds_file)}__{self.protocol_kind}"
                f"__k{self.k_pos}__n{self.n_neg}__s{self.seed}")

    @property
    def seed_value(self) -> int:
        return SEED0 + 10 * self.seed

    @property
    def ds_file(self) -> str:
        return DS_FILE.get(self.dataset, self.dataset)


# launcher name -> file under datasets/ (identity when absent)
DS_FILE = {"amazon_photo": "amazon-photo", "amazon_computers": "amazon-computers",
           "coauthor_cs": "coauthor-cs", "cityreviews": "city-reviews"}


def expand(orders: list[Order]) -> list[TrialSpec]:
    """Cartesian expansion of each order. `pos_weight` is not a plan choice: it
    is read from the arm registry, so no arm can silently pick up a second
    imbalance correction on top of the rows it already added."""
    from engine import runners

    specs: list[TrialSpec] = []
    for order in orders:
        if order.evaluation_scope not in ("test", "validation_only"):
            raise ValueError(
                f"{order.name}: unknown evaluation_scope "
                f"{order.evaluation_scope!r}"
            )
        if order.evaluation_scope == "validation_only" and order.save_predictions:
            raise ValueError(
                f"{order.name}: validation-only orders cannot save test predictions"
            )
        for ds in order.datasets:
            for cell in order.cells:
                arm = runners.arm_spec(cell.arm)
                for k in order.protocol.budgets:
                    for seed in order.seeds:
                        specs.append(TrialSpec(
                            order=order.name, priority=order.priority,
                            protocol=order.protocol.name,
                            protocol_kind=order.protocol.kind,
                            dataset=ds, learner=cell.learner, arm=cell.arm,
                            k_pos=k, n_neg=order.protocol.n_neg, seed=seed,
                            alpha=order.alpha if arm.takes_alpha else None,
                            pos_weight=arm.pos_weight,
                            representation=order.representation,
                            save_predictions=order.save_predictions,
                            evaluation_scope=order.evaluation_scope))
    dupes = [k for k, n in Counter(s.key() for s in specs).items() if n > 1]
    assert not dupes, f"duplicate trial keys: {dupes[:5]}"
    return sorted(specs, key=lambda s: (s.priority, s.order, s.key()))


def runnable(specs: list[TrialSpec]) -> tuple[list[TrialSpec], Counter]:
    """Partition runnable specs from missing implementations for validation."""
    from engine import runners

    ready, blocked = [], Counter()
    for s in specs:
        reason = runners.blocked_reason(s)
        if reason:
            blocked[reason] += 1
        else:
            ready.append(s)
    return ready, blocked


# ---------------------------------------------------------------------------
# 2. Splits — the single source of truth for labels
# ---------------------------------------------------------------------------

def _san(name: str) -> str:
    return name.replace("/", "__")


def split_path(spec: TrialSpec) -> Path:
    return CACHE_DIR / "splits" / f"{spec.split_key()}.npz"


def evaluable_nodes(graph) -> np.ndarray:
    """Nodes eligible for train/val/test. `mark` (city-reviews, amazon) flags the
    labelled subset; without it every node is evaluable."""
    n = graph.num_nodes()
    if "mark" in graph.ndata:
        return graph.ndata["mark"].nonzero().squeeze(1).cpu().numpy()
    return np.arange(n)


def limited_masks(labels: np.ndarray, evaluable: np.ndarray, k_pos: int,
                  n_neg: int, seed_value: int) -> dict[str, np.ndarray]:
    """P0/Pk masks. Deterministic in (dataset, seed) alone: k only chooses a
    longer prefix of the same permutation, so budgets nest and val/test do not
    move. See the module docstring for why the reservoir exists."""
    rng = np.random.default_rng(np.random.SeedSequence([seed_value, SPLIT_SALT]))
    ev = np.asarray(evaluable)
    pos = rng.permutation(ev[labels[ev] == 1])
    neg = rng.permutation(ev[labels[ev] == 0])
    if len(pos) < RESERVE_POS or len(neg) < RESERVE_NEG:
        raise ValueError(f"reservoir needs {RESERVE_POS} anomalies / {RESERVE_NEG} "
                         f"normals, dataset has {len(pos)} / {len(neg)}")
    if k_pos > K_MAX:
        raise ValueError(f"k_pos={k_pos} exceeds the reservoir headroom K_MAX={K_MAX}")

    n_nodes = len(labels)
    train = np.concatenate([pos[:k_pos], neg[:n_neg]])
    val = np.concatenate([pos[K_MAX:RESERVE_POS], neg[TRAIN_NEG:RESERVE_NEG]])
    reserved = np.concatenate([pos[:RESERVE_POS], neg[:RESERVE_NEG]])
    test = np.setdiff1d(ev, reserved, assume_unique=False)

    def to_mask(idx):
        m = np.zeros(n_nodes, dtype=bool)
        m[idx] = True
        return m
    return {"train_mask": to_mask(train), "val_mask": to_mask(val),
            "test_mask": to_mask(test)}


def official_masks(meta, trial: int) -> dict[str, np.ndarray]:
    """Pfull — GADBench's own full-supervision masks, column = trial."""
    if trial >= OFFICIAL_TRIALS:
        raise ValueError(f"Pfull has {OFFICIAL_TRIALS} official columns, got trial {trial}")
    return {"train_mask": meta["official_train"][:, trial].astype(bool),
            "val_mask": meta["official_val"][:, trial].astype(bool),
            "test_mask": meta["official_test"][:, trial].astype(bool)}


def build_split(meta, spec: TrialSpec) -> dict[str, np.ndarray]:
    labels = meta["labels"]
    if spec.protocol_kind == "limited":
        masks = limited_masks(labels, meta["evaluable"], spec.k_pos,
                              spec.n_neg, spec.seed_value)
    elif spec.protocol_kind == "official_full":
        masks = official_masks(meta, spec.seed)
    else:
        raise ValueError(f"unknown protocol kind {spec.protocol_kind}")
    tr = masks["train_mask"]
    return {**masks,
            "test_node_ids": np.flatnonzero(masks["test_mask"]).astype(np.int64),
            "n_train_pos": int(labels[tr].sum()),
            "n_train_neg": int((labels[tr] == 0).sum())}


def install_split(data, spec: TrialSpec) -> np.lib.npyio.NpzFile:
    """Put the CACHED masks on the graph for the detector lane. Both lanes read
    this one file, so the row path and the graph path cannot disagree."""
    import torch

    data.graph = data._base_graph          # a sampler may have swapped the graph
    sp = np.load(split_path(spec))
    g = data.graph
    for name in ("train_mask", "val_mask", "test_mask"):
        g.ndata[name] = torch.from_numpy(sp[name].copy()).bool()
    # transductive: no partition/label distinction to make
    g.ndata["train_part_mask"] = g.ndata["train_mask"]
    g.ndata["val_part_mask"] = g.ndata["val_mask"]
    g.ndata["test_part_mask"] = g.ndata["test_mask"]
    return sp


# ---------------------------------------------------------------------------
# 3. Cache layer — Φ / raw / CSR / splits / generated rows
#    Built sequentially in the parent (needs torch+dgl+cuda); workers only ever
#    read numpy files.
# ---------------------------------------------------------------------------

def _atomic_save(path: Path, save_fn, *args, **arrays):
    """Write-then-rename: an interrupted build must never leave a truncated file
    that a resumed run would trust."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        save_fn(handle, *args, **arrays)
    tmp.replace(path)


def phi_path(ds_file, representation="phi") -> Path:
    return CACHE_DIR / "phi" / f"{_san(ds_file)}__{representation}.npy"


def meta_path(ds_file) -> Path:
    return CACHE_DIR / "phi" / f"{_san(ds_file)}__meta.npz"


def csr_path(ds_file) -> Path:
    return CACHE_DIR / "csr" / f"{_san(ds_file)}__csr.npz"


def embedding_path(spec: TrialSpec) -> Path:
    """Frozen-encoder H of one split: the encoder saw that split's train labels,
    so the cache is keyed like the split, plus the representation name."""
    return CACHE_DIR / "embeddings" / f"{spec.representation}__{spec.split_key()}.npy"


def gen_rows_path(spec: TrialSpec) -> Path:
    """Synthetic Φ rows of one generator run — keyed like the split plus the arm
    and dose, never on the learner, so XGB and RF share a generation."""
    return (CACHE_DIR / "generated"
            / f"{spec.arm}__{spec.split_key()}__a{spec.alpha}.npy")


def build_caches(specs: list[TrialSpec]) -> None:
    """Materialize every cache the scheduled specs need. Idempotent."""
    from engine import runners

    needs: dict[str, dict] = {}
    for s in specs:
        req = needs.setdefault(s.ds_file, {"raw": False, "csr": False,
                                           "phi_dn": False,
                                           "splits": {}, "generated": {},
                                           "embeddings": {}})
        req["raw"] |= s.representation == "raw"
        req["phi_dn"] |= s.representation == "phi_dn"
        if s.representation in runners.ENCODERS:
            req["embeddings"].setdefault(str(embedding_path(s)), s)
        req["csr"] |= runners.arm_spec(s.arm).needs_csr
        req["splits"].setdefault(s.split_key(), s)
        if runners.arm_spec(s.arm).generator:
            req["generated"].setdefault(str(gen_rows_path(s)), s)

    for ds_file, req in sorted(needs.items()):
        missing_splits = [s for k, s in req["splits"].items()
                          if not split_path(s).exists()]
        # an .error.json marker records a generator failure; delete it to retry
        missing_gen = [s for _, s in req["generated"].items()
                       if not gen_rows_path(s).exists()
                       and not gen_rows_path(s).with_suffix(".error.json").exists()]
        # an .error.json marker records an encoder failure; delete it to retry
        missing_emb = [s for _, s in req["embeddings"].items()
                       if not embedding_path(s).exists()
                       and not embedding_path(s).with_suffix(".error.json").exists()]
        want_meta = not meta_path(ds_file).exists()
        want_phi = not phi_path(ds_file).exists()
        want_raw = req["raw"] and not phi_path(ds_file, "raw").exists()
        want_csr = req["csr"] and not csr_path(ds_file).exists()
        want_dn = req["phi_dn"] and not phi_path(ds_file, "phi_dn").exists()
        if not (missing_splits or missing_gen or missing_emb or want_meta
                or want_phi or want_raw or want_csr or want_dn):
            continue
        print(f"[cache] {ds_file}: meta={want_meta} phi={want_phi} raw={want_raw} "
              f"csr={want_csr} splits={len(missing_splits)} gen={len(missing_gen)} "
              f"emb={len(missing_emb)}", flush=True)

        data = None
        if (want_meta or want_phi or want_raw or want_csr or want_dn or missing_gen
                or missing_emb):
            from engine.dataset import Dataset
            data = Dataset(ds_file)
            _build_dataset_cache(data, ds_file, want_meta, want_phi, want_raw, want_csr)
            if want_dn:
                _build_phi_dn(data.graph, ds_file)

        meta = np.load(meta_path(ds_file))
        for s in missing_splits:
            _atomic_save(split_path(s), np.savez_compressed, **build_split(meta, s))
        for s in missing_gen:
            runners.build_generated_rows(data, s)
        for s in missing_emb:       # after the splits: the encoder trains on one
            runners.build_encoder_embeddings(data, s)
        del data


def _build_phi_dn(graph, ds_file):
    """`phi_dn`: the cached Φ plus two explicit columns computed
    on the graph Φ was built from — the in-degree (the row count of the mean
    operator P: in-neighbours of the loaded graph, including the self-loop
    `engine.dataset.Dataset` adds to the injected supports) and the L2 norm of the raw
    feature row. Unscaled; the first columns are the cached Φ, byte for byte."""
    phi = np.load(phi_path(ds_file))
    extra = np.stack(
        [graph.in_degrees().cpu().numpy(),
         np.linalg.norm(graph.ndata["feature"].cpu().numpy().astype(np.float64),
                        axis=1)], axis=1).astype(np.float32)
    _atomic_save(phi_path(ds_file, "phi_dn"), np.save,
                 np.concatenate([phi, extra], axis=1))


def _build_dataset_cache(data, ds_file, want_meta, want_phi, want_raw, want_csr):
    import torch
    from models.gnn import GIN_noparam

    graph = data.graph
    if want_phi or want_raw:
        assert torch.cuda.is_available(), \
            "the published Φ representation requires CUDA"
        g = graph.to("cuda")            # device copy; the CPU graph stays pristine
        if want_phi:
            gin = GIN_noparam().to("cuda")      # num_layers=2, agg='mean', eps=-1
            with torch.no_grad():
                feat = gin(g).cpu().numpy().astype(np.float32)
            _atomic_save(phi_path(ds_file), np.save, feat)
        if want_raw:
            _atomic_save(phi_path(ds_file, "raw"), np.save,
                         g.ndata["feature"].cpu().numpy().astype(np.float32))
        del g
        torch.cuda.empty_cache()

    if want_meta:
        cols = graph.ndata["train_masks"].shape[1]
        assert cols >= OFFICIAL_TRIALS, f"{ds_file}: only {cols} official mask columns"
        _atomic_save(
            meta_path(ds_file), np.savez_compressed,
            labels=graph.ndata["label"].cpu().numpy().astype(np.int8),
            evaluable=evaluable_nodes(graph).astype(np.int64),
            n_nodes=graph.num_nodes(),
            official_train=graph.ndata["train_masks"][:, :OFFICIAL_TRIALS].cpu().numpy(),
            official_val=graph.ndata["val_masks"][:, :OFFICIAL_TRIALS].cpu().numpy(),
            official_test=graph.ndata["test_masks"][:, :OFFICIAL_TRIALS].cpu().numpy())

    if want_csr:
        import dgl
        g = graph if graph.is_homogeneous else dgl.to_homogeneous(graph)
        bidir = dgl.to_bidirected(g.cpu())
        b_indptr, b_indices, _ = (bidir.adj_tensors if hasattr(bidir, "adj_tensors")
                                  else bidir.adj_sparse)("csr")
        # aggregation neighbourhood = IN-neighbours (GINConv means over
        # predecessors) → CSC of the loaded graph, self-loops included
        a_indptr, a_indices, _ = (g.adj_tensors if hasattr(g, "adj_tensors")
                                  else g.adj_sparse)("csc")
        # uncompressed on purpose: workers np.load(mmap_mode='r') and share the OS
        # page cache instead of re-decompressing 42M-edge arrays
        _atomic_save(csr_path(ds_file), np.savez,
                     burn_indptr=b_indptr.numpy().astype(np.int64),
                     burn_indices=b_indices.numpy().astype(np.int32),
                     agg_indptr=a_indptr.numpy().astype(np.int64),
                     agg_indices=a_indices.numpy().astype(np.int32))


# ---------------------------------------------------------------------------
# 4. Storage + resume
# ---------------------------------------------------------------------------
# results/
#   trials.csv        one row per finished trial, flushed per trial
#   predictions/<key>.npz   test scores (node ids live once in the split cache)
#   audits/<key>.json       augmenter/detector audit + fallback record
#   failures.csv            trial key + exception (tracebacks in audits/)
#   MANIFEST.json           census + resolved configs + code hashes

TRIAL_COLUMNS = [
    "key", "status", "order", "priority", "protocol", "dataset", "learner", "arm",
    "k_pos", "n_neg", "alpha", "pos_weight", "representation", "seed", "seed_value",
    "evaluation_scope",
    "n_train_pos", "n_train_neg", "rows_added", "rows_removed", "effective_method",
    "fallback_reason", "total_weight_post", "AUROC", "AUPRC", "RecK", "Brier",
    "val_AUROC", "val_AUPRC", "val_RecK", "val_Brier", "split_key",
    "gen_time", "fit_time", "total_time",
]
FAILURE_COLUMNS = ["key", "order", "protocol", "dataset", "learner", "arm", "seed", "error"]


def eval_scores(y, p) -> dict:
    """BaseDetector.eval definitions, plus Brier for calibration."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    k = int(y.sum())
    return {
        "AUROC": float(roc_auc_score(y, p)) if 0 < k < len(y) else float("nan"),
        "AUPRC": float(average_precision_score(y, p)) if 0 < k < len(y) else float("nan"),
        "RecK": float(y[np.argsort(p)[-k:]].sum() / k) if k else float("nan"),
        "Brier": float(np.mean((p - y) ** 2)),
    }


def set_seed(seed: int = SEED0) -> None:
    """Seed every stochastic backend (python, numpy, torch, dgl)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def save_predictions(spec: TrialSpec, scores) -> None:
    """Scores only — the matching node ids are `test_node_ids` in the split
    cache, which every arm of the contrast shares."""
    if not spec.save_predictions:
        return
    _atomic_save(RESULTS_DIR / "predictions" / f"{spec.key()}.npz",
                 np.savez_compressed,
                 scores=np.asarray(scores, dtype=np.float32),
                 split_key=np.asarray(spec.split_key()))


def save_audit(spec: TrialSpec, audit: dict) -> None:
    path = RESULTS_DIR / "audits" / f"{spec.key()}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"key": spec.key(), **asdict(spec), **audit},
                              indent=1, sort_keys=True, default=str))
    tmp.replace(path)


class RowWriter:
    """Single-writer CSV append, flushed per trial so tier-1 orders are
    analysable while later tiers still run."""

    def __init__(self, path: Path, columns: list[str]):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        if not new:
            with path.open(newline="") as existing:
                header = next(csv.reader(existing), [])
            if header != columns:
                raise RuntimeError(
                    f"{path} uses a different result schema; preserve that archive "
                    "and choose a fresh GGDA_RESULTS_DIR"
                )
        self.handle = path.open("a", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=columns,
                                     extrasaction="ignore", restval="")
        if new:
            self.writer.writeheader()
            self.handle.flush()

    def write(self, row: dict):
        self.writer.writerow(row)
        self.handle.flush()

    def close(self):
        self.handle.close()


def done_keys(retry_failed: bool) -> set[str]:
    keys = set()
    for name, use in (("trials.csv", True), ("failures.csv", not retry_failed)):
        path = RESULTS_DIR / name
        if use and path.exists():
            with path.open() as handle:
                keys |= {row["key"] for row in csv.DictReader(handle)}
    return keys


def _file_sha(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def write_manifest(orders: list[Order], specs: list[TrialSpec]) -> None:
    """Write once per results directory and reject incompatible resumes."""
    from engine import runners

    path = RESULTS_DIR / "MANIFEST.json"
    import subprocess
    manifest = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_declared": len(specs),
        "census": {o.name: {"priority": o.priority, "protocol": o.protocol.name,
                            "datasets": len(o.datasets), "cells": len(o.cells),
                            "fits": o.size(),
                            "evaluation_scope": o.evaluation_scope,
                            "note": o.note} for o in orders},
        "seed_rule": f"seed_value = {SEED0} + 10*trial",
        "protocols": {
            "transductive": "whole graph and all attributes always visible; "
                            "only labels are hidden",
            "shared_masks": "masks drawn once per (dataset, protocol kind, k, seed) "
                            "and reused by every learner and arm",
            "limited": {
                "train": f"k anomalies + {TRAIN_NEG} normals (permutation prefix)",
                "val": f"{VAL_POS} anomalies + {VAL_NEG} normals, disjoint, "
                       "identical for every k",
                "test": f"evaluable nodes minus a reservoir of {RESERVE_POS} "
                        f"anomalies and {RESERVE_NEG} normals, identical for every k",
                "K_MAX": K_MAX, "nested_budgets": True},
            "official_full": f"GADBench official masks, columns 0..{OFFICIAL_TRIALS - 1}",
        },
        "representation": "phi = [X || MX || M2X], GIN_noparam(num_layers=2, "
                          "agg=mean, init_eps=-1) on cuda; raw = X",
        "arms": runners.arm_manifest(),
        "learners": runners.learner_manifest(),
        "env": runners.env_manifest(),
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                     capture_output=True, text=True).stdout.strip(),
        "code_sha256": {p: _file_sha(ROOT / p) for p in [
            "engine/launcher.py", "engine/plan.py", "engine/runners.py",
            "engine/dataset.py", "models/lightgad.py",
            "models/detector.py", "models/gnn.py",
            "models/new_residual.py", "samplers/smote.py", "samplers/sffs.py",
            "samplers/base.py"] if (ROOT / p).exists()},
    }
    if path.exists():
        existing = json.loads(path.read_text())
        identity_fields = ("total_declared", "census", "code_sha256")
        if any(existing.get(key) != manifest.get(key) for key in identity_fields):
            raise RuntimeError(
                f"{RESULTS_DIR} belongs to a different experiment ledger or "
                "code revision; choose a fresh GGDA_RESULTS_DIR"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, sort_keys=True, default=str))
    print(f"[manifest] wrote {path}", flush=True)


# ---------------------------------------------------------------------------
# 5. Scheduler — process pool for the row path, one serial lane for the graph
#    path. Row workers never load a graph (Φ rows are mmap'd), so even tfinance
#    trials stay feather-light.
# ---------------------------------------------------------------------------

def _check_invariants(specs: list[TrialSpec]) -> None:
    """Assert on the built caches what the protocol promises: nested budgets,
    and a val/test pair that does not move with k."""
    from engine import runners

    by_ds: dict[str, list[TrialSpec]] = {}
    for s in specs:
        if s.protocol_kind == "limited":
            by_ds.setdefault((s.ds_file, s.seed), []).append(s)
    checked = 0
    for (ds_file, seed), group in sorted(by_ds.items()):
        ks = sorted({s.k_pos for s in group})
        if len(ks) < 2:
            continue
        ref = None
        prev_train = None
        for k in ks:
            s = next(x for x in group if x.k_pos == k)
            sp = np.load(split_path(s))
            val, test = sp["val_mask"], sp["test_mask"]
            train_idx = np.flatnonzero(sp["train_mask"])
            if ref is None:
                ref = (val, test)
            else:
                assert np.array_equal(val, ref[0]), f"{ds_file} s{seed}: val moved at k={k}"
                assert np.array_equal(test, ref[1]), f"{ds_file} s{seed}: test moved at k={k}"
                assert np.isin(prev_train, train_idx).all(), \
                    f"{ds_file} s{seed}: budgets not nested at k={k}"
            prev_train = train_idx
            assert not (sp["train_mask"] & sp["val_mask"]).any()
            assert not (sp["train_mask"] & sp["test_mask"]).any()
            assert not (sp["val_mask"] & sp["test_mask"]).any()
            checked += 1
    print(f"[invariants] ok — {checked} limited splits, "
          f"{len(by_ds)} (dataset, seed) groups", flush=True)
    runners.check_registries()


def run(specs: list[TrialSpec], workers: int, graph_workers: int = 1) -> tuple[int, int]:
    import multiprocessing as mp
    import queue
    import threading
    from concurrent.futures import ProcessPoolExecutor

    from engine import runners

    if graph_workers < 1:
        raise ValueError("graph_workers must be positive")

    for d in ("predictions", "audits"):
        (RESULTS_DIR / d).mkdir(parents=True, exist_ok=True)
    trials = RowWriter(RESULTS_DIR / "trials.csv", TRIAL_COLUMNS)
    failures = RowWriter(RESULTS_DIR / "failures.csv", FAILURE_COLUMNS)

    row_q = [s for s in specs if runners.lane(s) == "row"]
    # one dataset resident at a time: group the graph lane by dataset
    graph_q = sorted((s for s in specs if runners.lane(s) == "graph"),
                     key=lambda s: (s.dataset, s.order, s.key()))
    total = len(specs)
    print(f"[run] {total} trials: {len(row_q)} row-path (pool of {workers}), "
          f"{len(graph_q)} graph-path (pool of {graph_workers})", flush=True)

    results: "queue.Queue[dict]" = queue.Queue()

    def graph_lane():
        holder: dict = {}
        for s in graph_q:
            results.put(runners.run_graph_trial(s, holder))

    graph_thread = None
    graph_pool = None
    if graph_q:
        if graph_workers == 1:
            graph_thread = threading.Thread(target=graph_lane, daemon=True)
            graph_thread.start()
        else:
            groups: dict[str, list[TrialSpec]] = {}
            for spec in graph_q:
                groups.setdefault(spec.dataset, []).append(spec)
            graph_pool = ProcessPoolExecutor(
                max_workers=graph_workers, mp_context=mp.get_context("spawn")
            )
            for group in groups.values():
                future = graph_pool.submit(runners.run_graph_group, group)
                future.add_done_callback(
                    lambda f, batch=group: [results.put(row) for row in (
                        f.result() if f.exception() is None else [
                            {**asdict(spec), "key": spec.key(), "status": "failed",
                             "error": repr(f.exception())}
                            for spec in batch
                        ]
                    )]
                )

    pool = None
    if row_q:
        pool = ProcessPoolExecutor(max_workers=workers,
                                   mp_context=mp.get_context("spawn"))
        for s in row_q:
            future = pool.submit(runners.run_row_trial, s)
            future.add_done_callback(
                lambda f: results.put(
                    f.exception() and {"key": "?", "status": "failed",
                                       "error": repr(f.exception())} or f.result()))

    n_ok = n_fail = 0
    try:
        for _ in range(total):
            row = results.get()
            if row.get("status") == "ok":
                n_ok += 1
                trials.write(row)
                print(f"[{n_ok + n_fail}/{total}] ok    {row['key']} "
                      f"AUPRC={row.get('AUPRC', float('nan')):.4f}", flush=True)
            else:
                n_fail += 1
                failures.write(row)
                if row.get("traceback"):
                    p = RESULTS_DIR / "audits" / f"{row['key']}.error.txt"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(row["traceback"])
                print(f"[{n_ok + n_fail}/{total}] FAIL  {row.get('key')}: "
                      f"{row.get('error')}", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        if graph_thread is not None:
            graph_thread.join(timeout=5)
        if graph_pool is not None:
            graph_pool.shutdown(wait=True)
        trials.close()
        failures.close()
    return n_ok, n_fail


# ---------------------------------------------------------------------------
# 6. CLI — generic over any plan
# ---------------------------------------------------------------------------

def _census(specs: list[TrialSpec], blocked: Counter) -> None:
    by = Counter((s.priority, s.protocol, s.order) for s in specs)
    print(f"{'prio':>4}  {'protocol':<8} {'order':<28} {'fits':>6}")
    for (prio, proto, order), n in sorted(by.items()):
        print(f"{prio:>4}  {proto:<8} {order:<28} {n:>6}")
    print("-" * 50)
    for prio, n in sorted(Counter(s.priority for s in specs).items()):
        print(f"{prio:>4}  {'TOTAL priority':<37} {n:>6}")
    print(f"{'':>4}  {'RUNNABLE':<37} {len(specs):>6}")
    if blocked:
        print(f"{'':>4}  {'BLOCKED':<37} {sum(blocked.values()):>6}")
        for reason, n in sorted(blocked.items()):
            print(f"{'':>10}{reason:<39} {n:>6}")


def main(orders: list[Order]) -> None:
    parser = argparse.ArgumentParser(
        description="Experiment launcher",
            )
    order_names = sorted(order.name for order in orders)
    protocol_names = sorted({order.protocol.name for order in orders})
    dataset_names = sorted({dataset for order in orders for dataset in order.datasets})
    learner_names = sorted({cell.learner for order in orders for cell in order.cells})
    arm_names = sorted({cell.arm for order in orders for cell in order.cells})
    parser.add_argument("--census", action="store_true",
                        help="print the planned matrix and exit")
    parser.add_argument("--priority", type=int, default=None)
    parser.add_argument("--order", choices=order_names, default=None)
    parser.add_argument("--protocol", choices=protocol_names, default=None)
    parser.add_argument("--dataset", choices=dataset_names, default=None)
    parser.add_argument("--learner", choices=learner_names, default=None)
    parser.add_argument("--arm", choices=arm_names, default=None)
    parser.add_argument("--seeds", type=str, default=None,
                        help="comma list of trial ids, e.g. 0 for a smoke run")
    parser.add_argument("--limit", type=int, default=None,
                        help="cap the number of scheduled trials (smoke)")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help=f"row-path worker processes (default {DEFAULT_WORKERS}, "
                             f"{THREADS_PER_FIT} threads each = "
                             f"{DEFAULT_WORKERS * THREADS_PER_FIT} of {os.cpu_count()} CPUs; "
                             "override with GGDA_WORKERS / GGDA_THREADS_PER_FIT)")
    parser.add_argument("--graph-workers", type=int, default=DEFAULT_GRAPH_WORKERS,
                        help="dataset-parallel graph workers (default 1; each keeps "
                             "one graph resident)")
    parser.add_argument("--retry_failed", action="store_true",
                        help="re-run keys recorded in failures.csv")
    parser.add_argument("--cache_only", action="store_true",
                        help="build caches then exit")
    parser.add_argument("--check_invariants", action="store_true",
                        help="build caches, assert the protocol invariants, exit")
    args = parser.parse_args()

    specs = expand(orders)
    filters = [(args.priority, lambda s: s.priority == args.priority),
               (args.order, lambda s: s.order == args.order),
               (args.protocol, lambda s: s.protocol == args.protocol),
               (args.dataset, lambda s: s.dataset == args.dataset),
               (args.learner, lambda s: s.learner == args.learner),
               (args.arm, lambda s: s.arm == args.arm)]
    for value, keep in filters:
        if value is not None:
            specs = [s for s in specs if keep(s)]
    if args.seeds is not None:
        wanted = {int(x) for x in args.seeds.split(",")}
        specs = [s for s in specs if s.seed in wanted]

    specs, blocked = runnable(specs)
    if args.census:
        _census(specs, blocked)
        return
    if blocked:
        detail = ", ".join(f"{reason} ({n})" for reason, n in sorted(blocked.items()))
        raise RuntimeError(f"published ledger contains blocked trials: {detail}")

    if not (args.cache_only or args.check_invariants):
        done = done_keys(args.retry_failed)
        pending = [s for s in specs if s.key() not in done]
        if done:
            print(f"[resume] {len(done)} keys recorded, {len(pending)} to run")
        specs = pending[:args.limit] if args.limit is not None else pending
        if not specs:
            print("nothing to run")
            return

    build_caches(specs)
    if args.check_invariants:
        _check_invariants(specs)
        return
    if args.cache_only:
        print("[cache] done")
        return

    write_manifest(orders, expand(orders))
    n_ok, n_fail = run(specs, args.workers, args.graph_workers)
    print(f"[done] {n_ok} ok, {n_fail} failed "
          f"(results in {RESULTS_DIR / 'trials.csv'})", flush=True)
