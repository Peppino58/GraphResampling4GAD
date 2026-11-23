"""Faithful port of TFM4GAD (Liu et al., WWW 2026 short paper), "Tabular
Foundation Models are Strong Graph Anomaly Detectors" (arXiv 2601.17301), with
the TabPFN-v2 backbone.

Upstream: https://github.com/Cloudy1225/TFM4GAD
Pinned commit: 4bb8a5147a8589fe775ea8aa610d0e5a18ab0614

LICENSE: the README states "Code: Apache-2.0" but the repository ships no
LICENSE file. Backbone weights: TabPFN-v2 classifier `tabpfn-v2-classifier.ckpt`
(huggingface.co/Prior-Labs/TabPFN-v2-clf, public, not gated), Prior Labs License
1.1 = Apache-2.0 plus an attribution clause (products/publications using it must
display "Built with PriorLabs-TabPFN"). Runtime: the `tabpfn` package (Apache-2.0),
pinned to 6.0.6, the latest release before the upstream commit; it is NOT in the
GADBench environment and is imported lazily by `make_classifier`.

    TabPFN/tfm4gad/augment.py    -> standard_scale, sage_feature_augment,
                                    calculate_theta, poly_conv,
                                    bwgnn_feature_augment, compute_degree_encoding,
                                    compute_pagerank, get_laplacian_pe,
                                    augment_node_features            (verbatim
                                    numerics; caches/prints removed, see below)
    TabPFN/tfm4gad/dataloader.py -> prepare_graph (to_bidirected, self-loop reset)
    TabPFN/tfm4gad/misc.py       -> deep_update                      (verbatim)
    TabPFN/tfm4gad/icl.conf.yaml -> TFM4GAD_DEFAULT, TFM4GAD_OVERRIDES (verbatim)
    TabPFN/tfm4gad/main.py       -> TFM4GADDetector.train (one split: TabPFN
                                    fitted on the train rows, batched
                                    predict_proba on the test rows)

The method, as published: the graph is flattened, label-free, into one table
    [ neighbourhood block | log degree | log PageRank | Laplacian PE (k=16) ]
where the neighbourhood block is either a non-parametric Beta-wavelet filter bank
of the raw features (type 'bwgnn': C+1 filters of polynomial order C =
num_layers, d*(C+1) columns, the raw features themselves are NOT concatenated) or
SAGE-style mean aggregation (type 'sage': [x | A x | ... | A^C x]). The paper's
text writes the table as [x | x_lap | x_char | x_nbr]; the code (followed here)
has no separate x block for 'bwgnn'. The pretrained TabPFN-v2 classifier
(8-estimator default ensemble, softmax temperature 0.9) then takes the 100
labelled train rows as its context and scores every test row in-context: no
gradient step, no epoch, no validation use, no imbalance mechanism (the class
ratio of the context is all the model sees; `self.weight` is unused).

Configuration: icl.conf.yaml covers amazon, yelp, tfinance, tolokers, reddit and
questions (plus tsocial / elliptic / dgraphfin, outside our panel). weibo is an
accepted `--dataset` choice upstream but has no entry, so upstream runs it with
the `default` block; fdcompcn and the nine injected datasets get the same
`default` block, declared a priori as the authors' own fallback. The per-dataset
hop order was "selected from {1,2,3}" (paper), by an unreported procedure; the
shipped values are taken as published.

Deviations from upstream, and nothing else:
  - splits are the engine's P0 masks (20+80 train, disjoint 20+80 val) instead of
    GADBench's semi-supervised masks (same budget: 100 labels incl. 20
    anomalies); graph and features come from engine.dataset.Dataset, upstream's graph
    preprocessing is re-applied on top (so Dataset's own self-loop fix is
    neutral);
  - the validation rows are also scored, only to report validation metrics: no
    decision uses them, and TabPFN test rows attend to the context only, so the
    test scores are unchanged (checked in tests/test_tfm4gad.py);
  - disk caches of PageRank / Laplacian PE, logging and prints removed; both are
    label-free and split-independent, recomputed per trial;
  - Laplacian PE: the ARPACK start vector is fixed (v0 = RandomState(0).rand(n))
    and the sign flip is drawn from RandomState(0). Upstream lets ARPACK draw its
    own start vector, which changes from call to call (non-reproducible
    eigenbasis), and computes the PE once, under its default --seed 0, caching it
    for every split; RandomState(0).rand(k) is exactly the sign draw of that
    cache-creating run (first numpy draw after set_seed(0));
  - branches no CORE dataset reaches are not ported: approximate LapPE
    (n > approx_threshold = 100 000; tsocial only, guarded), the dense
    eigendecomposition fallback (n <= k + 2) and feat_trans != 'no';
  - TabPFN random_state = trial seed (upstream: library default 0), the shared
    protocol seed control;
  - wide tables: TabPFN-v2 refuses tables wider than its pretraining limit
    (InferenceConfig.MAX_NUMBER_OF_FEATURES = 500), so the upstream code raises a
    ValueError on weibo (1 218 columns), questions (620) and all nine injected
    datasets (1 518 to 36 159). For those tables only, ignore_pretraining_limits
    is set and each ensemble member sees a random subset of 500 columns
    (max_features_per_estimator = 500, TabPFN's own wide-table mechanism, used by
    its v2.5 / default configurations). Recorded as `wide_table_subsampling`.
    Consequence: the column subset is uniform, so the 18 structural columns
    (log degree, log PageRank, 16 LapPE) reach an ensemble member only rarely on
    the widest tables (on flickr each structural column reaches any of the 8
    members with probability ~11%). These cells lie outside the upstream domain
    and must be reported as such; no variant is selected on any result.

Added arms `ros` / `rose` (not part of the published method; `as_published`
is untouched): `model_config['resampler']` (`samplers.smote.imblearn_resample`
kind, seed = trial seed, 1:1 target) resamples the context rows only, i.e. the
train rows of the flattened table exactly as handed to `clf.fit` (the port and
upstream apply no scaling of their own: feat_trans 'no', sc False). The table,
the classifier and the test rows are unchanged. TabPFN's internal preprocessing
is then fitted on the resampled context, with two consequences to disclose: its
categorical inference only runs above 100 context rows (so never on the 100
published rows, but on the 160 resampled ones: columns with < 4 distinct values,
count recorded as `context.n_inferred_categorical`), and its fingerprint feature
gives exact duplicate rows distinct hashes. No row subsampling in the ensemble.
"""

import copy
import dataclasses
import hashlib
import os
import time

import dgl
import dgl.function as fn
import numpy as np
import scipy.sparse as sp
import scipy.special
import sympy
import torch

from models.detector import BaseDetector

# tabpfn reports usage telemetry unless told otherwise; never let a trial phone home.
os.environ.setdefault("TABPFN_DISABLE_TELEMETRY", "1")

UPSTREAM_COMMIT = "4bb8a5147a8589fe775ea8aa610d0e5a18ab0614"
TABPFN_VERSION = "6.0.6"

# ---------------------------------------------------------------------------
# icl.conf.yaml (verbatim, minus the cache_dir keys; `default` deep-merged
# under each dataset entry by `deep_update`, as get_training_config does)
# ---------------------------------------------------------------------------
TFM4GAD_DEFAULT = {
    "n_anomalies": 20,
    "feat_trans": "no",
    "augmentation": {
        "enable": True,
        "neighbor": {"enable": True, "type": "bwgnn", "num_layers": 2,
                     "agg": "mean", "sc": False},
        "degree": {"enable": True, "log": True},
        "pagerank": {"enable": True, "alpha": 0.85, "max_iterations": 100,
                     "tol": 0.000001, "log": True},
        "laplacian_pe": {"enable": True, "k": 16, "approx_threshold": 100000,
                         "approx_method": "randomized_svd"},
    },
    "batch_size": 2048,
    # main.py: README run command / --model_ckpt default; version V2 follows
    # from the checkpoint name ('v2.5' not in it)
    "model_ckpt": "tabpfn-v2-classifier.ckpt",
}


def _override(neighbor_type, num_layers):
    return {"augmentation": {"enable": True,
                             "neighbor": {"enable": True, "type": neighbor_type,
                                          "num_layers": num_layers},
                             "degree": {"enable": True},
                             "pagerank": {"enable": True},
                             "laplacian_pe": {"enable": True}}}


TFM4GAD_OVERRIDES = {
    "amazon": _override("bwgnn", 1),
    "yelp": _override("bwgnn", 2),
    "tfinance": _override("sage", 2),
    "tsocial": _override("bwgnn", 3),
    "tolokers": _override("bwgnn", 1),
    "elliptic": _override("bwgnn", 1),
    "dgraphfin": _override("bwgnn", 1),
    "reddit": _override("bwgnn", 1),
    "questions": _override("bwgnn", 1),
}


def deep_update(base: dict, overrides: dict) -> dict:
    """Recursively update nested dict (base <- overrides)."""
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = deep_update(base[k], v)
        else:
            base[k] = v
    return base


# ---------------------------------------------------------------------------
# dataloader.py
# ---------------------------------------------------------------------------
def prepare_graph(graph):
    """load_data's structural preprocessing (feat_trans 'no')."""
    g = dgl.to_bidirected(graph.cpu())
    g = dgl.remove_self_loop(g)
    return dgl.add_self_loop(g)


# ---------------------------------------------------------------------------
# augment.py
# ---------------------------------------------------------------------------
def standard_scale(x, dim=0, eps=1e-6):
    m = x.mean(dim, keepdim=True)
    s = x.std(dim, unbiased=False, keepdim=True) + eps
    x -= m
    x /= s
    return x


def sage_feature_augment(g, feat, num_layers=1, agg='mean', sc=False):
    """Non-parametric SAGE-style aggregation: [feat | A feat | ... ]."""
    assert agg in ['sum', 'mean', 'max'], "agg must be one of 'sum', 'mean', 'max'"

    results = [feat if not sc else standard_scale(feat)]
    h = feat

    with g.local_scope():
        for _ in range(num_layers):
            g.ndata['h'] = h
            if agg == 'sum':
                g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'neigh'))
            elif agg == 'mean':
                g.update_all(fn.copy_u('h', 'm'), fn.mean('m', 'neigh'))
            elif agg == 'max':
                g.update_all(fn.copy_u('h', 'm'), fn.max('m', 'neigh'))

            h = g.ndata['neigh']
            if sc:
                h = standard_scale(h)
            results.append(h)

    return torch.cat(results, dim=-1)


def calculate_theta(d):
    """Beta-distribution polynomial filter coefficients, (d+1) x (d+1)."""
    thetas = []
    x = sympy.symbols('x')
    for i in range(d + 1):
        f = sympy.poly((x / 2) ** i * (1 - x / 2) ** (d - i) /
                       (scipy.special.beta(i + 1, d + 1 - i)))
        coeff = f.all_coeffs()
        inv_coeff = []
        for j in range(d + 1):
            inv_coeff.append(float(coeff[d - j]))
        thetas.append(inv_coeff)
    return thetas


def poly_conv(graph, feat, theta):
    """Graph polynomial convolution with fixed coefficients."""

    def unn_laplacian(feat, D_invsqrt, graph):
        graph.ndata['h'] = feat * D_invsqrt
        graph.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'h'))
        return feat - graph.ndata.pop('h') * D_invsqrt

    with graph.local_scope():
        D_invsqrt = torch.pow(
            graph.in_degrees().float().clamp(min=1), -0.5
        ).unsqueeze(-1).to(feat.device)

        h = theta[0] * feat
        for k in range(1, len(theta)):
            feat = unn_laplacian(feat, D_invsqrt, graph)
            h += theta[k] * feat
    return h


def bwgnn_feature_augment(graph, feat, num_layers=2):
    """Non-parametric BWGNN filter bank: [feat * f_0 | ... | feat * f_d]."""
    thetas = calculate_theta(d=num_layers)

    results = []
    for theta in thetas:
        h_conv = poly_conv(graph, feat, theta)
        results.append(h_conv)

    return torch.cat(results, dim=-1)


def compute_degree_encoding(graph, log=True):
    degrees = 0.5 * (graph.in_degrees() + graph.out_degrees())
    if log:
        degrees = torch.log(1 + degrees)
    return degrees.unsqueeze(-1)


def compute_pagerank(graph, alpha=0.85, max_iterations=100, tol=1e-6, log=True):
    """PageRank by message passing (upstream, without its disk cache)."""
    assert alpha > 0.5, "Please make sure that you provide alpha, not 1-alpha"

    n_nodes = graph.num_nodes()
    pv = torch.ones(n_nodes) / n_nodes
    degrees = graph.out_degrees().float().clamp(min=1)

    reset_prob = (1 - alpha) / n_nodes

    with graph.local_scope():
        for _ in range(max_iterations):
            prev_pv = pv.clone()

            graph.ndata['pv'] = pv / degrees
            graph.update_all(fn.copy_u('pv', 'm'), fn.sum('m', 'pv_new'))
            new_pv = graph.ndata.pop('pv_new')

            pv = alpha * new_pv + reset_prob

            if torch.abs(pv - prev_pv).sum() < tol:
                break

    if log:
        pv = torch.log(tol + pv)

    return pv.unsqueeze(-1)


def get_laplacian_pe(g, k, approx_threshold=100_000, approx_method="randomized_svd"):
    """Laplacian PE: eigenvectors of the k smallest non-trivial eigenvalues of
    L = I - D^-1/2 A D^-1/2 (exact sparse branch of upstream), random signs.
    ARPACK start vector and sign draw fixed, see the module docstring."""
    num_nodes = g.num_nodes()
    if num_nodes > approx_threshold:
        raise NotImplementedError(f"approximate LapPE ({approx_method}) not ported: "
                                  f"n={num_nodes} > {approx_threshold}")

    A = g.adj_external(scipy_fmt="csr")
    deg_inv_sqrt = 1.0 / np.sqrt(np.clip(g.in_degrees().numpy(), 1, None))
    D_half = sp.diags(deg_inv_sqrt, dtype=float)
    L = sp.eye(num_nodes) - D_half @ A @ D_half

    EigVal, EigVec = sp.linalg.eigs(L, k=k+1, which="SR", ncv=4*k, tol=1e-2,
                                    v0=np.random.RandomState(0).rand(num_nodes))
    topk_indices = EigVal.argsort()[1:]

    topk_EigVec = EigVec[:, topk_indices].real
    rand_sign = 2 * (np.random.RandomState(0).rand(len(topk_indices)) > 0.5) - 1.0
    return torch.tensor(topk_EigVec * rand_sign, dtype=torch.float32)


def augment_node_features(graph, base_feat, conf):
    """Concatenate [neighbour block | degree | PageRank | LapPE] per `conf`."""
    features = []

    if conf.get("neighbor", {}).get("enable", False):
        neigh_conf = conf["neighbor"]
        if neigh_conf["type"] == "sage":
            h_aug = sage_feature_augment(
                g=graph,
                feat=base_feat,
                num_layers=neigh_conf.get("num_layers", 1),
                agg=neigh_conf.get("agg", "mean"),
                sc=neigh_conf.get("sc", False)
            )
        elif neigh_conf["type"] == "bwgnn":
            h_aug = bwgnn_feature_augment(
                graph,
                feat=base_feat,
                num_layers=neigh_conf.get("num_layers", 2)
            )
        else:
            h_aug = base_feat
        features.append(h_aug)

    if conf.get("degree", {}).get("enable", False):
        deg_conf = conf["degree"]
        features.append(compute_degree_encoding(graph, log=deg_conf.get("log", True)))

    if conf.get("pagerank", {}).get("enable", False):
        pr_conf = conf["pagerank"]
        features.append(compute_pagerank(
            graph,
            alpha=pr_conf.get("alpha", 0.85),
            max_iterations=pr_conf.get("max_iterations", 100),
            tol=pr_conf.get("tol", 1e-6),
            log=pr_conf.get("log", True),
        ))

    if conf.get("laplacian_pe", {}).get("enable", False):
        lap_conf = conf["laplacian_pe"]
        features.append(get_laplacian_pe(
            g=graph,
            k=lap_conf.get("k", 16),
            approx_threshold=lap_conf.get("approx_threshold", 100_000),
            approx_method=lap_conf.get("approx_method", "randomized_svd"),
        ))

    return torch.cat(
        [f if isinstance(f, torch.Tensor) else torch.tensor(f, dtype=torch.float32)
         for f in features],
        dim=-1
    )


MAX_FEATURES = 500      # TabPFN-v2 InferenceConfig.MAX_NUMBER_OF_FEATURES


def tabpfn_v2_classifier(n_features, model_ckpt, device, seed, numeric_only=False):
    """TabPFNClassifier.create_default_for_version(V2, model_path=...), with
    TabPFN's own wide-table mechanism above MAX_FEATURES columns (module
    docstring). `numeric_only` switches off TabPFN's categorical inference
    (columns with < 4 distinct values once the context exceeds 100 rows)."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    from tabpfn.model_loading import get_cache_dir
    from tabpfn.preprocessing import v2_classifier_preprocessor_configs

    extra, inference_config = {}, {}
    if n_features > MAX_FEATURES:
        extra["ignore_pretraining_limits"] = True
        inference_config["PREPROCESS_TRANSFORMS"] = [
            dataclasses.replace(c, max_features_per_estimator=MAX_FEATURES)
            for c in v2_classifier_preprocessor_configs()]
    if numeric_only:
        inference_config["MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE"] = 10**9
    if inference_config:
        extra["inference_config"] = inference_config
    model_path = get_cache_dir() / model_ckpt
    clf = TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, model_path=str(model_path), device=device,
        random_state=seed, **extra)
    return clf, model_path


class TabPFNPhi:
    """TabPFN-v2 as a row learner on the engine's Φ = [X | PX | P²X]
    (NOT TFM4GAD, whose table is its own). Same checkpoint and default
    8-estimator ensemble as the TFM4GAD port; the (possibly resampled) train
    rows are the in-context set, the test rows are scored in-context.

    Every column is typed numeric (categorical inference off, checked after
    fit), so the 100-row and the 160-row contexts are preprocessed alike.
    Tables wider than 500 columns use TabPFN's wide-table mechanism (each
    ensemble member sees 500 random columns), flagged `wide_table_subsampling`.
    TabPFN takes no sample weight: only unit weights are accepted."""
    BATCH_SIZE = TFM4GAD_DEFAULT["batch_size"]

    def __init__(self, seed_value, device="cuda"):
        self.seed_value, self.device = seed_value, device

    def fit(self, X, y, sample_weight=None):
        if sample_weight is not None and not np.all(sample_weight == 1):
            raise ValueError("TabPFN has no sample weights; use an unweighted arm")
        self.clf, model_path = tabpfn_v2_classifier(
            X.shape[1], TFM4GAD_DEFAULT["model_ckpt"], self.device, self.seed_value,
            numeric_only=True)
        self.clf.fit(X, y)
        if len(self.clf.inferred_categorical_indices_):
            raise RuntimeError("TabPFN typed a column as categorical")
        self.audit = {"learner": "tabpfn_v2", "tabpfn_version": TABPFN_VERSION,
                      "model_ckpt": model_path.name, "n_context_rows": int(len(y)),
                      "n_features": int(X.shape[1]),
                      "wide_table_subsampling": bool(X.shape[1] > MAX_FEATURES),
                      "max_features_per_estimator": (MAX_FEATURES
                                                     if X.shape[1] > MAX_FEATURES else None),
                      "n_inferred_categorical": 0}
        return self

    def predict_proba(self, X):
        return np.concatenate([self.clf.predict_proba(X[i:i + self.BATCH_SIZE])
                               for i in range(0, len(X), self.BATCH_SIZE)])


# ---------------------------------------------------------------------------
# main.py, one split
# ---------------------------------------------------------------------------
class TFM4GADDetector(BaseDetector):
    """TFM4GAD with TabPFN-v2: in-context scoring of the flattened graph table.

    No epochs and no checkpoint, hence no validation selection: the validation
    rows are scored with the same fitted classifier for reporting only.
    """
    UPSTREAM = f"github.com/Cloudy1225/TFM4GAD@{UPSTREAM_COMMIT}"
    MAX_FEATURES = 500      # TabPFN-v2 InferenceConfig.MAX_NUMBER_OF_FEATURES

    @classmethod
    def resolve_config(cls, dataset):
        conf = copy.deepcopy(TFM4GAD_DEFAULT)
        if dataset in TFM4GAD_OVERRIDES:
            return (deep_update(conf, copy.deepcopy(TFM4GAD_OVERRIDES[dataset])),
                    f"upstream TabPFN/tfm4gad/icl.conf.yaml [{dataset}] over "
                    f"[default] @{UPSTREAM_COMMIT[:7]}")
        return (conf,
                f"declared transfer default: upstream icl.conf.yaml [default] block "
                f"@{UPSTREAM_COMMIT[:7]} ({dataset} has no entry upstream; the block "
                f"upstream itself falls back to, fixed a priori)")

    def build_table(self):
        """Label-free graph-to-table flattening of every node (numpy float32)."""
        assert self.model_config["feat_trans"] == "no"
        g = prepare_graph(self.data.graph)
        x = self.data.graph.ndata['feature'].float().cpu()
        return augment_node_features(g, x, self.model_config["augmentation"]).numpy()

    def make_classifier(self, n_features):
        """TabPFNClassifier.create_default_for_version(V2, model_path=...)."""
        return tabpfn_v2_classifier(n_features, self.model_config["model_ckpt"],
                                    self.train_config['device'], self.train_config['seed'])

    def predict_scores(self, clf, X):
        """run_single_test: predict_proba in batches of `batch_size` rows."""
        batch_size = self.model_config["batch_size"]
        probs_all = np.zeros((X.shape[0],), dtype=float)
        for i in range(0, X.shape[0], batch_size):
            probs_all[i:i + batch_size] = clf.predict_proba(X[i:i + batch_size])[:, 1]
        return probs_all

    def train(self):
        t0 = time.time()
        device = torch.device(self.train_config['device'])
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)

        table = self.build_table()
        table_time = time.time() - t0
        labels = self.labels.cpu().numpy().astype(int)
        train_idx = np.flatnonzero(self.train_mask.cpu().numpy())
        val_idx = np.flatnonzero(self.val_mask.cpu().numpy())
        test_idx = np.flatnonzero(self.test_mask.cpu().numpy())

        clf, model_path = self.make_classifier(table.shape[1])
        X_ctx, y_ctx = table[train_idx], labels[train_idx]
        context = {"resampler": self.model_config.get("resampler"),
                   "n_rows_pre": len(y_ctx)}
        if context["resampler"] is not None:    # added arms, module docstring
            from samplers.smote import imblearn_resample
            X_ctx, y_ctx, extra = imblearn_resample(
                X_ctx, y_ctx, context["resampler"], self.model_config["random_state"],
                k_neighbors=5, over_ratio={1: int((y_ctx == 0).sum())},
                return_audit=True)
            context.update(extra)
        clf.fit(X_ctx, y_ctx)
        context.update(n_rows_post=len(y_ctx), n_pos_post=int((y_ctx == 1).sum()),
                       n_inferred_categorical=len(clf.inferred_categorical_indices_))
        self.test_probs = self.predict_scores(clf, table[test_idx])
        val_probs = self.predict_scores(clf, table[val_idx])
        test_score = self.eval(labels[test_idx], self.test_probs)
        self.val_score = self.eval(labels[val_idx], val_probs)

        self.audit = {
            "upstream": self.UPSTREAM,
            "license": "README states Apache-2.0, no LICENSE file; weights: Prior Labs "
                       "License 1.1 (Apache-2.0 + attribution)",
            "config_source": self.model_config.get('config_source'),
            "resolved_config": {k: v for k, v in self.model_config.items()
                                if k != 'in_feats'},
            "backbone": "TabPFN-v2 classifier", "tabpfn_version": TABPFN_VERSION,
            "checkpoint_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "n_estimators": clf.n_estimators,
            "softmax_temperature": clf.softmax_temperature,
            "context": context,
            "table_dim": int(table.shape[1]), "raw_dim": int(self.model_config['in_feats']),
            "wide_table_subsampling": bool(table.shape[1] > self.MAX_FEATURES),
            "max_features_per_estimator": (self.MAX_FEATURES
                                           if table.shape[1] > self.MAX_FEATURES else None),
            "selection": "none (in-context, no epochs); validation scored for reporting",
            "best_epoch": None, "epochs_run": 0,
            "table_time_s": table_time, "wall_time_s": time.time() - t0,
            "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated(device) / 2**20
                                if device.type == 'cuda' else 0.0),
        }
        return test_score
