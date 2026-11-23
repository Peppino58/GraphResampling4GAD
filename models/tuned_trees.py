"""XGBGraph / RFGraph tuned by GADBench's random search on the P0 validation labels.

Upstream: https://github.com/squareRoot3/GADBench (NeurIPS 2023 D&B)
Pinned commit: f9aa021ce9b6c6580427fb633b596843be76ddc6
License: no license file at the pinned commit (search space and protocol are
reproduced, no upstream code is executed). The verbatim search space is not covered by the MIT licence of this
repository; all rights in the original code remain with its authors. It is
included so that the experiments of the paper can be reproduced, and will be
removed at the authors' request (see THIRD_PARTY_NOTICES.md).
    random_search.py                    -> _TunedGraphTreeDetector.train (t=0 default
                                           config, then random draws; keep the
                                           candidate with the best validation AUPRC)
    utils.py param_space['XGBGraph']    -> XGBGRAPH_SPACE (verbatim)
    utils.py param_space['RFGraph']     -> RFGRAPH_SPACE (verbatim)
    utils.py sample_param               -> draw_candidates
    models/detector.py XGBGraphDetector,
                       RFGraphDetector  -> _make_model; Φ = GIN_noparam(num_layers,
                                           agg) = [X || AX || ... || A^L X]
                                           (models/gnn.py, same module upstream)

Candidate 0 is GADBench's t=0 configuration: learner library defaults (our pinned
`runners.make_row_learner('xgb_graph' | 'rf_graph')` parameters) on Φ with L=2,
agg='mean': the archived P0 cell for RF (reproduced exactly); for XGB the same
configuration under CPU 'hist' instead of the archived 'gpu_hist' (see below), so
tuning gains are measured against candidate 0 as recorded in the audit. Candidates 1..99 are drawn per split from
a numpy Generator seeded by (random_state, _SEARCH_SALT), so every arm of a seed
evaluates the same candidate list (paired). The arm only changes the TRAIN rows
of each Φ variant (`model_config['resampler']`, `samplers.smote.imblearn_resample`
kind, 1:1 target) and the positive weight (`model_config['pos_weight']`: 'auto' =
n_neg/n_pos on positives, as GADBench and runners `_apply_weights`; 'none' = 1).
Validation rows are never resampled; test labels are only read to report the
metrics of the selected model.

Deviations from upstream, and nothing else:
  - fixed budget of 100 candidates (random_search.py --trials default), without
    the 7200 s wall-clock cap, which would make the budget hardware-dependent and
    differ across arms;
  - draws from numpy.random.default_rng((random_state, salt)) per split instead of
    Python `random` seeded once with 3407 per dataset (same uniform choice per key);
  - validation = the P0 validation mask (20 anomalies + 80 normals), selection on
    its AUPRC (GADBench's metric), ties -> lowest candidate index (as upstream's
    strict `>`); test metrics are computed for the selected candidate only;
  - GADBench forwards its whole model_config to XGBClassifier and relies on the
    xgboost aliases (eta, lambda) while 'lr' / 'drop_rate' / 'model' /
    'num_layers' / 'agg' are silently ignored; here eta -> learning_rate and
    lambda -> reg_lambda are mapped explicitly and only learner keys reach the
    estimator;
  - XGBoost tree_method 'hist' on CPU (archived P0 cells and upstream: 'gpu_hist'),
    n_jobs=4, no eval_set / eval_metric (upstream has no early stopping, so they
    do not affect the fitted model); training matrix = plain DMatrix instead of
    the wrapper's QuantileDMatrix (same model, see _DMatrixXGBClassifier);
  - RFGraph max_samples=1 is an int in sklearn (= ONE bootstrap row per tree, an
    upstream bug); mapped to None (the whole training set, the intended 1.0);
  - random_state = protocol seed for XGBoost and RandomForest (upstream leaves RF
    unseeded and XGBoost at 0); RF n_jobs=4 (upstream 32, no numeric effect);
  - Φ variants computed on CPU (upstream on GPU); the L=2/mean variant matches the
    cached GPU Φ within float32 tolerance (tests/test_tuned_trees.py).
"""

import time

import numpy as np
import torch
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier

from models.detector import BaseDetector
from models.gnn import GIN_noparam
from samplers.smote import imblearn_resample

UPSTREAM = "github.com/squareRoot3/GADBench@f9aa021ce9b6c6580427fb633b596843be76ddc6"
N_ITER = 100                 # random_search.py --trials default (t=0 + 99 draws)
_SEARCH_SALT = 0x7E5EED      # fixed: candidate lists depend on the split seed only
_DEFAULT_PHI = {"num_layers": 2, "agg": "mean"}   # GIN_noparam defaults = cached Φ

# GADBench utils.py l.214-238, verbatim (the commented-out 'alpha' is upstream's).
XGBGRAPH_SPACE = {
    'n_estimators': list(range(10, 201)),
    'eta': 0.5 * 10 ** np.linspace(-1, 0, 1000),
    'lambda': [0, 1, 10],
    # 'alpha': [0, 0.5, 1],
    'subsample': [0.5, 0.75, 1],
    'num_layers': [1, 2, 3, 4],
    'agg': ['sum', 'max', 'mean'],
    'booster': ['gbtree', 'dart']
}
RFGRAPH_SPACE = {
    'n_estimators': list(range(10, 201)),
    'criterion': ['gini', 'entropy'],
    'max_samples': [0.5, 0.75, 1],
    'max_features': ['sqrt', 'log2', None],
    'num_layers': [1, 2, 3, 4],
    'agg': ['sum', 'max', 'mean'],
}


class _DMatrixXGBClassifier(xgb.XGBClassifier):
    """XGBClassifier fitted on a plain DMatrix. xgboost 1.7's wrapper builds a
    QuantileDMatrix for 'hist', on which the dart booster's per-round
    re-prediction of the training rows is ~10x slower; with <= 160 P0 training
    rows (< max_bin = 256) both sketches keep every distinct value as a cut, and the fitted
    model is identical (tests/test_tuned_trees.py)."""

    def _create_dmatrix(self, ref, **kwargs):
        return xgb.DMatrix(**kwargs, nthread=self.n_jobs)


def _native(value):
    return value.item() if isinstance(value, np.generic) else value


class _TunedGraphTreeDetector(BaseDetector):
    """Shared search; subclasses give the space, candidate 0 and the estimator."""
    UPSTREAM = UPSTREAM
    SPACE_NAME: str
    SPACE: dict
    DEFAULT_PARAMS: dict     # candidate 0 learner parameters (GADBench t=0)

    @classmethod
    def resolve_config(cls, dataset):
        return ({"n_iter": N_ITER, "space": cls.SPACE_NAME, "n_jobs": 4},
                "GADBench random_search.py (t=0 default + 99 draws) over utils.py "
                f"param_space['{cls.SPACE_NAME}'], selected on validation AUPRC; "
                "same for every dataset")

    @classmethod
    def _learner_params(cls, draw):
        """GADBench draw (upstream key names) -> estimator keyword arguments."""
        raise NotImplementedError

    @classmethod
    def draw_candidates(cls, random_state):
        """[candidate 0] + 99 GADBench draws; a function of the split seed only."""
        rng = np.random.default_rng([random_state, _SEARCH_SALT])
        candidates = [{**_DEFAULT_PHI, "params": dict(cls.DEFAULT_PARAMS)}]
        for _ in range(N_ITER - 1):
            draw = {k: _native(v[rng.integers(len(v))]) for k, v in cls.SPACE.items()}
            candidates.append({"num_layers": draw.pop("num_layers"),
                               "agg": draw.pop("agg"),
                               "params": cls._learner_params(draw)})
        return candidates

    def _make_model(self, params):
        raise NotImplementedError

    def _phi_rows(self, variants, idx):
        """{(L, agg): Φ_L,agg[idx]} — one GIN_noparam pass per aggregator at the
        largest L needed; Φ_l is the first (l+1)·d columns of Φ_L."""
        d = self.source_graph.ndata['feature'].shape[1]
        out = {}
        for agg in sorted({a for _, a in variants}):
            layers = max(L for L, a in variants if a == agg)
            gin = GIN_noparam(num_layers=layers, agg=agg).to(self.source_graph.device)
            with torch.no_grad():
                rows = gin(self.source_graph)[idx].cpu().numpy().astype(np.float32)
            for L, a in variants:
                if a == agg:
                    out[(L, a)] = np.ascontiguousarray(rows[:, :(L + 1) * d])
        return out

    def _train_rows(self, X, y):
        """The arm on the train rows only: resampler, then positive weights."""
        kind, mode = self.model_config["resampler"], self.model_config["pos_weight"]
        n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
        audit = {"resampler": kind, "pos_weight": mode, "n_rows_pre": len(y)}
        if kind is not None:
            X, y, extra = imblearn_resample(X, y, kind, self.model_config["random_state"],
                                            k_neighbors=5, over_ratio={1: n_neg},
                                            return_audit=True)
            audit.update(extra)
        w = (np.where(y == 0, 1.0, n_neg / max(n_pos, 1)) if mode == "auto"
             else np.ones(len(y), dtype=np.float64))
        audit.update(n_rows_post=len(y), n_pos_post=int((y == 1).sum()))
        return X, y, w, audit

    def train(self):
        t0 = time.time()
        y = self.labels.cpu().numpy()
        tr = np.flatnonzero(self.train_mask.cpu().numpy())
        va = np.flatnonzero(self.val_mask.cpu().numpy())
        te = np.flatnonzero(self.test_mask.cpu().numpy())
        candidates = self.draw_candidates(self.model_config["random_state"])
        variants = sorted({(c["num_layers"], c["agg"]) for c in candidates})

        phi = self._phi_rows(variants, np.concatenate([tr, va]))
        rows = {v: self._train_rows(phi[v][:len(tr)], y[tr]) for v in variants}

        records, best, best_val, best_model = [], None, None, None
        for i, cand in enumerate(candidates):
            v = (cand["num_layers"], cand["agg"])
            X, yt, w, _ = rows[v]
            model = self._make_model(cand["params"])
            fit_t0 = time.time()
            model.fit(X, yt, sample_weight=w)
            fit_s = time.time() - fit_t0
            val = self.eval(y[va], model.predict_proba(phi[v][len(tr):])[:, 1])
            records.append({"index": i, **cand, "val_AUPRC": float(val["AUPRC"]),
                            "val_AUROC": float(val["AUROC"]), "fit_seconds": fit_s})
            if best is None or val["AUPRC"] > best_val["AUPRC"]:   # ties: lowest index
                best, best_val, best_model = i, val, model
        del phi

        v = (candidates[best]["num_layers"], candidates[best]["agg"])
        self.test_probs = best_model.predict_proba(self._phi_rows([v], te)[v])[:, 1]
        self.val_score = {k: float(s) for k, s in best_val.items()}
        self.audit = {"upstream": UPSTREAM, "space": self.SPACE_NAME, "n_iter": N_ITER,
                      "search_salt": _SEARCH_SALT, "selected_index": best,
                      "selected": records[best], "phi_variant": {"num_layers": v[0], "agg": v[1]},
                      "resampling": rows[v][3], "candidates": records,
                      "wall_seconds": time.time() - t0}
        return {k: float(s) for k, s in self.eval(y[te], self.test_probs).items()}


class TunedXGBGraphDetector(_TunedGraphTreeDetector):
    """XGBGraph (GADBench) tuned on validation; see the module docstring."""
    SPACE_NAME = "XGBGraph"
    SPACE = XGBGRAPH_SPACE
    DEFAULT_PARAMS = {}      # xgboost defaults, as runners.make_row_learner('xgb_graph')
    _ALIASES = {"eta": "learning_rate", "lambda": "reg_lambda"}

    @classmethod
    def resolve_config(cls, dataset):
        config, source = super().resolve_config(dataset)
        return {**config, "tree_method": "hist"}, source

    @classmethod
    def _learner_params(cls, draw):
        return {cls._ALIASES.get(k, k): v for k, v in draw.items()}

    def _make_model(self, params):
        return _DMatrixXGBClassifier(tree_method=self.model_config["tree_method"],
                                     random_state=self.model_config["random_state"],
                                     n_jobs=self.model_config["n_jobs"], verbosity=0,
                                     **params)


class TunedRFGraphDetector(_TunedGraphTreeDetector):
    """RFGraph (GADBench) tuned on validation; see the module docstring."""
    SPACE_NAME = "RFGraph"
    SPACE = RFGRAPH_SPACE
    # GADBench RFGraphDetector defaults = runners.make_row_learner('rf_graph')
    DEFAULT_PARAMS = {"n_estimators": 100, "criterion": "gini", "max_samples": None,
                      "max_features": "sqrt"}

    @classmethod
    def _learner_params(cls, draw):
        if draw["max_samples"] == 1:     # int 1 = one bootstrap row in sklearn
            draw = {**draw, "max_samples": None}
        return draw

    def _make_model(self, params):
        return RandomForestClassifier(random_state=self.model_config["random_state"],
                                      n_jobs=self.model_config["n_jobs"], **params)
