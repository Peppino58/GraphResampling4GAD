"""Synthetic oversampling anchored on the real graph topology (graph SMOTE), for
the tree/boosting detectors (RFGraph, XGBGraph).

Unlike SFFSAugmenter (cloning disconnected islands into the graph,
samplers/sffs.py), which is ill-suited to semi-supervised GNNs because the
clones are isolated components that break message passing, interpolation here
happens directly in the already-aggregated feature matrix (post-GIN_noparam).
Trees do no message passing: there is no topology to break, only tabular rows to
synthesise.
"""

import dgl
import numpy as np

from samplers.base import CSRAdj
from samplers.sffs import sffs_np

# Multiplier on the canonical ROSE window. 1.0 = the asymptotically optimal
# window as-is (no shrinkage); 0 would recover exactly 'random'.
ROSE_SHRINKAGE = 1.0


def graph_smote_rows(det, feat, k=5, n_synth_per_anchor=5, B=20, p=0.6, lam_max=1.0):
    """Generates synthetic anomaly rows by SMOTE interpolation between each anchor
    (a revealed anomaly of det.train_graph) and STRUCTURAL neighbours obtained by
    a forest-fire burn from the anchor (sffs_np), instead of nearest neighbours in
    feature space (classic SMOTE -- a poor proxy for anomalies, which are defined
    precisely by their local dissimilarity).

    `feat`: aggregated feature tensor aligned on det.train_graph (same id space as
    the subgraph's ndata['train_mask']/['label']). `k`: number of candidate
    structural neighbours per anchor; `n_synth_per_anchor`: number of synthetic
    rows drawn per anchor; `B`/`p`: burn budget / propagation probability (same
    defaults as the 'ff' expansion in samplers/dynamic.py).

    `lam_max`: upper bound of the interpolation lambda~U(0, lam_max). Unlike
    classic SMOTE (SAME-class pairs, lambda in (0,1) is safe), structural
    neighbours are unverified and often normal: lambda->1 gives a near-copy of a
    neighbour labelled as an anomaly (label noise), lambda->0 duplicates the
    anchor (plain reweighting). lam_max bounds that poison.

    Returns (X_synth, y_synth): numpy arrays to concatenate to the real rows
    before .fit(). Empty if there is no anchor (no revealed anomaly)."""
    g = det.train_graph.cpu()
    g = dgl.to_bidirected(g if g.is_homogeneous else dgl.to_homogeneous(g))
    adj_fn = g.adj_tensors if hasattr(g, 'adj_tensors') else g.adj_sparse
    indptr, indices, _ = adj_fn('csr')
    adj = CSRAdj(indptr.numpy(), indices.numpy())

    tm = det.train_graph.ndata['train_mask']
    labels = det.train_graph.ndata['label']
    anchors = (tm & (labels == 1)).nonzero().squeeze(1).cpu().numpy()
    label_dtype = labels.cpu().numpy().dtype
    if anchors.size == 0:
        return np.empty((0, feat.shape[1])), np.empty((0,), dtype=label_dtype)

    feat_np = feat.detach().cpu().numpy()
    visited = np.zeros(det.train_graph.num_nodes(), dtype=np.int64)
    stamp = 0
    X_synth, y_synth = [], []
    for a in anchors:
        stamp += 1
        burned = sffs_np(adj, int(a), p, B, visited, stamp)
        siblings = [u for u in burned if u != a]
        if not siblings:
            continue
        chosen = np.random.choice(siblings, size=min(k, len(siblings)), replace=False)
        for _ in range(n_synth_per_anchor):
            sib = int(np.random.choice(chosen))
            lam = np.random.uniform(0, lam_max)
            X_synth.append(feat_np[a] + lam * (feat_np[sib] - feat_np[a]))
            y_synth.append(1)

    if not X_synth:
        return np.empty((0, feat.shape[1])), np.empty((0,), dtype=label_dtype)
    return np.stack(X_synth), np.array(y_synth, dtype=label_dtype)


def adasyn_rows(det, feat, k=5, n_synth_per_anchor=5, lam_max=1.0, kd=5):
    """ADASYN (He et al. 2008) as the budget-matched sibling of tabular_smote_rows.

    Identical to tabular_smote_rows -- same interpolation siblings (anchor-to-anchor
    kNN in feature space), same total row budget (n_synth_per_anchor x n_anchors),
    same intra-class interpolation lambda~U(0,lam_max) -- EXCEPT that the PER-ANCHOR
    allocation is ADAPTIVE: each anchor receives a number of rows proportional to
    its ADASYN density ratio

        r_i = (fraction of MAJORITY-class rows among the kd nearest neighbours of
               anchor i across the WHOLE training feature space -- anchors + normals),

    so anchors sitting in a dense region of normals (the boundary, harder cases) are
    over-synthesised. This isolates ADASYN's single idea -- difficulty-adaptive
    allocation -- on top of SMOTE at equal budget (if SMOTE-tab ~ this control, the
    adaptivity contributes nothing).

    Same input/output conventions as tabular_smote_rows."""
    tm = det.train_graph.ndata['train_mask']
    labels = det.train_graph.ndata['label']
    anchors = (tm & (labels == 1)).nonzero().squeeze(1).cpu().numpy()
    normals = (tm & (labels == 0)).nonzero().squeeze(1).cpu().numpy()
    label_dtype = labels.cpu().numpy().dtype
    if anchors.size < 2:
        return np.empty((0, feat.shape[1])), np.empty((0,), dtype=label_dtype)

    F = feat.detach().cpu().numpy()
    A = F[anchors]                                           # (n_anch, d)
    # interpolation siblings = anchor-to-anchor kNN (exactly tabular SMOTE)
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (A @ A.T)
    np.fill_diagonal(d2, np.inf)
    kk = min(k, len(anchors) - 1)
    knn = np.argsort(d2, axis=1)[:, :kk]

    # ADASYN density ratio r_i over anchors+normals (blockwise to bound memory)
    total = n_synth_per_anchor * len(anchors)               # budget matched to SMOTE
    if normals.size == 0:
        g = np.full(len(anchors), n_synth_per_anchor, dtype=int)
    else:
        allX = np.concatenate([A, F[normals]])              # anchors (0..n_anch-1) then normals
        is_norm = np.concatenate([np.zeros(len(anchors)), np.ones(len(normals))]).astype(bool)
        allsq = (allX ** 2).sum(1)
        kd_eff = min(kd, len(allX) - 1)
        r = np.empty(len(anchors))
        for s in range(0, len(anchors), 256):
            blk = A[s:s + 256]
            dd = (blk ** 2).sum(1)[:, None] + allsq[None, :] - 2.0 * (blk @ allX.T)
            dd[np.arange(len(blk)), np.arange(s, s + len(blk))] = np.inf   # exclude self
            nn = np.argpartition(dd, kd_eff, axis=1)[:, :kd_eff]
            r[s:s + len(blk)] = is_norm[nn].mean(1)
        rs = r.sum()
        if rs <= 0:                                          # no anchor has a majority neighbour
            g = np.full(len(anchors), n_synth_per_anchor, dtype=int)
        else:
            g = np.maximum(1, np.round(r / rs * total)).astype(int)

    X_synth, y_synth = [], []
    for i in range(len(anchors)):
        for _ in range(int(g[i])):
            j = int(np.random.choice(knn[i]))
            lam = np.random.uniform(0, lam_max)
            X_synth.append(A[i] + lam * (A[j] - A[i]))
            y_synth.append(1)
    if not X_synth:
        return np.empty((0, feat.shape[1])), np.empty((0,), dtype=label_dtype)
    return np.stack(X_synth), np.array(y_synth, dtype=label_dtype)


def tabular_smote_rows(det, feat, k=5, n_synth_per_anchor=5, lam_max=1.0):
    """The "graph-free" control for graph_smote_rows: classic tabular SMOTE
    (Chawla 2002). The interpolation siblings are the anchor's k nearest
    neighbours IN FEATURE SPACE among the other anchors (the same revealed
    anomalies), not the forest-fire STRUCTURAL neighbours. Interpolation stays
    intra-class (both endpoints are anomalies), so lambda~U(0,lam_max) is safe.
    This isolates the contribution of the topology: if XGBGraphSMOTE ~ this
    control, the forest-fire burn (the graph) adds nothing over tabular SMOTE.

    Same input/output conventions as graph_smote_rows."""
    tm = det.train_graph.ndata['train_mask']
    labels = det.train_graph.ndata['label']
    anchors = (tm & (labels == 1)).nonzero().squeeze(1).cpu().numpy()
    label_dtype = labels.cpu().numpy().dtype
    if anchors.size < 2:
        return np.empty((0, feat.shape[1])), np.empty((0,), dtype=label_dtype)

    A = feat.detach().cpu().numpy()[anchors]                 # (n_anchors, d)
    sq = (A ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (A @ A.T)         # squared anchor-anchor distances (no 3D broadcast)
    np.fill_diagonal(d2, np.inf)                              # exclude self
    kk = min(k, len(anchors) - 1)
    knn = np.argsort(d2, axis=1)[:, :kk]                      # kk nearest anchors (indices into A)

    X_synth, y_synth = [], []
    for i in range(len(anchors)):
        for _ in range(n_synth_per_anchor):
            j = int(np.random.choice(knn[i]))
            lam = np.random.uniform(0, lam_max)
            X_synth.append(A[i] + lam * (A[j] - A[i]))
            y_synth.append(1)
    return np.stack(X_synth), np.array(y_synth, dtype=label_dtype)


def mgs_rows(X_min, n_new, K, rng):
    """Multivariate Gaussian SMOTE (Sakho et al. 2026, Algorithm 2): each row is
    drawn from N(mu, Sigma), with mu and Sigma the mean and the 1/(K+1) covariance
    of a uniformly drawn minority row and its K nearest minority neighbours.

    Drawn as mu + C^T z / sqrt(K+1), z ~ N(0, I_{K+1}), C the centred
    neighbourhood: its covariance is C^T C / (K+1) = Sigma exactly, and the d x d
    matrix is never formed (the mgs-grf package builds it: ~10 GB per centre on
    Flickr's Phi). Unlike the package, no 1e-8 I Cholesky jitter is added."""
    from sklearn.neighbors import NearestNeighbors
    X_min = np.asarray(X_min, dtype=np.float64)
    idx = NearestNeighbors(n_neighbors=K + 1).fit(X_min).kneighbors(
        X_min, return_distance=False)                       # the row itself + K neighbours
    centres = rng.integers(len(X_min), size=n_new)
    Z = rng.standard_normal((n_new, K + 1))
    out = np.empty((n_new, X_min.shape[1]))
    for r, c in enumerate(centres):
        P = X_min[idx[c]]
        mu = P.mean(axis=0)
        out[r] = mu + (P - mu).T @ Z[r] / np.sqrt(K + 1)
    return out


def imblearn_resample(train_X, train_y, kind, seed, k_neighbors=5, over_ratio=None,
                      return_audit=False):
    """ENCODER-AGNOSTIC over/under-sampling of the aggregated training rows, via
    imbalanced-learn. Operates directly on already-aggregated (X, y) -> pluggable
    as-is into the tree detectors (XGBGraph/RFGraph), without touching message
    passing.

    `kind`: 'random' (RandomOverSampler = naive duplication, THE control), 'smote'
    (vanilla SMOTE, the paper's `smote_phi` arm), 'rus' (RandomUnderSampler:
    removes normals), 'rose' (ROSE, see below), 'borderline' (BorderlineSMOTE),
    'svm' (SVMSMOTE), 'kmeans' (KMeansSMOTE). Unlike the in-house *_rows functions
    (which return ONLY the synthetic rows to concatenate), imblearn returns the
    WHOLE resampled set (originals + syntheses): it is returned as-is (the mixin
    REPLACES, it does not concatenate). `sampling_strategy='auto'` by default ->
    minority rebalanced up to the majority (the standard SMOTE setting).
    `over_ratio` also accepts an imblearn dict {class: target count} for a dose in
    EXACT COUNTS (the launcher's rule d, alpha>1 included).

    Scarce-label guardrails (the paper's target regime):
      - k_neighbors bounded to n_min-1; with <2 anomalies interpolation is
        impossible -> fall back to RandomOverSampler (duplication);
      - Borderline/SVM/KMeans-SMOTE can RAISE (no usable cluster / borderline /
        minority SV) -> fall back to SMOTE then to duplication, so a trial never
        crashes. Every fallback is logged (how often they fire is itself a signal
        of the method's fragility).
    Reproducible through `seed`. With `return_audit=True`, returns (X, y, audit)
    where audit records the requested/effective method, the fallback reason and
    the effective k -- never a silent change of identity.

    ROSE (Menardi & Torelli 2014) = `RandomOverSampler(shrinkage=ROSE_SHRINKAGE)`:
    imblearn documents the smoothed bootstrap as ROSE and implements the canonical
    window h_j = (4 / ((d+2) n))^(1/(d+4)) * sigma_j (sigma_j = standard deviation
    of dimension j over the drawn class). Where SMOTE interpolates BETWEEN two
    anomalies (syntheses confined to the convex hull) and 'random' duplicates,
    ROSE draws an anchor then perturbs it with a Gaussian kernel. CAUTION: the
    exponent 1/(d+4) tends to 0 as d grows, so on Phi (d = 3 * feat_dim) the factor
    tends to 1 and h_j -> sigma_j: ROSE degenerates there into noise of the same
    amplitude as the class dispersion. That is the method's canonical behaviour;
    `audit['shrinkage']` keeps it legible.
    """
    from imblearn.over_sampling import (RandomOverSampler, SMOTE, ADASYN, BorderlineSMOTE,
                                        SVMSMOTE, KMeansSMOTE)
    from imblearn.under_sampling import RandomUnderSampler
    y = np.asarray(train_y)
    n_min = int((y == 1).sum())
    n_maj = int((y == 0).sum())
    audit = {'requested': kind, 'effective': kind, 'fallback_reason': None, 'k_eff': None}

    def ret(res, effective=None, reason=None):
        if effective is not None:
            audit['effective'] = effective
        if reason is not None:
            audit['fallback_reason'] = reason
        return (res[0], res[1], audit) if return_audit else (res[0], res[1])

    if kind == 'rus':
        # uniform undersampling of the normals without replacement; float strat = target n_min/n_maj
        if n_min == 0 or n_maj <= n_min:
            return ret((train_X, train_y), effective='identity', reason='nothing_to_remove')
        strat = 'auto' if over_ratio in (None, 'auto') else over_ratio
        rus = RandomUnderSampler(sampling_strategy=strat, random_state=seed)
        return ret(rus.fit_resample(train_X, y))

    # dose: 'auto' (=1.0, full balance), float = target minority/majority ratio AFTER
    # resampling, dict = exact target counts per class.
    if isinstance(over_ratio, dict):
        strat = over_ratio
        target = int(over_ratio.get(1, n_min))
    elif over_ratio in (None, 'auto'):
        strat, target = 'auto', n_maj
    else:
        strat = float(over_ratio)
        target = round(strat * n_maj)
    if n_min == 0 or target <= n_min:                # target <= current minority: nothing to add
        return ret((train_X, train_y), effective='identity', reason='target_not_above_current')
    if kind == 'random':
        return ret(RandomOverSampler(sampling_strategy=strat, random_state=seed).fit_resample(train_X, y))
    if kind == 'rose':
        # n_min == 1: sigma is zero -> the kernel collapses and ROSE reverts to duplication.
        audit['shrinkage'] = ROSE_SHRINKAGE
        if n_min == 1:
            audit['fallback_reason'] = 'single_minority_row_zero_bandwidth'
        return ret(RandomOverSampler(sampling_strategy=strat, shrinkage=ROSE_SHRINKAGE,
                                     random_state=seed).fit_resample(train_X, y))
    k = min(k_neighbors, n_min - 1)
    audit['k_eff'] = k
    if k < 1:                                        # <2 anomalies: no interpolation possible
        print('imblearn {}: {} labelled anomal(y/ies) -> RandomOverSampler fallback'.format(kind, n_min))
        return ret(RandomOverSampler(sampling_strategy=strat, random_state=seed).fit_resample(train_X, y),
                   effective='random', reason='fewer_than_2_minority_rows')
    if k < k_neighbors:                              # audited reduction k = n_min - 1, never silent
        audit['fallback_reason'] = 'k_neighbors_reduced_to_{}'.format(k)
    m = min(10, n_min + n_maj - 1)                   # neighbourhood for danger / SV detection
    try:
        if kind == 'smote':
            samp = SMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k)
        elif kind == 'adasyn':
            samp = ADASYN(sampling_strategy=strat, random_state=seed, n_neighbors=k)
        elif kind == 'borderline':
            samp = BorderlineSMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k, m_neighbors=m)
        elif kind == 'svm':
            samp = SVMSMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k, m_neighbors=m)
        elif kind == 'kmeans':
            samp = KMeansSMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k,
                               cluster_balance_threshold='auto')
        else:
            raise ValueError('unknown imblearn kind: ' + repr(kind))
        res = samp.fit_resample(train_X, y)
        if kind == 'adasyn' and int((res[1] == 1).sum()) != target:
            synth, need = res[0][len(y):], target - n_min
            rng = np.random.default_rng(seed)
            idx = np.arange(len(synth)) if len(synth) >= need else np.r_[np.arange(len(synth)), rng.choice(len(synth), need - len(synth))]
            res = (np.r_[train_X, synth[idx[:need]]], np.r_[y, np.ones(need, dtype=y.dtype)])
            audit['count_adjustment'] = 'trim_or_repeat_to_exact_target'
        # Borderline/SVM/KMeans-SMOTE can return the input UNCHANGED without raising
        # when their selection is empty (no anomaly "in danger", no minority SV, no
        # retained cluster). Without this check the trial would be recorded under the
        # identity of the requested method even though not one row was synthesised:
        # a silent identity, exactly what the audit exists to forbid.
        n_after = int((np.asarray(res[1]) == 1).sum())
        audit['n_pos_after'] = n_after
        if n_after <= n_min:
            return ret(res, effective='identity', reason='no_rows_generated')
        return ret(res)
    except (ValueError, RuntimeError) as exc:
        print('imblearn {} a leve ({}) -> repli SMOTE/dup'.format(kind, exc))
        try:
            return ret(SMOTE(sampling_strategy=strat, random_state=seed, k_neighbors=k).fit_resample(train_X, y),
                       effective='smote', reason='raised: {}'.format(exc))
        except (ValueError, RuntimeError):
            return ret(RandomOverSampler(sampling_strategy=strat, random_state=seed).fit_resample(train_X, y),
                       effective='random', reason='raised: {}'.format(exc))
