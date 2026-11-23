"""Converts the "injection support" graphs (Amazon-Photo, Amazon-Computers,
Coauthor-CS -- normally PyG loaders, fetched here as raw .npz to avoid a PyG
dependency) to the engine.dataset.Dataset DGL format, INJECTING anomalies into them.

Injection recipe = the DOMINANT / CoLA / SL-GAD lineage, identical to the family
already in the repo (cora, blogcatalog, flickr, ...) so the two stay comparable:
    - STRUCTURAL anomalies: q cliques of size CLIQUE_SIZE (dense neighbourhoods)
    - CONTEXTUAL anomalies: feature swap towards the most distant of
      K_CANDIDATES random candidates, 50/50 with the structural ones.
CLIQUE_SIZE is the anomaly-density dial: vary it to change how dense the injected
structural neighbourhoods are.

Each output graph carries the ndata the pipeline expects:
    feature      [n, d] float32
    label        [n]    int64   (1 = injected anomaly)
    train_masks  [n, T] uint8   stratified 40/20/40 splits, T trials
    val_masks    [n, T] uint8
    test_masks   [n, T] uint8

Injection is DETERMINISTIC (fixed SEED): graph and labels are written once and
shared by every trial; only the masks vary column by column.
"""
import os
import urllib.request
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
import dgl
from dgl.data.utils import save_graphs

from convert_mat_datasets import build_masks   # same mask contract (40/20/40, 20 trials)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('GGDA_DATA_DIR', ROOT / 'data')).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR
RAW = DATA_DIR / 'raw_npz'
OUT = DATA_DIR
BASE_URL = 'https://github.com/shchur/gnn-benchmark/raw/master/data/npz'

# remote .npz file -> output dataset name (as used in the code)
DATASETS = {
    'amazon_electronics_photo.npz': 'amazon-photo',
    'amazon_electronics_computers.npz': 'amazon-computers',
    'ms_academic_cs.npz': 'coauthor-cs',
}

SEED = 3407
ANOM_RATE = 0.05        # target ~5% (comparable to the existing injected family)
CLIQUE_SIZE = 15        # structural clique size = the anomaly-density dial
K_CANDIDATES = 50       # candidates drawn for the contextual swap (most distant wins)


def _load_npz(path):
    """CSR adjacency + CSR features from a shchur/gnn-benchmark .npz."""
    f = np.load(path, allow_pickle=True)
    adj = sp.csr_matrix((f['adj_data'], f['adj_indices'], f['adj_indptr']),
                        shape=tuple(f['adj_shape']))
    attr = sp.csr_matrix((f['attr_data'], f['attr_indices'], f['attr_indptr']),
                         shape=tuple(f['attr_shape']))
    return adj, np.asarray(attr.todense(), dtype=np.float32)


def _inject(adj, feat, rng, eligible=None, clique_size=CLIQUE_SIZE,
            k_candidates=K_CANDIDATES):
    """Inject structural cliques + contextual swaps. Returns (adj', feat', labels,
    is_struct). `eligible` (node ids; default = every node, the published
    supports) is the only pool injected nodes AND contextual candidates are drawn
    from, and ANOM_RATE is taken of that pool. `k_candidates` = number of
    uniform candidates per swap (1 = a random donor, no selection by distance)."""
    n = adj.shape[0]
    source = n if eligible is None else np.asarray(eligible)   # int n == arange(n) for rng
    labels = np.zeros(n, dtype=np.int64)
    is_struct = np.zeros(n, dtype=bool)
    n_anom = int(round(ANOM_RATE * (n if eligible is None else len(source))))
    n_struct = (n_anom // 2 // clique_size) * clique_size   # multiple of the clique size
    n_context = n_anom - n_struct

    # --- structural: full cliques over still-normal nodes ---
    adj = adj.tolil()
    pool = rng.permutation(source)
    ptr = 0
    q = n_struct // clique_size
    for _ in range(q):
        members = pool[ptr:ptr + clique_size]
        ptr += clique_size
        for i in members:
            for j in members:
                if i != j:
                    adj[i, j] = 1.0
        labels[members] = 1
        is_struct[members] = True
    adj = adj.tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()

    # --- contextual: replace the feature with the most distant candidate ---
    remaining = pool[ptr:]
    ctx_targets = remaining[labels[remaining] == 0][:n_context]
    feat = feat.copy()
    for v in ctx_targets:
        cand = rng.choice(source, size=k_candidates, replace=False)
        d = np.linalg.norm(feat[cand] - feat[v], axis=1)
        feat[v] = feat[cand[int(np.argmax(d))]]
        labels[v] = 1
    return adj, feat, labels, is_struct


def convert(fname, outname):
    os.makedirs(RAW, exist_ok=True)
    path = RAW / fname
    if not os.path.exists(path):
        print('download {} ...'.format(fname))
        urllib.request.urlretrieve('{}/{}'.format(BASE_URL, fname), path)

    adj, feat = _load_npz(path)
    adj = adj + adj.T           # undirected
    adj.data[:] = 1.0           # binarise
    adj.setdiag(0)              # drop self-loops
    adj.eliminate_zeros()

    rng = np.random.RandomState(SEED)
    adj, feat, labels, _ = _inject(adj, feat, rng)
    n = adj.shape[0]

    g = dgl.from_scipy(adj)
    g.ndata['feature'] = torch.from_numpy(feat)
    g.ndata['label'] = torch.from_numpy(labels)
    tr, va, te = build_masks(labels, n)
    g.ndata['train_masks'] = tr
    g.ndata['val_masks'] = va
    g.ndata['test_masks'] = te

    OUT.mkdir(parents=True, exist_ok=True)
    save_graphs(str(OUT / outname), [g])
    print('{:18} nodes={:6} edges={:8} feat={:5} anom={:5} ({:.1f}%) -> {}/{}'.format(
        outname, n, g.num_edges(), feat.shape[1], int(labels.sum()),
        labels.mean() * 100, OUT, outname))


# --- E7: the SAME recipe injected into ORGANIC graphs ----------------------
# `<host>_<tag><seed>`: the organic anomalies stay in the graph as context (edges
# and attributes untouched) but are never injected, never contextual candidates,
# and are dropped from the labelled pool through `mark` (the evaluable-node flag
# launcher.evaluable_nodes already honours). label = 1 for injected nodes only.
ORGANIC_HOSTS = ('weibo', 'yelp', 'questions', 'reddit', 'fdcompcn', 'tolokers')
ORGANIC_SEEDS = (3407, 3408, 3409)      # independent injection realisations
DIRECTED_HOSTS = ('weibo', 'questions')  # of the five primary hosts


def _degree_clique(adj):
    """A-priori sensitivity rule: m = clip(round(median total degree), 5, 50),
    total degree = distinct neighbours in either direction, self excluded."""
    und = adj + adj.T
    return int(np.clip(round(float(np.median(und.getnnz(axis=1)))), 5, 50))


def inject_organic(host, seed, tag='inj', degree_clique=False, symmetrize=False,
                   recipe='dom', k_candidates=K_CANDIDATES):
    """Host edges keep their native direction (the graph the organic task is run
    on); only the clique edges are added, in both directions, as in `_inject`.
    Self-loops are removed for the injection and restored on every node, which
    is how engine.dataset.Dataset serves every host. `symmetrize` instead applies
    convert()'s undirected preprocessing to the host first. `recipe='dn'` is
    the degree- and norm-preserving `_inject_dn` (undirected hosts only)."""
    outname = '{}_{}{}'.format(host, tag, seed)
    assert not (OUT / outname).exists(), '{} exists: never overwritten'.format(outname)
    g0 = dgl.remove_self_loop(dgl.load_graphs(str(DATA_DIR / host))[0][0])
    n = g0.num_nodes()
    src, dst = (e.numpy() for e in g0.edges())
    adj = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n))
    if symmetrize:
        adj = adj + adj.T
    adj.data[:] = 1.0
    organic = g0.ndata['label'].numpy().astype(bool)
    normal = np.flatnonzero(~organic)
    m = _degree_clique(adj) if degree_clique else CLIQUE_SIZE

    feat0, rng = g0.ndata['feature'].numpy().astype(np.float32), np.random.RandomState(seed)
    if recipe == 'dn':
        assert symmetrize, 'edge swaps need an undirected host'
        adj, feat, labels, is_struct, audit = _inject_dn(
            adj, feat0, rng, clique_size=m, eligible=normal)
        print(outname, audit, flush=True)
    else:
        adj, feat, labels, is_struct = _inject(adj, feat0, rng, eligible=normal, clique_size=m,
                                               k_candidates=k_candidates)
    assert not labels[organic].any()

    g = dgl.add_self_loop(dgl.from_scipy(adj))
    g.ndata['feature'] = torch.from_numpy(feat)
    g.ndata['label'] = torch.from_numpy(labels)
    g.ndata['mark'] = torch.from_numpy((~organic).astype(np.uint8))
    g.ndata['organic_label'] = torch.from_numpy(organic.astype(np.int64))
    g.ndata['str_anomaly_label'] = torch.from_numpy(is_struct.astype(np.uint8))
    g.ndata['attr_anomaly_label'] = torch.from_numpy(
        ((labels == 1) & ~is_struct).astype(np.uint8))
    # official-mask contract only (never used under P0); evaluable nodes only
    for key, part in zip(('train_masks', 'val_masks', 'test_masks'),
                         build_masks(labels[normal], len(normal))):
        full = torch.zeros(n, part.shape[1], dtype=torch.uint8)
        full[normal] = part
        g.ndata[key] = full

    save_graphs(str(OUT / outname), [g])
    print('{:24} nodes={:6} edges={:8} feat={:4} clique={:2} struct={:5} ctx={:5} '
          'evaluable={:6} prevalence={:.2f}% (organic masked={})'.format(
              outname, n, g.num_edges(), feat.shape[1], m, int(is_struct.sum()),
              int(labels.sum() - is_struct.sum()), len(normal),
              labels[normal].mean() * 100, int(organic.sum())))


# --- A second recipe on the same support graphs -----------------------------
# `dn` = degree- and norm-preserving variant of `_inject`, aimed at the two leaks
# Huang et al. (ICDE 2023) identified in the DOMINANT/CoLA recipe:
#   - STRUCTURAL: the m = CLIQUE_SIZE members of a group are wired together by
#     double edge swaps (a-x, b-y) -> (a-b, x-y), a, b in the group, x, y
#     outside it: every node keeps its exact degree, the group becomes dense.
#   - CONTEXTUAL: the swap donor is the most distant of the K_CANDIDATES
#     eligible nodes whose L2 norm is closest to the target's, instead of
#     K_CANDIDATES uniform draws: the feature norm barely moves.
# Anomaly count, structural/contextual split and group size are those of
# `_inject`. `dom` = the original recipe at another seed (3407 is the archived
# benchmark file), so both recipes have three realisations on the same graph.
RECIPE_SUPPORTS = tuple(DATASETS.items())
RECIPE_SEEDS = (3407, 3408, 3409)
LADDER_K = (1, 2, 5, 15)
LADDER_SEEDS = (3408, 3409)


def _inject_dn(adj, feat, rng, clique_size=CLIQUE_SIZE, eligible=None):
    """Degree-preserving groups + norm-matched swaps on an undirected adj.
    Returns (adj', feat', labels, is_struct, audit). `eligible` as in `_inject`."""
    n = adj.shape[0]
    source = n if eligible is None else np.asarray(eligible)
    labels = np.zeros(n, dtype=np.int64)
    is_struct = np.zeros(n, dtype=bool)
    n_anom = int(round(ANOM_RATE * (n if eligible is None else len(source))))
    n_struct = (n_anom // 2 // clique_size) * clique_size
    n_context = n_anom - n_struct
    nbrs = [set(adj.indices[adj.indptr[i]:adj.indptr[i + 1]]) for i in range(n)]
    degree0 = np.array([len(s) for s in nbrs])

    pool = rng.permutation(source)
    ptr, swaps, possible = 0, 0, 0
    for _ in range(n_struct // clique_size):
        members = pool[ptr:ptr + clique_size]
        ptr += clique_size
        group = set(members.tolist())
        labels[members] = 1
        is_struct[members] = True
        pairs = [(a, b) for i, a in enumerate(members) for b in members[i + 1:]]
        possible += len(pairs)
        for idx in rng.permutation(len(pairs)):
            a, b = pairs[idx]
            if b in nbrs[a]:
                continue
            xs = [x for x in nbrs[a] if x not in group]
            ys = [y for y in nbrs[b] if y not in group]
            if not xs or not ys:
                continue
            done = False
            for x in rng.permutation(xs):
                for y in rng.permutation(ys):
                    if x != y and y not in nbrs[x]:
                        for u, v in ((a, x), (b, y)):
                            nbrs[u].discard(v); nbrs[v].discard(u)
                        for u, v in ((a, b), (x, y)):
                            nbrs[u].add(v); nbrs[v].add(u)
                        swaps += 1
                        done = True
                        break
                if done:
                    break
    assert np.array_equal(degree0, [len(s) for s in nbrs]), 'degree drift'
    rows = np.repeat(np.arange(n), [len(s) for s in nbrs])
    cols = np.fromiter((v for s in nbrs for v in sorted(s)), dtype=np.int64)
    adj = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))

    remaining = pool[ptr:]
    ctx_targets = remaining[labels[remaining] == 0][:n_context]
    feat = feat.copy()
    norm = np.linalg.norm(feat, axis=1)
    ratios = []
    for v in ctx_targets:
        order = rng.permutation(source)
        order = order[order != v]
        cand = order[np.argsort(np.abs(norm[order] - norm[v]), kind='stable')[:K_CANDIDATES]]
        d = np.linalg.norm(feat[cand] - feat[v], axis=1)
        new = feat[cand[int(np.argmax(d))]]
        ratios.append(float(np.linalg.norm(new) / max(norm[v], 1e-12)))
        feat[v] = new
        labels[v] = 1
    intra = sum(len(nbrs[a] & set(pool[:ptr].tolist())) for a in pool[:ptr]) // 2
    audit = dict(swaps=swaps, intra_group_edges=intra, intra_group_pairs=possible,
                 norm_ratio_median=float(np.median(ratios)),
                 norm_ratio_p05_p95=[float(np.quantile(ratios, .05)),
                                     float(np.quantile(ratios, .95))])
    return adj, feat, labels, is_struct, audit


def inject_recipe(fname, base, seed, recipe, k_candidates=K_CANDIDATES, outname=None):
    """`<base>_<recipe><seed>` on the support graph exactly as `convert` loads it."""
    outname = outname or '{}_{}{}'.format(base, recipe, seed)
    assert not (OUT / outname).exists(), '{} exists: never overwritten'.format(outname)
    adj, feat = _load_npz(RAW / fname)
    adj = adj + adj.T
    adj.data[:] = 1.0
    adj.setdiag(0)
    adj.eliminate_zeros()
    rng = np.random.RandomState(seed)
    if recipe == 'dom':
        adj, feat, labels, is_struct = _inject(adj, feat, rng, k_candidates=k_candidates)
        audit = {}
    elif recipe == 'dn':
        adj, feat, labels, is_struct, audit = _inject_dn(adj, feat, rng)
    else:
        raise ValueError(recipe)
    n = adj.shape[0]
    g = dgl.add_self_loop(dgl.from_scipy(adj))     # what engine.dataset.Dataset serves for `base`
    g.ndata['feature'] = torch.from_numpy(feat)
    g.ndata['label'] = torch.from_numpy(labels)
    g.ndata['str_anomaly_label'] = torch.from_numpy(is_struct.astype(np.uint8))
    g.ndata['attr_anomaly_label'] = torch.from_numpy(((labels == 1) & ~is_struct).astype(np.uint8))
    tr, va, te = build_masks(labels, n)
    g.ndata['train_masks'], g.ndata['val_masks'], g.ndata['test_masks'] = tr, va, te
    save_graphs(str(OUT / outname), [g])
    print('{:26} nodes={:6} edges={:8} struct={:4} ctx={:4} {}'.format(
        outname, n, g.num_edges(), int(is_struct.sum()),
        int(labels.sum() - is_struct.sum()), audit), flush=True)


if __name__ == '__main__':
    import sys
    if sys.argv[1:] == ['recipes']:
        for fname, base in RECIPE_SUPPORTS:
            for seed in RECIPE_SEEDS:
                inject_recipe(fname, base, seed, 'dn')
                if seed != SEED:
                    inject_recipe(fname, base, seed, 'dom')
        sys.exit()
    if sys.argv[1:] == ['organic']:
        for host in ORGANIC_HOSTS:
            for seed in ORGANIC_SEEDS:
                inject_organic(host, seed)                       # primary + tolokers extra
        for host in ORGANIC_HOSTS[:5]:
            inject_organic(host, SEED, tag='injdeg', degree_clique=True)
        for host in DIRECTED_HOSTS:
            inject_organic(host, SEED, tag='injsym', symmetrize=True)
        sys.exit()
    if sys.argv[1:] == ['k-ladder']:   # the DOMINANT/CoLA recipe with k swap candidates
        # Same seeds as the standard realisations, hence the same cliques and the
        # same swap targets: only the donors change with k (k = 50 is the recipe).
        for k in LADDER_K:
            for seed in LADDER_SEEDS:
                for fname, base in RECIPE_SUPPORTS:
                    inject_recipe(fname, base, seed, 'dom', k_candidates=k,
                                  outname='{}_domk{}s{}'.format(base, k, seed))
                for host in ORGANIC_HOSTS:
                    inject_organic(host, seed, tag='injsymk{}s'.format(k), symmetrize=True,
                                   k_candidates=k)
        sys.exit()
    if sys.argv[1:] == ['organic-recipes']:   # both recipes on the symmetrised hosts
        for host in ORGANIC_HOSTS:
            for seed in ORGANIC_SEEDS:
                inject_organic(host, seed, tag='injsymdn', symmetrize=True, recipe='dn')
                if not (OUT / '{}_injsym{}'.format(host, seed)).exists():
                    inject_organic(host, seed, tag='injsym', symmetrize=True)
        sys.exit()
    for fname, outname in DATASETS.items():
        convert(fname, outname)
