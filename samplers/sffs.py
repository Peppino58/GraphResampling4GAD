import math
import random
from collections import deque

import numpy as np

from samplers.base import StaticGraphAugmenter


SCHEMAS = {
    'ANNA': ['A', 'N', 'N', 'A'],     # anomaly -> normal -> normal -> anomaly
    'ANA':  ['A', 'N', 'A'],          # anomaly -> normal -> anomaly
    'ANAN': ['A', 'N', 'A', 'N'],     # anomaly -> normal -> anomaly -> normal
}


def _validate_reignition_flag(value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(
            "enable_reignition must be a boolean, received {!r}".format(value)
        )
    return bool(value)


def sffs(adj, init_nodes, p, B, max_depth=None, enable_reignition=False):
    """Subgraph Forest Fire Sampling: a randomised BFS that "burns", on each
    dequeue, a fraction (drawn from a triangular law) of the current node's
    unvisited neighbours. Returns a connected set of at most B nodes. With
    init_nodes={seed} and max_depth=None this is the base sampler.

    If ``enable_reignition`` is true and the queue dies out before ``B``, a node
    of the already-burned frontier is chosen uniformly and pushed back. The fire
    thus stays connected to its seed and restarts until it fills ``B`` or
    exhausts the component (or the ball allowed by ``max_depth``). False
    preserves the historical behaviour exactly, including how it consumes the
    random generators."""
    enable_reignition = _validate_reignition_flag(enable_reignition)
    S_sub = set(init_nodes)
    visited = set(init_nodes)
    queue = deque((n, 0) for n in init_nodes)             # (node, depth)
    depth = {n: 0 for n in init_nodes}
    while len(S_sub) < B:
        if not queue:
            if not enable_reignition:
                break
            frontier = [
                v for v in sorted(S_sub)
                if (max_depth is None or depth[v] < max_depth)
                and any(int(u) not in visited for u in adj[v])
            ]
            if not frontier:
                break
            v = random.choice(frontier)
            queue.append((v, depth[v]))

        v, d = queue.popleft()
        if max_depth is not None and d >= max_depth:
            continue
        Nu = [int(u) for u in adj[v] if int(u) not in visited]
        if not Nu:
            continue
        frac = np.random.triangular(0, p, 1)              # burned fraction
        x = max(1, min(int(math.floor(frac * len(Nu))), B - len(S_sub)))
        for u in random.sample(Nu, x):
            S_sub.add(u)
            visited.add(u)
            depth[u] = d + 1
            queue.append((u, d + 1))
    return S_sub                                          # connected, |S_sub| <= B


def sffs_np(
    adj, seed, p, B, visited, stamp, enable_reignition=False, rng=None,
):
    """Numpy version of `sffs` (same draws: triangular fraction, sample without
    replacement), for PER-EPOCH resampling where the python loop becomes the
    bottleneck (high-degree graphs, e.g. tfinance). `visited` is an integer
    buffer of size n marked with `stamp` (a fresh stamp per seed avoids an O(n)
    reset). Returns the list of burned nodes. ``enable_reignition`` applies the
    same local restart as `sffs` (without a depth limit). ``rng`` supplies a
    local numpy generator; by default the historical global generator is kept.
    As in the project's DGL CSR, each adjacency row must hold unique neighbours."""
    enable_reignition = _validate_reignition_flag(enable_reignition)
    draw = rng if rng is not None else np.random
    S = [seed]
    visited[seed] = stamp
    queue = deque([seed])
    while len(S) < B:
        if not queue:
            if not enable_reignition:
                break
            frontier = [
                v for v in sorted(S)
                if np.any(visited[adj[v]] != stamp)
            ]
            if not frontier:
                break
            queue.append(int(draw.choice(frontier)))

        v = queue.popleft()
        nbrs = adj[v]
        nu = nbrs[visited[nbrs] != stamp]
        if nu.size == 0:
            continue
        frac = draw.triangular(0, p, 1)
        x = max(1, min(int(math.floor(frac * nu.size)), B - len(S)))
        for u in draw.choice(nu, size=x, replace=False):
            u = int(u)
            S.append(u)
            visited[u] = stamp
            queue.append(u)
    return S


def _type(u, seeds):
    return 'A' if u in seeds else 'N'                     # only revealed anomalies are typed 'A'


def find_schema_path(adj, seed, schema, seeds):
    """Typed backtracking search for a path following `schema` from `seed`."""
    def dfs(current, pos, path, visited):
        if pos == len(schema):
            return list(path)
        required = schema[pos]
        cands = [int(u) for u in adj[current]
                 if int(u) not in visited and _type(int(u), seeds) == required]
        random.shuffle(cands)
        for u in cands:
            path.append(u); visited.add(u)
            result = dfs(u, pos + 1, path, visited)
            if result is not None:
                return result
            path.pop(); visited.remove(u)                 # backtrack
        return None
    return dfs(seed, 1, [seed], {seed})


def random_typed_walk(adj, seed, schema, seeds):
    """Stochastic typed walk (no backtracking); returns a full path or None."""
    path, visited, current = [seed], {seed}, seed
    for pos in range(1, len(schema)):
        cands = [int(u) for u in adj[current]
                 if int(u) not in visited and _type(int(u), seeds) == schema[pos]]
        if not cands:
            return None
        current = random.choice(cands)
        path.append(current); visited.add(current)
    return path


def _restrict(adj, nodes):
    """Adjacency restricted to `nodes` (for the post-hoc fe_schema check)."""
    nodes = set(nodes)
    return {v: [int(u) for u in adj[v] if int(u) in nodes] for v in nodes}


def build_subgraph(strategy, adj, seed, seeds, p, B, enable_reignition=False):
    """Builds a subgraph from `seed`. Returns a set of nodes, or None if the seed
    is discarded (only the schema strategies can discard). Schema strategies try
    the schemas in order and keep the FIRST valid one. A/N typing uses nothing
    but membership in `seeds` (the revealed anomalies)."""
    if strategy == 'fe_generic':                          # free expansion, cannot fail
        return sffs(adj, {seed}, p, B, enable_reignition=enable_reignition)

    for schema in SCHEMAS.values():
        if strategy == 'fe_path':                         # path only (3-4 nodes)
            path = find_schema_path(adj, seed, schema, seeds)
            sub = set(path) if path is not None else None
        elif strategy == 'fe_schema':                     # depth-limited SFFS, then post-hoc check
            cand = sffs(
                adj, {seed}, p, B, max_depth=len(schema) - 1,
                enable_reignition=enable_reignition,
            )
            sub = cand if find_schema_path(_restrict(adj, cand), seed, schema, seeds) is not None else None
        elif strategy == 'fe_wind':                       # guarantee a path, then expand around it
            path = None
            for _ in range(200):
                path = random_typed_walk(adj, seed, schema, seeds)
                if path is not None:
                    break
            sub = sffs(
                adj, set(path), p, B, enable_reignition=enable_reignition,
            ) if path is not None else None
        else:
            raise ValueError('unknown strategy {}'.format(strategy))
        if sub is not None:
            return sub                                    # first valid schema
    return None


class SFFSAugmenter(StaticGraphAugmenter):
    """SFFS: around each revealed anomaly, grow a small connected subgraph by
    forest fire (`sffs` / `build_subgraph`), then clone it. Assembly and
    labelling are handled by `StaticGraphAugmenter.augment()` (each copy keeps
    the status of its original).

    `build_clones()` only produces the sets of nodes to clone. Config:
    B (budget=20), p (propagation probability=0.6), strategy ('fe_generic' by
    default; schema variants 'fe_path' / 'fe_schema' / 'fe_wind'),
    enable_reignition (False by default)."""

    def build_clones(self):
        B = self.config.get('B', 20)
        p = self.config.get('p', 0.6)
        strategy = self.config.get('strategy', 'fe_generic')
        enable_reignition = self.config.get('enable_reignition', False)
        if isinstance(enable_reignition, str):
            normalized = enable_reignition.strip().lower()
            if normalized not in {'true', 'false'}:
                raise ValueError(
                    "enable_reignition must be a boolean (true/false), received {!r}"
                    .format(enable_reignition)
                )
            enable_reignition = normalized == 'true'
        elif not isinstance(enable_reignition, (bool, np.bool_)):
            raise ValueError(
                "enable_reignition must be a boolean, received {!r}"
                .format(enable_reignition)
            )
        seeds = set(int(s) for s in self.revealed_anomaly_seeds())
        # seed_frac decouples the SFFS SEEDS from the training mask: the detector
        # may see 100% of the labels while cloning starts from only a fraction of
        # the revealed anomalies (seed_frac filters the seeds ONLY). np.random is
        # already reseeded by set_seed(seed) before augment() -> deterministic
        # per trial.
        seed_frac = self.config.get('seed_frac', 1.0)
        if seed_frac < 1.0 and len(seeds) > 1:
            arr = np.array(sorted(seeds))
            n_keep = max(1, int(round(len(arr) * seed_frac)))
            seeds = set(int(s) for s in np.random.choice(arr, size=n_keep, replace=False))
        adj = self.adj
        clones = []
        for seed in seeds:
            sub = build_subgraph(
                strategy, adj, seed, seeds, p, B,
                enable_reignition=bool(enable_reignition),
            )
            if sub:
                clones.append(sub)
        return clones
