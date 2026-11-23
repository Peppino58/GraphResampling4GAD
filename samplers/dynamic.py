"""DYNAMIC sampling blocks for ResamplingGNNDetector (models/detector.py).

Per-epoch resampling decomposes into two orthogonal axes, each a registry of
short functions:

  SEEDERS     which nodes seed the epoch -- detector -> index tensor. The
              DataLoader is rebuilt every epoch, so a stochastic seeder draws
              fresh seeds on each call.
  EXPANSIONS  how each seed becomes a subgraph -- detector -> (DGL sampler,
              unpack), where unpack reduces a DataLoader batch to a subgraph.

A dynamic trainer is one seeder x expansion pair. TRAINER_ALIASES keeps the
historical names for detector-internal compatibility.
"""

import dgl
import numpy as np
import torch

from samplers.base import CSRAdj
from samplers.sffs import sffs_np

SEEDERS = {}
EXPANSIONS = {}


def seeder(name):
    def register(fn):
        SEEDERS[name] = fn
        return fn
    return register


def expansion(name):
    def register(fn):
        EXPANSIONS[name] = fn
        return fn
    return register


TRAINER_ALIASES = {
    'shadow': ('labeled', 'khop'),   # ShaDow-GNN baseline
    'anom':   ('anom', 'khop'),      # anomaly-aware seeds, k-hop expansion
    'dsffs':  ('anom', 'ff'),        # anomaly-aware seeds, forest-fire expansion
}


def trainer_axes(name):
    """Resolve a trainer name ('shadow'/'anom'/'dsffs' or 'seeder:expansion')
    into a pair validated against the registries."""
    pair = TRAINER_ALIASES.get(name) or tuple(name.split(':'))
    if len(pair) != 2 or pair[0] not in SEEDERS or pair[1] not in EXPANSIONS:
        raise ValueError("unknown trainer '{}' (aliases: {}; seeders: {}; expansions: {})".format(
            name, sorted(TRAINER_ALIASES), sorted(SEEDERS), sorted(EXPANSIONS)))
    return pair


# ---- Seeders -----------------------------------------------------------------------

@seeder('labeled')
def _labeled(det):
    """Seeds = labelled train nodes (original ShaDow behaviour)."""
    return det.train_graph.ndata['train_mask'].nonzero().squeeze(1).to(det.train_graph.idtype)


@seeder('anom')
def _anom(det):
    """Anomaly-aware seeds: every revealed anomaly (anchors -- a guaranteed
    minority inside the subgraphs, which supports AUPRC) plus a fresh draw of
    random train-graph nodes (global context -- preserves calibration and hence
    AUROC; redrawing each epoch regularises). `global_ratio` sets the context
    size as a fraction of the nodes (default 0.1)."""
    tm = det.train_graph.ndata['train_mask']
    pos = (tm & (det.train_graph.ndata['label'] == 1)).nonzero().squeeze(1)
    n = det.train_graph.num_nodes()
    m = max(int(det.model_config.get('global_ratio', 0.1) * n), pos.numel())
    rand = torch.randperm(n, device=pos.device)[:m]
    return torch.cat([pos, rand]).unique().to(det.train_graph.idtype)


# ---- Expansions --------------------------------------------------------------------

@expansion('khop')
def _khop(det):
    """ShaDow k-hop subgraph around each seed batch. `fanouts` is the number of
    neighbours sampled per hop (default [10, 10], i.e. 2 hops)."""
    sampler = dgl.dataloading.ShaDowKHopSampler(det.model_config.get('fanouts', [10, 10]))
    return sampler, lambda batch: batch[-1]        # ShaDow returns (in, out, subg)


@expansion('ff')
def _forest_fire(det):
    """One forest-fire burn per seed (the SFFS core, cf. samplers/sffs.py):
    connected subgraphs of variable, stochastic shape. `B` is the node budget
    per burn (default 20), `p` the propagation probability (default 0.6). The
    bidirected CSR adjacency is built once and cached on the detector."""
    if getattr(det, '_ff_adj_cache', None) is None:
        g = det.train_graph.cpu()
        g = dgl.to_bidirected(g if g.is_homogeneous else dgl.to_homogeneous(g))
        adj_fn = g.adj_tensors if hasattr(g, 'adj_tensors') else g.adj_sparse
        indptr, indices, _ = adj_fn('csr')
        det._ff_adj_cache = CSRAdj(indptr.numpy(), indices.numpy())
    sampler = SFFSBatchSampler(det._ff_adj_cache, det.train_graph.num_nodes(),
                               det.model_config.get('B', 20), det.model_config.get('p', 0.6))
    return sampler, lambda batch: batch            # the sampler already returns the subgraph


class SFFSBatchSampler(dgl.dataloading.Sampler):
    """Forest-fire DGL sampler, used by the 'ff' expansion.

    For each seed batch: one independent forest-fire burn per seed, union of the
    reached nodes, then the induced subgraph. The _visited/_stamp buffer avoids
    reallocating on every burn."""

    def __init__(self, adj, num_nodes, B=20, p=0.6):
        super().__init__()
        self.adj, self.B, self.p = adj, B, p
        self._visited = np.zeros(num_nodes, dtype=np.int64)
        self._stamp = 0

    def sample(self, g, indices):
        nodes = set()
        for s in indices.cpu().numpy():
            self._stamp += 1
            nodes.update(sffs_np(self.adj, int(s), self.p, self.B, self._visited, self._stamp))
        sub = torch.as_tensor(sorted(nodes), dtype=g.idtype, device=g.device)
        return g.subgraph(sub)
