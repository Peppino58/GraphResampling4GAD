"""Augmentation foundations for semi-supervised graph anomaly detection.

Context. A large graph where only a few nodes carry a label (anomaly / normal);
the vast majority is unlabelled. A GNN learns by message passing: at each layer
every node updates its representation by aggregating those of its neighbours.
Unlabelled nodes therefore remain useful -- they propagate information -- even
though they do not enter the loss, which covers labelled nodes only.

Two deliberately separated families of augmentation:

  * STATIC -- `StaticGraphAugmenter` (transforms the DATA)
      Before training, build a new graph G' ONCE by CLONING small subgraphs
      around the labelled anomalies, then train the detector on G' as usual.
      This is where SFFS lives.

  * DYNAMIC -- `ResamplingGNNDetector` (transforms the TRAINING)
      Every epoch, resample a fresh subgraph through a DGL DataLoader and run
      the forward pass on it, in the spirit of GraphSAINT / ShaDow-GNN. The loop
      lives in models/detector.py; the pluggable blocks (seeders, expansions) in
      samplers/dynamic.py.
"""

import dgl
import numpy as np
import torch
from abc import ABC, abstractmethod


class CSRAdj:
    """O(1) neighbour lookup: `adj[v]` -> np.ndarray of the neighbour ids of v."""
    def __init__(self, indptr, indices):
        self.indptr = indptr
        self.indices = indices

    def __getitem__(self, v):
        return self.indices[self.indptr[v]:self.indptr[v + 1]]



MRQ_EPS = 1e-12


def mrq_norms(features):
    """Node signal of UniGAD's MRQSampler (one-hop path): the L2 norm of the
    column-min-max-normalised features, float32 as in models.apf.mrqsample."""
    x = torch.from_numpy(np.array(features, dtype=np.float32))
    x -= x.min(0, keepdim=True)[0]
    x /= x.max(0, keepdim=True)[0] + MRQ_EPS
    return torch.norm(x, dim=1).numpy()


def mrq_star_np(neighbours, centre, xn):
    """UniGAD MRQSampler, one-hop rule, for ONE centre (the per-node twin of
    models.apf.mrqsample, same float32 arithmetic): the neighbours (unique,
    ascending id, centre excluded) are stably sorted by -(x0-xj)^2/xj^2 and
    taken greedily while (x0-xj)^2/(xj^2+EPS) exceeds the running Rayleigh
    quotient sum_up/(x0^2+EPS+sum_down). Returns the kept neighbour ids."""
    nb = np.unique(neighbours[neighbours != centre])
    eps = np.float32(MRQ_EPS)
    x0, xi = np.float32(xn[centre]), xn[nb].astype(np.float32)
    with np.errstate(divide='ignore', invalid='ignore'):
        order = np.argsort(-(x0 - xi) ** 2 / xi ** 2, kind='stable')   # NaN last
    ups, downs = ((x0 - xi) ** 2)[order], (xi ** 2 + eps)[order]
    up, down, taken = np.float32(0), x0 ** 2 + eps, 0
    for u, dn in zip(ups, downs):
        if not up / down < u / dn:
            break
        up, down, taken = up + u, down + dn, taken + 1
    return nb[order[:taken]]


# ABSTRACT CLASS FOR STATIC AUGMENTATION

class StaticGraphAugmenter(ABC):
    """STATIC augmentation by CLONING: builds a new graph G' before training.

    Idea. Labelled anomalies are rare. Around each one, take a small local
    subgraph (via `build_clones`) and DUPLICATE it as fresh nodes appended to the
    graph, forming a separate component (an "island": no edge back to the
    original nodes). This multiplies the number of anomaly examples, each with a
    realistic neighbourhood -- structural oversampling of the minority class, in
    the spirit of SMOTE but on a graph.

    Clone labelling. Every cloned node KEEPS the status of its original: if the
    original is labelled (present in `train_mask` -- the seed anomaly, or a
    labelled normal node swept up by the subgraph), its copy keeps the same label
    and counts in the loss; otherwise the copy stays unlabelled and only serves
    message passing. Every scarce label available is thus exploited, and none is
    invented.

    Seam (implemented by subclasses):
        build_clones() -> list[set[int]]
            For each seed, the set of node ids (seed included) of the local
            subgraph to clone. This is the ONLY point custom methods (e.g. SFFS)
            override.

    The rest (`augment`) is shared: assembling G', copying features/labels/masks,
    then replacing `data.graph`.
    """

    def __init__(self, sampler_config, data):
        self.config = sampler_config
        self.data = data
        self.graph = data.graph
        self.labels = self.graph.ndata['label'].cpu().numpy()
        self.train_mask = self.graph.ndata['train_mask'].cpu().numpy().astype(bool)

    @property
    def adj(self):
        """Undirected neighbour table (DGL's CSR), cached on the Dataset since
        topology does not change between trials. Single-node-type graphs only
        (otherwise DGL renumbers nodes and breaks alignment with the dataset
        masks)."""
        if getattr(self.data, '_adj_cache', None) is None:
            if len(self.graph.ntypes) > 1:
                raise NotImplementedError(
                    "Sampling only handles single-node-type graphs; "
                    "got ntypes {}".format(self.graph.ntypes))
            g = self.graph if self.graph.is_homogeneous else dgl.to_homogeneous(self.graph)
            g = dgl.to_bidirected(g)                  # symmetrise + merge duplicate edges
            adj_fn = g.adj_tensors if hasattr(g, 'adj_tensors') else g.adj_sparse  # renamed in DGL 2.x
            indptr, indices, _ = adj_fn('csr')        # DGL already holds the CSR; reuse it
            self.data._adj_cache = CSRAdj(indptr.cpu().numpy(), indices.cpu().numpy())
        return self.data._adj_cache

    def revealed_anomaly_seeds(self):
        """Ids of the train anomalies whose label is REVEALED
        (`train_mask & label==1`): the starting points of the cloning. Helper
        shared across the family."""
        return np.nonzero(self.train_mask & (self.labels == 1))[0]

    @abstractmethod
    def build_clones(self):
        """SEAM. Returns a list of sets of node ids to clone (one per seed, seed
        included). Implemented by subclasses (e.g. `SFFSAugmenter`)."""

    def _log_enrichment(self, clones):
        """Offline diagnostic: anomaly concentration inside the clones vs the
        global train rate. `enrichment` = anomaly rate among the clones that
        enter the loss (original train_mask True) / anomaly rate of the original
        train set. `enrichment <= 1x` => expected gain ~ 0 (the forest fire swept
        up mostly normal nodes)."""
        labels, tm = self.labels, self.train_mask
        p_global = labels[tm].mean() if tm.sum() else 0.0
        nodes = np.fromiter((u for sub in clones for u in sub), dtype=int)
        loss_nodes = nodes[tm[nodes]]                       # clones counted in the loss
        p_struct = labels[nodes].mean() if len(nodes) else 0.0
        p_loss = labels[loss_nodes].mean() if len(loss_nodes) else 0.0
        enr = p_loss / p_global if p_global > 0 else float('nan')
        print('SFFS enrichment: {} clones, {} nodes ({} in the loss) | '
              'p_global {:.4f}, p_clone_struct {:.4f}, p_clone_loss {:.4f} -> enrichment {:.2f}x'.format(
                  len(clones), len(nodes), len(loss_nodes), p_global, p_struct, p_loss, enr))

    def augment(self):
        """Builds G' = original graph + cloned islands and installs it on the Dataset.

        With no clone -> identity (the "none" baseline). Otherwise each subgraph
        returned by `build_clones` is duplicated as fresh nodes, appended as an
        ISOLATED component (no edge to the original). Each copy keeps the status
        of its original through `train_mask` (it counts in the loss IFF the
        original is labelled); every copy does message passing
        (`train_part_mask=True`) and none is ever evaluated (val/test = False)."""
        clones = self.build_clones()
        if not clones:
            return self.graph                       # identity: baseline without augmentation
        self._log_enrichment(clones)

        islands = []
        for sub in clones:
            nodes = torch.as_tensor(sorted(sub), dtype=self.graph.idtype,
                                    device=self.graph.device)
            isl = self.graph.subgraph(nodes)  # internal edges + ndata copied, nodes relabelled
            # DGL may add or omit internal fields (e.g. _ID) depending on the
            # source graph. Align the node schemas before batching so converted
            # and native datasets behave uniformly.
            for k in list(isl.ndata.keys()):
                if k not in self.graph.ndata:
                    del isl.ndata[k]
            for k, v in self.graph.ndata.items():
                if k not in isl.ndata:
                    idx = nodes.to(device=v.device, dtype=torch.long)
                    isl.ndata[k] = v[idx].clone()
            if dgl.EID in isl.edata and dgl.EID not in self.graph.edata:
                del isl.edata[dgl.EID]
            # copies = synthetic TRAINING-only nodes (train_mask left untouched)
            if 'train_part_mask' in isl.ndata:
                isl.ndata['train_part_mask'] = torch.ones_like(isl.ndata['train_part_mask'])
            for k in ('val_mask', 'test_mask', 'val_part_mask'):
                if k in isl.ndata:
                    isl.ndata[k] = torch.zeros_like(isl.ndata[k])
            islands.append(isl)

        g_prime = dgl.batch([self.graph] + islands)  # disjoint components (isolated islands)
        self.data.graph = self.graph = g_prime
        return g_prime


class IdentitySampler(StaticGraphAugmenter):
    """The "none" baseline: no augmentation (produces no clone)."""
    def build_clones(self):
        return []
