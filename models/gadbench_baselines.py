"""Faithful ports of the GADBench GHRN and PC-GNN detectors (Tang et al., NeurIPS 2023 D&B).

Upstream: https://github.com/squareRoot3/GADBench
Pinned commit: f9aa021ce9b6c6580427fb633b596843be76ddc6
License: no LICENSE file at the pinned commit and none stated in the README
(this repository's models/detector.py and models/gnn.py already descend from it).
The upstream-derived code is not covered by the MIT licence of this
repository; all rights in the original code remain with its authors. It is
included so that the experiments of the paper can be reproduced, and will be
removed at the authors' request (see THIRD_PARTY_NOTICES.md).
    models/detector.py GHRNDetector  -> GHRNDetector  (random_walk_update,
                                        inner_product_black, train)
    models/detector.py PCGNNDetector -> PCGNNDetector (process, train)
    models/gnn.py ChebNet            -> ChebNet (verbatim)
    models/gnn.py BWGNN, PolyConv, MLP, calculate_theta
                                     -> models.gnn (already in this repository,
                                        source-identical at the pinned commit)
    benchmark.py + utils.sample_param(t=0)
                                     -> resolve_config

What GADBench runs under these names (and therefore what these ports are):
  - GHRN: BWGNN on a graph from which the ``del_ratio`` = 1.5 % of edges with
    the smallest inner product of the endpoints' high-pass feature signals
    (x - D^-1/2 A D^-1/2 x) are deleted, self-loops then reset. Label-free.
  - PC-GNN: GADBench's full-batch simplification of PC-GNN, NOT the original
    pick/choose mini-batch samplers. "Choose" = delete the ``del_ratio`` = 70 %
    of edges with the largest L1 feature distance, then add a kNN graph
    (cosine, k = min(int(0.3 * mean in-degree of the train anomalies), 5) + 1)
    among the TRAIN anomalies; "pick" = a ChebNet trained with a cross-entropy
    reweighted per node by its in-degree in that graph.
Imbalance handling (arm ``as_published``): both use GADBench's weighted
cross-entropy, class weights [1, n_neg/n_pos] computed on the train labels
(BaseDetector.weight, 4 at P0); PC-GNN additionally adds kNN edges among the
train anomalies and weights the loss by node in-degree (normalised by the max).

Configuration: GADBench's semi-supervised runs use the t=0 default
(benchmark.py ``{'model', 'lr': 0.01, 'drop_rate': 0}`` + the class signature
defaults), identical for every dataset; ``resolve_config`` returns exactly that,
with the signature defaults spelled out. As upstream, ``drop_rate`` never
reaches the networks (BWGNN/ChebNet read ``dropout_rate``, default 0): no
dropout is ever active. Training: the engine's train_config (200 epochs,
patience 50, validation AUPRC), which is also what benchmark.py uses.

Deviations from upstream, and nothing else:
  - checkpoint bookkeeping through ValidationSelector (same rule as upstream:
    first epoch with a strict val-AUPRC improvement, stop when more than
    ``patience`` epochs pass without one; scores are those of the epoch's
    training forward, as upstream) and the selected test scores are archived;
  - probabilities are detached before scoring (upstream calls .numpy() on a
    tensor that requires grad, which only works on CUDA tensors);
  - per-edge scores (GHRN inner products, PC-GNN L1 distances) are computed in
    edge blocks sized to ~256 MB of gathered features (upstream: one UDF call
    for GHRN, 5M-edge blocks for PC-GNN, i.e. tens of GB on our 12k-dim
    injected graphs); memory-only, each edge's score is independent;
  - PC-GNN computes the edge distances in edge-id order. Upstream computes them
    in the order of ``graph.adj().coalesce()`` (lexicographic (src, dst)) and
    passes those positions to ``dgl.remove_edges`` as edge ids: identical
    whenever the edge list is sorted and duplicate-free, which holds on every
    GADBench file (verified on our 8 organic files), but would delete unrelated
    edges on our files with appended self-loops (9 injected + fdcompcn). This
    also avoids dgl.sparse, whose C++ library is absent from our DGL build;
  - PC-GNN's kNN step uses ``algorithm='bruteforce'`` instead of
    'bruteforce-sharemem': both are exact; the latter is CUDA-only and its
    kernel fails ("invalid argument") on flickr's 12,047-dim features; the
    neighbour sets were identical on 11 of our datasets x 5 anomaly draws;
  - the GHRN temporaries ('w', 'h', 'ay', 'ly') are computed in a local scope
    instead of being written into the shared source graph (side effect only);
  - ``F.cross_entropy(reduce=False)`` written ``reduction='none'`` (same op);
  - PC-GNN's ``drop_rate > 0`` branch (evaluation on the unprocessed graph) is
    not ported, unreachable at the t=0 default: such a config is refused;
  - prints removed.
"""

import time

import dgl
import dgl.function as fn
import dgl.nn.pytorch.conv as dglnn
import torch
import torch.nn.functional as F
from torch import nn

from models.detector import BaseDetector, ValidationSelector
from models.gnn import BWGNN

UPSTREAM = "github.com/squareRoot3/GADBench@f9aa021ce9b6c6580427fb633b596843be76ddc6"
# benchmark.py's train_config (semi-supervised command of the README)
UPSTREAM_TRAIN_CONFIG = {"device": "cuda", "epochs": 200, "patience": 50,
                         "metric": "AUPRC", "inductive": False}
# one line per bullet of "Deviations from upstream" above, recorded in every audit
DEVIATIONS = (
    "checkpoint bookkeeping via ValidationSelector (upstream rule: first strict val-AUPRC "
    "max, patience 50, scores of the epoch's training forward); test scores archived",
    "probabilities detached before scoring (upstream .numpy() on a grad tensor, CUDA-only)",
    "per-edge scores computed in ~256 MB edge blocks (memory only)",
    "PC-GNN edge distances in edge-id order instead of adj().coalesce() order used as edge "
    "ids (identical on sorted duplicate-free edge lists = every GADBench file; fixes our "
    "self-looped injected/fdcompcn files; avoids dgl.sparse)",
    "PC-GNN kNN algorithm 'bruteforce' instead of 'bruteforce-sharemem' (exact; the latter "
    "fails on 12k-dim features; identical neighbours on 11 datasets x 5 draws)",
    "GHRN temporaries computed in a local scope, not written into the source graph",
    "cross_entropy(reduce=False) written reduction='none'",
    "PC-GNN drop_rate>0 branch not ported (unreachable at the t=0 default; refused)",
    "prints removed",
)
CONFIG_SOURCE = ("GADBench t=0 default: benchmark.py model_config {'model', lr=0.01, "
                 "drop_rate=0} + class signature defaults, identical for every dataset")


class ChebNet(nn.Module):
    """models/gnn.py ChebNet, verbatim."""

    def __init__(self, in_feats, h_feats=32, num_classes=2, num_layers=2, dropout_rate=0, activation='ReLU', **kwargs):
        super().__init__()
        self.input_linear = nn.Linear(in_feats, h_feats)
        self.act = getattr(nn, activation)()
        self.chebconv = dglnn.ChebConv(h_feats, h_feats, num_layers, activation=self.act)
        self.output_linear = nn.Linear(h_feats, num_classes)
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, graph):
        h = graph.ndata['feature']
        h = self.input_linear(h)
        h = self.act(h)
        h = self.dropout(h)
        h = self.chebconv(graph, h, lambda_max=[2])
        h = self.dropout(h)
        h = self.output_linear(h)
        return h


def edge_scores(score, src, dst, width):
    """``score(src_block, dst_block)`` over blocks of edges, concatenated; a block
    gathers at most 2**26 feature values per endpoint (~256 MB in float32)."""
    step = max(1, min(5_000_000, 2 ** 26 // max(width, 1)))
    return torch.cat([score(src[i:i + step], dst[i:i + step]) for i in range(0, len(src), step)])


class _GADBenchDetector(BaseDetector):
    """Shared GADBench training loop (GHRNDetector.train / PCGNNDetector.train)."""
    UPSTREAM = UPSTREAM
    MODEL = None        # GADBench model name
    NETWORK = None      # network built from model_config
    DEFAULTS = {}       # signature defaults of NETWORK and of the preprocessing

    @classmethod
    def resolve_config(cls, dataset):
        return {"model": cls.MODEL, "lr": 0.01, "drop_rate": 0, **cls.DEFAULTS}, CONFIG_SOURCE

    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        self.model = self.NETWORK(**model_config).to(train_config['device'])
        self.best_epoch, self.test_probs, self.audit = None, None, None

    def preprocess(self):
        """-> (training graph, audit dict of the graph surgery)."""
        raise NotImplementedError

    def loss(self, graph, logits, train_labels, weight):
        return F.cross_entropy(logits[self.train_mask], train_labels, weight=weight)

    def train(self):
        t0 = time.time()
        cuda = self.labels.is_cuda
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.labels.device)
        graph, graph_audit = self.preprocess()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.model_config['lr'])
        train_labels, val_labels, test_labels = self.labels[self.train_mask], \
                                                self.labels[self.val_mask], self.labels[self.test_mask]
        weight = torch.tensor([1., self.weight], device=self.labels.device)
        selector = ValidationSelector(self.train_config['metric'], self.train_config['patience'])
        for e in range(self.train_config['epochs']):
            self.model.train()
            logits = self.model(graph)
            loss = self.loss(graph, logits, train_labels, weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            probs = logits.detach().softmax(1)[:, 1]
            if selector.update(e, val_labels, probs[self.val_mask], test_labels, probs[self.test_mask]):
                break
        self.best_epoch, self.val_score, self.test_probs = selector.best_epoch, selector.val_score, selector.test_probs
        self.audit = {
            "upstream": UPSTREAM, "model": self.MODEL,
            "resolved_config": {k: v for k, v in self.model_config.items() if k != "in_feats"},
            "train_config": {k: self.train_config[k] for k in ("epochs", "patience", "metric", "inductive")},
            "upstream_train_config": UPSTREAM_TRAIN_CONFIG,
            "checkpoint_rule": "ValidationSelector, val AUPRC, scores of the epoch's training "
                               "forward (upstream rule)",
            "class_weight_pos": self.weight,
            "best_epoch": selector.best_epoch, "epochs_run": selector.epochs_seen,
            "graph": {"num_nodes": graph.num_nodes(), "source_edges": self.source_graph.num_edges(),
                      "train_edges": graph.num_edges(), **graph_audit},
            "deviations": list(DEVIATIONS),
            "peak_gpu_mb": round(torch.cuda.max_memory_allocated(self.labels.device) / 2 ** 20, 1) if cuda else None,
            "wall_time_s": round(time.time() - t0, 2),
        }
        return selector.test_score


class GHRNDetector(_GADBenchDetector):
    """GADBench GHRN: BWGNN on the heterophily-pruned graph.

    Imbalance: weighted cross-entropy [1, n_neg/n_pos] (GADBench). Checkpoint:
    val AUPRC, as upstream.
    """
    MODEL = "GHRN"
    NETWORK = BWGNN
    DEFAULTS = {"h_feats": 32, "num_layers": 2, "mlp_layers": 2, "dropout_rate": 0,
                "activation": "ReLU", "del_ratio": 0.015}

    def random_walk_update(self, delete_ratio):
        graph = self.source_graph
        with graph.local_scope():
            edge_weight = torch.ones(graph.num_edges()).to(self.train_config['device'])
            norm = dgl.nn.pytorch.conv.EdgeWeightNorm(norm='both')
            graph.edata['w'] = norm(graph, edge_weight)
            aggregate_fn = fn.u_mul_e('h', 'w', 'm')
            reduce_fn = fn.sum(msg='m', out='ay')

            graph.ndata['h'] = graph.ndata['feature']
            graph.update_all(aggregate_fn, reduce_fn)
            ly = graph.ndata['feature'] - graph.ndata['ay']
        src, dst = graph.edges()
        black = edge_scores(lambda s, d: self.inner_product_black(ly[s], ly[d]), src, dst, ly.shape[1])
        threshold = int(delete_ratio * graph.num_edges())
        edge_to_move = black.sort()[1][:threshold].to(graph.idtype)
        graph_new = dgl.remove_edges(graph, edge_to_move)
        return graph_new

    @staticmethod
    def inner_product_black(src_ly, dst_ly):
        return (src_ly * dst_ly).sum(axis=1)

    def preprocess(self):
        del_ratio = self.model_config.get('del_ratio', 0.015)
        graph = self.random_walk_update(del_ratio)
        deleted = self.source_graph.num_edges() - graph.num_edges()
        graph = dgl.add_self_loop(dgl.remove_self_loop(graph))
        return graph, {"edges_deleted": deleted}


class PCGNNDetector(_GADBenchDetector):
    """GADBench PC-GNN: ChebNet on the "choose" graph, degree-weighted loss.

    Imbalance: weighted cross-entropy [1, n_neg/n_pos] times the node in-degree
    (normalised by the max in-degree), plus kNN edges among the train anomalies
    (GADBench). Not the original PC-GNN label-balanced sampler (see module
    docstring). Checkpoint: val AUPRC, as upstream.
    """
    MODEL = "PCGNN"
    NETWORK = ChebNet
    DEFAULTS = {"h_feats": 32, "num_layers": 2, "dropout_rate": 0, "activation": "ReLU",
                "del_ratio": 0.7, "add_ratio": 0.3, "k_max": 5, "dist": "cosine"}

    def __init__(self, train_config, model_config, data):
        if model_config.get('drop_rate', 0) > 0:
            raise ValueError("PCGNN drop_rate > 0 (upstream evaluates on the unprocessed graph) is not ported")
        super().__init__(train_config, model_config, data)

    def process(self, del_ratio=0.7, add_ratio=0.3, k_max=5, dist='cosine', **kwargs):
        graph = self.source_graph.long()
        features = graph.ndata['feature']
        src, dst = graph.edges()
        edges_num = graph.num_edges()
        dd = edge_scores(lambda s, d: (features[s] - features[d]).norm(1, dim=1), src, dst, features.shape[1])

        # the choose step: remove edges
        selected_edges = (dd).topk(int(edges_num * del_ratio)).indices.long()
        graph = dgl.remove_edges(graph, selected_edges)
        selected_nodes = (graph.ndata['label'] == 1) & (graph.ndata['train_mask'] == 1)

        # the choose step: add edges
        g_id = selected_nodes.nonzero().squeeze(-1)
        ave_degree = graph.in_degrees(g_id).float().mean() * add_ratio
        k = min(int(ave_degree), k_max) + 1

        knn_g = dgl.knn_graph(graph.ndata['feature'][selected_nodes], algorithm="bruteforce",
                              k=k, dist=dist)
        u, v = g_id[knn_g.edges()[0]], g_id[knn_g.edges()[1]]
        graph = dgl.add_edges(graph, u.long(), v.long())
        return graph, {"edges_deleted": len(selected_edges), "knn_k": k, "edges_added": len(u)}

    def preprocess(self):
        return self.process(**self.model_config)

    def loss(self, graph, logits, train_labels, weight):
        loss = F.cross_entropy(logits[self.train_mask], train_labels, weight=weight, reduction='none')
        degree_weight = graph.in_degrees()
        return (loss * degree_weight[self.train_mask]).mean() / degree_weight.max()
