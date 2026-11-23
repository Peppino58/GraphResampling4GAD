"""GATv2 encoder with a node-wise head for the RQ1 H-resampling protocol.

Two DGL GATv2Conv layers (4 x 8 channels), ELU, residual connections,
and a two-layer MLP. These fixed settings are shared by all sampler arms.
"""
import dgl
import torch
from torch import nn
from dgl.nn import GATv2Conv

from models.gnn import MLP

CONFIG = dict(h_feats=32, num_heads=4, num_layers=2, mlp_layers=2,
              dropout_rate=0., residual=True, share_weights=False,
              activation='ELU', negative_slope=.2)


def prepare_graph(graph):
    """One self-loop per node, uniformly for real, island and generated graphs."""
    return dgl.add_self_loop(dgl.remove_self_loop(graph))


class ResamplingGATv2(nn.Module):
    def __init__(self, in_feats):
        super().__init__()
        self.layers = nn.ModuleList([
            GATv2Conv(in_feats if layer == 0 else 32, 8, 4,
                      residual=True, share_weights=False, activation=nn.ELU())
            for layer in range(2)
        ])
        self.mlp = MLP(32, h_feats=32, num_classes=2, num_layers=2, dropout_rate=0)

    def encode(self, graph):
        h = graph.ndata['feature']
        for layer in self.layers:
            h = layer(graph, h).flatten(1)
        return h

    def forward(self, graph):
        return self.mlp(self.encode(graph), False)
