"""Faithful port of SpaceGNN (Dong et al., ICLR 2025, "Multi-Space Graph Neural
Network for Node Anomaly Detection with Extremely Limited Labels").

Upstream: https://github.com/xydong127/SpaceGNN
Pinned commit: 921c03ff879b239dab9b319b296fef3bc3bda2d2
LICENSE: upstream ships no LICENSE file. The upstream-derived code is not covered by the MIT licence of this
repository; all rights in the original code remain with its authors. It is
included so that the experiments of the paper can be reproduced, and will be
removed at the authors' request (see THIRD_PARTY_NOTICES.md).
    model.py -> expmap, logmap, proj, CustomLinear, LinearLayer, CurvLayer,
                CurvGNN, SpaceGNN                                    (verbatim)
    utils.py -> propogate, prepare_graph (the graph/feature part of load_data)
    name.py  -> PARAMETERS (lr, layer_num, drop_rate, alpha, beta, stdneg,
                stdpos per dataset; the random.seed(1) draws reproduced)
    main.py  -> DEFAULTS (argparse defaults), curvature init, the train() and
                evaluation() score mixing -> SpaceGNNDetector

Method as published: three CurvGNN towers (learnable negative curvature,
learnable positive curvature, Euclidean c=0) on one-hop blocks over features
pre-propagated i times by mean aggregation; training mixes their
log-probabilities, (1-beta)*((1-alpha)*h_neg + alpha*h_pos) + beta*h_euc, under
an unweighted NLL loss on mini-batches of 50 labelled nodes; the score mixes
their probabilities the same way. Imbalance handling: none (no class weights,
no sampler) -- the arm `as_published` keeps exactly that.

Graph preprocessing is upstream's: dgl.add_self_loop on the loaded GADBench
graph, which already carries one self-loop per node (our injected datasets get
that same one self-loop in engine.dataset.Dataset), so every node has two.

Deviations from upstream, and nothing else:
  - splits are the launcher's P0 masks (20+80 train, disjoint 20+80 val)
    instead of datasets/main.py's own 50-train / 50-val stratified draw;
  - checkpoint selection: validation AUPRC at every epoch (ValidationSelector)
    instead of val AUROC + macro-F1 at a val-tuned threshold, checked every
    test_epoch=25 epochs (with the shipped defaults: once, at the last epoch).
    Upstream also passes (beta, alpha) swapped to its validation evaluation
    call; here validation and test are scored with the same (alpha, beta);
  - the epoch budget is upstream's nepoch=25; the engine's 200 epochs /
    patience 50 are not applied (patience > nepoch is inert). With P0's 100
    train nodes and batch_size 50 (drop_last) an epoch is 2 optimiser steps,
    i.e. 50 steps in total, against 25 for upstream's 50 train nodes;
  - evaluation runs in node chunks bounded by in-edge count (EVAL_EDGE_BUDGET)
    instead of 50-node val / 100000-node test batches: memory only, an
    eval-mode forward is row-independent (BatchNorm on running statistics),
    up to float rounding -- which upstream's arctanh amplifies for rows
    projected onto the ball boundary (<= 5e-3 on scores in tests/);
  - runs on the engine device (upstream's code never leaves the CPU);
  - curvature init and mini-batch shuffling draw from a torch.Generator seeded
    with train_config['seed'] instead of re-seeding the global RNGs twice;
    torch.use_deterministic_algorithms / cudnn flags are not set (global state);
  - datasets outside PARAMETERS get a declared transfer default (see
    resolve_config) -- upstream main.py crashes on them (stdneg undefined);
  - the one-hop full-neighbour block is built as to_block(in_subgraph(...)):
    on GPU bit-identical to MultiLayerFullNeighborSampler(1).sample_blocks
    (checked), without the CPU sampler's run-to-run random edge order;
  - prints, F1 threshold search, argparse and file reads removed; labels are
    read from the detector's label tensor instead of block dstdata (same values;
    the message-passing graph carries features only).
"""

import random
import time

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.detector import BaseDetector, ValidationSelector


# ---------------------------------------------------------------------------
# name.py / main.py configuration
# ---------------------------------------------------------------------------

def _upstream_parameters():
    """name.py PARAMETERS: the dict literal draws its uniforms in order after
    random.seed(1); a private Random(1) reproduces them without global state."""
    rnd = random.Random(1)
    u = lambda: rnd.uniform(0.01, 0.02)
    return {'weibo': [0.001, 6, 0, 0.5, 1, u(), u()],
            'reddit': [0.001, 5, 0.05, 0, 0, 0, u()],
            'tolokers': [0.001, 1, 0.05, 0, 0.5, 0, u()],
            'amazon': [0.001, 3, 0.05, 0, 0, 0, u()],
            'tfinance': [0.001, 3, 0.1, 1, 1, u(), u()],
            'yelp': [0.0001, 1, 0.1, 0, 0, 0, u()],
            'questions': [0.0001, 6, 0.1, 0.5, 0.5, 0, 0],
            'dgraphfin': [0.001, 4, 0.05, 0, 1, u(), u()],
            'tsocial': [0.001, 6, 0.05, 0.5, 1, u(), u()]}


PARAMETERS = _upstream_parameters()
PARAMETER_KEYS = ('lr', 'layer_num', 'drop_rate', 'alpha', 'beta', 'stdneg', 'stdpos')
# main.py argparse defaults (seed and data excepted)
DEFAULTS = {'lr': 0.001, 'nepoch': 25, 'hid_dim': 128, 'layer_num': 3,
            'drop_rate': 0.05, 'batch_size': 50, 'test_epoch': 25,
            'alpha': 0.5, 'beta': 0.5}
num_class = 2


# ---------------------------------------------------------------------------
# model.py (verbatim)
# ---------------------------------------------------------------------------

def expmap(e, c):
    sqrt_c = abs(c) ** 0.5
    e_norm = torch.clamp_min(e.norm(dim=-1, p=2, keepdim=True), 1e-15)
    if float(c) < 0:
        hemb = torch.tanh(sqrt_c * e_norm) * e / (sqrt_c * e_norm)
    else:
        hemb = torch.tan(sqrt_c * e_norm) * e / (sqrt_c * e_norm)
    return hemb


def logmap(h, c):
    sqrt_c = abs(c) ** 0.5
    h_norm = h.norm(dim=-1, p=2, keepdim=True).clamp_min(1e-15)
    if float(c) < 0:
        scale = 1. / sqrt_c * torch.arctanh(sqrt_c * h_norm) / h_norm
    else:
        scale = 1. / sqrt_c * torch.atan(sqrt_c * h_norm) / h_norm
    return scale * h


def proj(x, c):
    norm = torch.clamp_min(x.norm(dim=-1, keepdim=True, p=2), 1e-15)
    maxnorm = (1 - 1e-5) / (abs(c) ** 0.5)
    cond = norm > maxnorm
    projected = x / norm * maxnorm
    return torch.where(cond, projected, x)


class CustomLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)


class LinearLayer(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, drop_rate, final=True):
        super(LinearLayer, self).__init__()
        self.linear1 = CustomLinear(in_dim, hid_dim)
        self.linear2 = CustomLinear(hid_dim, out_dim)
        self.act = nn.ELU()
        self.drop = nn.Dropout(drop_rate)
        self.norm = nn.LayerNorm(hid_dim)
        self.final = final

    def forward(self, h):
        h = self.linear1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.norm(h)
        h = self.linear2(h)
        if self.final:
            h = self.act(h)
            h = self.drop(h)
        return h


class CurvLayer(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, drop_rate):
        super(CurvLayer, self).__init__()
        self.edge_linear = LinearLayer(in_dim * 2, hid_dim, hid_dim, drop_rate)
        self.out_linear = CustomLinear(hid_dim, out_dim)
        self.edge_bn = nn.BatchNorm1d(hid_dim)

    def edge_udf(self, c):
        edge_linear = self.edge_linear
        def weighted_message(edges):
            src = edges.src['h']
            dst = edges.dst['h']

            if float(c) == 0:
                coef = 1 - torch.sigmoid((src - dst).norm(dim=-1, p=2, keepdim=True))
            else:
                dist = (src - dst).norm(dim=-1, p=2, keepdim=True)
                multi = (src * dst).sum(dim=-1, keepdim=True)
                coef = 1 - torch.sigmoid(2 * dist - 2 * c * ((dist ** 3) / 3 + multi * (dist ** 2)))

            msg = torch.cat([coef * src + src, dst], dim=-1)
            msg = edge_linear(msg)
            return {'msg': msg}
        return weighted_message

    def forward(self, graph, features, c):
        with graph.local_scope():
            if not (float(c) == 0):
                features = expmap(features, c)
                features = proj(features, c)
                features = logmap(features, c)

            src_feats = features
            dst_feats = features[:graph.num_dst_nodes()]
            graph.srcdata['h'] = src_feats
            graph.dstdata['h'] = dst_feats

            graph.apply_edges(self.edge_udf(c))

            graph.edata['msg'] = self.edge_bn(graph.edata['msg'])
            graph.update_all(fn.copy_e('msg', 'msg'), fn.sum('msg', 'out'))
            out = graph.dstdata.pop('out')
            out = self.out_linear(out)
            if not (float(c) == 0):
                out = expmap(out, c)
                out = proj(out, c)
                out = logmap(out, c)
                out = F.selu(out)
            out += dst_feats

            return out


class CurvGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, layer_num, drop_rate):
        super(CurvGNN, self).__init__()
        self.in_linears = nn.ModuleList()
        self.gnns = nn.ModuleList()
        self.bns = nn.ModuleList()
        self.out_linears = nn.ModuleList()
        self.layer_num = layer_num

        for i in range(layer_num):
            self.in_linears.append(LinearLayer(in_dim, hid_dim, hid_dim, drop_rate))
            self.gnns.append(CurvLayer(hid_dim, hid_dim, hid_dim, drop_rate))
            self.bns.append(nn.BatchNorm1d(hid_dim))
            self.out_linears.append(CustomLinear(hid_dim * 2, hid_dim))

        self.out_linear = CustomLinear(hid_dim * layer_num, out_dim)

        self.act = F.selu

    def forward(self, blocks, c):
        final_num = blocks[0].num_dst_nodes()
        results = []

        for i in range(self.layer_num):
            inter_results = []
            h = self.in_linears[i](blocks[0].srcdata['feature_{}'.format(i)])
            inter_results.append(h[:final_num])
            h = self.gnns[i](blocks[0], h, c[i])
            h = self.bns[i](h)
            h = self.act(h)
            inter_results.append(h[:final_num])
            h = torch.stack(inter_results, dim=1)
            h = h.reshape(h.shape[0], -1)
            h = self.out_linears[i](h)
            results.append(h)

        h = torch.stack(results, dim=1)
        h = h.reshape(h.shape[0], -1)
        h = self.out_linear(h)

        return h.log_softmax(dim=-1)


class SpaceGNN(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim, layer_num, drop_rate, cneg, cpos):
        super(SpaceGNN, self).__init__()
        self.curvgnnneg = CurvGNN(in_dim, hid_dim, out_dim, layer_num, drop_rate)
        self.curvgnnpos = CurvGNN(in_dim, hid_dim, out_dim, layer_num, drop_rate)
        self.eucgnn = CurvGNN(in_dim, hid_dim, out_dim, layer_num, drop_rate)
        self.cneg = nn.Parameter(cneg)
        self.cpos = nn.Parameter(cpos)
        self.zeros = [0] * layer_num

    def forward(self, blocks):
        h1 = self.curvgnnneg(blocks, self.cneg)
        h2 = self.curvgnnpos(blocks, self.cpos)
        h3 = self.eucgnn(blocks, self.zeros)

        return h1, h2, h3


# ---------------------------------------------------------------------------
# utils.py preprocessing
# ---------------------------------------------------------------------------

def propogate(h, graph):
    graph.ndata['h'] = h
    graph.update_all(fn.copy_u('h', 'm'), fn.mean('m', 'h'))
    return graph.ndata.pop('h')


def prepare_graph(source_graph, layer_num):
    """load_data: add_self_loop, then feature_i = i mean-propagation steps of
    the float features. The returned graph carries those features only."""
    src, dst = source_graph.edges()
    graph = dgl.add_self_loop(dgl.graph((src, dst), num_nodes=source_graph.num_nodes()))
    h = source_graph.ndata['feature'].float()
    graph.ndata['feature_0'] = h
    for i in range(1, layer_num):
        h = propogate(h, graph)
        graph.ndata['feature_{}'.format(i)] = h
    return graph.long()


def mix(alpha, beta, h1, h2, h3):
    """main.py's combination of the three spaces (log-probs in training,
    probabilities in evaluation)."""
    return (1 - beta) * ((1 - alpha) * h1 + alpha * h2) + beta * h3


# ---------------------------------------------------------------------------
# Detector (our contract)
# ---------------------------------------------------------------------------

class SpaceGNNDetector(BaseDetector):
    """SpaceGNN as published, on the installed train/val/test masks.

    Unlabelled nodes (val/test included) enter only as message-passing
    neighbours, as upstream's transductive blocks do; the loss reads train
    labels, the selector reads val labels, test labels are only recorded.
    Imbalance handling as published: none (unweighted NLL, uniform batches).
    """

    UPSTREAM = "github.com/xydong127/SpaceGNN@921c03ff879b239dab9b319b296fef3bc3bda2d2"
    EVAL_EDGE_BUDGET = 1 << 19      # in-edges per evaluation chunk (memory only)
    DEVIATIONS = (
        "splits: launcher P0 masks instead of datasets/main.py 50/50 stratified draw",
        "selection: val AUPRC every epoch (ValidationSelector) instead of val AUROC + "
        "macro-F1 at a val-tuned threshold every test_epoch=25 epochs (= last epoch); "
        "upstream's val call swaps alpha/beta, here val and test share one scoring",
        "epoch budget: upstream nepoch=25, engine epochs/patience not applied; "
        "100 P0 train nodes / batch 50 = 2 steps per epoch (upstream: 50 nodes, 1 step)",
        "evaluation chunked by in-edge budget instead of 50 / 100000-node batches "
        "(memory only, eval forward is row-independent up to float rounding)",
        "device: engine device (upstream code runs on CPU)",
        "block = to_block(in_subgraph): the sampler's block, deterministic edge order",
        "RNG: curvature init and batch shuffling from a Generator seeded with "
        "train_config['seed']; no global deterministic/cudnn flags",
        "datasets outside name.py PARAMETERS: declared transfer default",
    )

    @classmethod
    def resolve_config(cls, dataset):
        if dataset in PARAMETERS:
            config = {**DEFAULTS, **dict(zip(PARAMETER_KEYS, PARAMETERS[dataset]))}
            return config, f"upstream name.py PARAMETERS['{dataset}'] over main.py argparse defaults"
        config = {**DEFAULTS, 'stdneg': 0.015, 'stdpos': 0.015}
        return config, ("declared transfer default: main.py argparse defaults (lr, layer_num, "
                        "drop_rate, alpha, beta, nepoch, hid_dim, batch_size), curvature std = "
                        "0.015, the midpoint of name.py's uniform(0.01, 0.02) draws; upstream "
                        "ships no values for this dataset (main.py leaves stdneg/stdpos undefined)")

    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        cfg, device = model_config, train_config['device']
        self.graph = prepare_graph(self.source_graph, cfg['layer_num'])
        self.rng = torch.Generator().manual_seed(int(train_config['seed']))
        cneg = torch.empty(cfg['layer_num']).normal_(-0.1, cfg['stdneg'], generator=self.rng)
        cpos = torch.empty(cfg['layer_num']).normal_(0.1, cfg['stdpos'], generator=self.rng)
        self.curvature_init = {'cneg': cneg.tolist(), 'cpos': cpos.tolist()}
        self.model = SpaceGNN(model_config['in_feats'], cfg['hid_dim'], num_class,
                              cfg['layer_num'], cfg['drop_rate'], cneg, cpos).to(device)

    def _blocks(self, index):
        """The one-hop block of main.py's MultiLayerFullNeighborSampler(1)."""
        return [dgl.to_block(dgl.in_subgraph(self.graph, index), index)]

    def _eval_chunks(self):
        """Consecutive node-id chunks of at most ~EVAL_EDGE_BUDGET in-edges."""
        cum = self.graph.in_degrees().cumsum(0)
        _, counts = torch.unique_consecutive((cum - 1) // self.EVAL_EDGE_BUDGET, return_counts=True)
        return torch.arange(self.graph.num_nodes(), device=cum.device).split(counts.tolist())

    def _train_epoch(self, optimizer, loader):
        """main.py train()."""
        alpha, beta = self.model_config['alpha'], self.model_config['beta']
        self.model.train()
        for index in loader:
            index = index.to(self.labels.device)
            subgraphs = self._blocks(index)
            probs1, probs2, probs3 = self.model(subgraphs)
            probs = mix(alpha, beta, probs1, probs2, probs3)
            loss = F.nll_loss(probs, self.labels[index])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    @torch.no_grad()
    def predict(self, chunks=None):
        """main.py evaluation() score for every node: mixed class-1 probabilities."""
        alpha, beta = self.model_config['alpha'], self.model_config['beta']
        self.model.eval()
        out = []
        for index in self._eval_chunks() if chunks is None else chunks:
            blocks = self._blocks(index)
            probs1, probs2, probs3 = (p.exp()[:, 1] for p in self.model(blocks))
            out.append(mix(alpha, beta, probs1, probs2, probs3))
        return torch.cat(out)

    def train(self):
        t0 = time.time()
        cfg, tc = self.model_config, self.train_config
        optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg['lr'])
        train_index = self.train_mask.nonzero().squeeze(1).cpu()
        loader = DataLoader(train_index, batch_size=cfg['batch_size'], shuffle=True,
                            drop_last=True, generator=self.rng)
        chunks = self._eval_chunks()
        val_labels, test_labels = self.labels[self.val_mask], self.labels[self.test_mask]
        selector = ValidationSelector(tc['metric'], tc['patience'])
        epochs_run = 0
        for epoch in range(cfg['nepoch']):
            self._train_epoch(optimizer, loader)
            epochs_run = epoch + 1
            probs = self.predict(chunks)
            if selector.update(epoch + 1, val_labels, probs[self.val_mask],
                               test_labels, probs[self.test_mask]):
                break
        self.val_score, self.test_probs = selector.val_score, selector.test_probs
        self.audit = {'upstream': self.UPSTREAM, 'license': 'none shipped upstream',
                      'resolved_config': {k: cfg[k] for k in (*DEFAULTS, 'stdneg', 'stdpos')},
                      'config_source': cfg.get('config_source'),
                      'curvature_init': self.curvature_init,
                      'best_epoch': selector.best_epoch, 'epochs_run': epochs_run,
                      'selection': f"val {tc['metric']}, first maximum, every epoch",
                      'deviations': list(self.DEVIATIONS),
                      'wall_time': round(time.time() - t0, 2)}
        return selector.test_score
