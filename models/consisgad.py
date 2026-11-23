"""Faithful port of ConsisGAD (Chen et al., ICLR 2024).

Upstream: https://github.com/Xtra-Computing/ConsisGAD
Pinned commit: 36811c5bc79be49c9740f25a1f260496bb4736af
    modules/conv_mod.py     -> CustomLinear
    modules/mr_conv_mod.py  -> build_mlp
    modules/loss.py         -> nll_loss, nll_loss_raw, l2_regularization
    modules/aux_mod.py      -> fixed_augmentation
    models.py               -> CustomBatchNorm1d, MySimpleConv_MR_test, simpleGNN_MR
    main.py                 -> SoftAttentionDrop, create_model, UDA_train_epoch,
                               get_model_pred, run_model (-> ConsisGADDetector.train)
    config/{amazon,yelp,tfinance}.yml -> UPSTREAM_CONFIGS
License: MIT, Copyright (c) 2023-2024 Xtra Computing Group, NUS, Singapore
(full notice at the end of this docstring).

Method as published (arm ``as_published``): simpleGNN_MR backbone (edge-MLP
messages on [h_src || h_dst], sum aggregation, skip projection, concatenation
of every layer's representation), trained with UDA consistency training: for
each step, a weak (no-augmentation, eval-mode) pass on an unlabelled batch
gives pseudo-labels kept only when p(anomaly) <= normal-th% or >= fraud-th%;
the learnable augmenter SoftAttentionDrop is updated to maximise diversity
while keeping the pseudo-labels (consistency weight trainable-consis-weight),
then the backbone is updated on supervised NLL + consistency NLL + L2.
Imbalance handling as published: none -- the supervised loss is the
unweighted NLL (``loss_func(s_pred, s_target)`` with the default pos_w=1.0);
the method's answer to scarce anomalies is the consistency term itself.

Configuration (``resolve_config``): upstream config/amazon.yml, yelp.yml and
tfinance.yml for our amazon, yelp (YelpChi) and tfinance. Declared transfer
default for the 14 other datasets, fixed a priori: config/tfinance.yml, the
only shipped config that is (i) tuned for a natively homogeneous,
single-relation graph, i.e. the exact backbone path (one edge type) that
every one of our graphs takes, and (ii) tuned at upstream's 1% training-ratio
regime, the closest to P0 (100 labels = 0.2-3.7% of our graphs).
config/tsocial.yml, the other homogeneous one, is tuned at 0.01% labels;
upstream's main.py has no argparse defaults to fall back on.

Deviations from upstream, and nothing else:
  - data: our homogeneous DGL graphs. amazon and yelp run on their
    homogeneous graph, whereas upstream (to-homo: False) uses the three DGL
    relations; the backbone then holds one edge MLP instead of one per
    relation (MySimpleConv_MR_test's own single-relation path). Chosen for
    comparability: every baseline and every one of our methods sees the
    same homogeneous graph, as in GADBench. Our graphs carry one self-loop
    per node (engine.dataset.Dataset), which upstream's amazon/yelp relations lack,
    so the edge MLP also sees an [h_v || h_v] message;
  - splits: engine P0 masks (20 anomalies + 80 normals train, disjoint
    20 + 80 validation, rest test) instead of upstream's
    train_test_split(training-ratio, random_state=2) and 33/67 val/test;
  - unlabelled pool: every evaluable node outside the validation mask
    (train nodes included, as upstream does; `mark` restricts amazon to its
    labelled subset, as upstream's index = arange(3305, N) does). Upstream
    draws it from train U val U test;
    validation nodes are excluded so the selection set never enters a loss,
    not even through pseudo-labels. No val/test LABEL is read for training:
    the working graph carries train labels only (-1 elsewhere);
  - labelled batch size capped at |train| when batch-size > |train| (yelp,
    tfinance and the transfer default: 128 > 100): upstream's
    drop_last=True loader would be empty and its loop would raise
    StopIteration. The unlabelled batch stays batch-size x unlabel-ratio, as
    upstream computes it;
  - selection: best epoch on validation AUPRC (protocol metric, shared
    ValidationSelector). Upstream keeps the epoch with the best validation
    AUROC (strict >). Upstream has no patience: all ``epochs`` (100) are run
    and no early stopping is added; the engine's epochs/patience are ignored;
  - evaluation batches hold ~2**18 in-edges (consecutive node ids;
    upstream: 2**16 nodes, 2**10 on tfinance): memory only, eval mode makes
    scores batch-independent. One batch on the sparse graphs, ~250 nodes on
    tfinance/amazon (amazon already reserves 7.4 GB at 2**10 nodes);
  - test nodes are scored only at the epochs where validation improves
    (upstream scores them every epoch, for the record only): the selected
    epoch and its test scores are unchanged;
  - SoftAttentionDrop reads ``trainable-eps`` from its own config instead of
    upstream's module-global ``args`` (same value, no global state);
  - fixed_augmentation keeps the two branches UDA_train_epoch calls ('none',
    'drophidden', both plain full-neighbour block sampling); bare ``except:``
    around loader iteration narrowed to StopIteration;
  - removed: wandb/yaml/argparse, model saving (store-model), prints, the
    macro-F1/KS evaluation (scikit-plot), DataLoader worker processes for
    evaluation; seeds come from the engine (upstream is unseeded).

MIT License

Copyright (c) 2023-2024 Xtra Computing Group, NUS, Singapore.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
import math
import time

import dgl
import dgl.function as fn
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader as torch_dataloader

from models.detector import BaseDetector, ValidationSelector

# config/*.yml at the pinned commit, minus the I/O keys `device` and `store-model`.
_COMMON = {
    'to-homo': False, 'shuffle-train': True, 'model': 'backbone', 'hidden-dim': 64,
    'num-layers': 1, 'epochs': 100, 'lr': 0.001, 'weight-decay': 0.00001,
    'training-ratio': 1, 'train-procedure': 'CT', 'input-drop': 0.0, 'hidden-drop': 0.0,
    'bn-type': 2, 'optim': 'adam', 'trainable-temp': 0.0001,
    'trainable-eps': 0.000000000001, 'trainable-drop-rate': 0.2,
    'trainable-warm-up': -1, 'trainable-optim': 'adam', 'topk-mode': 4,
    'trainable-detach-y': True, 'trainable-div-eps': True,
    'trainable-detach-mask': False, 'train-iterations': 128,
}
UPSTREAM_CONFIGS = {
    'amazon': {**_COMMON, 'data-set': 'amazon', 'mlp-drop': 0.3, 'mlp12-dim': 128,
               'mlp3-dim': 128, 'trainable-consis-weight': 1.5, 'trainable-model': 'proj',
               'trainable-lr': 0.01, 'trainable-weight-decay': 0.0, 'diversity-type': 'euc',
               'unlabel-ratio': 6, 'normal-th': 5, 'fraud-th': 85, 'batch-size': 32},
    'yelp': {**_COMMON, 'data-set': 'yelp', 'mlp-drop': 0.4, 'mlp12-dim': 128,
             'mlp3-dim': 128, 'trainable-consis-weight': 1.5, 'trainable-model': 'mlp',
             'trainable-lr': 0.005, 'trainable-weight-decay': 0.00001, 'diversity-type': 'cos',
             'unlabel-ratio': 4, 'normal-th': 7, 'fraud-th': 88, 'batch-size': 128},
    'tfinance': {**_COMMON, 'data-set': 'tfinance', 'mlp-drop': 0.5, 'mlp12-dim': 64,
                 'mlp3-dim': 128, 'trainable-consis-weight': 1.0, 'trainable-model': 'proj',
                 'trainable-lr': 0.005, 'trainable-weight-decay': 0.0, 'diversity-type': 'euc',
                 'unlabel-ratio': 4, 'normal-th': 5, 'fraud-th': 88, 'batch-size': 128},
}
TRANSFER_DEFAULT = 'tfinance'
EVAL_EDGES = 2 ** 18

DEVIATIONS = (
    'homogeneous graph: one edge MLP (upstream amazon/yelp use their 3 DGL relations)',
    'splits: engine P0 masks instead of train_test_split(training-ratio, random_state=2)',
    'homogeneous graphs carry one self-loop per node (upstream amazon/yelp relations: none)',
    'unlabelled pool: evaluable (mark) nodes outside val_mask (upstream: train U val U test)',
    'labelled batch size capped at |train| when batch-size > |train| '
    '(upstream drop_last loader would be empty)',
    'checkpoint selection on validation AUPRC (upstream: validation AUROC); '
    'no patience, all config epochs run (upstream has none)',
    'evaluation batches of ~2**18 in-edges (upstream 2**16 nodes, 2**10 on tfinance); memory only',
    'test nodes scored only at validation-improving epochs (upstream: every epoch, record only)',
    'SoftAttentionDrop reads trainable-eps from its config instead of a module-global args',
    'fixed_augmentation: only the none/drophidden branches used by UDA_train_epoch kept',
    'removed wandb, model saving, prints, macro-F1/KS evaluation; engine seeds',
)


# ---- modules/conv_mod.py, modules/mr_conv_mod.py ---------------------------

class CustomLinear(nn.Linear):
    def reset_parameters(self):
        nn.init.xavier_normal_(self.weight)
        nn.init.zeros_(self.bias)


def build_mlp(in_dim: int, out_dim: int, p: float, hid_dim: int=64, final_act: bool=True):
    mlp_list = []

    mlp_list.append(CustomLinear(in_dim, hid_dim, bias=True))
    mlp_list.append(nn.ELU())
    mlp_list.append(nn.Dropout(p=p))
    mlp_list.append(nn.LayerNorm(hid_dim))
    mlp_list.append(CustomLinear(hid_dim, out_dim, bias=True))
    if final_act:
        mlp_list.append(nn.ELU())
        mlp_list.append(nn.Dropout(p=p))

    return nn.Sequential(*mlp_list)


# ---- modules/loss.py --------------------------------------------------------

def nll_loss(pred, target, pos_w: float=1.0):
    weight_tensor = torch.tensor([1., pos_w]).to(pred.device)
    loss_value = F.nll_loss(pred, target.long(), weight=weight_tensor)

    return loss_value, loss_value.cpu().detach().numpy()


def nll_loss_raw(pred, target, pos_w, reduction: str='mean'):
    weight_tensor = torch.tensor([1., pos_w]).to(pred.device)
    loss_value = F.nll_loss(pred, target.long(), weight=weight_tensor,
                           reduction=reduction)

    return loss_value


def l2_regularization(model):
    l2_reg = torch.tensor(0., requires_grad=True)
    for key, value in model.named_parameters():
        if len(value.shape) > 1 and 'weight' in key:
            l2_reg = l2_reg + torch.sum(value ** 2) * 0.5
    return l2_reg


# ---- modules/aux_mod.py -----------------------------------------------------

def fixed_augmentation(graph, seed_nodes, sampler, aug_type: str):
    assert aug_type in ['drophidden', 'none']
    with graph.local_scope():
        input_nodes, output_nodes, blocks = sampler.sample_blocks(graph, seed_nodes)
        return input_nodes, output_nodes, blocks


# ---- models.py --------------------------------------------------------------

class CustomBatchNorm1d(nn.BatchNorm1d):
    def forward(self, input, update_running_stats: bool=True):
        self.track_running_stats = update_running_stats
        return super(CustomBatchNorm1d, self).forward(input)


class MySimpleConv_MR_test(nn.Module):
    def __init__(self, in_feats: int, out_feats: int, e_types: list, drop_rate:float=0.0,
                 mlp3_dim: int=64, bn_type: int=0):
        super(MySimpleConv_MR_test, self).__init__()
        self.e_types = e_types
        self.mlp3_dim = mlp3_dim
        self.bn_type = bn_type
        self.multi_relation = len(self.e_types) > 1

        self.proj_edges = nn.ModuleDict()
        for e_t in self.e_types:
            self.proj_edges[e_t] = build_mlp(in_feats * 2, out_feats, drop_rate, hid_dim=self.mlp3_dim)

        self.proj_out = CustomLinear(out_feats, out_feats, bias=True)
        if in_feats != out_feats:
            self.proj_skip = CustomLinear(in_feats, out_feats, bias=True)
        else:
            self.proj_skip = nn.Identity()

        if self.bn_type in [2, 3]:
            self.edge_bn = nn.ModuleDict()
            for e_t in self.e_types:
                self.edge_bn[e_t] = CustomBatchNorm1d(out_feats)

    def udf_edges(self, e_t: str):
        assert e_t in self.e_types, 'Invalid edge types!'
        tmp_fn = self.proj_edges[e_t]

        def fnc(edges):
            msg = torch.cat([edges.src['h'], edges.dst['h']], dim=-1)
            msg = tmp_fn(msg)
            return {'msg': msg}
        return fnc

    def forward(self, g, features, update_bn: bool=True):
        with g.local_scope():
            src_feats = dst_feats = features
            if g.is_block:
                dst_feats = src_feats[:g.num_dst_nodes()]
            g.srcdata['h'] = src_feats
            g.dstdata['h'] = dst_feats

            for e_t in g.etypes:
                g.apply_edges(self.udf_edges(e_t), etype=e_t)

            if self.bn_type in [2, 3]:
                if not self.multi_relation:
                    g.edata['msg'] = self.edge_bn[self.e_types[0]](g.edata['msg'], update_running_stats=update_bn)
                else:
                    for e_t in g.canonical_etypes:
                        g.edata['msg'][e_t] = self.edge_bn[e_t[1]](g.edata['msg'][e_t], update_running_stats=update_bn)

            etype_dict = {}
            for e_t in g.etypes:
                etype_dict[e_t] = (fn.copy_e('msg', 'msg'), fn.sum('msg', 'out'))
            g.multi_update_all(etype_dict=etype_dict, cross_reducer='stack')

            out = g.dstdata.pop('out')
            out = torch.sum(out, dim=1)
            out = self.proj_out(out) + self.proj_skip(dst_feats)

            return out


class simpleGNN_MR(nn.Module):
    def __init__(self, in_feats: int, hidden_feats: int, out_feats: int, num_layers: int, e_types: list,
                 input_drop: float, hidden_drop: float, mlp_drop: float, mlp12_dim: int,
                 mlp3_dim: int, bn_type: int):
        super(simpleGNN_MR, self).__init__()
        self.gnn_list = nn.ModuleList()
        self.bn_list = nn.ModuleList()
        self.num_layers = num_layers
        self.input_drop = input_drop
        self.hidden_drop = hidden_drop
        self.mlp_drop = mlp_drop
        self.mlp12_dim = mlp12_dim
        self.mlp3_dim = mlp3_dim
        self.bn_type = bn_type

        self.proj_in = build_mlp(in_feats, hidden_feats, self.mlp_drop, hid_dim=self.mlp12_dim)
        in_feats = hidden_feats

        self.in_bn = None
        if self.bn_type in [1, 3]:
            self.in_bn = CustomBatchNorm1d(hidden_feats)

        for i in range(num_layers):
            in_dim = in_feats if i==0 else hidden_feats

            self.gnn_list.append(
                MySimpleConv_MR_test(in_feats=in_dim, out_feats=hidden_feats,
                                e_types=e_types, drop_rate=self.mlp_drop,
                                mlp3_dim=self.mlp3_dim, bn_type=self.bn_type))

            self.bn_list.append(CustomBatchNorm1d(hidden_feats))

        self.proj_out = build_mlp(hidden_feats*(num_layers+1), out_feats, self.mlp_drop,
                                  hid_dim=self.mlp12_dim, final_act=False)

        self.dropout = nn.Dropout(p=self.hidden_drop)
        self.dropout_in = nn.Dropout(p=self.input_drop)
        self.activation = F.selu

    def forward(self, blocks: list, update_bn: bool=True, return_logits: bool=False):
        final_num = blocks[-1].num_dst_nodes()
        h = blocks[0].srcdata['feature']
        h = self.dropout_in(h)

        inter_results = []
        h = self.proj_in(h)

        if self.in_bn is not None:
            h = self.in_bn(h, update_running_stats=update_bn)

        inter_results.append(h[:final_num])
        for block, gnn, bn in zip(blocks, self.gnn_list, self.bn_list):
            h = gnn(block, h, update_bn)
            h = bn(h, update_running_stats=update_bn)
            h = self.activation(h)
            h = self.dropout(h)

            inter_results.append(h[:final_num])

        if return_logits:
            return inter_results
        else:
            h = torch.stack(inter_results, dim=1)
            h = h.reshape(h.shape[0], -1)
            h = self.proj_out(h)
            return h.log_softmax(dim=-1)


# ---- main.py ----------------------------------------------------------------

class SoftAttentionDrop(nn.Module):
    def __init__(self, args):
        super(SoftAttentionDrop, self).__init__()
        dim = args['hidden-dim']

        self.temp = args['trainable-temp']
        self.p = args['trainable-drop-rate']
        if args['trainable-model'] == 'proj':
            self.mask_proj = CustomLinear(dim, dim)
        else:
            self.mask_proj = build_mlp(in_dim=dim, out_dim=dim, p=args['mlp-drop'], final_act=False)

        self.detach_y = args['trainable-detach-y']
        self.div_eps = args['trainable-div-eps']
        self.detach_mask = args['trainable-detach-mask']
        self.eps = args['trainable-eps']

    def forward(self, feature, in_eval=False):
        mask = self.mask_proj(feature)

        y = torch.zeros_like(mask)
        k = round(mask.shape[1] * self.p)

        for _ in range(k):
            if self.detach_y:
                w = torch.zeros_like(y)
                w[y>0.5] = 1
                w = (1. - w).detach()
            else:
                w = (1. - y)

            logw = torch.log(w + 1e-12)
            y1 = (mask + logw) / self.temp
            y1 = y1 - torch.amax(y1, dim=1, keepdim=True)

            if self.div_eps:
                y1 = torch.exp(y1) / (torch.sum(torch.exp(y1), dim=1, keepdim=True) + self.eps)
            else:
                y1 = torch.exp(y1) / torch.sum(torch.exp(y1), dim=1, keepdim=True)

            y = y + y1 * w

        mask = 1. - y
        mask = mask / (1. - self.p)

        if in_eval and self.detach_mask:
            mask = mask.detach()

        return feature * mask


def create_model(args, e_ts):
    if args['model'] != 'backbone':
        raise ValueError(f"unknown ConsisGAD model {args['model']!r}")
    tmp_model = simpleGNN_MR(in_feats=args['node-in-dim'], hidden_feats=args['hidden-dim'], out_feats=args['node-out-dim'],
                             num_layers=args['num-layers'], e_types=e_ts, input_drop=args['input-drop'], hidden_drop=args['hidden-drop'],
                             mlp_drop=args['mlp-drop'], mlp12_dim=args['mlp12-dim'], mlp3_dim=args['mlp3-dim'], bn_type=args['bn-type'])
    tmp_model.to(args['device'])

    return tmp_model


def UDA_train_epoch(epoch, model, loss_func, graph, label_loader, unlabel_loader, optimizer, augmentor, args):
    model.train()
    num_iters = args['train-iterations']

    sampler, attn_drop, ad_optim = augmentor

    unlabel_loader_iter = iter(unlabel_loader)
    label_loader_iter = iter(label_loader)

    for idx in range(num_iters):
        try:
            label_idx = label_loader_iter.__next__()
        except StopIteration:
            label_loader_iter = iter(label_loader)
            label_idx = label_loader_iter.__next__()
        try:
            unlabel_idx = unlabel_loader_iter.__next__()
        except StopIteration:
            unlabel_loader_iter = iter(unlabel_loader)
            unlabel_idx = unlabel_loader_iter.__next__()

        if epoch > args['trainable-warm-up']:
            model.eval()
            with torch.no_grad():
                _, _, u_blocks = fixed_augmentation(graph, unlabel_idx.to(args['device']), sampler, aug_type='none')
                weak_inter_results = model(u_blocks, update_bn=False, return_logits=True)
                weak_h = torch.stack(weak_inter_results, dim=1)
                weak_h = weak_h.reshape(weak_h.shape[0], -1)
                weak_logits = model.proj_out(weak_h)
                u_pred_weak_log = weak_logits.log_softmax(dim=-1)
                u_pred_weak = u_pred_weak_log.exp()[:, 1]

            pseudo_labels = torch.ones_like(u_pred_weak).long()
            neg_tar = (u_pred_weak <= (args['normal-th']/100.)).bool()
            pos_tar = (u_pred_weak >= (args['fraud-th']/100.)).bool()
            pseudo_labels[neg_tar] = 0
            pseudo_labels[pos_tar] = 1
            u_mask = torch.logical_or(neg_tar, pos_tar)

            model.train()
            attn_drop.train()
            for param in model.parameters():
                param.requires_grad = False
            for param in attn_drop.parameters():
                param.requires_grad = True

            _, _, u_blocks = fixed_augmentation(graph, unlabel_idx.to(args['device']), sampler, aug_type='drophidden')

            inter_results = model(u_blocks, update_bn=False, return_logits=True)
            dropped_results = [inter_results[0]]
            for i in range(1, len(inter_results)):
                dropped_results.append(attn_drop(inter_results[i]))
            h = torch.stack(dropped_results, dim=1)
            h = h.reshape(h.shape[0], -1)
            logits = model.proj_out(h)
            u_pred = logits.log_softmax(dim=-1)

            consistency_loss = nll_loss_raw(u_pred, pseudo_labels, pos_w=1.0, reduction='none')
            consistency_loss = torch.mean(consistency_loss * u_mask)

            if args['diversity-type'] == 'cos':
                diversity_loss = F.cosine_similarity(weak_h, h, dim=-1)
            elif args['diversity-type'] == 'euc':
                diversity_loss = F.pairwise_distance(weak_h, h)
            else:
                raise ValueError(f"unknown diversity-type {args['diversity-type']!r}")
            diversity_loss = torch.mean(diversity_loss * u_mask)

            total_loss = args['trainable-consis-weight'] * consistency_loss - diversity_loss + args['trainable-weight-decay'] * l2_regularization(attn_drop)

            ad_optim.zero_grad()
            total_loss.backward()
            ad_optim.step()

            for param in model.parameters():
                param.requires_grad = True
            for param in attn_drop.parameters():
                param.requires_grad = False

            inter_results = model(u_blocks, update_bn=False, return_logits=True)
            dropped_results = [inter_results[0]]
            for i in range(1, len(inter_results)):
                dropped_results.append(attn_drop(inter_results[i], in_eval=True))

            h = torch.stack(dropped_results, dim=1)
            h = h.reshape(h.shape[0], -1)
            logits = model.proj_out(h)
            u_pred = logits.log_softmax(dim=-1)

            unsup_loss = nll_loss_raw(u_pred, pseudo_labels, pos_w=1.0, reduction='none')
            unsup_loss = torch.mean(unsup_loss * u_mask)
        else:
            unsup_loss = 0.0

        _, _, s_blocks = fixed_augmentation(graph, label_idx.to(args['device']), sampler, aug_type='none')
        s_pred = model(s_blocks)
        s_target = s_blocks[-1].dstdata['label']

        sup_loss, _ = loss_func(s_pred, s_target)

        loss = sup_loss + unsup_loss + args['weight-decay'] * l2_regularization(model)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def eval_batches(graph, node_ids):
    """Consecutive chunks of ``node_ids``, each holding at most EVAL_EDGES in-edges
    plus the in-degree of its first node."""
    cum = torch.cumsum(graph.in_degrees(node_ids), 0)
    chunk = torch.div(cum - 1, EVAL_EDGES, rounding_mode='floor')
    return torch.split(node_ids, torch.unique_consecutive(chunk, return_counts=True)[1].tolist())


def get_model_pred(model, graph, node_ids, sampler, args):
    """Anomaly probabilities of ``node_ids`` (upstream minus the target return)."""
    model.eval()

    pred_list = []
    with torch.no_grad():
        for node_idx in eval_batches(graph, node_ids):
            _, _, blocks = sampler.sample_blocks(graph, node_idx.to(args['device']))
            pred_list.append(model(blocks).detach())
        pred_list = torch.cat(pred_list, dim=0)
        pred_list = pred_list.exp()[:, 1]

    return pred_list


# ---- our contract -----------------------------------------------------------

class ConsisGADDetector(BaseDetector):
    """ConsisGAD on the engine's masks; see the module docstring for the
    published mechanism and the exhaustive list of deviations."""

    UPSTREAM = "github.com/Xtra-Computing/ConsisGAD@36811c5bc79be49c9740f25a1f260496bb4736af"
    # Upstream's block sampler. DGL's to_block orders the source nodes and edges
    # nondeterministically, so the training-time dropout masks fall on different
    # nodes/edges on every call: two runs with the same seed follow different
    # trajectories (as upstream) and seed-paired reruns do not reproduce. The
    # tests swap in a canonically ordered sampler to check determinism.
    sampler = dgl.dataloading.MultiLayerFullNeighborSampler

    @classmethod
    def resolve_config(cls, dataset):
        if dataset in UPSTREAM_CONFIGS:
            return dict(UPSTREAM_CONFIGS[dataset]), f"upstream config/{dataset}.yml"
        return (dict(UPSTREAM_CONFIGS[TRANSFER_DEFAULT]),
                "declared transfer default: upstream config/tfinance.yml, the only shipped "
                "config tuned on a natively homogeneous (single-relation) graph at the "
                "1% training-ratio regime closest to P0")

    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        device = torch.device(train_config['device'])
        src = self.source_graph
        # Working graph: structure + features, and the TRAIN labels only. int64
        # ids, as the node-id loaders produce (tolokers/questions ship int32).
        graph = dgl.graph(src.edges(), num_nodes=src.num_nodes(), idtype=torch.int64)
        graph.ndata['feature'] = src.ndata['feature'].float()
        graph.ndata['label'] = torch.where(self.train_mask, self.labels,
                                           torch.full_like(self.labels, -1))
        self.graph = graph
        evaluable = src.ndata['mark'].bool() if 'mark' in src.ndata else torch.ones_like(self.val_mask)
        self.unlabel_mask = evaluable & ~self.val_mask
        # The working graph replaces the base-class device copy (tfinance: 42M edges).
        self.source_graph = self.train_graph = self.val_graph = None
        self.args = {**model_config, 'device': device,
                     'node-in-dim': graph.ndata['feature'].shape[1], 'node-out-dim': 2}
        self.model = create_model(self.args, graph.etypes)
        self.attn_drop = SoftAttentionDrop(self.args).to(device)

    def _loaders(self):
        args = self.args
        train_nids = torch.nonzero(self.train_mask.cpu()).squeeze(1)
        unlabel_nids = torch.nonzero(self.unlabel_mask.cpu()).squeeze(1)
        batch_size = min(args['batch-size'], len(train_nids))
        label_loader = torch_dataloader(train_nids, batch_size=batch_size,
                                        shuffle=args['shuffle-train'], drop_last=True, num_workers=0)
        unlabel_loader = torch_dataloader(unlabel_nids, batch_size=args['batch-size'] * args['unlabel-ratio'],
                                          shuffle=args['shuffle-train'], drop_last=True, num_workers=0)
        return label_loader, unlabel_loader, batch_size, len(unlabel_nids)

    def train(self):
        t0 = time.time()
        args, my_model, attn_drop = self.args, self.model, self.attn_drop
        if args['optim'] == 'adam':
            optimizer = optim.Adam(my_model.parameters(), lr=args['lr'], weight_decay=0.0)
        elif args['optim'] == 'rmsprop':
            optimizer = optim.RMSprop(my_model.parameters(), lr=args['lr'], weight_decay=0.0)
        if args['trainable-optim'] == 'rmsprop':
            ad_optim = optim.RMSprop(attn_drop.parameters(), lr=args['trainable-lr'], weight_decay=0.0)
        else:
            ad_optim = optim.Adam(attn_drop.parameters(), lr=args['trainable-lr'], weight_decay=0.0)
        sampler = self.sampler(args['num-layers'])
        augmentor = (sampler, attn_drop, ad_optim)
        label_loader, unlabel_loader, label_bs, pool_size = self._loaders()

        device = args['device']
        val_nids = torch.nonzero(self.val_mask).squeeze(1)
        test_nids = torch.nonzero(self.test_mask).squeeze(1)
        val_labels, test_labels = self.labels[val_nids], self.labels[test_nids]
        selector = ValidationSelector(self.train_config['metric'], patience=math.inf)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        for epoch in range(args['epochs']):
            UDA_train_epoch(epoch, my_model, nll_loss, self.graph, label_loader, unlabel_loader,
                            optimizer, augmentor, args)
            val_pred = get_model_pred(my_model, self.graph, val_nids, sampler, args)
            improves = self.eval(val_labels, val_pred)[selector.metric] > selector.best
            # the selector reads test scores only at an improving epoch
            test_pred = (get_model_pred(my_model, self.graph, test_nids, sampler, args)
                         if improves else None)
            selector.update(epoch, val_labels, val_pred, test_labels, test_pred)

        self.val_score, self.test_probs = selector.val_score, selector.test_probs
        self.audit = {
            'upstream': self.UPSTREAM, 'config_source': self.model_config.get('config_source'),
            'resolved_config': {k: v for k, v in self.args.items() if k != 'device'},
            'selection': f"validation {self.train_config['metric']} (upstream: validation AUROC)",
            'best_epoch': selector.best_epoch, 'epochs_run': selector.epochs_seen,
            'labelled_batch_size': label_bs,
            'unlabelled_batch_size': args['batch-size'] * args['unlabel-ratio'],
            'unlabelled_pool_size': pool_size, 'deviations': list(DEVIATIONS),
            'wall_time': time.time() - t0,
            'peak_gpu_mem_gb': (torch.cuda.max_memory_allocated(device) / 2 ** 30
                                if device.type == 'cuda' else None),
        }
        return selector.test_score
