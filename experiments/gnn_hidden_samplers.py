"""Samplers inside GNNs: resampling at the hidden representation H of BWGNN,
GATv2, GHRN and SpaceGNN, and ROSE / MGS / MRQ at the input of the GNN.

Uses the shared P0 masks (17 datasets x 10 seeds, GODM strictly last) and its
own scheduler. Run --smoke before launching the resumable full campaign.

    python -m experiments.gnn_hidden_samplers --learner bwgnn --census
    python -m experiments.gnn_hidden_samplers --learner ghrn --arms rose,ros --workers 2

Writes to runs/gnn_hidden_samplers/<learner>/ unless GGDA_RESULTS_DIR is set.
Archived: results/results_bwgnn_rq1, results_gatv2_rq1,
results_rebuttal_{ghrn,spacegnn}_resampling, results_rebuttal_{input_rose,mgs,mrq}_*.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from dataclasses import asdict

LEARNERS = ('bwgnn', 'gatv2', 'ghrn', 'spacegnn')


def _learner_from_argv() -> str:
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == '--learner' and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith('--learner='):
            return arg.split('=', 1)[1]
    return 'bwgnn'


os.environ.setdefault('GGDA_RESULTS_DIR', f'runs/gnn_hidden_samplers/{_learner_from_argv()}')
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('MKL_NUM_THREADS', '4')
import numpy as np                              # noqa: E402  (env first)

from engine import launcher, plan, runners      # noqa: E402
from engine.dataset import DATA_DIR             # noqa: E402

STATIC = ('weight_only', 'none', 'ros', 'rose', 'smote_h', 'adasyn_h', 'sffs_island_view',
          'rose_x', 'mgs_h', 'mgs_k5_h', 'mrq_star_view',
          'rose_x_s010', 'rose_x_s025', 'rose_x_s050', 'rose_x_s200')
# `rose_x` with its window multiplied by the imblearn shrinkage (rose_x is 1).
ROSE_X_SHRINKAGE = {'rose_x': 1.0, 'rose_x_s010': 0.1, 'rose_x_s025': 0.25,
                    'rose_x_s050': 0.5, 'rose_x_s200': 2.0}
VIEW_ARMS = ('sffs_island_view', 'mrq_star_view')
H_SAMPLERS = ('ros', 'rose', 'smote_h', 'adasyn_h', 'mgs_h', 'mgs_k5_h')
PHASES = (STATIC, ('godm',))
# Added learners (samplers inside post-2022 GNNs): the static
# H-resampling arms only. GHRN = this BWGNN on GHRN's pruned graph; SpaceGNN =
# its three towers resampled at their pre-classifier H with shared draws.
LEARNER_ARMS = {'ghrn': ('weight_only', 'none', 'ros', 'rose', 'smote_h', 'adasyn_h', 'rose_x',
                         'mgs_h', 'mgs_k5_h', 'mrq_star_view'),
                'spacegnn': ('none', 'weight_only', 'ros', 'rose', 'smote_h', 'adasyn_h', 'rose_x',
                             'mgs_h', 'mgs_k5_h')}
HOLDER = {}


def input_rose_graph(graph, train_ids, seed, shrinkage=1.0):
    """`rose_x`: ROSE at the INPUT of a GNN. The 60 synthetic anomalies of the
    trees' ROSE on the raw features X (imblearn smoothed bootstrap, shrinkage 1,
    same seed) become new labelled nodes. Each copies the in-edges of its source
    anomaly (the source's self-loop becomes its own) and sends no message, so no
    original node's representation, degree or score input changes. Returns the
    augmented graph (new nodes appended, label 1) and their ids."""
    import dgl
    import torch
    from imblearn.over_sampling import RandomOverSampler
    labels = graph.ndata['label'][torch.as_tensor(train_ids, device=graph.device)].cpu().numpy()
    X = graph.ndata['feature'][torch.as_tensor(train_ids, device=graph.device)].cpu().numpy()
    n = len(labels)
    sampler = RandomOverSampler(sampling_strategy={1: int((labels == 0).sum())},
                                random_state=seed, shrinkage=shrinkage)
    Xs, ys = sampler.fit_resample(X, labels)
    sources = train_ids[sampler.sample_indices_[n:]]
    assert (ys[n:] == 1).all() and (labels[sampler.sample_indices_[n:]] == 1).all()
    first = graph.num_nodes()
    feat = graph.ndata['feature']
    out = dgl.add_nodes(graph, len(sources), {
        'feature': torch.as_tensor(Xs[n:], dtype=feat.dtype, device=graph.device),
        'label': torch.ones(len(sources), dtype=graph.ndata['label'].dtype, device=graph.device)})
    us, vs = [], []
    for j, source in enumerate(sources):
        u = graph.in_edges(int(source))[0]
        us.append(torch.where(u == int(source), torch.full_like(u, first + j), u))
        vs.append(torch.full_like(u, first + j))
    out = dgl.add_edges(out, torch.cat(us), torch.cat(vs))
    new_ids = torch.arange(first, first + len(sources), device=graph.device)
    return out, new_ids, {'rows_added': len(sources), 'level': 'input features X',
                          'shrinkage': shrinkage,
                          'edges_added': int(sum(len(u) for u in us)),
                          'sources': sources.tolist()}


def ghrn_graph(graph):
    """GADBench GHRN preprocessing (models.gadbench_baselines.GHRNDetector):
    delete the 1.5 % lowest high-pass inner-product edges, reset self-loops."""
    import dgl
    from types import SimpleNamespace
    from models.gadbench_baselines import GHRNDetector
    host = SimpleNamespace(source_graph=graph, train_config={'device': graph.device},
                           inner_product_black=GHRNDetector.inner_product_black)
    pruned = GHRNDetector.random_walk_update(host, GHRNDetector.DEFAULTS['del_ratio'])
    audit = {'edges_deleted': graph.num_edges() - pruned.num_edges(),
             'del_ratio': GHRNDetector.DEFAULTS['del_ratio']}
    return dgl.add_self_loop(dgl.remove_self_loop(pruned)), audit


def run_spacegnn_trial(spec, data, sp, started):
    """SpaceGNN as in models.spacegnn.SpaceGNNDetector.train (published
    config, 50-node mini-batches, nepoch, val-AUPRC selection every epoch), with
    the arm applied to each batch at the towers' pre-classifier H. The three
    towers are resampled with one seed, hence the same sources and the same
    standardised ROSE noise (scaled by each tower's own class std)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from models.bwgnn_resampling import resample_embeddings
    from models.detector import ValidationSelector
    from models.spacegnn import SpaceGNNDetector, mix

    config, source = SpaceGNNDetector.resolve_config(spec.ds_file)
    train_config = {'device': 'cuda', 'inductive': False, 'seed': spec.seed_value,
                    **runners.GNN_TRAIN_CONFIG}
    input_audit = None
    if spec.arm == 'rose_x':
        from types import SimpleNamespace
        graph, new_ids, input_audit = input_rose_graph(
            data.graph, np.flatnonzero(sp['train_mask']), spec.seed_value)
        for name in ('train_mask', 'train_part_mask'):
            graph.ndata[name][new_ids] = True
        data = SimpleNamespace(graph=graph)
    launcher.set_seed(spec.seed_value)
    det = SpaceGNNDetector(train_config, {**config, 'config_source': source}, data)
    cfg, model = det.model_config, det.model

    def embed(tower, blocks, c):            # CurvGNN.forward without out_linear
        final_num = blocks[0].num_dst_nodes()
        results = []
        for i in range(tower.layer_num):
            h = tower.in_linears[i](blocks[0].srcdata['feature_{}'.format(i)])
            inter = [h[:final_num]]
            h = tower.act(tower.bns[i](tower.gnns[i](blocks[0], h, c[i])))
            inter.append(h[:final_num])
            results.append(tower.out_linears[i](torch.stack(inter, 1).reshape(final_num, -1)))
        return torch.stack(results, 1).reshape(final_num, -1)

    towers = ((model.curvgnnneg, model.cneg), (model.curvgnnpos, model.cpos),
              (model.eucgnn, model.zeros))
    weight = torch.tensor([1., det.weight], device='cuda')
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loader = DataLoader(det.train_mask.nonzero().squeeze(1).cpu(), batch_size=cfg['batch_size'],
                        shuffle=True, drop_last=True, generator=det.rng)
    chunks = det._eval_chunks()
    val_labels, test_labels = det.labels[det.val_mask], det.labels[det.test_mask]
    selector = ValidationSelector(train_config['metric'], train_config['patience'])
    events, aug_audit, epochs_run = [], {'rows_added': 0}, 0
    fit_start = time.time()
    for epoch in range(cfg['nepoch']):
        model.train()
        for index in loader:
            index = index.to('cuda')
            blocks = det._blocks(index)
            yb = det.labels[index].long()
            logps = []
            for tower, c in towers:
                h, y = embed(tower, blocks, c), yb
                if spec.arm in H_SAMPLERS:
                    h, y, aug_audit = resample_embeddings(
                        h, yb, spec.arm.removesuffix('_h'), spec.seed_value)
                    events.append(aug_audit['rows_added'])
                logps.append(tower.out_linear(h).log_softmax(dim=-1))
            probs = mix(cfg['alpha'], cfg['beta'], *logps)
            loss = F.nll_loss(probs, y, weight=weight if spec.arm == 'weight_only' else None)
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite spacegnn training loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epochs_run = epoch + 1
        scores = det.predict(chunks)
        if selector.update(epoch + 1, val_labels, scores[det.val_mask],
                           test_labels, scores[det.test_mask]):
            break
    test_probs = selector.test_probs
    test_y = test_labels.cpu().numpy()
    result = launcher.eval_scores(test_y, test_probs)
    launcher.save_predictions(spec, test_probs)
    launcher.save_audit(spec, {
        'model': 'spacegnn', 'resolved_config': {k: cfg[k] for k in cfg if k != 'in_feats'},
        'config_source': source, 'curvature_init': det.curvature_init,
        'best_epoch': selector.best_epoch, 'epochs_run': epochs_run,
        'resampling': input_audit or 'per 50-node batch, each tower pre-out_linear H, shared seed',
        'rows_added_per_tower_batch': events[:8], 'pos_weight': spec.pos_weight,
        'class_weight_pos': det.weight if spec.arm == 'weight_only' else None,
        'selection': 'validation AUPRC only, every epoch'})
    y = det.labels[det.train_mask]
    if input_audit:
        events = [input_audit['rows_added']]
    return {**asdict(spec), 'key': spec.key(), 'status': 'ok', **result,
            **{'val_' + k: v for k, v in selector.val_score.items()},
            'seed_value': spec.seed_value, 'n_train_pos': int((y == 1).sum()),
            'n_train_neg': int((y == 0).sum()), 'split_key': spec.split_key(),
            'rows_added': int(np.mean(events)) if events else 0,
            'effective_method': spec.arm, 'fallback_reason': None,
            'fit_time': time.time() - fit_start, 'total_time': time.time() - started}


def spec_for(dataset, arm, seed, learner='bwgnn'):
    return launcher.TrialSpec(
        order=f'{learner}_rq1_godm' if arm == 'godm' else f'{learner}_rq1_static',
        priority=2 if arm == 'godm' else 1, protocol='P0', protocol_kind='limited',
        dataset=dataset, learner=learner, arm=arm, k_pos=20, n_neg=80,
        seed=seed, representation=f'{learner}_h',
        pos_weight='auto' if arm == 'weight_only' else 'none')


def island_graph(graph, spec, train_ids, train_y):
    """Exactly the published static island draws, with only seed loss nodes.
    `mrq_star_view`: the island is the seed's UniGAD MRQ one-hop star instead
    (runners._mrq_star_rows), induced on `graph`."""
    import dgl
    import torch
    from samplers.base import CSRAdj, mrq_norms, mrq_star_np
    from samplers.sffs import sffs_np
    with np.load(launcher.csr_path(spec.ds_file)) as csr:
        adj = CSRAdj(csr['burn_indptr'], csr['burn_indices'])
    seeds = train_ids[train_y == 1]
    count = int((train_y == 0).sum() - len(seeds))
    rng = np.random.default_rng(np.random.SeedSequence([spec.seed_value, 0x5FF5]))
    visited = np.zeros(graph.num_nodes(), dtype=np.int64)
    mrq = spec.arm == 'mrq_star_view'
    if mrq:
        xn = mrq_norms(graph.ndata['feature'])
    views, roots, sizes, nodes = [], [], [], []
    offset = 0
    for i in range(count):
        seed = int(seeds[i % len(seeds)])
        ids = ([seed, *mrq_star_np(adj[seed], seed, xn).tolist()] if mrq else
               sffs_np(adj, seed, runners.BURN_P, runners.BURN_B,
                       visited, i + 1, rng=rng))
        view = dgl.node_subgraph(graph, ids)
        roots.append(offset + int((view.ndata[dgl.NID] == seed).nonzero()[0]))
        sizes.append(len(ids))
        nodes.append(ids)
        offset += len(ids)
        for key in list(view.ndata):
            if key != 'feature':
                del view.ndata[key]
        views.append(view)
    return dgl.batch(views), torch.tensor(roots), {
        'rows_added': count, 'island_sizes': sizes, 'island_nodes': nodes,
        'loss_scope': 'seed_only',
        **({'view': 'UniGAD MRQ one-hop star, deterministic'} if mrq else
           {'B': runners.BURN_B, 'p': runners.BURN_P})}


def godm_graph(graph, spec, sp):
    """Read the same generated component as RQ1's trees, with real edges intact."""
    import dgl
    import torch
    cache = launcher.gen_rows_path(spec)
    path = cache.parent / 'ckpt' / (cache.stem + '_aug_data.pt')
    if not cache.exists() or not path.exists():
        error = cache.with_suffix('.error.json')
        raise RuntimeError('GODM graph unavailable: ' +
                           (error.read_text() if error.exists() else str(path)))
    aug = torch.load(path, map_location='cpu', weights_only=False)
    n = graph.num_nodes()
    for name in ('train_mask', 'val_mask', 'test_mask'):
        if not np.array_equal(aug[name][:n].numpy().astype(bool), sp[name]):
            raise ValueError('GODM cached split mismatch: ' + name)
    ei = aug.edge_index
    if ((ei >= n).any(0) & (ei < n).any(0)).any():
        raise ValueError('GODM component has cross edges')
    keep = (ei >= n).all(0)
    features = aug.x[n:].float()
    if len(features) != 60 or not torch.isfinite(features).all():
        raise ValueError('GODM synthetic features/count invalid')
    cached_phi = np.load(cache, mmap_mode='r')
    if not np.allclose(features.numpy(), cached_phi[:, :features.shape[1]], atol=1e-6):
        raise ValueError('GODM graph and historical Phi cache differ')
    generated = dgl.graph((ei[0, keep] - n, ei[1, keep] - n), num_nodes=len(features))
    generated.ndata['feature'] = features
    return generated, torch.arange(len(features)), {
        'rows_added': len(features), 'generated_edges': generated.num_edges(),
        'cache': str(path), 'split_verified': True, 'phi_features_verified': True,
        'generation_reused': True}


def run_trial(spec):
    import torch
    import torch.nn.functional as F
    from models.bwgnn_resampling import ResamplingBWGNN, resample_embeddings
    from engine.dataset import Dataset

    started = time.time()
    try:
        torch.set_num_threads(4)
        if HOLDER.get('dataset') != spec.ds_file:
            HOLDER.clear()
            HOLDER.update(dataset=spec.ds_file, data=Dataset(spec.ds_file))
        data = HOLDER['data']
        sp = launcher.install_split(data, spec)
        if spec.learner == 'spacegnn':
            return run_spacegnn_trial(spec, data, sp, started)
        graph = data.graph
        train_ids = np.flatnonzero(sp['train_mask'])
        y = graph.ndata['label'][train_ids].long().to('cuda')
        extra_graph = extra_ids = None
        aug_audit = {'rows_added': 0}
        if spec.arm in VIEW_ARMS and spec.learner != 'ghrn':
            extra_graph, extra_ids, aug_audit = island_graph(
                graph, spec, train_ids, y.cpu().numpy())
        elif spec.arm == 'godm':
            extra_graph, extra_ids, aug_audit = godm_graph(graph, spec, sp)
        if spec.learner == 'gatv2':
            from models.gatv2_resampling import prepare_graph
            graph = prepare_graph(graph)
            if extra_graph is not None:
                extra_graph = prepare_graph(extra_graph)
        if extra_graph is not None:
            extra_graph, extra_ids = extra_graph.to('cuda'), extra_ids.to('cuda')
        graph = graph.to('cuda')
        graph_audit = None
        if spec.learner == 'ghrn':
            graph, graph_audit = ghrn_graph(graph)
            if spec.arm in VIEW_ARMS:           # views induced on the pruned graph
                extra_graph, extra_ids, aug_audit = island_graph(
                    graph.cpu(), spec, train_ids, y.cpu().numpy())
                extra_graph, extra_ids = extra_graph.to('cuda'), extra_ids.to('cuda')
        train_idx = torch.as_tensor(train_ids, device='cuda')
        if spec.arm in ROSE_X_SHRINKAGE:
            graph, new_ids, aug_audit = input_rose_graph(
                graph, train_ids, spec.seed_value, ROSE_X_SHRINKAGE[spec.arm])
            train_idx = torch.cat([train_idx, new_ids])
            y = torch.cat([y, y.new_ones(len(new_ids))])
        launcher.set_seed(spec.seed_value)  # identical initialization across arms
        in_feats = graph.ndata['feature'].shape[1]
        if spec.learner == 'gatv2':
            from models.gatv2_resampling import ResamplingGATv2, CONFIG
            model = ResamplingGATv2(in_feats=in_feats).to('cuda')
            model_config = dict(in_feats=in_feats, **CONFIG)
            representation_note = 'learned GATv2 pre-MLP H (32 dimensions)'
        elif spec.learner in ('bwgnn', 'ghrn'):
            model = ResamplingBWGNN(in_feats=in_feats).to('cuda')
            model_config = dict(in_feats=in_feats, h_feats=32, num_layers=2,
                                mlp_layers=2, dropout_rate=0)
            representation_note = 'learned BWGNN pre-MLP H (96 dimensions)' + (
                ' on the GHRN-pruned graph' if spec.learner == 'ghrn' else '')
        else:
            raise ValueError(f'Unsupported learner: {spec.learner}')
        optimizer = torch.optim.Adam(model.parameters(), lr=runners.GNN_MODEL_CONFIG['lr'])
        val_idx = torch.as_tensor(np.flatnonzero(sp['val_mask']), device='cuda')
        test_idx = torch.as_tensor(sp['test_node_ids'], device='cuda')
        val_y = graph.ndata['label'][val_idx].cpu().numpy()
        test_y = graph.ndata['label'][test_idx].cpu().numpy()
        weight = torch.tensor([1., float((y == 0).sum() / (y == 1).sum())], device='cuda')
        best, stale, best_probs, best_val, best_epoch = -1., 0, None, None, None
        events = []
        fit_start = time.time()
        for epoch in range(runners.GNN_TRAIN_CONFIG['epochs']):
            model.train()
            h = model.encode(graph)
            train_h, train_y = h[train_idx], y
            if spec.arm in H_SAMPLERS:
                train_h, train_y, aug_audit = resample_embeddings(
                    train_h, y, spec.arm.removesuffix('_h'), spec.seed_value)
                if not events or events[-1]['audit'] != aug_audit:
                    events.append({'epoch': epoch, 'audit': aug_audit})
            elif extra_graph is not None:
                extra_h = model.encode(extra_graph)[extra_ids]
                train_h = torch.cat([train_h, extra_h])
                train_y = torch.cat([y, y.new_ones(len(extra_h))])
            logits = model.mlp(train_h, False)
            loss = F.cross_entropy(logits, train_y,
                                   weight=weight if spec.arm == 'weight_only' else None)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite {spec.learner} training loss')
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model.eval()
            with torch.no_grad():
                probs = model(graph).softmax(1)[:, 1]
            val = launcher.eval_scores(val_y, probs[val_idx].cpu().numpy())
            if val['AUPRC'] > best:
                best, stale, best_epoch = val['AUPRC'], 0, epoch
                best_val = val
                best_probs = probs[test_idx].cpu().numpy().copy()
            else:
                stale += 1
                if stale > runners.GNN_TRAIN_CONFIG['patience']:
                    break
        scores = launcher.eval_scores(test_y, best_probs)
        launcher.save_predictions(spec, best_probs)
        audit = {'model': spec.learner, 'model_config': model_config,
                 'train_config': runners.GNN_TRAIN_CONFIG, 'lr': .01,
                 'best_epoch': best_epoch, 'epochs_run': epoch + 1,
                 'resampling': aug_audit, 'resampling_events': events,
                 'graph_preprocessing': graph_audit,
                 'representation': representation_note,
                 'self_loop_policy': 'exactly_one' if spec.learner == 'gatv2' else 'dataset_default',
                 'sampler_randomness': 'same seed each epoch; geometry follows H',
                 'selection': 'validation AUPRC only', 'pos_weight': spec.pos_weight,
                 'split_hashes': {k: hashlib.sha256(sp[k].tobytes()).hexdigest()
                                  for k in ('train_mask', 'val_mask', 'test_mask')}}
        launcher.save_audit(spec, audit)
        return {**asdict(spec), 'key': spec.key(), 'status': 'ok', **scores,
                **{'val_' + k: v for k, v in best_val.items()},
                'seed_value': spec.seed_value, 'n_train_pos': int((y == 1).sum()),
                'n_train_neg': int((y == 0).sum()), 'split_key': spec.split_key(),
                'rows_added': aug_audit['rows_added'],
                'effective_method': aug_audit.get('effective', spec.arm),
                'fallback_reason': aug_audit.get('fallback_reason'),
                'fit_time': time.time() - fit_start,
                'total_time': time.time() - started}
    except Exception as exc:
        trace = traceback.format_exc()
        dest = launcher.RESULTS_DIR / 'audits' / (spec.key() + '.error.txt')
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(trace)
        return {**asdict(spec), 'key': spec.key(), 'status': 'failed',
                'error': f'{type(exc).__name__}: {exc}', 'traceback': trace}


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing as mp
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--learner', choices=LEARNERS, default='bwgnn')
    learner = _learner_from_argv()
    if learner not in LEARNERS:
        parser.error(f'--learner must be one of {LEARNERS}')
    parser.add_argument('--datasets', default=','.join(plan.CORE))
    parser.add_argument('--seeds', default=','.join(map(str, range(10))))
    all_arms = LEARNER_ARMS.get(learner, STATIC + ('godm',))
    phases = (all_arms,) if learner in LEARNER_ARMS else PHASES
    parser.add_argument('--arms', default=','.join(all_arms))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--census', action='store_true')
    parser.add_argument('--detach', action='store_true', help='launch a persistent process and log its PID')
    args = parser.parse_args()
    datasets, seeds, arms = args.datasets.split(','), list(map(int, args.seeds.split(','))), args.arms.split(',')
    # CORE, or an injection variant (data/convert_injection_supports.py) by file name
    if (not all(d in plan.CORE or (DATA_DIR / d).exists() for d in datasets)
            or not set(arms) <= set(all_arms)):
        parser.error('unknown dataset or arm')
    if not set(seeds) <= set(range(10)) or args.workers < 1:
        parser.error('seeds must be 0..9 and workers positive')
    if args.smoke:
        datasets, seeds = ['cora'], [0]
    specs = [spec_for(ds, arm, seed, learner) for phase in phases for ds in datasets
             for seed in seeds for arm in phase if arm in arms]
    print(f'[plan] {len(specs)} fits; {len(datasets)} datasets; {len(seeds)} seeds; GODM last', flush=True)
    if args.census:
        return
    out = launcher.RESULTS_DIR
    if args.detach:
        import subprocess
        out.mkdir(parents=True, exist_ok=True)
        with (out / 'run.log').open('a') as log:
            child = subprocess.Popen([sys.executable, '-m', 'experiments.gnn_hidden_samplers'] +
                [arg for arg in sys.argv[1:] if arg != '--detach'],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True, cwd=launcher.ROOT,
                env={**os.environ, 'PYTHONUNBUFFERED': '1'})
        (out / 'run.pid').write_text(str(child.pid) + '\n')
        print(f'[detached] PID={child.pid}; log={out / "run.log"}', flush=True)
        return
    for folder in ('audits', 'predictions'):
        (out / folder).mkdir(parents=True, exist_ok=True)
    import fcntl
    lock = (out / 'campaign.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Read existing splits, never regenerate masks or historical caches.
    missing = [str(launcher.split_path(s)) for s in specs if not launcher.split_path(s).exists()]
    if missing:
        raise FileNotFoundError(f'Missing shared P0 splits: {missing}')
    manifest = out / 'CAMPAIGN.json'
    configuration = {'learner': learner, 'datasets': plan.CORE, 'seeds': list(range(10)),
            'arms': all_arms, 'phases': phases, 'expected_fits': 170 * len(all_arms),
            'protocol': 'P0: 20 positives, 80 negatives; existing shared masks',
            'adaptive': 'deferred: current R1/R2/R3 require boosting-specific mass and continuation',
            'sources': {str(p.relative_to(launcher.ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in {Path(__file__).resolve(),
                                  launcher.ROOT / 'models/bwgnn_resampling.py',
                                  *[launcher.ROOT / f'models/{m}.py' for m in
                                    {'ghrn': ('gadbench_baselines',), 'spacegnn': ('spacegnn',)}.get(
                                        learner, (f'{learner}_resampling',))]}}
        }
    invocation = {**configuration, 'requested_datasets': datasets,
                  'requested_seeds': seeds, 'requested_arms': arms,
                  'requested_fits': len(specs), 'workers': args.workers}
    (out / f'invocation_{time.time_ns()}.json').write_text(json.dumps(invocation, indent=2))
    manifest.write_text(json.dumps(configuration, indent=2))
    done = set()
    for filename in ('trials.csv', 'failures.csv'):
        path = out / filename
        if path.exists():
            with path.open() as handle:
                done.update(row['key'] for row in csv.DictReader(handle))
    writers = {'ok': launcher.RowWriter(out / 'trials.csv', launcher.TRIAL_COLUMNS),
               'failed': launcher.RowWriter(out / 'failures.csv', launcher.FAILURE_COLUMNS)}
    failed = 0
    try:
        for phase in phases:
            pending = [s for s in specs if s.arm in phase and s.key() not in done]
            print(f'[phase] {phase}: {len(pending)} pending', flush=True)
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
                jobs = {pool.submit(run_trial, s): s for s in pending}
                for i, future in enumerate(as_completed(jobs), 1):
                    row = future.result()
                    writers[row['status']].write(row)
                    failed += row['status'] != 'ok'
                    print(f"[{i}/{len(pending)}] {row['status']} {row['key']} "
                          f"AUPRC={row.get('AUPRC', '')} {row.get('error', '')}", flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    print(f'[done] {failed} new failures; {out}', flush=True)
    if args.smoke and failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
