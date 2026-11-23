# Derived from GADBench (https://github.com/squareRoot3/GADBench @ f9aa021).
# Upstream ships no LICENSE file: the upstream-derived code in this file is
# not covered by the MIT licence of this repository; all rights in it remain
# with the GADBench authors (see THIRD_PARTY_NOTICES.md).
from models.gnn import *
from models.attention import *
from samplers.dynamic import SEEDERS, EXPANSIONS
from samplers.smote import adasyn_rows, graph_smote_rows, tabular_smote_rows, imblearn_resample
from samplers.base import CSRAdj
from samplers.sffs import sffs_np
from models.resampling_trace import (block_context, planning_trace,
                              replay_plan_sha256, summarize_refresh)
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
import dgl
import numpy as np


class BaseDetector(object):
    def __init__(self, train_config, model_config, data):
        self.model_config = model_config
        self.train_config = train_config
        self.data = data
        model_config['in_feats'] = self.data.graph.ndata['feature'].shape[1]
        graph = self.data.graph.to(self.train_config['device'])
        self.labels = graph.ndata['label']
        self.train_mask = graph.ndata['train_mask'].bool()
        self.val_mask = graph.ndata['val_mask'].bool()
        self.test_mask = graph.ndata['test_mask'].bool()
        # Partition masks: all train/val nodes, including those whose label is hidden.
        # Under the flexible semi-supervised protocol these are supersets of the label masks.
        self.train_part_mask = graph.ndata['train_part_mask'].bool() if 'train_part_mask' in graph.ndata else self.train_mask
        self.val_part_mask = graph.ndata['val_part_mask'].bool() if 'val_part_mask' in graph.ndata else self.val_mask
        self.weight = (1 - self.labels[self.train_mask]).sum().item() / self.labels[self.train_mask].sum().item()
        self.source_graph = graph
        if train_config['inductive'] == False:
            self.train_graph = graph
            self.val_graph = graph
        else:
            # Subgraph induced on the partition masks: unlabelled nodes stay available for
            # message passing; the loss and model selection still use
            # ndata['train_mask'] / ndata['val_mask'] inside the subgraph.
            self.train_graph = graph.subgraph(self.train_part_mask)
            self.val_graph = graph.subgraph(self.train_part_mask+self.val_part_mask)
        self.best_score = -1
        self.val_score = None
        self.patience_knt = 0
        
    def train(self):
        pass

    def _augment_train_rows(self, train_X, train_y):
        """Seam: tabular subclasses may synthesise extra training rows before
        .fit(). Identity by default."""
        return train_X, train_y

    def _pos_weights(self, train_y):
        """sample_weight vector, making class weighting ORTHOGONAL to augmentation.
        The DEFAULT depends on the detector: as soon as a subclass ADDS rows (i.e.
        overrides `_augment_train_rows`), the default moves from 'auto' to
        'rebalanced' -- otherwise the frozen n_-/n_+ weight would stack on top of
        already-balanced rows (DOUBLE correction). `model_config['pos_weight']`
        forces the mode:
          - 'auto'       : n_-/n_+ FROZEN on the original train set (self.weight).
                           Combined with augmentation this is the historical double
                           correction (exploratory survey).
          - 'none'       : 1.0 everywhere, positives not up-weighted (augmentation alone).
          - 'rebalanced' : n_-/n_+ RECOMPUTED on the current train_y (post-augmentation),
                           a single correction even after oversampling.
        With no added rows, 'auto' and 'rebalanced' coincide (except for pos_mult)."""
        augments = type(self)._augment_train_rows is not BaseDetector._augment_train_rows
        mode = self.model_config.get('pos_weight', 'rebalanced' if augments else 'auto')
        if mode == 'none':
            w = 1.0
        elif mode == 'rebalanced':
            w = float((train_y == 0).sum()) / max(int((train_y == 1).sum()), 1)
        else:
            w = self.weight
        return np.where(train_y == 0, 1.0, w)

    @staticmethod
    def eval(labels, probs):
        score = {}
        with torch.no_grad():
            if torch.is_tensor(labels):
                labels = labels.cpu().numpy()
            if torch.is_tensor(probs):
                probs = probs.cpu().numpy()
            score['AUROC'] = roc_auc_score(labels, probs)
            score['AUPRC'] = average_precision_score(labels, probs)
            labels = np.array(labels)
            k = labels.sum()
        score['RecK'] = sum(labels[probs.argsort()[-k:]]) / sum(labels)
        return score


class ValidationSelector:
    """Checkpoint selection on the validation mask, shared by every ported GNN.

    The protocol rule is enforced here once: the selected epoch is the first one
    that maximises ``metric`` on validation, test scores are *recorded* at that
    epoch and never read to take a decision. ``patience`` counts epochs without a
    strict improvement, as in ``BaseGNNDetector.train``. Ported methods call
    :meth:`update` once per evaluated epoch and stop when it returns True.

    After training: ``best_epoch``, ``val_score`` / ``test_score`` (BaseDetector
    metric dicts) and ``test_probs`` (scores of the test-mask nodes, in node-id
    order, i.e. aligned with ``np.flatnonzero(test_mask)``).
    """

    def __init__(self, metric='AUPRC', patience=50):
        self.metric, self.patience = metric, patience
        self.best_epoch, self.val_score, self.test_score, self.test_probs = None, None, None, None
        self.best, self.stale, self.epochs_seen = -np.inf, 0, 0

    @staticmethod
    def _numpy(x):
        return x.detach().float().cpu().numpy() if torch.is_tensor(x) else np.asarray(x, dtype=np.float64)

    def update(self, epoch, val_labels, val_probs, test_labels, test_probs):
        """Record one epoch; returns True when patience is exhausted."""
        self.epochs_seen += 1
        val_score = BaseDetector.eval(val_labels, val_probs)
        if val_score[self.metric] > self.best:
            self.best, self.stale, self.best_epoch = val_score[self.metric], 0, epoch
            self.val_score = val_score
            self.test_probs = self._numpy(test_probs).copy()
            self.test_score = BaseDetector.eval(test_labels, test_probs)
            return False
        self.stale += 1
        return self.stale > self.patience


class BaseGNNDetector(BaseDetector):
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        gnn = globals()[model_config['model']]
        model_config['in_feats'] = self.data.graph.ndata['feature'].shape[1]
        self.model = gnn(**model_config).to(train_config['device'])

    def _predict_proba(self, graph):
        self.model.eval()
        with torch.no_grad():
            return self.model(graph).softmax(1)[:, 1]

    def train(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.model_config['lr'])
        train_labels, val_labels, test_labels = self.labels[self.train_mask], self.labels[self.val_mask], self.labels[self.test_mask]
        has_val = int(self.val_mask.sum()) > 0      # 80/20 split: no val -> 200 epochs, test at the last one
        test_score = None
        for e in range(self.train_config['epochs']):
            self.model.train()
            logits = self.model(self.train_graph)
            loss = F.cross_entropy(logits[self.train_graph.ndata['train_mask']], train_labels,
                                   weight=torch.tensor([1., self.weight], device=self.labels.device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            probs = self._predict_proba(self.val_graph)
            if has_val:
                val_score = self.eval(val_labels, probs[self.val_graph.ndata['val_mask']])
                improved = val_score[self.train_config['metric']] > self.best_score
            else:
                improved = (e == self.train_config['epochs'] - 1)   # no val: test once, at the last epoch
            if improved:
                if self.train_config['inductive']:
                    probs = self._predict_proba(self.source_graph)
                self.patience_knt = 0
                test_score = self.eval(test_labels, probs[self.test_mask])
                self.test_probs = probs[self.test_mask].cpu().numpy().copy()   # archived per-node scores
                if self.train_config.get('keep_best_state'):       # frozen-encoder bridge
                    self.best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
                    self.best_epoch = e
                if has_val:
                    self.val_score = val_score
                    self.best_score = val_score[self.train_config['metric']]
                    print('Epoch {}, Loss {:.4f}, Val AUC {:.4f}, PRC {:.4f}, RecK {:.4f}, test AUC {:.4f}, PRC {:.4f}, RecK {:.4f}'.format(
                        e, loss, val_score['AUROC'], val_score['AUPRC'], val_score['RecK'],
                        test_score['AUROC'], test_score['AUPRC'], test_score['RecK']))
            else:
                if has_val:
                    self.patience_knt += 1
                    if self.patience_knt > self.train_config['patience']:
                        break
        return test_score

# Dynamic-resampling detector. The loop lives here; the blocks (what to seed, how to
# expand) are short functions registered in samplers/dynamic.py.
# CLI aliases: shadow = labeled:khop, anom = anom:khop, dsffs = anom:ff.

class ResamplingGNNDetector(BaseGNNDetector):
    """Training loop with dynamic subgraph resampling.

    Instead of freezing an augmented graph once and for all (StaticGraphAugmenter),
    a fresh subgraph is drawn for every minibatch (in the spirit of GraphSAINT /
    ShaDow-GNN) and the forward pass runs on it. Only training is sampled:
    evaluation stays on the whole graph (the BaseGNNDetector scheme) so results
    remain comparable to the GADBench baselines. The weighted loss covers only the
    labelled nodes of the subgraph.

    Behaviour is composed from two blocks named in model_config (the registries in
    samplers/dynamic.py):
      - 'seeder'    : which seeds each epoch (the loader is rebuilt, so a
                      stochastic seeder redraws fresh seeds);
      - 'expansion' : how each seed becomes a subgraph (DGL sampler + unpack
                      function).

    Compatible with the whole message-passing family (the model reads
    graph.ndata['feature'] back)."""

    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        self.seeder = SEEDERS[model_config.get('seeder', 'labeled')]
        self.build_expansion = EXPANSIONS[model_config.get('expansion', 'khop')]

    def train(self):
        sampler, unpack = self.build_expansion(self)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.model_config['lr'])
        val_labels, test_labels = self.labels[self.val_mask], self.labels[self.test_mask]
        has_val = int(self.val_mask.sum()) > 0      # no val -> test once, at the last epoch
        weight = torch.tensor([1., self.weight], device=self.labels.device)
        test_score = None
        for e in range(self.train_config['epochs']):
            # loader rebuilt every epoch: the seeder can redraw fresh seeds
            loader = dgl.dataloading.DataLoader(
                self.train_graph, self.seeder(self), sampler,
                batch_size=self.train_config.get('batch_size', 64), shuffle=True, drop_last=False,
                device=self.train_config['device'])
            self.model.train()
            for batch in loader:                 # <-- resampling happens here
                subg = unpack(batch)
                mask = subg.ndata['train_mask']
                if mask.sum() == 0:
                    continue
                logits = self.model(subg)
                loss = F.cross_entropy(logits[mask], subg.ndata['label'][mask], weight=weight)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            self.model.eval()            # whole-graph evaluation
            with torch.no_grad():
                probs = self.model(self.val_graph).softmax(1)[:, 1]
                if has_val:
                    val_score = self.eval(val_labels, probs[self.val_graph.ndata['val_mask']])
                    improved = val_score[self.train_config['metric']] > self.best_score
                else:
                    improved = (e == self.train_config['epochs'] - 1)
                if improved:
                    if self.train_config['inductive']:
                        probs = self.model(self.source_graph).softmax(1)[:, 1]
                    self.patience_knt = 0
                    test_score = self.eval(test_labels, probs[self.test_mask])
                    if has_val:
                        self.val_score = val_score
                        self.best_score = val_score[self.train_config['metric']]
                elif has_val:
                    self.patience_knt += 1
                    if self.patience_knt > self.train_config['patience']:
                        break
        return test_score


# From here on: GADBench baselines (original code).
_XGB_CONTROL_KEYS = {
    'model', 'in_feats', 'lr', 'drop_rate',
    'num_layers', 'agg', 'init_eps', 'h_feats', 'num_classes', 'mlp_layers',
    'dropout_rate', 'activation',
    'B', 'p', 'warmup_rounds', 'block_rounds', 'hard_frac',
    'probe_min', 'dose_mode', 'goss_a', 'goss_b',
    'smote_k', 'n_synth_per_anchor', 'smote_B', 'smote_p', 'smote_lam_max',
    'strategy', 'seed_frac', 'enable_reignition', 'pos_mult', 'dup_k', 'global_ratio',
    'seeder', 'expansion', 'tree_method', 'disjoint_islands', 'pool_crit',
    'resampling_trace', 'plan_mode',
}


def _xgb_kwargs(model_config, drop=()):
    # 'lr' (the GNNs' Adam rate, present in shared configurations) is filtered out by
    # _XGB_CONTROL_KEYS and must NEVER fall through into learning_rate: only an
    # explicit learning_rate counts, otherwise XGBoost keeps its native default (0.3).
    return {k: v for k, v in model_config.items()
            if k not in _XGB_CONTROL_KEYS and k not in drop}


def _xgb_tree_method(model_config):
    return model_config.get('tree_method', 'gpu_hist')


def _fit_xgb_in_blocks(train_config, model_config, train_X, train_y, weights,
                       make_block_rows=None, on_block_plan=None):
    """Trains XGBoost through a warm-up followed by successive warm-starts.

    ``make_block_rows`` receives the current booster and a block context before each
    continuation, then returns ``(X, y, sample_weight)``. Without a callback, every
    block reads strictly the same rows as the warm-up: that is the null planning
    control used by ``XGBGraphResidual``. ``on_block_plan`` receives the same current
    booster and context before the rows are built, so it can record a reference
    trajectory without interfering with training.
    """
    import xgboost as xgb

    n_estimators = model_config.get('n_estimators', 100)
    warmup_rounds = min(model_config.get('warmup_rounds', 30), n_estimators)
    block_rounds = model_config.get('block_rounds', 15)
    eval_metric = (roc_auc_score if train_config['metric'] == "AUROC"
                   else average_precision_score)
    xgb_kwargs = _xgb_kwargs(model_config, drop={'n_estimators'})
    # The same intercept must be reused at each continuation. Without an explicit value,
    # some XGBoost versions re-estimate it for every new XGBClassifier.
    xgb_kwargs.setdefault('base_score', 0.5)

    booster = xgb.XGBClassifier(tree_method=_xgb_tree_method(model_config),
                                eval_metric=eval_metric,
                                n_estimators=warmup_rounds, **xgb_kwargs)
    booster.fit(train_X, train_y, sample_weight=weights)
    rounds_done = warmup_rounds
    block_index = 0

    while rounds_done < n_estimators:
        block = min(block_rounds, n_estimators - rounds_done)
        block_index += 1
        context = block_context(block_index, rounds_done, block,
                                warmup_rounds, n_estimators)
        if on_block_plan is not None:
            on_block_plan(booster, context)
        if make_block_rows is None:
            block_X, block_y, block_weights = train_X, train_y, weights
        else:
            block_X, block_y, block_weights = make_block_rows(booster, context)
        prev_raw_booster = booster.get_booster()
        booster = xgb.XGBClassifier(tree_method=_xgb_tree_method(model_config),
                                    eval_metric=eval_metric,
                                    n_estimators=block, **xgb_kwargs)
        booster.fit(block_X, block_y, sample_weight=block_weights,
                    xgb_model=prev_raw_booster)
        rounds_done += block
    return booster


class XGBoostDetector(BaseDetector):
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        import xgboost as xgb
        eval_metric = roc_auc_score if train_config['metric'] == "AUROC" else average_precision_score
        self.model = xgb.XGBClassifier(tree_method=_xgb_tree_method(model_config), eval_metric=eval_metric,
                                       verbosity=2, **_xgb_kwargs(model_config))

    def train(self):
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        train_X, train_y = self._augment_train_rows(train_X, train_y)
        weights = self._pos_weights(train_y)

        if has_val:
            self.model.fit(train_X, train_y, sample_weight=weights, eval_set=[(val_X, val_y)], verbose=False)
        else:
            self.model.fit(train_X, train_y, sample_weight=weights, verbose=False)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score


class XGBGraphDetector(BaseDetector):
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        import xgboost as xgb
        eval_metric = roc_auc_score if train_config['metric'] == "AUROC" else average_precision_score
        self.model = xgb.XGBClassifier(tree_method=_xgb_tree_method(model_config), eval_metric=eval_metric,
                                       verbosity=2, **_xgb_kwargs(model_config))
        gnn = GIN_noparam(**model_config).to(self.source_graph.device)
        self.raw_feature = self.source_graph.ndata['feature'].detach().clone()
        new_feat = gnn(self.source_graph)
        if self.train_config['inductive'] == True:
            new_feat[self.train_part_mask] = gnn(self.source_graph.subgraph(self.train_part_mask))
            val_graph = self.source_graph.subgraph(self.train_part_mask+self.val_part_mask)
            new_feat[self.val_part_mask] = gnn(val_graph)[val_graph.ndata['val_part_mask']]
        self.source_graph.ndata['feature'] = new_feat

    def train(self):
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        train_X, train_y = self._augment_train_rows(train_X, train_y)
        weights = self._pos_weights(train_y)

        if has_val:
            self.model.fit(train_X, train_y, sample_weight=weights, eval_set=[(val_X, val_y)])  # early_stopping_rounds =20
        else:
            self.model.fit(train_X, train_y, sample_weight=weights)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score


class RFDetector(BaseDetector):
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        n_estimators = 100 if 'n_estimators' not in model_config else model_config['n_estimators']
        criterion = 'gini' if 'criterion' not in model_config else model_config['criterion']
        max_samples = None if 'max_samples' not in model_config else model_config['max_samples']
        max_features = 'sqrt' if 'max_features' not in model_config else model_config['max_features']
        n_jobs = model_config.get('n_jobs', 32)
        self.model = RandomForestClassifier(n_jobs=n_jobs, n_estimators=n_estimators, criterion=criterion,
                                            max_samples=max_samples, max_features=max_features,
                                            random_state=train_config.get('seed'))

    def train(self):
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        train_X, train_y = self._augment_train_rows(train_X, train_y)
        weights = self._pos_weights(train_y)
        self.model.fit(train_X, train_y, sample_weight=weights)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score


class RFGraphDetector(BaseDetector):
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        n_estimators = 100 if 'n_estimators' not in model_config else model_config['n_estimators']
        criterion = 'gini' if 'criterion' not in model_config else model_config['criterion']
        max_samples = None if 'max_samples' not in model_config else model_config['max_samples']
        max_features = 'sqrt' if 'max_features' not in model_config else model_config['max_features']
        n_jobs = model_config.get('n_jobs', 32)
        self.model = RandomForestClassifier(n_jobs=n_jobs, n_estimators=n_estimators, criterion=criterion,
                                            max_samples=max_samples, max_features=max_features,
                                            random_state=train_config.get('seed'))
        gnn = GIN_noparam(**model_config).to(self.source_graph.device)
        new_feat = gnn(self.source_graph)
        if self.train_config['inductive'] == True:
            new_feat[self.train_part_mask] = gnn(self.source_graph.subgraph(self.train_part_mask))
            val_graph = self.source_graph.subgraph(self.train_part_mask+self.val_part_mask)
            new_feat[self.val_part_mask] = gnn(val_graph)[val_graph.ndata['val_part_mask']]
        self.source_graph.ndata['feature'] = new_feat

    def train(self):
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        train_X, train_y = self._augment_train_rows(train_X, train_y)
        weights = self._pos_weights(train_y)
        self.model.fit(train_X, train_y, sample_weight=weights)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score


# Topology-anchored synthetic oversampling (graph_smote_rows, samplers/smote.py).
# Only the _augment_train_rows hook changes (synthetic rows added before the single
# .fit()); val/test keep the parent class's inductive-safe static featurisation. The
# aggregated training features are read back from source_graph (the parent has already
# written them into ndata['feature'] via GIN_noparam, deterministically): the same values
# a second GIN pass would give in the inductive case, and in the transductive case this
# avoids re-aggregating already-aggregated features (3x width, a space inconsistent with
# train_X).

class GraphSMOTEMixin:
    def _augment_train_rows(self, train_X, train_y):
        train_feat = (self.source_graph.ndata['feature'][self.train_part_mask]
                      if self.train_config['inductive'] else self.source_graph.ndata['feature'])
        X_synth, y_synth = graph_smote_rows(
            self, train_feat, k=self.model_config.get('smote_k', 5),
            n_synth_per_anchor=self.model_config.get('n_synth_per_anchor', 5),
            B=self.model_config.get('smote_B', 20), p=self.model_config.get('smote_p', 0.6),
            lam_max=self.model_config.get('smote_lam_max', 1.0))
        if len(y_synth):
            train_X = np.concatenate([train_X, X_synth])
            train_y = np.concatenate([train_y, y_synth])
        return train_X, train_y


class RFGraphSMOTEDetector(GraphSMOTEMixin, RFGraphDetector):
    pass


class XGBGraphSMOTEDetector(GraphSMOTEMixin, XGBGraphDetector):
    pass


# SFFS / graph-SMOTE ablation controls (decomposing reweight -> duplication -> island
# re-aggregation). Each is compared, at PAIRED seeds, against static SFFS (samplers, via
# `--samplers none-SFFS`) or against XGBGraphSMOTE, in the same harness. They answer
# "is SFFS just reweighting?" and "does the topology help?".
#   (a) PosWeight : up-weights the positives, adds NO row -> is SFFS just scale_pos_weight?
#   (c) Dup       : duplicates the anchor (whole-graph features, WITHOUT island re-aggregation)
#                   -> does the re-aggregated island help, compared to duplicating?
#   (b) SMOTETab  : tabular SMOTE (feature kNN) instead of the forest-fire siblings
#                   -> does the graph help SMOTE?

class PosWeightMixin:
    """(a) Multiplies the positive class weight by `pos_mult` (default 2.0, matched to
    static SFFS's ~doubling of anchors: one island per anchor), WITHOUT adding any row.
    If SFFS does not beat this control, its gain reduces to reweighting the positives."""
    def __init__(self, train_config, model_config, data):
        super().__init__(train_config, model_config, data)
        self.weight *= model_config.get('pos_mult', 2.0)


class DupPositivesMixin:
    """(c) Duplicates `dup_k` times (default 1, matched to SFFS) each revealed anchor row
    WITH its features aggregated over the WHOLE GRAPH -- hence without the re-aggregation
    over the restricted island that distinguishes SFFS. If SFFS ~ this control, island
    re-aggregation ("the island IS the feature engineering") adds nothing beyond
    duplicating the positives."""
    def _augment_train_rows(self, train_X, train_y):
        k = int(self.model_config.get('dup_k', 1))
        pos = train_y == 1
        if k <= 0 or pos.sum() == 0:
            return train_X, train_y
        X_dup = np.repeat(train_X[pos], k, axis=0)
        y_dup = np.repeat(train_y[pos], k, axis=0)
        return np.concatenate([train_X, X_dup]), np.concatenate([train_y, y_dup])


class TabSMOTEMixin:
    """(b) Tabular SMOTE (siblings = feature-space kNN among the anchors) instead of
    GraphSMOTEMixin's structural forest-fire siblings. Same code path, only the
    neighbourhood changes: isolates what the topology contributes to graph-SMOTE."""
    def _augment_train_rows(self, train_X, train_y):
        train_feat = (self.source_graph.ndata['feature'][self.train_part_mask]
                      if self.train_config['inductive'] else self.source_graph.ndata['feature'])
        X_synth, y_synth = tabular_smote_rows(
            self, train_feat, k=self.model_config.get('smote_k', 5),
            n_synth_per_anchor=self.model_config.get('n_synth_per_anchor', 5),
            lam_max=self.model_config.get('smote_lam_max', 1.0))
        if len(y_synth):
            train_X = np.concatenate([train_X, X_synth])
            train_y = np.concatenate([train_y, y_synth])
        return train_X, train_y


class XGBGraphPosWeightDetector(PosWeightMixin, XGBGraphDetector):
    pass


class RFGraphPosWeightDetector(PosWeightMixin, RFGraphDetector):
    pass


class XGBGraphDupDetector(DupPositivesMixin, XGBGraphDetector):
    pass


class RFGraphDupDetector(DupPositivesMixin, RFGraphDetector):
    pass


class XGBGraphSMOTETabDetector(TabSMOTEMixin, XGBGraphDetector):
    pass


class AdasynMixin:
    """(b') ADASYN (He 2008): tabular SMOTE with ADAPTIVE allocation (siblings =
    anchor-to-anchor kNN, but the number of syntheses per anchor is weighted by the local
    density of normals). Same code path and same budget as TabSMOTEMixin: isolates what
    adaptivity contributes to synthetic oversampling. Reuses the SMOTE knobs; `adasyn_kd`
    is the neighbourhood of the density ratio."""
    def _augment_train_rows(self, train_X, train_y):
        train_feat = (self.source_graph.ndata['feature'][self.train_part_mask]
                      if self.train_config['inductive'] else self.source_graph.ndata['feature'])
        X_synth, y_synth = adasyn_rows(
            self, train_feat, k=self.model_config.get('smote_k', 5),
            n_synth_per_anchor=self.model_config.get('n_synth_per_anchor', 5),
            lam_max=self.model_config.get('smote_lam_max', 1.0),
            kd=self.model_config.get('adasyn_kd', 5))
        if len(y_synth):
            train_X = np.concatenate([train_X, X_synth])
            train_y = np.concatenate([train_y, y_synth])
        return train_X, train_y


class XGBGraphAdasynDetector(AdasynMixin, XGBGraphDetector):
    pass


# Feature-space oversampling via imbalanced-learn (encoder-agnostic: operates on the
# ALREADY-aggregated rows, pluggable as-is into the tree detector). Unlike the in-house
# mixins, fit_resample returns the complete resampled set -> we REPLACE (train_X, train_y)
# instead of concatenating. The scarce-label guardrails live in imblearn_resample
# (bounded k, KMeans/Borderline/SVM -> SMOTE -> duplication fallbacks). `random` = naive
# duplication, THE control every synthesis must be measured against.

class ImblearnOverMixin:
    _imblearn_kind = None

    def _augment_train_rows(self, train_X, train_y):
        return imblearn_resample(train_X, train_y, self._imblearn_kind,
                                 seed=self.train_config.get('seed'),
                                 k_neighbors=self.model_config.get('smote_k', 5),
                                 over_ratio=self.model_config.get('over_ratio'))


class XGBGraphRandomOverDetector(ImblearnOverMixin, XGBGraphDetector):
    _imblearn_kind = 'random'


class XGBGraphBorderlineSMOTEDetector(ImblearnOverMixin, XGBGraphDetector):
    _imblearn_kind = 'borderline'


class XGBGraphSVMSMOTEDetector(ImblearnOverMixin, XGBGraphDetector):
    _imblearn_kind = 'svm'


class XGBGraphKMeansSMOTEDetector(ImblearnOverMixin, XGBGraphDetector):
    _imblearn_kind = 'kmeans'


# Null planning control for XGBGraphResidual: same warm-up, block splitting and
# warm-starts, but always the original XGBGraph rows. No seed choice, no burn and no
# subgraph re-featurisation takes place.

class BlockwiseXGBGraphDetector(XGBGraphDetector):
    def train(self):
        self.resampling_trace = []
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        weights = self._pos_weights(train_y)

        trace_enabled = bool(self.model_config.get('resampling_trace', False))
        on_block_plan = None
        if trace_enabled:
            on_block_plan = lambda _booster, context: self.resampling_trace.append(
                planning_trace(context))
        self.model = _fit_xgb_in_blocks(
            self.train_config, self.model_config, train_X, train_y, weights,
            on_block_plan=on_block_plan)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        return self.eval(test_y, pred_y)


# Residual-guided dynamic neighbourhood rebuilding ("Graph-GOSS"). After a warm-up
# (warmup_rounds), boosting resumes in blocks (block_rounds): at each block the hardest
# training rows (|y - p|, exactly GOSS's gradient criterion) become fresh seeds, a
# forest-fire burn is relaunched from them (sffs_np, like the 'ff' expansion), and the
# labelled rows of the burn are added as a temporary augmentation for that block. The
# original train/val/test features stay in the same space.

class ResidualGuidedXGBGraphDetector(XGBGraphDetector):
    # Do the added rows carry the features re-aggregated over the burned island (True) or
    # their original features, aggregated over the whole graph (False)? False = the
    # IslandDup control.
    refeaturize = True
    plan_seed_policy = 'residual'
    _plan_policy_code = 0

    def _select_refresh_seeds(self, booster, train_y, p, train_idx_np, n_hard):
        """Reburn seeds: the n_hard HARDEST training rows (|y-p|, GOSS's gradient
        criterion). Overridden by the random control to isolate what the error signal
        contributes."""
        hardness = np.abs(train_y - p)
        return train_idx_np[np.argsort(-hardness)[:n_hard]]

    def _select_plan_seeds(self, booster, train_y, p, train_idx_np, n_hard, rng):
        """Selection along the reference Blockwise trajectory.

        ``rng`` is deliberately local to the plan. The residual path does not need it, but
        the Random control overrides it so its selection never depends on the global RNG.
        """
        del rng
        return self._select_refresh_seeds(booster, train_y, p, train_idx_np, n_hard)

    def _make_plan_rng(self, block_index, stream):
        """Generator stable per split/block/policy, with separate selection and burn streams."""
        seed = int(self.train_config.get('seed', 0)) % (2 ** 32)
        entropy = [seed, int(block_index), int(self._plan_policy_code), int(stream)]
        return np.random.default_rng(np.random.SeedSequence(entropy))

    @staticmethod
    def _make_refresh_adjacency(raw_train_graph):
        g = raw_train_graph.cpu()
        g = dgl.to_bidirected(g if g.is_homogeneous else dgl.to_homogeneous(g))
        adj_fn = g.adj_tensors if hasattr(g, 'adj_tensors') else g.adj_sparse
        indptr, indices, _ = adj_fn('csr')
        return CSRAdj(indptr.numpy(), indices.numpy())

    def _build_plan(self, train_X, train_y, weights, train_idx_np, adj,
                    graph_num_nodes, hard_frac, burn_B, burn_p):
        """Builds the islands along a Blockwise trajectory without resampling.

        This reference booster reads the original rows back at every continuation. It is
        therefore independent of the ``refeaturize`` intervention and rebuilds exactly the
        same plan in the Residual and IslandDup arms at identical seed/config/split.
        """
        n_estimators = int(self.model_config.get('n_estimators', 100))
        warmup_rounds = min(int(self.model_config.get('warmup_rounds', 30)), n_estimators)
        self._plan = []
        if warmup_rounds >= n_estimators:
            return self._plan

        visited = np.zeros(graph_num_nodes, dtype=np.int64)
        stamp = 0

        def record_plan(ref_booster, context):
            nonlocal stamp
            p = ref_booster.predict_proba(train_X)[:, 1]
            n_hard = max(1, int(hard_frac * len(train_y)))
            select_rng = self._make_plan_rng(context['block_index'], stream=0)
            seed_nodes = self._select_plan_seeds(
                ref_booster, train_y, p, train_idx_np, n_hard, select_rng)
            burn_rng = self._make_plan_rng(context['block_index'], stream=1)
            islands = []
            for seed_node in seed_nodes:
                stamp += 1
                burn = sffs_np(adj, int(seed_node), burn_p, burn_B,
                               visited, stamp, rng=burn_rng)
                islands.append(tuple(int(node_id) for node_id in burn))
            self._plan.append({
                'block_index': int(context['block_index']),
                'seed_nodes': tuple(int(node_id) for node_id in seed_nodes),
                'islands': tuple(islands),
            })

        _fit_xgb_in_blocks(
            self.train_config, self.model_config, train_X, train_y, weights,
            make_block_rows=None, on_block_plan=record_plan)
        return self._plan

    def train(self):
        self.resampling_trace = []
        trace_enabled = bool(self.model_config.get('resampling_trace', False))
        plan_mode = self.model_config.get('plan_mode', 'live')
        if plan_mode not in {'live', 'replay'}:
            raise ValueError("plan_mode must be one of {'live', 'replay'}")
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0

        raw_train_graph = self.train_graph
        if not self.train_config['inductive']:
            raw_train_graph = self.train_graph.local_var()
            raw_train_graph.ndata['feature'] = self.raw_feature

        gin = GIN_noparam(**self.model_config).to(raw_train_graph.device)
        train_feat = gin(raw_train_graph)
        train_idx = raw_train_graph.ndata['train_mask'].nonzero().squeeze(1)
        train_idx_np = train_idx.cpu().numpy()
        train_y = raw_train_graph.ndata['label'][train_idx].cpu().numpy()
        train_X = train_feat[train_idx].detach().cpu().numpy()
        weights = self._pos_weights(train_y)

        # UNLABELLED POOL of the train partition. GOSS seeds on labelled rows (it needs a
        # gradient), so the historical path could never seed anywhere else. Under semi-supervision
        # this pool is ~10x larger than the labelled train set (amazon: 5442 vs 605): the only
        # still-untouched source of seeds. Exploited by PoolGuidedXGBGraphDetector.
        part_mask = raw_train_graph.ndata.get('train_part_mask',
                                              raw_train_graph.ndata['train_mask']).bool()
        pool_idx = (part_mask & ~raw_train_graph.ndata['train_mask'].bool()).nonzero().squeeze(1)
        self._pool_idx_np = pool_idx.cpu().numpy()
        self._pool_X = train_feat[pool_idx].detach().cpu().numpy()

        hard_frac = self.model_config.get('hard_frac', 0.15)
        burn_B = self.model_config.get('B', 20)
        burn_p = self.model_config.get('p', 0.6)

        adj, visited, stamp = None, None, 0
        self._plan = []
        if plan_mode == 'replay':
            adj = self._make_refresh_adjacency(raw_train_graph)
            self._build_plan(
                train_X, train_y, weights, train_idx_np, adj,
                raw_train_graph.num_nodes(), hard_frac, burn_B, burn_p)

        def make_resampled_block(booster, context):
            nonlocal adj, visited, stamp
            if plan_mode == 'replay':
                plan_entry = self._plan[context['refresh_index']]
                if plan_entry['block_index'] != context['block_index']:
                    raise RuntimeError("replay plan is not aligned with the continuation block")
                hard_nodes = np.asarray(plan_entry['seed_nodes'], dtype=np.int64)
                burns = [list(island) for island in plan_entry['islands']]
            else:
                p = booster.predict_proba(train_X)[:, 1]
                n_hard = max(1, int(hard_frac * len(train_y)))
                hard_nodes = self._select_refresh_seeds(
                    booster, train_y, p, train_idx_np, n_hard)

                if adj is None:
                    adj = self._make_refresh_adjacency(raw_train_graph)
                    visited = np.zeros(raw_train_graph.num_nodes(), dtype=np.int64)

                burns = []
                for h in hard_nodes:
                    stamp += 1
                    burns.append(sffs_np(adj, int(h), burn_p, burn_B, visited, stamp))
            # `disjoint_islands`: one subgraph PER SEED, as isolated components (like static
            # SFFS), instead of the union that glues the burns back together. The union
            # (~1500 nodes) barely truncates neighbourhoods any more -> gin(sub) ~ gin(whole
            # graph) -> the added rows degenerate into exact copies (the Dup control). But
            # islands only win on DENSE graphs (tolokers +0.014): on a sparse graph
            # (questions, median degree 3) a 20-node island is a near-tree where GIN
            # aggregation has nothing left to aggregate, and AUPRC collapses (-0.027).
            # Default = union, the historical behaviour.
            burn_node_lists = [np.asarray(sorted(set(b)), dtype=np.int64) for b in burns]
            to_t = lambda ns: torch.as_tensor(ns, dtype=self.train_graph.idtype,
                                              device=raw_train_graph.device)
            if self.model_config.get('disjoint_islands', False):
                sub = dgl.batch([raw_train_graph.subgraph(to_t(b))
                                 for b in burn_node_lists])
                assembled_node_ids = np.concatenate(burn_node_lists)
            else:
                assembled_node_ids = np.unique(np.concatenate(burn_node_lists))
                sub = raw_train_graph.subgraph(to_t(assembled_node_ids))
            sub_feat = gin(sub).detach().cpu().numpy()
            sub_train_mask_t = sub.ndata['train_mask'].bool()
            sub_train_mask = sub_train_mask_t.cpu().numpy()
            if self.refeaturize:
                added_X = sub_feat[sub_train_mask]
            else:
                row_of = np.full(raw_train_graph.num_nodes(), -1, dtype=np.int64)
                row_of[train_idx_np] = np.arange(len(train_idx_np))
                added_X = train_X[row_of[assembled_node_ids[sub_train_mask]]]
            block_X = np.concatenate([train_X, added_X])
            block_y = np.concatenate([
                train_y,
                # Index BEFORE the CPU transfer: no hidden, val or test label is ever read.
                sub.ndata['label'][sub_train_mask_t].cpu().numpy().astype(train_y.dtype)
            ])
            if trace_enabled:
                added_node_ids = assembled_node_ids[sub_train_mask]
                train_row_lookup = np.full(raw_train_graph.num_nodes(), -1,
                                           dtype=np.int64)
                train_row_lookup[train_idx_np] = np.arange(len(train_idx_np))
                aligned_train_rows = train_row_lookup[added_node_ids]
                if np.any(aligned_train_rows < 0):
                    raise RuntimeError("trace alignment reached a non-visible label")
                trace_context = {
                    **context,
                    'plan_mode': plan_mode,
                    'plan_seed_policy': self.plan_seed_policy,
                    'plan_sha256': (
                        replay_plan_sha256(
                            plan_entry['seed_nodes'], plan_entry['islands'])
                        if plan_mode == 'replay' else None
                    ),
                    'assembly': ('disjoint_islands'
                                 if self.model_config.get('disjoint_islands', False)
                                 else 'union'),
                    'burn_graph_scope': ('induced_train_partition'
                                         if self.train_config['inductive']
                                         else 'transductive_full_graph'),
                }
                self.resampling_trace.append(summarize_refresh(
                    trace_context,
                    burns=burn_node_lists,
                    seed_nodes=hard_nodes,
                    visible_node_ids=train_idx_np,
                    visible_labels=train_y,
                    graph_num_nodes=raw_train_graph.num_nodes(),
                    burn_budget=burn_B,
                    added_visible_node_ids=added_node_ids,
                    original_aligned_features=train_X[aligned_train_rows],
                    refeatured_aligned_features=sub_feat[sub_train_mask],
                ))
            # Class weight recomputed ON THE BLOCK: `self.weight` is frozen on the original
            # train set, but the block has changed composition -> the balancing drifted at
            # every block, and drifted differently from the baseline, confounding any
            # comparison.
            block_weight = (block_y == 0).sum() / max(int(block_y.sum()), 1)
            block_weights = np.where(block_y == 0, 1, block_weight)
            return block_X, block_y, block_weights

        self.model = _fit_xgb_in_blocks(
            self.train_config, self.model_config, train_X, train_y, weights,
            make_block_rows=make_resampled_block)
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score


# Control for XGBGraphResidual, which combines 4 ingredients (residual selection, dynamic
# reburn, combined-subgraph featurisation, warm-start). This control neutralises residual
# selection ALONE: the same NUMBER of seeds, but drawn at random. If random ~ residual (at
# paired seeds), the error signal guides nothing and the gain comes from the dynamic reburn
# during boosting.

class RandomGuidedXGBGraphDetector(ResidualGuidedXGBGraphDetector):
    plan_seed_policy = 'random'
    # Stable numeric identifier (SeedSequence does not accept the text tag ``'random'``).
    _plan_policy_code = 0x52414E44

    def _select_refresh_seeds(self, booster, train_y, p, train_idx_np, n_hard):
        return np.random.choice(train_idx_np, size=n_hard, replace=False)

    def _select_plan_seeds(self, booster, train_y, p, train_idx_np, n_hard, rng):
        del booster, train_y, p
        return rng.choice(train_idx_np, size=n_hard, replace=False)


# Control for the TOPOLOGY in the dynamic path. XGBGraphResidual adds to the block those
# train rows that fell inside the burned islands, with their features RE-AGGREGATED over the
# island. This control adds exactly the same rows (same seeds, same burns, same cadence) but
# with their original features, aggregated over the whole graph. If the two are equivalent,
# the burn, the subgraph and the topology contribute nothing: the gain is only row duplication.

class IslandDupXGBGraphDetector(ResidualGuidedXGBGraphDetector):
    refeaturize = False


# Seeds taken from the UNLABELLED POOL (cf. train()), not from the labelled rows. This is no
# longer GOSS (which requires a gradient, hence a label) but uncertainty sampling: reburning
# around unannotated regions where the model hesitates. The burn still sweeps up labelled
# nodes, which enter the block with island features -> new views of the scarce labels, guided
# by uncertainty. `pool_crit`: 'unc' = minimal |p-0.5| (maximal hesitation), 'top' = maximal
# anomaly score, 'rand' = the CONTROL (same number of seeds, drawn at random from the pool) --
# that last one tells whether the criterion contributes anything, or whether only seeding
# outside the labels matters.

class PoolGuidedXGBGraphDetector(ResidualGuidedXGBGraphDetector):
    def _select_refresh_seeds(self, booster, train_y, p, train_idx_np, n_hard):
        pool = self._pool_idx_np
        if len(pool) == 0:
            return super()._select_refresh_seeds(booster, train_y, p, train_idx_np, n_hard)
        n = min(n_hard, len(pool))
        crit = self.model_config.get('pool_crit', 'unc')
        if crit == 'rand':
            return np.random.choice(pool, size=n, replace=False)
        pp = booster.predict_proba(self._pool_X)[:, 1]
        score = pp if crit == 'top' else -np.abs(pp - 0.5)
        return pool[np.argsort(-score)[:n]]


# SINGLE-feedback-step variants, val/test never touched, final refit from scratch. They
# address the three possible pathologies of XGBGraphResidual's block scheme: in-place
# substitution = a train/test mismatch concentrated on the hard rows; |y-p| is blind to the
# sign; warm-start blocks = a moving target.
#
#   XGBGraphResidualAnom -- the residual no longer anchors the mutation, it ALLOCATES: after a
#   warm-up, the hardness (1-p) of the revealed anomalies alone distributes a budget of
#   forest-fire islands (total budget = number of anchors, matched to static SFFS's
#   one-island-per-anchor). The rows of the re-featurised islands are ADDED through
#   _augment_train_rows (never substituted), with their true labels -- the same semantics as
#   the SFFSAugmenter clones, on the tabular side.
#   Params: warmup_rounds (30), B (20), p (0.6), dose_mode ('residual'|'uniform'),
#   probe_min (0 = off) -- a PER-ANCHOR enrichment probe (excluding the seed) that gates cloning.
#
#   XGBGraphGOSS -- a faithful transplant of GOSS: rows reweighted/subsampled by |gradient|,
#   feature space intact (a mismatch is impossible). Restricted to the normals: the revealed
#   anomalies, being rare, are all kept. The null control for "does the error signal carry
#   information beyond what boosting already exploits?"; it also serves as the pure
#   sample_weight control for the residual-allocation variant. Params: warmup_rounds (30),
#   goss_a (0.2), goss_b (0.1).

class ResidualAnomXGBGraphDetector(XGBGraphDetector):
    def _augment_train_rows(self, train_X, train_y):
        import xgboost as xgb
        work_graph = self.train_graph
        if not self.train_config['inductive']:
            # The parent replaced the transductive graph's features with their XGBGraph
            # aggregation. The islands must start again from the raw attributes so as not
            # to aggregate them a second time.
            work_graph = self.train_graph.local_var()
            work_graph.ndata['feature'] = self.raw_feature
        anchor_rows = np.nonzero(train_y == 1)[0]
        if anchor_rows.size == 0:
            return train_X, train_y
        warmup_rounds = self.model_config.get('warmup_rounds', 30)
        burn_B = self.model_config.get('B', 20)
        burn_p = self.model_config.get('p', 0.6)
        probe_min = self.model_config.get('probe_min', 0)
        dose_mode = self.model_config.get('dose_mode', 'residual')
        eval_metric = roc_auc_score if self.train_config['metric'] == "AUROC" else average_precision_score
        xgb_kwargs = _xgb_kwargs(self.model_config, drop={'n_estimators'})

        weights = self._pos_weights(train_y)
        warmup = xgb.XGBClassifier(tree_method=_xgb_tree_method(self.model_config), eval_metric=eval_metric,
                                   n_estimators=warmup_rounds, **xgb_kwargs)
        warmup.fit(train_X, train_y, sample_weight=weights)
        hardness = 1.0 - warmup.predict_proba(train_X)[anchor_rows, 1]

        # work_graph space: the rows of train_X follow increasing node id order, like the
        # subgraph's train_mask nodes (the same alignment as GraphSMOTEMixin)
        tm = work_graph.ndata['train_mask'].bool()
        tm_np = tm.cpu().numpy()
        labels = work_graph.ndata['label'].cpu().numpy()
        anchors = tm.nonzero().squeeze(1).cpu().numpy()[anchor_rows]

        g = work_graph.cpu()
        g = dgl.to_bidirected(g if g.is_homogeneous else dgl.to_homogeneous(g))
        adj_fn = g.adj_tensors if hasattr(g, 'adj_tensors') else g.adj_sparse
        indptr, indices, _ = adj_fn('csr')
        adj = CSRAdj(indptr.numpy(), indices.numpy())
        visited = np.zeros(work_graph.num_nodes(), dtype=np.int64)
        stamp = 0

        # PER-ANCHOR probe (the burn then serves as the first island): enrichment measured
        # on the burn's labelled nodes EXCLUDING the seed -- the seed, anomalous by
        # construction, saturates the probe on small burns
        p_global = labels[tm_np].mean()
        probe_burns, enrich = [], np.zeros(anchors.size)
        for i, a in enumerate(anchors):
            stamp += 1
            burned = np.array(sffs_np(adj, int(a), burn_p, burn_B, visited, stamp))
            probe_burns.append(burned)
            lab_others = burned[tm_np[burned] & (burned != a)]
            if p_global > 0 and lab_others.size:
                enrich[i] = labels[lab_others].mean() / p_global
        keep = enrich >= probe_min if probe_min > 0 else np.ones(anchors.size, dtype=bool)
        if not keep.any():
            print('ResidualAnom: {} anchors, all filtered out by the probe (probe_min={}) -> identity'
                  .format(anchors.size, probe_min))
            return train_X, train_y

        # island budget allocation; 'uniform' = 1 island per kept anchor (static SFFS
        # semantics, an internal control), 'residual' = total budget distributed in
        # proportion to hardness (largest-remainder apportionment, filtered anchors excluded)
        budget = anchors.size
        n_islands = np.zeros(anchors.size, dtype=int)
        if dose_mode == 'uniform':
            n_islands[keep] = 1
        else:
            h = np.where(keep, hardness, 0.0)
            h = h / h.sum() if h.sum() > 0 else keep / keep.sum()
            raw = budget * h
            n_islands = np.floor(raw).astype(int)
            rem = np.where(keep, raw - n_islands, -1.0)
            for i in np.argsort(-rem)[:budget - n_islands.sum()]:
                n_islands[i] += 1

        islands = []
        for i, a in enumerate(anchors):
            for j in range(n_islands[i]):
                if j == 0:
                    burned = probe_burns[i]
                else:
                    stamp += 1
                    burned = np.array(sffs_np(adj, int(a), burn_p, burn_B, visited, stamp))
                nodes = torch.as_tensor(np.sort(burned), dtype=work_graph.idtype,
                                        device=work_graph.device)
                islands.append(work_graph.subgraph(nodes))
        batched = dgl.batch(islands)
        gin = GIN_noparam(**self.model_config).to(work_graph.device)
        isl_feat = gin(batched).detach().cpu().numpy()
        isl_tm = batched.ndata['train_mask'].bool().cpu().numpy()
        X_new = isl_feat[isl_tm]
        y_new = batched.ndata['label'].cpu().numpy()[isl_tm].astype(train_y.dtype)
        print('ResidualAnom: {} ancres ({} gardees par sonde), {} ilots, {} lignes clones '
              '({} anomalies) | durete moyenne {:.3f}'.format(
                  anchors.size, int(keep.sum()), len(islands), len(y_new), int(y_new.sum()),
                  float(hardness[keep].mean())))
        return np.concatenate([train_X, X_new]), np.concatenate([train_y, y_new])


class GOSSXGBGraphDetector(XGBGraphDetector):
    def train(self):
        import xgboost as xgb
        train_X = self.source_graph.ndata['feature'][self.train_mask].cpu().numpy()
        train_y = self.source_graph.ndata['label'][self.train_mask].cpu().numpy()
        val_X = self.source_graph.ndata['feature'][self.val_mask].cpu().numpy()
        val_y = self.source_graph.ndata['label'][self.val_mask].cpu().numpy()
        test_X = self.source_graph.ndata['feature'][self.test_mask].cpu().numpy()
        test_y = self.source_graph.ndata['label'][self.test_mask].cpu().numpy()
        has_val = int(self.val_mask.sum()) > 0
        weights = np.where(train_y == 0, 1.0, float(self.weight))

        warmup_rounds = self.model_config.get('warmup_rounds', 30)
        a = self.model_config.get('goss_a', 0.2)
        b = self.model_config.get('goss_b', 0.1)
        eval_metric = roc_auc_score if self.train_config['metric'] == "AUROC" else average_precision_score
        xgb_kwargs = _xgb_kwargs(self.model_config, drop={'n_estimators'})
        warmup = xgb.XGBClassifier(tree_method=_xgb_tree_method(self.model_config), eval_metric=eval_metric,
                                   n_estimators=warmup_rounds, **xgb_kwargs)
        warmup.fit(train_X, train_y, sample_weight=weights)
        grad = np.abs(warmup.predict_proba(train_X)[:, 1] - train_y)

        # GOSS on the normals only: the top a% by |gradient| kept as-is, b% drawn from the
        # remainder and reweighted x(1-a)/b, the others dropped from the refit
        norm = np.nonzero(train_y == 0)[0]
        order = norm[np.argsort(-grad[norm])]
        n_top = max(1, int(np.ceil(a * norm.size)))
        top, rest = order[:n_top], order[n_top:]
        n_small = min(rest.size, max(1, int(np.ceil(b * norm.size)))) if rest.size else 0
        small = np.random.choice(rest, size=n_small, replace=False) if n_small else rest[:0]
        weights[small] *= (1 - a) / b
        keep_rows = np.sort(np.concatenate([np.nonzero(train_y == 1)[0], top, small]))
        print('GOSS: {} rows -> {} ({} anomalies, {} hard normals, {} sampled normals x{:.1f})'
              .format(train_y.size, keep_rows.size, int(train_y.sum()), top.size, small.size,
                      (1 - a) / b))

        self.model.fit(train_X[keep_rows], train_y[keep_rows], sample_weight=weights[keep_rows],
                       **({'eval_set': [(val_X, val_y)]} if has_val else {}))
        pred_y = self.model.predict_proba(test_X)[:, 1]
        if has_val:
            pred_val_y = self.model.predict_proba(val_X)[:, 1]
            val_score = self.eval(val_y, pred_val_y)
            self.val_score = val_score
            self.best_score = val_score[self.train_config['metric']]
        test_score = self.eval(test_y, pred_y)
        return test_score
