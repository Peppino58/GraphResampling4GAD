"""Loading of the prepared DGL graphs (see data/ for their preparation).

The experiment engine installs its own label masks (engine/launcher.py); the
`split` protocols below are the GADBench-style splits of the original code base.
"""
from pathlib import Path

import dgl
import numpy as np
import torch
from dgl.data.utils import load_graphs
from sklearn.model_selection import train_test_split

from engine.launcher import DATA_DIR, ROOT


class Dataset:
    # Datasets with a preserved train/test/val partition and/or a temporal link
    official_split = {'amazon', 'yelp', 'elliptic', 'dgraphfin'}
    # BOND datasets (.mat -> DGL via convert_mat_datasets.py) exported WITHOUT self-loops
    bond_injected = {'cora', 'citeseer', 'blogcatalog', 'flickr', 'acm', 'pubmed'}
    # Added datasets (injected Amazon/Coauthor supports via convert_injection_supports.py +
    # organic FDCompCN/City-Reviews via convert_organic_datasets.py), also built without
    # self-loops -> same "0-in-degree" fix (fdcompcn has isolated nodes, city-reviews does not).
    added_no_self_loop = {'amazon-photo', 'amazon-computers', 'coauthor-cs', 'fdcompcn', 'city-reviews'}

    def __init__(self, name='tfinance', prefix=None):
        data_dir = DATA_DIR if prefix is None else ROOT / Path(prefix).expanduser()
        graph = load_graphs(str(data_dir / name))[0][0]
        self.name = name
        # BOND without self-loops -> isolated nodes -> GraphConv/GATConv raise "0-in-degree".
        # Self-loops are the standard, uniform fix (they do not affect SFFS: self is filtered
        # by `visited`). Scoped to BOND so the comparability of native datasets is untouched.
        if name in self.bond_injected or name in self.added_no_self_loop:
            graph = dgl.add_self_loop(dgl.remove_self_loop(graph))
        self.graph = graph
        self._base_graph = graph        # pristine graph; a sampler may replace self.graph with G'

    def split(self, semi_supervised=0, trial_id=0, split_protocol='custom', label_rate=0.1, train_ratio=0.4,
              val_ratio=0.2, rho=None, anom_count=None, normal_count=None, val_anom_count=None,
              val_normal_count=None, val_label_rate=None, custom_force_ratios=False,
              hide_test_stats=False, fixed_test_seed=None):
        self.graph = self._base_graph   # restart from the clean graph (a sampler may have installed G' last trial)
        graph = self.graph
        n = graph.num_nodes()

        if split_protocol == 'gadbench':
            # Official GADBench protocol: trials 0-9 = fully supervised; trials 10-19 =
            # constrained semi-supervised, 100 train / 100 val / rest test, all labelled.
            mask_trial = trial_id + 10 if semi_supervised else trial_id
            if mask_trial >= graph.ndata['train_masks'].shape[1]:
                raise ValueError('GADBench split trial {} unavailable for {} mask columns'
                                 .format(mask_trial, graph.ndata['train_masks'].shape[1]))
            graph.ndata['train_mask'] = graph.ndata['train_masks'][:, mask_trial].bool()
            graph.ndata['val_mask'] = graph.ndata['val_masks'][:, mask_trial].bool()
            graph.ndata['test_mask'] = graph.ndata['test_masks'][:, mask_trial].bool()
            graph.ndata['train_part_mask'] = graph.ndata['train_mask']
            graph.ndata['val_part_mask'] = graph.ndata['val_mask']
            graph.ndata['test_part_mask'] = graph.ndata['test_mask']
            labels = graph.ndata['label']
            test_anom = ('hidden' if hide_test_stats
                         else str(int(labels[graph.ndata['test_mask']].sum())))
            print('GADBench split trial {}: train/val/test {}/{}/{} | anom {}/{}/{}'
                  .format(mask_trial, int(graph.ndata['train_mask'].sum()),
                          int(graph.ndata['val_mask'].sum()), int(graph.ndata['test_mask'].sum()),
                          int(labels[graph.ndata['train_mask']].sum()),
                          int(labels[graph.ndata['val_mask']].sum()), test_anom))
            return

        if not semi_supervised:
            # original label selection under full supervision
            graph.ndata['train_mask'] = graph.ndata['train_masks'][:, trial_id].bool()
            graph.ndata['val_mask'] = graph.ndata['val_masks'][:, trial_id].bool()
            graph.ndata['test_mask'] = graph.ndata['test_masks'][:, trial_id].bool()
            graph.ndata['train_part_mask'] = graph.ndata['train_mask']
            graph.ndata['val_part_mask'] = graph.ndata['val_mask']
            graph.ndata['test_part_mask'] = graph.ndata['test_mask']
            print(graph.ndata['train_mask'].sum(), graph.ndata['val_mask'].sum(), graph.ndata['test_mask'].sum())
            return

        # Semi-supervised protocol: label_rate = fraction of visible labels; the remaining
        # train nodes stay in the graph for message passing
        labels = graph.ndata['label'].cpu().numpy()
        seed = 3407 + 10 * trial_id

        if self.name in self.official_split and not custom_force_ratios:
            train_part = graph.ndata['train_masks'][:, 0].bool()
            val_part = graph.ndata['val_masks'][:, 0].bool()
            test_part = graph.ndata['test_masks'][:, 0].bool()
            if val_ratio == 0:      # no-val protocol: fold the official val back into train
                train_part = train_part | val_part
                val_part = torch.zeros(n, dtype=torch.bool)
        else:
            index = graph.ndata['mark'].nonzero().squeeze(1).cpu().numpy() \
                if 'mark' in graph.ndata else np.arange(n)
            if fixed_test_seed is not None:
                # Strict holdout: the test set is drawn ONCE with a campaign seed, after
                # which only train/val vary with trial_id inside the development block.
                # Aggregating several validations therefore never migrates a former
                # validation node into another trial's test set.
                dev_ratio = train_ratio + val_ratio
                if not 0 < dev_ratio < 1:
                    raise ValueError('fixed_test_seed requires 0 < train_ratio + val_ratio < 1')
                idx_dev, idx_test = train_test_split(
                    index, stratify=labels[index], train_size=dev_ratio,
                    random_state=fixed_test_seed, shuffle=True)
                if val_ratio > 0:
                    idx_train, idx_val = train_test_split(
                        idx_dev, stratify=labels[idx_dev],
                        train_size=train_ratio / dev_ratio,
                        random_state=seed, shuffle=True)
                else:
                    idx_train, idx_val = idx_dev, np.empty(0, dtype=int)
            else:                                          # comportement custom historique
                idx_train, idx_rest = train_test_split(
                    index, stratify=labels[index], train_size=train_ratio,
                    random_state=seed, shuffle=True)
                if val_ratio > 0:
                    idx_val, idx_test = train_test_split(
                        idx_rest, stratify=labels[idx_rest], train_size=int(len(index) * val_ratio),
                        random_state=seed, shuffle=True)
                else:
                    idx_val, idx_test = np.empty(0, dtype=int), idx_rest
            train_part = torch.zeros(n, dtype=torch.bool)
            val_part = torch.zeros(n, dtype=torch.bool)
            test_part = torch.zeros(n, dtype=torch.bool)
            train_part[idx_train] = True
            val_part[idx_val] = True
            test_part[idx_test] = True

        if val_label_rate is None:
            val_label_rate = label_rate
        train_mask = self._reveal_labels(train_part, labels, label_rate, seed, rho=rho, anom_count=anom_count,
                                         normal_count=normal_count)
        val_mask = self._reveal_labels(val_part, labels, val_label_rate, seed + 1, rho=None,
                                       anom_count=val_anom_count, normal_count=val_normal_count)

        graph.ndata['train_mask'] = train_mask              # labels visibles pris pour la loss
        graph.ndata['val_mask'] = val_mask                  # labels visibles pour validation
        graph.ndata['test_mask'] = test_part                # full test 
        graph.ndata['train_part_mask'] = train_part         # noeuds visibles train 
        graph.ndata['val_part_mask'] = val_part             # noeuds visibles val
        graph.ndata['test_part_mask'] = test_part           # holdout complet (fixe si seed fournie)

        test_anom = ('hidden' if hide_test_stats
                     else str(int(labels[test_part.numpy()].sum())))
        print('Partition train/val/test: {}/{}/{} | visible train {} (anom {}), '
              'val {} (anom {}) | test {} (anom {})'.format(
                  int(train_part.sum()), int(val_part.sum()), int(test_part.sum()),
                  int(train_mask.sum()), int(labels[train_mask.numpy()].sum()),
                  int(val_mask.sum()), int(labels[val_mask.numpy()].sum()),
                  int(test_part.sum()), test_anom))

    @staticmethod
    def _reveal_labels(part_mask, labels, rate, seed, rho=None, anom_count=None, normal_count=None):
        """Stratified subsample of a fraction `rate` of a partition's nodes as the
        labelled set, guaranteeing at least one revealed positive and negative.

        If `rho` is given (the rho protocol), the per-class rates are decoupled:
        `rate` of the normals (abundant negatives -> solid baseline) and `rho` of
        the anomalies (rare positives = seeds, |S| = round(rho * |A_part|)). Each
        class is sampled independently. Without `rho`, the default stratified
        behaviour is unchanged.

        If `anom_count` is given: `rate` of the normals as for `rho`, and EXACTLY
        min(anom_count, |A_part|) anomalies, taken as the prefix of a seeded
        permutation -- so the labels revealed at k are a subset of those revealed
        at k' > k within a trial (nested dose-response).

        If `normal_count` is given (the paper's P0/P1 protocol: a budget of 20
        anomalies / 80 normals): EXACTLY min(normal_count, |N_part|) normals, the
        prefix of a seeded permutation (nested, like the anomalies). Without
        normal_count the normals follow `rate` (historical RandomState draws
        unchanged)."""
        if anom_count is not None or normal_count is not None:
            n = part_mask.shape[0]
            out = torch.zeros(n, dtype=torch.bool)
            idx = part_mask.nonzero().squeeze(1).cpu().numpy()
            y = labels[idx]
            norm_idx = idx[y == 0]
            if len(norm_idx) > 0:
                if normal_count is not None:
                    order = np.random.RandomState(seed).permutation(norm_idx)
                    out[order[:min(normal_count, len(norm_idx))]] = True
                else:
                    n_keep = max(int(round(len(norm_idx) * rate)), 1)
                    keep = np.random.RandomState(seed).choice(norm_idx, size=n_keep, replace=False)
                    out[keep] = True
            anom_idx = idx[y == 1]
            if len(anom_idx) > 0:
                if anom_count is not None:
                    order = np.random.RandomState(seed + 1).permutation(anom_idx)
                    out[order[:min(anom_count, len(anom_idx))]] = True
                else:
                    n_keep = max(int(round(len(anom_idx) * rate)), 1)
                    keep = np.random.RandomState(seed + 1).choice(anom_idx, size=n_keep, replace=False)
                    out[keep] = True
            return out
        if rho is not None:
            n = part_mask.shape[0]
            out = torch.zeros(n, dtype=torch.bool)
            idx = part_mask.nonzero().squeeze(1).cpu().numpy()
            y = labels[idx]
            for cls, cls_rate in ((0, rate), (1, rho)):
                cls_idx = idx[y == cls]
                if len(cls_idx) == 0:
                    continue
                if cls_rate >= 1:
                    out[cls_idx] = True
                else:
                    n_keep = max(int(round(len(cls_idx) * cls_rate)), 1)
                    keep = np.random.RandomState(seed + cls).choice(cls_idx, size=n_keep, replace=False)
                    out[keep] = True
            return out
        n = part_mask.shape[0]
        out = torch.zeros(n, dtype=torch.bool)
        idx = part_mask.nonzero().squeeze(1).cpu().numpy()
        if rate >= 1 or len(idx) == 0:
            out[idx] = True
            return out
        y = labels[idx]
        n_keep = max(int(round(len(idx) * rate)), 2)
        try:
            keep, _ = train_test_split(idx, train_size=n_keep, stratify=y,
                                       random_state=seed, shuffle=True)
        except ValueError:
            # stratification can fail for a very small n_keep; fall back on a plain random draw.
            keep = np.random.RandomState(seed).choice(idx, size=n_keep, replace=False)
        out[keep] = True
        # at least one example of each class
        for cls in (0, 1):
            cls_idx = idx[y == cls]
            if len(cls_idx) > 0 and out[cls_idx].sum() == 0:
                out[np.random.RandomState(seed + cls).choice(cls_idx)] = True
        return out
