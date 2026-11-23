"""Converts the added ORGANIC datasets to the engine.dataset.Dataset DGL format (real
labels, no injection):

    fdcompcn     -- financial-statement fraud of Chinese companies (SplitGNN,
                    CIKM'23). data/FDCompCN.zip -> comp.dgl (a 'company'
                    heterograph with 3 business relations plus an already-merged
                    'homo' relation). Homogenised through 'homo' (== the union
                    of invest/provide/sale, verified), 57 features, 559 anomalies.
    city-reviews -- fake reviews (GraphLand, NeurIPS'25 D&B). Zenodo record
                    16895532, CSV archive (edgelist / features / targets).
                    148,801 nodes, 37 features, is_fraudster ~12.1%. Above the
                    100k ceiling: message passing is expensive.

Output contract identical to the rest of the pipeline:
    feature [n,d] float32 | label [n] int64 (1=anomaly) | train/val/test_masks [n,T] uint8
"""
import os
import zipfile
import urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import dgl
from dgl.data.utils import load_graphs, save_graphs

from convert_mat_datasets import build_masks, TRIALS, TRAIN_RATIO, VAL_RATIO
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('GGDA_DATA_DIR', ROOT / 'data')).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR
RAW = DATA_DIR / 'raw_organic'
OUT = DATA_DIR
SPLITGNN_ZIP = 'https://github.com/Split-GNN/SplitGNN/raw/master/data/FDCompCN.zip'
GRAPHLAND_CITY = 'https://zenodo.org/records/16895532/files/city-reviews.zip?download=1'


def _clean_adj(adj):
    """Symmetrise, binarise, drop self-loops (clean undirected graph)."""
    adj = adj + adj.T
    adj.data[:] = 1.0
    adj.setdiag(0)
    adj.eliminate_zeros()
    return adj


def _build_masks_marked(labels, mark):
    """Stratified 40/20/40 masks (TRIALS trials) restricted to labelled nodes
    (mark=1); unlabelled nodes stay in the graph for message passing but out of
    train/val/test. Mirrors the elliptic protocol (unknown nodes are marked)."""
    n = len(labels)
    idx = np.nonzero(mark)[0]
    y = labels[idx]
    train = torch.zeros(n, TRIALS, dtype=torch.uint8)
    val = torch.zeros(n, TRIALS, dtype=torch.uint8)
    test = torch.zeros(n, TRIALS, dtype=torch.uint8)
    for t in range(TRIALS):
        seed = 3407 + 10 * t
        idx_train, idx_rest = train_test_split(
            idx, train_size=TRAIN_RATIO, stratify=y, random_state=seed)
        idx_val, idx_test = train_test_split(
            idx_rest, train_size=int(len(idx) * VAL_RATIO),
            stratify=labels[idx_rest], random_state=seed)
        train[idx_train, t] = 1
        val[idx_val, t] = 1
        test[idx_test, t] = 1
    return train, val, test


def _save(outname, adj, feat, labels, mark=None):
    n = adj.shape[0]
    g = dgl.from_scipy(adj)
    g.ndata['feature'] = torch.from_numpy(feat)
    g.ndata['label'] = torch.from_numpy(labels)
    if mark is None:
        tr, va, te = build_masks(labels, n)
    else:
        g.ndata['mark'] = torch.from_numpy(mark.astype(np.uint8))
        tr, va, te = _build_masks_marked(labels, mark)
    g.ndata['train_masks'] = tr
    g.ndata['val_masks'] = va
    g.ndata['test_masks'] = te
    OUT.mkdir(parents=True, exist_ok=True)
    save_graphs(str(OUT / outname), [g])
    print('{:14} nodes={:7} edges={:9} feat={:5} anom={:6} ({:.2f}%) -> {}/{}'.format(
        outname, n, g.num_edges(), feat.shape[1], int(labels.sum()),
        labels.mean() * 100, OUT, outname))


def convert_fdcompcn():
    RAW.mkdir(parents=True, exist_ok=True)
    path = RAW / 'FDCompCN.zip'
    if not (RAW / 'comp.dgl').exists():
        if not os.path.exists(path):
            print('download FDCompCN.zip ...')
            urllib.request.urlretrieve(SPLITGNN_ZIP, path)
        with zipfile.ZipFile(path) as z:
            z.extractall(RAW)

    g = load_graphs(str(RAW / 'comp.dgl'))[0][0]
    n = g.num_nodes('company')
    u, v = g.edges(etype='homo')          # 'homo' = merge of the 3 business relations (verified)
    adj = sp.csr_matrix((np.ones(len(u), np.float32), (u.numpy(), v.numpy())), shape=(n, n))
    adj = _clean_adj(adj)
    feat = g.nodes['company'].data['feature'].numpy().astype(np.float32)
    labels = g.nodes['company'].data['label'].numpy().astype(np.int64)
    _save('fdcompcn', adj, feat, labels)


def convert_city_reviews():
    RAW.mkdir(parents=True, exist_ok=True)
    d = RAW / 'city-reviews'
    if not os.path.exists(d):
        path = RAW / 'city-reviews.zip'
        if not os.path.exists(path):
            print('download city-reviews.zip ...')
            urllib.request.urlretrieve(GRAPHLAND_CITY, path)
        with zipfile.ZipFile(path) as z:
            z.extractall(RAW)

    feat_df = pd.read_csv('{}/features.csv'.format(d)).sort_values('node_id')
    tgt_df = pd.read_csv('{}/targets.csv'.format(d)).sort_values('node_id')
    edges = pd.read_csv('{}/edgelist.csv'.format(d))
    n = len(feat_df)

    feat = feat_df.drop(columns=['node_id']).to_numpy(dtype=np.float32)
    y = tgt_df['is_fraudster'].to_numpy()                 # NaN = unlabelled node
    mark = ~np.isnan(y)                                   # 1 = labelled (evaluated)
    labels = np.where(mark, y, 0).astype(np.int64)        # unlabelled -> 0 (never evaluated, via mark)
    adj = sp.csr_matrix((np.ones(len(edges), np.float32),
                         (edges['source'].to_numpy(), edges['target'].to_numpy())), shape=(n, n))
    adj = _clean_adj(adj)
    _save('city-reviews', adj, feat, labels, mark=mark)


if __name__ == '__main__':
    convert_fdcompcn()
    convert_city_reviews()
