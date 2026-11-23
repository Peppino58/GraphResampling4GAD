"""Converts the injected-anomaly GAD datasets shipped as .mat (Cora, Citeseer,
BlogCatalog, Flickr, ACM, Pubmed -- the DOMINANT/CoLA/SL-GAD lineage) to the
engine.dataset.Dataset DGL graph format.

Each output graph carries the ndata the pipeline expects:
    feature      [n, d] float32
    label        [n]    int64   (1 = injected anomaly)
    train_masks  [n, T] uint8   stratified 40/20/40 splits, T trials
    val_masks    [n, T] uint8
    test_masks   [n, T] uint8

The adjacency is symmetrised, binarised and stripped of self-loops to yield a
clean undirected graph (detector models add self-loops where they need them).
"""
import os
from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import dgl
from dgl.data.utils import save_graphs
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get('GGDA_DATA_DIR', ROOT / 'data')).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR
SRC = DATA_DIR / 'raw_mat'
OUT = DATA_DIR
TRIALS = 20
TRAIN_RATIO, VAL_RATIO = 0.4, 0.2

# .mat file -> output dataset name, as used in the code (lowercase)
DATASETS = {
    'cora.mat': 'cora',
    'citeseer.mat': 'citeseer',
    'BlogCatalog.mat': 'blogcatalog',
    'Flickr.mat': 'flickr',
    'ACM.mat': 'acm',
    'pubmed.mat': 'pubmed',
}


def build_masks(labels, n):
    train = torch.zeros(n, TRIALS, dtype=torch.uint8)
    val = torch.zeros(n, TRIALS, dtype=torch.uint8)
    test = torch.zeros(n, TRIALS, dtype=torch.uint8)
    idx = np.arange(n)
    for t in range(TRIALS):
        seed = 3407 + 10 * t
        idx_train, idx_rest = train_test_split(
            idx, train_size=TRAIN_RATIO, stratify=labels, random_state=seed)
        idx_val, idx_test = train_test_split(
            idx_rest, train_size=int(n * VAL_RATIO),
            stratify=labels[idx_rest], random_state=seed)
        train[idx_train, t] = 1
        val[idx_val, t] = 1
        test[idx_test, t] = 1
    return train, val, test


def convert(fname, outname):
    m = sio.loadmat(SRC / fname)
    net = sp.csr_matrix(m['Network']).astype(np.float32)
    net = net + net.T                 # undirected
    net.data[:] = 1.0                 # binarise
    net.setdiag(0)                    # drop self-loops
    net.eliminate_zeros()

    feat = np.asarray(m['Attributes'].todense() if sp.issparse(m['Attributes'])
                      else m['Attributes'], dtype=np.float32)
    labels = np.asarray(m['Label']).ravel().astype(np.int64)
    n = net.shape[0]

    g = dgl.from_scipy(net)
    g.ndata['feature'] = torch.from_numpy(feat)
    g.ndata['label'] = torch.from_numpy(labels)
    tr, va, te = build_masks(labels, n)
    g.ndata['train_masks'] = tr
    g.ndata['val_masks'] = va
    g.ndata['test_masks'] = te

    OUT.mkdir(parents=True, exist_ok=True)
    save_graphs(str(OUT / outname), [g])
    print('{:12} nodes={:6} edges={:8} feat={:5} anom={:5} ({:.1f}%) -> {}/{}'.format(
        outname, n, g.num_edges(), feat.shape[1], int(labels.sum()),
        labels.mean() * 100, OUT, outname))


if __name__ == '__main__':
    for fname, outname in DATASETS.items():
        convert(fname, outname)
