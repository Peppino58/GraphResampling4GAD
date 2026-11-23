"""Dataset statistics (Table 12) and structural covariates, from the prepared graphs.

    python data/dataset_stats.py      # writes tables/dataset_stats.csv

Per dataset: edge label homophily (anomaly vs normal), anomaly-edge isolation
(fraction of anomaly edges pointing to normals), feature smoothness along edges
vs random pairs (cosine), degree stats split by class. Sampled where huge.
"""
import numpy as np
import pandas as pd
import torch
import dgl
import os
from pathlib import Path

DATASETS = ["reddit", "weibo", "amazon", "yelp", "tfinance", "tolokers", "questions",
            "flickr", "acm", "pubmed", "cora", "citeseer", "blogcatalog",
            "amazon-photo", "amazon-computers", "coauthor-cs", "fdcompcn"]
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("GGDA_DATA_DIR", ROOT / "data")).expanduser()
if not DATA_DIR.is_absolute():
    DATA_DIR = ROOT / DATA_DIR
OUT = ROOT / "tables"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
rows = []
for name in DATASETS:
    g = dgl.load_graphs(str(DATA_DIR / name))[0][0]
    y = g.ndata["label"].numpy().astype(int)
    X = g.ndata["feature"]
    n = g.num_nodes()
    src, dst = g.edges()
    src, dst = src.numpy(), dst.numpy()
    mask = src != dst
    src, dst = src[mask], dst[mask]
    m = len(src)
    if m > 2_000_000:
        idx = rng.choice(m, 2_000_000, replace=False)
        src_s, dst_s = src[idx], dst[idx]
    else:
        src_s, dst_s = src, dst
    ys, yd = y[src_s], y[dst_s]
    # edge homophily overall and per class
    homo = float((ys == yd).mean())
    an_edges = ys == 1
    anom_iso = float((yd[an_edges] == 0).mean()) if an_edges.sum() else np.nan  # anomaly edge -> normal
    anom_anom = float((yd[an_edges] == 1).mean()) if an_edges.sum() else np.nan
    # feature smoothness: cosine along edges vs random pairs
    k = min(200_000, len(src_s))
    ii = rng.choice(len(src_s), k, replace=False)
    a = X[torch.as_tensor(src_s[ii])].float()
    b = X[torch.as_tensor(dst_s[ii])].float()
    cs_edge = torch.nn.functional.cosine_similarity(a, b).mean().item()
    ri = torch.as_tensor(rng.integers(0, n, k)); rj = torch.as_tensor(rng.integers(0, n, k))
    cs_rand = torch.nn.functional.cosine_similarity(X[ri].float(), X[rj].float()).mean().item()
    # degree by class
    deg = np.zeros(n); np.add.at(deg, src, 1)
    rows.append(dict(dataset=name, n_nodes=n, n_edges=m, anom_rate=float(y.mean()),
                     mean_deg=float(deg.mean()), deg_anom=float(deg[y == 1].mean()),
                     deg_norm=float(deg[y == 0].mean()),
                     edge_homophily=homo, anom_to_normal=anom_iso, anom_to_anom=anom_anom,
                     anom_homophily_lift=anom_anom / y.mean() if y.mean() else np.nan,
                     cos_edge=cs_edge, cos_rand=cs_rand, feat_smooth=cs_edge - cs_rand,
                     feat_dim=X.shape[1]))
    print("done", name)
st = pd.DataFrame(rows).set_index("dataset")
st.to_csv(OUT / "dataset_stats.csv")
pd.set_option("display.width", 250); pd.set_option("display.float_format", lambda x: f"{x: .3f}")
print(st.to_string())
