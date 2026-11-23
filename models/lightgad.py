"""Faithful port of LightGAD / LightGAD+ (Liu et al., KBS 2026).

Upstream: https://github.com/lxdgogogo/LIGHTGAD
Pinned commit: c727e114b0ce4ae7a64100614e63ee2b808543fe
License: upstream ships no LICENSE file. The upstream-derived code is
not covered by the MIT licence of this
repository; all rights in the original code remain with its authors. It is
included so that the experiments of the paper can be reproduced, and will be
removed at the authors' request (see THIRD_PARTY_NOTICES.md).
    detector/improve_detector.py -> GraphDetector            (lightgad)
    performance++.py             -> DissimilarityNeighborSampler,
                                    GraphDetector_block,
                                    run_lightgad_plus (their train() flow)
    utils/utils.py               -> prepare_graph (their Dataset preprocessing:
                                    add_self_loop then to_bidirected)

Frozen official configurations (§8.bis, one per method, no tuning):
    lightgad       n_estimators=200, learning_rate=0.02, max_depth=12
                   (README documented run; scale_pos_weight=20 hardcoded upstream)
    lightgad_plus  n_estimators=200, learning_rate=0.2, max_depth=12,
                   batch_size=2000, dims=200 (4 on tfinance/tsocial),
                   fanout=10, batch_size_mini=100
                   (performance++.py test_one configuration)

Deviations from upstream, and nothing else:
  - prints, matplotlib/pandas imports, results-file writes and GPU-usage
    bookkeeping removed (side effects only, no numeric path touched);
  - optional 'random_state' config key forwarded to XGBoost (shared protocol
    seed control; omitted -> upstream behaviour);
  - shap imported lazily inside train_mini (keeps lightgad runnable without it);
  - torch tensors converted to numpy before xgb.DMatrix (xgboost 1.7.6 does
    not ingest torch tensors; upstream ran 2.1.3 — numeric path unchanged);
  - empty trailing train/test block skipped in run_lightgad_plus (upstream
    crashes when len(idx) is a multiple of batch_size; unreachable under P0);
  - splits come from the launcher instead of their unseeded train_test_split
    (shared protocol control: identical splits across methods).
Environment note: runs under xgboost 1.7.6 / dgl 2.4.0 (upstream README pins
xgboost 2.1.3 / dgl 2.4.0); recorded in the trial audit as version transfer.
"""

import dgl
import numpy as np
import torch
import xgboost as xgb
from dgl.dataloading.base import Sampler
from sklearn.metrics import roc_auc_score


def prepare_graph(graph):
    """utils/utils.py Dataset preprocessing on an already-split DGL graph."""
    g = dgl.add_self_loop(graph)
    g = dgl.to_bidirected(g, copy_ndata=True)
    g.ndata["feature"] = g.ndata["feature"].float()
    return g


class GraphDetector:
    """detector/improve_detector.py — LightGAD base."""

    def __init__(self, graph: dgl.DGLGraph, train_config: dict):
        n_estimators = 100 if train_config["n_estimators"] is None else train_config["n_estimators"]
        learning_rate = 0.2 if train_config["learning_rate"] is None else train_config["learning_rate"]
        max_depth = 12 if train_config["max_depth"] is None else train_config["max_depth"]
        nodes = graph.nodes()
        labels = graph.ndata["label"]
        mask = graph.ndata["mask"]
        feature = graph.ndata["feature"]
        anomaly_nodes = nodes[((labels == 1) & (mask == 1))].numpy()
        normal_nodes = nodes[((labels == 0) & (mask == 1))].numpy()
        train_nodes = np.hstack((anomaly_nodes, normal_nodes))
        self.edges = graph.edges()
        self.homo = self.homophilic(train_nodes, anomaly_nodes, normal_nodes)
        seed_kw = ({"random_state": train_config["random_state"]}
                   if train_config.get("random_state") is not None else {})
        self.model = xgb.XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate,
                                       eval_metric=roc_auc_score, max_depth=max_depth,
                                       scale_pos_weight=20, **seed_kw)
        self.node_num = feature.shape[0]
        self.feature_final = self.message_passing(feature, self.edges)

    def message_passing(self, feature, edges):
        n = feature.shape[0]
        rows = edges[0]
        cols = edges[1]
        data = torch.ones(len(rows), dtype=torch.int)
        adj_matrix_sparse = torch.sparse_coo_tensor(torch.stack([rows, cols]), data, (self.node_num, self.node_num))

        degree_matrix_data = torch.sum(adj_matrix_sparse, dim=1).to_dense()
        i_sparse = torch.sparse_coo_tensor(torch.stack([torch.arange(n), torch.arange(n)]),
                                           torch.ones(n), (n, n))
        L = i_sparse + self.homo * adj_matrix_sparse
        L_sym = L * (degree_matrix_data ** (-1.0))
        h1 = L_sym @ feature
        h_final = torch.cat([feature, h1], -1)
        return h_final

    def train(self, train_idx, train_y, test_idx):
        x_trainScaled = self.feature_final[train_idx].cpu().numpy()
        y_trainScaled = train_y.cpu().numpy()
        self.model.fit(x_trainScaled, y_trainScaled)
        pred_y = self.model.predict_proba(self.feature_final[test_idx].cpu().numpy())
        pred_y = pred_y[:, 1]
        return pred_y

    def homophilic(self, train_nodes, anomaly_nodes, normal_nodes):
        edge_layer = np.array([self.edges[0].numpy(), self.edges[1].numpy()]).T
        edge_train = edge_layer[np.isin(edge_layer, train_nodes).all(axis=1)]
        anomaly_homo = np.isin(edge_train, anomaly_nodes).all(axis=1)
        anomaly_edge = edge_train[anomaly_homo]
        normal_homo = np.isin(edge_train, normal_nodes).all(axis=1)
        normal_edge = edge_train[normal_homo]
        homophilic_score = (anomaly_edge.shape[0] + normal_edge.shape[0]) / edge_train.shape[0]
        return homophilic_score


class DissimilarityNeighborSampler(Sampler):
    """performance++.py — top-K most dissimilar neighbours per seed node."""

    def __init__(self, fanout, g, device="cpu"):
        super().__init__()
        self.fanout = fanout
        self.g = g
        self.device = device

    def sample(self, g, seed_nodes, dims=None):
        src_nodes = []
        dst_nodes = []

        x = g.ndata["feature"]

        for dst in seed_nodes.tolist():
            nbrs = g.successors(dst).to(self.device)
            nbrs_cpu = nbrs.cpu()
            if len(nbrs) == 0:
                continue

            dst_feat = x[dst][dims].to(self.device)
            nbr_feat = x[nbrs_cpu][:, dims].to(self.device)
            dissim = torch.norm(nbr_feat - dst_feat, dim=1)

            probs = dissim + 1e-6
            probs = probs / probs.sum()
            K = min(self.fanout, nbrs.shape[0])
            idx = probs.sort(descending=True)[1][:K]

            selected_nbrs = nbrs[idx]
            src_nodes.append(selected_nbrs)
            dst_nodes.append(torch.tensor([dst] * K, device=self.device))

        src_nodes = torch.concat(src_nodes).to(self.device).to(self.g.idtype)
        dst_nodes = torch.concat(dst_nodes).to(self.device).to(self.g.idtype)

        block = dgl.to_block(
            dgl.graph((src_nodes, dst_nodes), num_nodes=g.number_of_nodes(), device=self.device),
            seed_nodes,
        )
        src_orig_id = block.srcdata[dgl.NID]
        dst_orig_id = block.dstdata[dgl.NID]

        block.srcdata["feature"] = g.ndata["feature"][src_orig_id.to("cpu")][:, dims].to(self.device)
        block.dstdata["label"] = g.ndata["label"][dst_orig_id.to("cpu")].to(self.device)
        return seed_nodes, seed_nodes, block


class GraphDetector_block:
    """performance++.py — LightGAD+ incremental block detector."""

    def __init__(self, train_config: dict, labels, nodes, k=5):
        self.n_estimators = 100 if train_config["n_estimators"] is None else train_config["n_estimators"]
        self.learning_rate = 0.1 if train_config["learning_rate"] is None else train_config["learning_rate"]
        self.max_depth = 12 if train_config["max_depth"] is None else train_config["max_depth"]

        self.device = train_config["device"]
        self.seed = train_config.get("random_state")
        self.node_num = labels.shape[0]
        self.theta = 1
        self.homo_edge = 0
        self.all_edge = 0
        self.k = k
        self.model = None

    def _params(self):
        params = {
            "tree_method": "hist",
            "max_depth": 12,
            "eta": self.learning_rate,
            "eval_metric": "auc",
            "objective": "binary:logistic",
        }
        if self.seed is not None:
            params["seed"] = self.seed
        return params

    def train(self, sub_g):
        dst_idx = torch.arange(sub_g.number_of_dst_nodes(), device=self.device)
        all_x = sub_g.srcdata["feature"]
        dst_label = sub_g.dstdata["label"]
        homo = self.homophilic(dst_idx.cpu(), sub_g.edges(), dst_label.cpu())
        feature_final = self.message_passing(all_x, sub_g.edges(), homo)
        dtrain = xgb.DMatrix(data=feature_final[dst_idx].cpu().numpy(),
                             label=dst_label.cpu().numpy())
        if self.model is None:
            self.model = xgb.train(
                params=self._params(),
                num_boost_round=self.n_estimators,
                dtrain=dtrain,
            )
        else:
            self.model = xgb.train(
                params=self._params(),
                dtrain=dtrain,
                num_boost_round=self.n_estimators,
                xgb_model=self.model,
            )
        return {}

    def homophilic(self, nodes, edges, train_label):
        anomaly_nodes = nodes[train_label == 1]
        normal_nodes = nodes[train_label == 0]
        edge = np.array([edges[0].cpu().numpy(), edges[1].cpu().numpy()]).T
        edge_train = edge[np.isin(edge, nodes).all(axis=1)]
        anomaly_homo = np.isin(edge_train, anomaly_nodes).all(axis=1)
        anomaly_edge = edge_train[anomaly_homo]
        normal_homo = np.isin(edge_train, normal_nodes).all(axis=1)
        normal_edge = edge_train[normal_homo]
        self.homo_edge += anomaly_edge.shape[0] + normal_edge.shape[0]
        self.all_edge += edge_train.shape[0]
        if edge_train.shape[0] == 0:
            return 1
        homophilic_score = (anomaly_edge.shape[0] + normal_edge.shape[0]) / edge_train.shape[0]
        return homophilic_score

    def message_passing(self, feature, edges, homo):
        n = feature.shape[0]
        rows = edges[0]
        cols = edges[1]
        data = torch.ones(len(rows), dtype=torch.float, device=self.device)
        adj_matrix_sparse = torch.sparse_coo_tensor(torch.stack([rows, cols]), data, (n, n))
        degree_matrix_data = torch.sum(adj_matrix_sparse, dim=1).to_dense()
        neigh_sum = torch.sparse.mm(adj_matrix_sparse, feature)
        neigh_mean = neigh_sum / degree_matrix_data.unsqueeze(-1)
        h1 = homo * neigh_mean + feature
        h_final = torch.cat([feature, h1], -1)
        return h_final

    def inference(self, sub_g):
        test_idx = torch.arange(sub_g.number_of_dst_nodes(), device=self.device)
        all_feature = sub_g.srcdata["feature"]
        homo = self.homo_edge / self.all_edge
        feature_message = self.message_passing(all_feature, sub_g.edges(), homo=homo)
        dtest = xgb.DMatrix(data=feature_message[test_idx].cpu().numpy())
        pred_y = self.model.predict(dtest)
        return pred_y

    def train_mini(self, sub_g, d=10):
        import shap
        dst_idx = torch.arange(sub_g.number_of_dst_nodes(), device=self.device)
        all_x = sub_g.srcdata["feature"]
        dst_label = sub_g.dstdata["label"]
        feature_final = self.message_passing(all_x, sub_g.edges(), 1)
        dtrain = xgb.DMatrix(data=feature_final[dst_idx].cpu().numpy(),
                             label=dst_label.cpu().numpy())
        model = xgb.train(
            params=self._params(),
            num_boost_round=self.n_estimators,
            dtrain=dtrain,
        )
        explainer = shap.Explainer(model)
        shap_values = explainer(feature_final[dst_idx].cpu().numpy()).values
        shap_values = shap_values.mean(0)
        dims = np.argsort(shap_values)[-d:]
        return dims


def run_lightgad(graph, train_idx, train_y, test_idx, config):
    """performance.py train() minus file I/O; returns (test scores, detector)."""
    detector = GraphDetector(graph, config)
    pred_y = detector.train(train_idx, train_y, test_idx)
    return pred_y, detector


def run_lightgad_plus(graph, train_idx, test_idx, config):
    """performance++.py train() minus file I/O; returns (test scores, detector, dims)."""
    device = config["device"]
    reduce_dim = config["dims"]
    if config["dataset"] in ["tfinance", "tsocial"]:
        reduce_dim = 4
    label = graph.ndata["label"]
    feature = graph.ndata["feature"]
    batch_size = config["batch_size"]

    nodes = graph.nodes()
    detector = GraphDetector_block(config, label, nodes)
    sampler = DissimilarityNeighborSampler(10, graph, "cpu")
    batch_size_mini = 100
    train_idx_tensor = torch.Tensor(train_idx).long()
    train_mini_nodes = torch.concat((train_idx_tensor[label[train_idx_tensor] == 1][:batch_size_mini],
                                     train_idx_tensor[label[train_idx_tensor] == 0][:batch_size_mini]))
    train_block = train_mini_nodes
    train_block = torch.Tensor(train_block).to(graph.idtype)
    train_block = torch.sort(train_block)[0]
    dims_all = torch.arange(feature.shape[1]).long()
    in_node, out_node, sub_g = sampler.sample(graph, train_block, dims_all)
    sub_g = sub_g.to(device)

    dims = detector.train_mini(sub_g, reduce_dim)
    dims = dims % feature.shape[1]
    dims = np.unique(dims)
    dims = torch.Tensor(dims).long()
    for i in range(len(train_idx) // batch_size + 1):
        train_block = train_idx[i * batch_size: (i + 1) * batch_size]
        if len(train_block) == 0:
            continue
        train_block = torch.Tensor(train_block).to(graph.idtype)
        train_block = torch.sort(train_block)[0]
        in_node, out_node, sub_g = sampler.sample(graph, train_block, dims)
        sub_g = sub_g.to(device)
        detector.train(sub_g)
    pred_y = np.zeros(label.shape[0], dtype=float)
    for i in range(len(test_idx) // batch_size + 1):
        test_block = test_idx[i * batch_size: (i + 1) * batch_size]
        if len(test_block) == 0:
            continue
        test_block = torch.Tensor(test_block).to(graph.idtype)
        test_block = torch.sort(test_block)[0]
        in_node, out_node, sub_g = sampler.sample(graph, test_block, dims)
        sub_g = sub_g.to(device)
        res = detector.inference(sub_g)
        pred_y[test_block.cpu().numpy()] = res

    return pred_y[test_idx], detector, dims.numpy()
