"""BWGNN resampling in its learned pre-classifier representation.

Neighbour search and bandwidth estimation are detached. Synthetic embeddings
retain gradients to their source embeddings; validation/test never resample.
The same random seed is replayed each epoch, with geometry recomputed in H.
This is a non-residual adaptation, not the frozen Phi used by tree learners.
"""
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from models.gnn import BWGNN


class ResamplingBWGNN(BWGNN):
    def encode(self, graph):
        h = self.act(self.linear(graph.ndata['feature']))
        h = self.act(self.linear2(h))
        return self.dropout(torch.cat([conv(graph, h) for conv in self.conv], -1))

    def forward(self, graph):
        return self.mlp(self.encode(graph), False)


def resample_embeddings(h, y, kind, seed):
    """Match imblearn's ROS/ROSE/SMOTE/ADASYN values, preserving autograd.

    Exact 1:1 target and ADASYN trim/repeat/fallback follow samplers.smote.
    Only the caller's labelled training embeddings may be passed here.
    """
    labels = y.detach().cpu().numpy()
    x = h.detach().cpu().numpy()
    pos = np.flatnonzero(labels == 1)
    target = int((labels == 0).sum())
    count = max(0, target - len(pos))
    audit = dict(requested=kind, effective=kind, rows_added=count,
                 fallback_reason=None)
    if not count or not len(pos):
        return h, y, {**audit, 'rows_added': 0, 'effective': 'identity'}
    rng = np.random.RandomState(seed)
    if kind in ('ros', 'rose') or len(pos) < 2:
        src = rng.choice(pos, count, replace=True)
        synth = h[src]
        if kind == 'rose':
            width = (4 / ((h.shape[1] + 2) * len(y))) ** (1 / (h.shape[1] + 4))
            noise = rng.randn(count, h.shape[1]) * (width * x[pos].std(axis=0))
            synth = synth + h.new_tensor(noise)
        if len(pos) < 2 and kind not in ('ros', 'rose'):
            audit.update(effective='ros', fallback_reason='fewer_than_2_minority_rows')
    elif kind in ('mgs', 'mgs_k5'):
        # samplers.smote.mgs_rows on H, same draws; mu and C keep their gradient.
        # 'mgs': K = d capped at the n_pos - 1 neighbours that exist (the trees' arm).
        K = min(h.shape[1] if kind == 'mgs' else 5, len(pos) - 1)
        hp = h[torch.as_tensor(pos, device=h.device)]
        idx = torch.cdist(hp.detach(), hp.detach()).topk(K + 1, largest=False).indices
        draw = np.random.default_rng(seed)
        centres = torch.as_tensor(draw.integers(len(pos), size=count), device=h.device)
        z = h.new_tensor(draw.standard_normal((count, K + 1)))
        P = hp[idx[centres]]                                # count x (K+1) x d
        mu = P.mean(1)
        synth = mu + torch.einsum('ck,ckd->cd', z, P - mu[:, None]) / (K + 1) ** .5
        audit['k_eff'] = K
    else:
        k = min(5, len(pos) - 1)
        nn = NearestNeighbors(n_neighbors=k + 1)
        neighbours = nn.fit(x[pos]).kneighbors(x[pos], return_distance=False)[:, 1:]
        effective = kind
        if kind == 'adasyn':
            all_nn = nn.fit(x).kneighbors(x[pos], return_distance=False)[:, 1:]
            ratios = (labels[all_nn] != 1).sum(axis=1) / k
            if ratios.sum() == 0:
                effective = 'smote'
                audit.update(effective='smote', fallback_reason='no_majority_neighbours')
            else:
                counts = np.rint(ratios / ratios.sum() * count).astype(int)
                if counts.sum() == 0:
                    effective = 'smote'
                    audit.update(effective='smote', fallback_reason='zero_rounded_samples')
                else:
                    rows = np.repeat(np.arange(len(pos)), counts)
                    cols = rng.choice(k, size=len(rows))
                    steps = rng.uniform(size=(len(rows), 1))
        if effective == 'smote':
            samples = rng.randint(0, neighbours.size, size=count)
            steps = rng.uniform(size=count)[:, None]
            rows, cols = samples // k, samples % k
        elif effective != 'adasyn':
            raise ValueError(kind)
        src, dst = pos[rows], pos[neighbours[rows, cols]]
        synth = h[src] + h.new_tensor(steps) * (h[dst] - h[src])
        if len(synth) != count:
            adjust = np.random.default_rng(seed)
            idx = np.arange(len(synth))
            if len(synth) < count:
                idx = np.r_[idx, adjust.choice(len(synth), count - len(synth))]
            synth = synth[idx[:count]]
            audit['count_adjustment'] = 'trim_or_repeat_to_exact_target'
    return torch.cat([h, synth]), torch.cat([y, y.new_ones(count)]), audit
