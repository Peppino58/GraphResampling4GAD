"""Frozen-encoder bridge: the embedding of a trained GNN becomes a new Φ.

Encoders: BWGNN and GraphSAGE as in GADBench
(https://github.com/squareRoot3/GADBench, models/gnn.py; our copy in
models/gnn.py is identical at commit f9aa021ce9b6c6580427fb633b596843be76ddc6).
They are trained by ``BaseGNNDetector`` exactly as the archived end-to-end
cell (runners.build_encoder_embeddings), with ``keep_best_state`` so that the
validation-selected checkpoint is kept.

H is the input of the classification head, captured by a forward pre-hook:
    BWGNN      model.mlp            the concatenated Beta-wavelet filters
                                    h_final (3 x h_feats = 96-d), after the
                                    (eval-mode, i.e. identity) dropout
    GraphSAGE  model.output_linear  the last SAGEConv output (ReLU)

No new model code: nothing in the encoders is changed, the hook only reads.
"""

import numpy as np
import torch

from models.detector import BaseDetector

HEADS = {"BWGNN": "mlp", "GraphSAGE": "output_linear"}
# frozen re-forward vs the score recorded at best_epoch. GPU scatter ops are not
# bit-deterministic (observed |dAUPRC| up to ~6e-6 on large graphs); a wrong
# checkpoint or hook moves AUPRC by orders of magnitude more.
AUPRC_TOL = 1e-4


def embed_frozen(detector):
    """(H [n_nodes, d] float32, audit) of a trained ``BaseGNNDetector``.

    Restores the validation-selected checkpoint, runs one eval-mode forward on
    the full graph and returns the head input. Raises if the head replayed on H
    does not reproduce the model logits bit for bit, or if the frozen model's
    test AUPRC differs from the one recorded at the selected epoch (test labels
    are only read for this consistency check, never for a decision).
    """
    model = detector.model
    name = type(model).__name__
    if name not in HEADS:
        raise ValueError(f"no head mapping for encoder class {name}; known: {sorted(HEADS)}")
    if getattr(detector, "best_state", None) is None:
        raise RuntimeError("detector has no best_state: train it with "
                           "train_config['keep_best_state']=True")
    head = getattr(model, HEADS[name])
    model.load_state_dict(detector.best_state)
    model.eval()

    calls = []
    handle = head.register_forward_pre_hook(lambda module, args: calls.append(args))
    try:
        with torch.no_grad():
            logits = model(detector.source_graph)
    finally:
        handle.remove()
    if len(calls) != 1:
        raise RuntimeError(f"{name}.{HEADS[name]} called {len(calls)} times in one forward")
    args = calls[0]
    with torch.no_grad():
        replay = head(*args)
    if not torch.equal(replay, logits):
        raise RuntimeError(f"{name}: head(H) does not reproduce the model logits "
                           f"(max |diff| {(replay - logits).abs().max().item():.3g})")

    test_labels = detector.labels[detector.test_mask].cpu().numpy()
    frozen_probs = logits.softmax(1)[:, 1][detector.test_mask].cpu().numpy()
    frozen = BaseDetector.eval(test_labels, frozen_probs)["AUPRC"]
    recorded = BaseDetector.eval(test_labels, detector.test_probs)["AUPRC"]
    if abs(frozen - recorded) > AUPRC_TOL:
        raise RuntimeError(f"{name}: frozen test AUPRC {frozen:.6f} != recorded "
                           f"{recorded:.6f} at best_epoch {detector.best_epoch}")

    H = args[0].detach().float().cpu().numpy().astype(np.float32)
    audit = {"encoder_class": name, "head": HEADS[name], "dim": int(H.shape[1]),
             "n_nodes": int(H.shape[0]), "best_epoch": int(detector.best_epoch),
             "head_replay_exact": True,
             "test_AUPRC_frozen": float(frozen), "test_AUPRC_recorded": float(recorded),
             "test_probs_max_abs_diff": float(np.abs(frozen_probs - detector.test_probs).max())}
    return H, audit


class FrozenHead:
    """Retrained classification head of the bridge, on frozen H rows.

    A fresh copy of the encoder's own head geometry (``models.gnn.MLP``:
    BWGNN = 2 layers of 32 units, GraphSAGE = its single ``output_linear``)
    trained exactly like the end-to-end GNN cell: full batch, Adam at 0.01, at
    most 200 epochs, checkpoint = first strict maximum of validation AUPRC,
    patience 50. ``sample_weight`` enters as a weighted mean of the per-row
    cross-entropy, which equals ``F.cross_entropy(weight=[1, w])`` for the
    class-weighted reference. sklearn-like: ``fit`` / ``predict_proba``; the
    engine passes the validation rows because ``uses_validation`` is set.
    """

    uses_validation = True
    GEOMETRY = {"bwgnn_frozen": dict(h_feats=32, num_layers=2),
                "graphsage_frozen": dict(num_layers=1)}

    def __init__(self, representation, random_state, lr=0.01, epochs=200, patience=50):
        if representation not in self.GEOMETRY:
            raise ValueError(f"no head geometry for {representation!r}")
        self.representation, self.random_state = representation, random_state
        self.lr, self.epochs, self.patience = lr, epochs, patience

    def get_params(self, deep=False):
        return dict(representation=self.representation, random_state=self.random_state,
                    lr=self.lr, epochs=self.epochs, patience=self.patience,
                    **self.GEOMETRY[self.representation])

    def fit(self, X, y, sample_weight=None, *, X_val, y_val):
        import torch.nn.functional as F
        from models.gnn import MLP

        torch.manual_seed(self.random_state)
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(y), dtype=torch.long)
        w = torch.as_tensor(np.ones(len(y)) if sample_weight is None else sample_weight,
                            dtype=torch.float32)
        X_val = torch.as_tensor(np.asarray(X_val), dtype=torch.float32)
        self.model_ = MLP(X.shape[1], num_classes=2, **self.GEOMETRY[self.representation])
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        best, stale, self.best_state_, self.best_epoch_ = -np.inf, 0, None, None
        for epoch in range(self.epochs):
            self.model_.train()
            losses = F.cross_entropy(self.model_(X, False), y, reduction="none")
            loss = (w * losses).sum() / w.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            val = BaseDetector.eval(np.asarray(y_val), self._scores(X_val))["AUPRC"]
            if val > best:
                best, stale, self.best_epoch_ = val, 0, epoch
                self.best_state_ = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                stale += 1
                if stale > self.patience:
                    break
        self.model_.load_state_dict(self.best_state_)
        self.val_AUPRC_ = best
        return self

    def _scores(self, X):
        self.model_.eval()
        with torch.no_grad():
            return self.model_(X, False).softmax(1)[:, 1].numpy()

    def predict_proba(self, X):
        p = self._scores(torch.as_tensor(np.asarray(X), dtype=torch.float32))
        return np.stack([1 - p, p], axis=1)
