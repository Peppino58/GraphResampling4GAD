"""Vendored port of GODM (github.com/kayzliu/godm @ bf1e61d, pypi godm).

Five minimal compatibility patches for this env (torch 2.7 / PyG 2.6.1),
no behavioral change intended — diffable against upstream:
  1. sage.py: `# propagate_type:` comment declares edge_time/edge_type
     (PyG >= 2.5 derives the propagate() signature from it).
  2. godm.py: torch.load(..., weights_only=False) on the two module
     checkpoints (torch >= 2.6 defaults to weights_only=True).
  3. godm.py: ReduceLROnPlateau without `verbose` (removed in torch 2.7).
  4. godm.py: ClusterData num_parts floored at 2 — pyg_lib's METIS SIGFPEs
     (uncatchable core dump) at num_parts=1, which upstream's integer
     division yields for any graph below 2*batch_size nodes. Affects only
     cora and citeseer in this campaign; flagged per trial in the audit.
  5. godm.py: feature-normalization std floored at 1 for constant columns.
     Upstream divides by zero there, every loss goes NaN, no autoencoder
     checkpoint is written and the run dies on FileNotFoundError. Affects
     cora (1 column), flickr (2) and acm (2); flagged per trial in the audit.
"""
from .godm import GODM

__all__ = ["GODM"]
