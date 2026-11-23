"""Leakage-safe summaries and JSONL I/O for dynamic resampling traces.

The summarizer deliberately accepts only the labels revealed in the training
mask, aligned with ``visible_node_ids``.  It has no parameter through which a
validation, test, or hidden-train label vector could accidentally enter the
diagnostic.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np


TRACE_SCHEMA_VERSION = 1


def replay_plan_sha256(
    seed_nodes: Iterable[int], islands: Sequence[Iterable[int]]
) -> str:
    """Hash one replay block's ordered seeds and ordered burned islands.

    NumPy integer scalars, tuples and lists normalize to the same canonical
    JSON.  Ordering is retained because it is part of the replay plan.
    """

    canonical_seeds = [int(node_id) for node_id in seed_nodes]
    canonical_islands = [
        [int(node_id) for node_id in island]
        for island in islands
    ]
    if len(canonical_seeds) != len(canonical_islands):
        raise ValueError("one replay island is required per seed node")
    payload = {
        "islands": canonical_islands,
        "seed_nodes": canonical_seeds,
    }
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def block_context(block_index: int, round_start: int, rounds_added: int,
                  warmup_rounds: int, target_total_rounds: int) -> dict:
    """Return a common, one-based continuation-block description."""

    return {
        "trace_schema_version": TRACE_SCHEMA_VERSION,
        "block_index": int(block_index),
        "refresh_index": int(block_index - 1),
        "round_start": int(round_start),
        "rounds_added": int(rounds_added),
        "round_end": int(round_start + rounds_added),
        "warmup_rounds": int(warmup_rounds),
        "target_total_rounds": int(target_total_rounds),
    }


def _null_burn_measurements() -> dict:
    return {
        "seed_count": None,
        "seed_unique_count": None,
        "seed_visible_count": None,
        "seed_anomaly_count": None,
        "seed_anomaly_fraction": None,
        "burn_budget_per_seed": None,
        "island_sizes": None,
        "island_size_mean": None,
        "island_size_min": None,
        "island_size_max": None,
        "island_fill_rate": None,
        "burn_rows": None,
        "union_unique_size": None,
        "burn_graph_num_nodes": None,
        "union_graph_coverage": None,
        "overlap_rows": None,
        "overlap_duplication_ratio": None,
        "overlap_factor": None,
        "labeled_rows_added": None,
        "labeled_unique_added": None,
        "visible_train_count": None,
        "visible_train_anomaly_count": None,
        "visible_train_anomaly_prevalence": None,
        "enrichment_visible_nonseed_count": None,
        "enrichment_visible_nonseed_anomaly_count": None,
        "enrichment_visible_nonseed_anomaly_rate": None,
        "enrichment_ratio": None,
        "feature_shift_alignable_rows": None,
        "feature_shift_rms": None,
        "feature_shift_l2_mean": None,
        "feature_shift_l2_median": None,
        "feature_shift_l2_max": None,
        "feature_shift_changed_fraction": None,
    }


def planning_trace(context: Mapping, trace_kind: str = "blockwise_control") -> dict:
    """Trace a continuation block that performs no graph resampling.

    Burn fields are explicitly null rather than zero: zero would incorrectly
    suggest that a burn was attempted and failed to fill its budget.
    """

    entry = dict(context)
    entry.update(_null_burn_measurements())
    entry["trace_kind"] = str(trace_kind)
    entry["assembly"] = None
    entry["burn_graph_scope"] = None
    return entry


def summarize_refresh(
    context: Mapping,
    *,
    burns: Sequence[Iterable[int]],
    seed_nodes: Iterable[int],
    visible_node_ids: Iterable[int],
    visible_labels: Iterable[int],
    graph_num_nodes: int,
    burn_budget: int,
    added_visible_node_ids: Iterable[int],
    original_aligned_features=None,
    refeatured_aligned_features=None,
) -> dict:
    """Summarize one *actual* Residual refresh without hidden labels.

    ``burn_rows`` counts one row per node per island; ``union_unique_size``
    counts distinct burned nodes.  The duplication ratio is therefore
    ``(burn_rows - union_unique_size) / burn_rows``.  Enrichment uses distinct
    revealed training nodes in the burn union, excluding every selected seed,
    and divides their anomaly rate by the revealed-train prevalence.
    """

    if graph_num_nodes <= 0:
        raise ValueError("graph_num_nodes must be positive")
    if burn_budget <= 0:
        raise ValueError("burn_budget must be positive")

    seeds = np.asarray(list(seed_nodes), dtype=np.int64)
    visible_ids = np.asarray(list(visible_node_ids), dtype=np.int64)
    visible_y = np.asarray(list(visible_labels), dtype=np.int64)
    added_ids = np.asarray(list(added_visible_node_ids), dtype=np.int64)
    if visible_ids.ndim != 1 or visible_y.ndim != 1 or len(visible_ids) != len(visible_y):
        raise ValueError("visible_node_ids and visible_labels must be aligned 1-D arrays")
    if len(np.unique(visible_ids)) != len(visible_ids):
        raise ValueError("visible_node_ids must be unique")
    if np.any((visible_ids < 0) | (visible_ids >= graph_num_nodes)):
        raise ValueError("visible node id outside graph")
    if np.any((seeds < 0) | (seeds >= graph_num_nodes)):
        raise ValueError("seed node id outside graph")
    if np.any((added_ids < 0) | (added_ids >= graph_num_nodes)):
        raise ValueError("added node id outside graph")
    if np.any((visible_y != 0) & (visible_y != 1)):
        raise ValueError("visible_labels must be binary")

    islands = []
    for burn in burns:
        nodes = np.asarray(list(burn), dtype=np.int64)
        if nodes.ndim != 1:
            raise ValueError("each burn must be one-dimensional")
        if np.any((nodes < 0) | (nodes >= graph_num_nodes)):
            raise ValueError("burn node id outside graph")
        # DGL subgraph construction has one row per distinct node in an island.
        islands.append(np.unique(nodes))
    if len(islands) != len(seeds):
        raise ValueError("one burn is required per seed")

    island_sizes = [int(len(nodes)) for nodes in islands]
    burn_rows = int(sum(island_sizes))
    union_nodes = (np.unique(np.concatenate(islands))
                   if islands and burn_rows else np.empty(0, dtype=np.int64))
    union_size = int(len(union_nodes))
    overlap_rows = int(burn_rows - union_size)

    # Dense lookup stores only labels explicitly passed as visible training labels.
    # Every other node remains -1 and is categorically excluded from label statistics.
    visible_lookup = np.full(graph_num_nodes, -1, dtype=np.int8)
    visible_lookup[visible_ids] = visible_y.astype(np.int8)
    seed_visible_y = visible_lookup[seeds] if len(seeds) else np.empty(0, dtype=np.int8)
    seed_visible_y = seed_visible_y[seed_visible_y >= 0]

    seed_set = np.unique(seeds)
    nonseed_nodes = np.setdiff1d(union_nodes, seed_set, assume_unique=True)
    enrichment_y = visible_lookup[nonseed_nodes]
    enrichment_y = enrichment_y[enrichment_y >= 0]
    prevalence = float(visible_y.mean()) if len(visible_y) else None
    enrichment_rate = float(enrichment_y.mean()) if len(enrichment_y) else None
    enrichment_ratio = (
        float(enrichment_rate / prevalence)
        if enrichment_rate is not None and prevalence is not None and prevalence > 0
        else None
    )

    entry = dict(context)
    entry.update({
        "trace_kind": "resampling_refresh",
        "seed_count": int(len(seeds)),
        "seed_unique_count": int(len(seed_set)),
        "seed_visible_count": int(len(seed_visible_y)),
        "seed_anomaly_count": int(seed_visible_y.sum()),
        "seed_anomaly_fraction": (
            float(seed_visible_y.mean()) if len(seed_visible_y) else None),
        "burn_budget_per_seed": int(burn_budget),
        "island_sizes": island_sizes,
        "island_size_mean": float(np.mean(island_sizes)) if island_sizes else None,
        "island_size_min": int(min(island_sizes)) if island_sizes else None,
        "island_size_max": int(max(island_sizes)) if island_sizes else None,
        "island_fill_rate": (
            float(burn_rows / (len(islands) * burn_budget)) if islands else None),
        "burn_rows": burn_rows,
        "union_unique_size": union_size,
        "burn_graph_num_nodes": int(graph_num_nodes),
        "union_graph_coverage": float(union_size / graph_num_nodes),
        "overlap_rows": overlap_rows,
        "overlap_duplication_ratio": (
            float(overlap_rows / burn_rows) if burn_rows else None),
        "overlap_factor": float(burn_rows / union_size) if union_size else None,
        "labeled_rows_added": int(len(added_ids)),
        "labeled_unique_added": int(len(np.unique(added_ids))),
        "visible_train_count": int(len(visible_y)),
        "visible_train_anomaly_count": int(visible_y.sum()),
        "visible_train_anomaly_prevalence": prevalence,
        "enrichment_visible_nonseed_count": int(len(enrichment_y)),
        "enrichment_visible_nonseed_anomaly_count": int(enrichment_y.sum()),
        "enrichment_visible_nonseed_anomaly_rate": enrichment_rate,
        "enrichment_ratio": enrichment_ratio,
    })

    if (original_aligned_features is None) != (refeatured_aligned_features is None):
        raise ValueError("both aligned feature arrays must be provided together")
    if original_aligned_features is None:
        entry.update({key: None for key in (
            "feature_shift_alignable_rows", "feature_shift_rms",
            "feature_shift_l2_mean", "feature_shift_l2_median",
            "feature_shift_l2_max", "feature_shift_changed_fraction")})
    else:
        original = np.asarray(original_aligned_features, dtype=np.float64)
        refreshed = np.asarray(refeatured_aligned_features, dtype=np.float64)
        if original.shape != refreshed.shape or original.ndim != 2:
            raise ValueError("aligned feature arrays must have the same 2-D shape")
        if len(original) != len(added_ids):
            raise ValueError("one aligned feature row is required per added row")
        delta = refreshed - original
        row_l2 = np.linalg.norm(delta, axis=1) if len(delta) else np.empty(0)
        entry.update({
            "feature_shift_alignable_rows": int(len(delta)),
            "feature_shift_rms": (
                float(np.sqrt(np.mean(delta ** 2))) if delta.size else None),
            "feature_shift_l2_mean": float(row_l2.mean()) if len(row_l2) else None,
            "feature_shift_l2_median": float(np.median(row_l2)) if len(row_l2) else None,
            "feature_shift_l2_max": float(row_l2.max()) if len(row_l2) else None,
            "feature_shift_changed_fraction": (
                float(np.mean(row_l2 > 0)) if len(row_l2) else None),
        })
    return entry


def _json_safe(value):
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_trace_jsonl(path, records: Iterable[Mapping], mode: str = "a") -> None:
    """Write trace records as strict JSONL (NaN/Infinity are rejected)."""

    if mode not in {"a", "w"}:
        raise ValueError("mode must be 'a' or 'w'")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open(mode, encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(_json_safe(record), sort_keys=True,
                                    allow_nan=False) + "\n")
