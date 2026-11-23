"""Hierarchical paired bootstrap for the released numerical analyses."""
import numpy as np

BOOTSTRAPS = 20000
RNG_SEED = 3407


def bootstrap(pairs, column):
    """Sample datasets, then paired seeds independently per sampled occurrence."""
    values = [g[column].to_numpy() for _, g in pairs.groupby("dataset", sort=True)]
    rng = np.random.default_rng(RNG_SEED)
    choices = rng.integers(len(values), size=(BOOTSTRAPS, len(values)))
    sample = np.empty(choices.shape)
    for j, v in enumerate(values):
        mask = choices == j
        sample[mask] = v[rng.integers(len(v), size=(mask.sum(), len(v)))].mean(axis=1)
    return np.quantile(sample.mean(axis=1), [0.025, 0.975])


def summarize(pairs):
    means = pairs.groupby("dataset")[["absolute", "baseline", "delta"]].mean()
    lo, hi = bootstrap(pairs, "delta")
    alo, ahi = bootstrap(pairs, "absolute")
    return {**means.mean().to_dict(), "wins": int(means.delta.gt(0).sum()),
            "n_datasets": len(means), "n_trials": len(pairs),
            "delta_ci_low": lo, "delta_ci_high": hi,
            "absolute_ci_low": alo, "absolute_ci_high": ahi}
