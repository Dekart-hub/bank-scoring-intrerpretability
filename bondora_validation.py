"""Validation utilities for the velocity-direction work.

Currently provides one tool used by ``validation_cross_style.ipynb``:

    bootstrap_ci_score(y_true, y_score, metric_fn, ...)
        Bootstrap the test set, return (point estimate, low, high) at a chosen
        confidence level. Cheap — re-samples the score array, no model retrain.

Seed-sweep helpers (re-train under N seeds, report mean ± std) are left for
the next iteration; full-stack training is too expensive to bake into a
general helper for now.
"""

from typing import Callable

import numpy as np


def bootstrap_ci_score(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 500,
    ci: float = 0.95,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap percentile CI for ``metric_fn(y_true, y_score)``.

    Re-samples ``len(y_true)`` indices with replacement. ``metric_fn`` should
    accept (y_true, y_score) and return a scalar. Returns
    ``(point, low, high)`` where ``point`` is the metric on the original
    sample.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    if len(y_true) != len(y_score):
        raise ValueError(f"length mismatch: y_true {len(y_true)} vs y_score {len(y_score)}")
    rng = np.random.RandomState(random_state)
    n = len(y_true)
    point = float(metric_fn(y_true, y_score))
    samples = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        try:
            samples[i] = float(metric_fn(y_true[idx], y_score[idx]))
        except ValueError:
            # e.g. only one class in resample for AUC — replace with point estimate
            samples[i] = point
    alpha = (1 - ci) / 2
    low = float(np.quantile(samples, alpha))
    high = float(np.quantile(samples, 1 - alpha))
    return point, low, high


if __name__ == "__main__":
    # smoke test against sklearn roc_auc_score
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, size=2000)
    s = 0.6 * y + 0.4 * rng.rand(2000)  # noisy positive correlation
    point, lo, hi = bootstrap_ci_score(y, s, roc_auc_score, n_resamples=200)
    print(f"AUC = {point:.4f}  [{lo:.4f}, {hi:.4f}]  (n=2000, 200 resamples)")
