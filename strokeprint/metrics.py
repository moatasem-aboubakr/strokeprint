"""Verification metrics and writer-level confidence intervals."""

from collections.abc import Callable

import numpy as np

BOOTSTRAP = 300


def eer(genuine: np.ndarray, forgery: np.ndarray) -> tuple[float, float]:
    """Equal error rate and its threshold, from a sweep over every distinct score."""
    thresholds = np.unique(np.concatenate([genuine, forgery]))
    frr = np.searchsorted(np.sort(genuine), thresholds, side="left") / len(genuine)
    far = (len(forgery) - np.searchsorted(np.sort(forgery), thresholds, side="left")) / len(forgery)
    best = np.argmin(np.abs(far - frr))
    return float((far[best] + frr[best]) / 2), float(thresholds[best])


def acceptance(scores: np.ndarray, threshold: float, weights: np.ndarray | None = None) -> float:
    """Share of scores at or above the threshold, each score counted with its weight."""
    return float(np.average(scores >= threshold, weights=weights))


def threshold_at_far(forgery: np.ndarray, far: float, weights: np.ndarray | None = None) -> float:
    """Lowest threshold at which the weighted share of accepted forgeries is at most far.

    Give each forgery the weight 1 / (forgeries in its dataset) to count datasets equally.
    """
    order = np.argsort(forgery)
    scores = forgery[order]
    sorted_weights = np.ones(len(scores)) if weights is None else weights[order]
    accepted_from = np.cumsum(sorted_weights[::-1])[::-1] / sorted_weights.sum()
    distinct, first = np.unique(scores, return_index=True)
    # Weights such as 1/n summed in floating point can land a rounding error above an exact far.
    passing = np.flatnonzero(accepted_from[first] <= far + 1e-12)
    if len(passing) == 0:
        return float(np.nextafter(distinct[-1], np.inf))
    return float(distinct[passing[0]])


def three_outcomes(
    scores: np.ndarray, t_accept: float, t_reject: float, weights: np.ndarray | None = None
) -> dict[str, float]:
    """Shares of scores that come out Same, Not sure and Different."""
    # Invalid boundaries would double-count some decisions.
    if t_reject > t_accept:
        raise ValueError("Rejection threshold exceeds acceptance threshold")
    return {
        "same": float(np.average(scores >= t_accept, weights=weights)),
        "not_sure": float(np.average((scores >= t_reject) & (scores < t_accept), weights=weights)),
        "different": float(np.average(scores < t_reject, weights=weights)),
    }


def bootstrap(
    writer_ids: np.ndarray,
    statistic: Callable[[np.ndarray], float],
    n: int = BOOTSTRAP,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Statistic on all rows with a 95% interval from resampling writers with replacement.

    Rows of one writer are not independent, so a drawn writer brings all its rows, repeated as
    many times as the writer was drawn. statistic receives an array of row indices.
    """
    _, writer_of_row = np.unique(writer_ids, return_inverse=True)
    n_writers = writer_of_row.max() + 1
    rows = np.arange(len(writer_ids))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        times_drawn = np.bincount(rng.integers(n_writers, size=n_writers), minlength=n_writers)
        values.append(statistic(np.repeat(rows, times_drawn[writer_of_row])))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(statistic(rows)), float(low), float(high)


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order]) / weights.sum()
    cumulative[-1] = 1.0
    return float(values[order[np.searchsorted(cumulative, q)]])


def roc(genuine: np.ndarray, attacks: np.ndarray):
    """Sweep tied scores together, starting with all queries refused."""
    if not len(genuine) or not len(attacks):
        raise ValueError("ROC requires both query classes")
    thresholds = np.unique(np.concatenate([genuine, attacks]))[::-1]
    if not np.isfinite(thresholds).all():
        raise ValueError("Nonfinite scores")

    def accepted(values):
        return np.r_[0.0, 1.0 - np.searchsorted(np.sort(values), thresholds) / len(values)]

    return accepted(attacks), accepted(genuine)


def discrimination(genuine, attacks):
    """Report empirical operating points. These sweeps do not set app thresholds."""
    far, gar = roc(genuine, attacks)
    return {
        "auc": float(np.trapezoid(gar, far)),
        "tar_at_far": {
            str(p): float(gar[far <= p + 1e-12].max())
            for p in (0.001, 0.005, 0.01, 0.05)
            if len(attacks) * p >= 1
        },
    }
