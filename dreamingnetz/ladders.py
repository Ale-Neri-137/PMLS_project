"""Replica-exchange graph and acceptance-based temperature spacing."""

from itertools import combinations

import numpy as np
from scipy.special import erfcinv


def _nearest(beta, value):
    pos = int(np.searchsorted(beta, value))
    if pos == 0 or pos == len(beta):
        return min(pos, len(beta) - 1)
    return pos - 1 if value - beta[pos - 1] <= beta[pos] - value else pos


def build_edge_list_two_sided_nearest_beta(beta_by_t, k_start, *, fully_connect_hottest=True):
    """Link nearest inverse temperatures in both directions between adjacent rows."""
    rows = [np.asarray(row, dtype=float) for row in beta_by_t]
    offsets = np.asarray(k_start)
    if not np.array_equal(offsets, np.r_[0, np.cumsum([row.size for row in rows])]):
        raise ValueError("k_start must contain the cumulative row lengths")
    for row in rows:
        if (
            row.ndim != 1
            or not row.size
            or not np.all(np.isfinite(row))
            or np.any(np.diff(row) < 0)
        ):
            raise ValueError("each ladder must be a finite, non-empty, increasing sequence")
    edges = set()
    for b, (left, right) in enumerate(zip(rows, rows[1:])):
        i, j = offsets[b : b + 2]
        edges.update((i + k, j + _nearest(right, x)) for k, x in enumerate(left))
        edges.update((i + _nearest(left, y), j + k) for k, y in enumerate(right))
    if fully_connect_hottest:
        edges.update(combinations(offsets[:-1], 2))
    return np.array(sorted(edges), dtype=np.int64).reshape(-1, 2)


def retune_ladder(beta, acceptance, target=0.30, *, quantile=0.2, damping=0.6):
    """Adjust interior inverse temperatures using per-interface swap acceptance.

    With several realizations, the low-acceptance tail determines the update.
    The endpoints and the number of temperatures stay fixed.
    """
    beta = np.asarray(beta, float)
    a = np.asarray(acceptance, float)
    if (
        beta.ndim != 1
        or beta.size < 2
        or not np.all(np.isfinite(beta))
        or np.any(np.diff(beta) <= 0)
    ):
        raise ValueError("beta must be a strictly increasing finite ladder")
    if a.ndim not in (1, 2) or a.shape[-1] != beta.size - 1 or not a.size:
        raise ValueError("provide one acceptance probability per temperature interface")
    if not np.all(np.isfinite(a)) or np.any((a < 0) | (a > 1)):
        raise ValueError("acceptance probabilities must be in [0, 1]")
    if not 0 < target < 1 or not 0 <= quantile <= 1 or not 0 < damping <= 1:
        raise ValueError("invalid target, quantile or damping")
    difficulty = erfcinv(np.clip(a, 1e-6, 1 - 1e-6))
    if a.ndim == 2:
        difficulty = np.quantile(difficulty, 1 - quantile, axis=0)
    widths = np.diff(beta) * np.clip((erfcinv(target) / difficulty) ** damping, 0.7, 1.4)
    return beta[0] + np.r_[0.0, np.cumsum(widths)] * ((beta[-1] - beta[0]) / widths.sum())
