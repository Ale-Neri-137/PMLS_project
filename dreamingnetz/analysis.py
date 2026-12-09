"""Sampling and retrieval observables for two-chain replica exchange."""

from pathlib import Path

import numpy as np

from .storage import load_system


def integrated_time(series):
    """Geyer initial monotone estimate of 1 + 2 sum(rho), in saved samples.

    Constant, non-finite and short traces have no estimate. For reporting
    effective sample sizes the estimate is bounded below by one sample.
    """
    x = np.asarray(series, dtype=float)
    if x.ndim != 1:
        raise ValueError("provide one time series")
    n = len(x)
    if n < 4 or not np.all(np.isfinite(x)) or np.all(x == x[0]):
        return np.nan
    centered = x - x.mean()
    nfft = 1 << (2 * n - 1).bit_length()
    spectrum = np.fft.rfft(centered, nfft)
    cov = np.fft.irfft(spectrum * spectrum.conj(), nfft)[:n]
    # Pair lags (0,1), (2,3), ... and truncate at the first non-positive pair.
    pairs = cov[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
    stop = np.flatnonzero(pairs <= 0)
    prefix = pairs[: stop[0]] if stop.size else pairs
    if cov[0] <= 0:
        return np.nan
    return float(max(1.0, -1.0 + 2.0 * np.minimum.accumulate(prefix).sum() / cov[0]))


def autocorrelation_by_slot(series):
    """Evaluate each chain and temperature separately along the sample axis."""
    values = np.asarray(series)
    if values.ndim not in (2, 3):
        raise ValueError("expected (sample, slot) or (chain, sample, slot)")
    return np.apply_along_axis(integrated_time, -2, values)


def row_slice(system, dreaming):
    rows = np.flatnonzero(system.t_grid == dreaming)
    if len(rows) != 1:
        raise ValueError(f"expected exactly one ladder at t={dreaming}")
    row = rows[0]
    return slice(system.k_start[row], system.k_start[row + 1])


def paired_row(first, second, dreaming=0.0):
    """Match a temperature row, quenched patterns and sample spacing across runs."""
    a, b = map(load_system, (first, second))
    left, right = row_slice(a, dreaming), row_slice(b, dreaming)
    if not np.array_equal(a.beta[left], b.beta[right]) or not np.array_equal(
        a.mu_to_store, b.mu_to_store
    ):
        raise ValueError("temperature nodes or recorded pattern indices differ")
    first, second = Path(first), Path(second)
    with np.load(first / "disorder.npz") as x, np.load(second / "disorder.npz") as y:
        if not np.array_equal(x["ξ"], y["ξ"]):
            raise ValueError("the quenched patterns differ")
    with np.load(first / "sysconfig.npz") as x, np.load(second / "sysconfig.npz") as y:
        if any("sampling_interval" not in z for z in (x, y)):
            raise ValueError("sample spacing is missing from the run metadata")
        if int(x["sampling_interval"]) != int(y["sampling_interval"]):
            raise ValueError("sample spacings differ")
    return a.beta[left], left, right
