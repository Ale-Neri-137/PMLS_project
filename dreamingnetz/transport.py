"""Transport of labeled configurations between replica-exchange slots."""

import numpy as np
from scipy.sparse.csgraph import connected_components


def hot_to_cold_passages(walkers, hot, cold):
    """Count arrivals at cold after a visit to hot, separately for each walker.

    walkers[sample, slot] is the physical configuration occupying that slot.
    Visits are observed at the sampling cadence.
    """
    walkers = np.asarray(walkers)
    if walkers.ndim != 2 or not np.issubdtype(walkers.dtype, np.integer):
        raise ValueError("expected an integer array with shape (sample, slot)")
    slots = walkers.shape[1]
    if not np.all(np.sort(walkers, axis=1) == np.arange(slots)):
        raise ValueError("each snapshot must contain every walker once")
    if hot == cold or min(hot, cold) < 0 or max(hot, cold) >= slots:
        raise ValueError("hot and cold must be distinct valid slots")
    last_hot = np.zeros(slots, dtype=bool)
    passages = np.zeros(slots, dtype=np.int64)
    for frame in walkers:
        arriving, departing = frame[cold], frame[hot]
        if last_hot[arriving]:
            passages[arriving] += 1
        last_hot[arriving] = False
        last_hot[departing] = True
    return passages


def reactive_current(histories, source, target):
    """Net transition-path current for the empirical one-sample transition matrix.

    Each row of a history maps slots to walkers. Equal slot occupancy gives a
    uniform stationary distribution and a time-reversed kernel equal to P.T.
    """
    histories = np.asarray(histories)
    if histories.ndim == 2:
        histories = histories[None, ...]
    if histories.ndim != 3 or histories.shape[1] < 2:
        raise ValueError("at least two snapshots per chain are required")
    if not np.issubdtype(histories.dtype, np.integer):
        raise ValueError("walker labels must be integers")
    slots = histories.shape[-1]
    if source == target or min(source, target) < 0 or max(source, target) >= slots:
        raise ValueError("source and target must be distinct valid slots")
    counts = np.zeros((slots, slots), dtype=np.int64)
    for chain in histories:
        if not np.all(np.sort(chain, axis=1) == np.arange(slots)):
            raise ValueError("each snapshot must contain every walker once")
        positions = np.argsort(chain, axis=1)
        moves = positions[:-1] * slots + positions[1:]
        counts += np.bincount(moves.ravel(), minlength=slots * slots).reshape(slots, slots)
    transition = counts / counts.sum(axis=1, keepdims=True)
    _, labels = connected_components(counts, directed=True, connection="strong")
    if labels[source] != labels[target]:
        return np.zeros_like(transition)
    interior = np.flatnonzero(
        (labels == labels[source]) & ~np.isin(np.arange(slots), [source, target])
    )

    def hitting_probability(matrix, boundary):
        result = np.zeros(slots)
        result[boundary] = 1.0
        if len(interior):
            lhs = np.eye(len(interior)) - matrix[np.ix_(interior, interior)]
            result[interior] = np.linalg.solve(lhs, matrix[interior, boundary])
        return result

    forward = hitting_probability(transition, target)
    backward = hitting_probability(transition.T, source)
    flux = backward[:, None] * transition * forward[None, :] / slots
    return np.maximum(flux - flux.T, 0.0)
