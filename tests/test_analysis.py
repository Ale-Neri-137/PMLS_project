import numpy as np
import pytest

from dreamingnetz.analysis import integrated_time
from dreamingnetz.ladders import retune_ladder
from dreamingnetz.transport import hot_to_cold_passages, reactive_current


@pytest.mark.parametrize("length", [200, 201])
def test_autocorrelation_matches_direct_lag_sums(length):
    x = np.random.default_rng(20).normal(size=length).cumsum()
    y = x - x.mean()
    covariance = np.correlate(y, y, mode="full")[length - 1 :]
    pairs = covariance[: 2 * (length // 2)].reshape(-1, 2).sum(axis=1)
    limit = next((i for i, p in enumerate(pairs) if p <= 0), len(pairs))
    expected = max(1.0, 2 * np.minimum.accumulate(pairs[:limit]).sum() / covariance[0] - 1.0)
    assert integrated_time(x) == pytest.approx(expected)


def test_constant_trace_has_no_correlation_time_estimate():
    assert np.isnan(integrated_time(np.ones(21)))


def test_passages_require_a_previous_hot_visit():
    history = np.array([[0, 1], [0, 1], [1, 0], [1, 0], [0, 1]])
    np.testing.assert_array_equal(hot_to_cold_passages(history, 0, 1), [1, 1])


def test_reactive_current_on_a_directed_cycle():
    history = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [0, 1, 2]])
    current = reactive_current(history, 0, 2)
    expected = np.zeros((3, 3))
    expected[0, 1] = expected[1, 2] = 1 / 3
    np.testing.assert_allclose(current, expected)
    np.testing.assert_array_equal(reactive_current(np.tile(np.arange(3), (4, 1)), 0, 2), 0.0)


def test_ladder_feedback_narrows_the_low_acceptance_gap():
    beta = np.array([0.2, 0.6, 1.0, 1.4])
    tuned = retune_ladder(beta, [0.8, 0.05, 0.8])
    np.testing.assert_allclose(tuned[[0, -1]], beta[[0, -1]])
    assert 0 < np.diff(tuned)[1] < np.diff(beta)[1]
