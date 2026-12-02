"""Explicit lag values of a time-lag grid, and a covariance given with ``standardize``."""

from __future__ import annotations

import numpy as np
import pytest

from andrey.api._marks import directed_marks
from andrey.core.structure import GraphStructure, TemporalStructure
from andrey.search.calm import calm
from andrey.search.continuous import canonicalize


def _grid():
    inst = GraphStructure.from_numpy(directed_marks(np.array([[0, 0], [1, 0]])), kind="dag")
    lagged = GraphStructure.from_numpy(directed_marks(np.array([[0, 1], [0, 0]])), kind="digraph")
    return [[inst, lagged]]


def test_explicit_lags_name_the_columns_of_a_time_lag_grid():
    assert TemporalStructure.from_time_lag_graphs(_grid()).lags == (0, 1)
    assert TemporalStructure.from_time_lag_graphs(_grid(), lags=[0, 3]).lags == (0, 3)


@pytest.mark.parametrize(("lags", "message"), [([0], "row width"), ([2, 2], "unique")])
def test_lags_that_do_not_fit_the_grid_are_rejected(lags, message):
    with pytest.raises(ValueError, match=message):
        TemporalStructure.from_time_lag_graphs(_grid(), lags=lags)


def _data_and_another_covariance():
    """Data, and the covariance of other data with another dependence and other scales."""
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 4)) * np.array([1.0, 20.0, 0.05, 3.0])
    data[:, 1] += 5.0 * data[:, 0]
    other = rng.standard_normal((300, 4)) * np.array([7.0, 0.3, 2.0, 40.0])
    other[:, 3] += 15.0 * other[:, 2]
    cov = np.cov(other.T, bias=True)
    scale = np.sqrt(np.diagonal(cov))
    return data, cov, cov / np.outer(scale, scale)


def test_a_given_covariance_is_scaled_to_its_correlation_matrix():
    data, cov, correlation = _data_and_another_covariance()
    given = canonicalize(data, standardize=True, cov=cov)
    np.testing.assert_allclose(
        given.cov, correlation[np.ix_(given.order, given.order)], rtol=1e-12, atol=1e-12
    )
    own = canonicalize(data, standardize=True)
    assert np.abs(given.cov - own.cov).max() > 0.1  # the data's own covariance is not used


@pytest.mark.filterwarnings("ignore::andrey.SearchLimitWarning")
def test_calm_fits_the_correlation_matrix_of_a_given_covariance():
    data, cov, correlation = _data_and_another_covariance()
    limits = {"max_outer": 3, "subproblem_iter": 100}
    given = calm(data, standardize=True, cov=cov, **limits)
    want = calm(data, cov=correlation, **limits)
    assert np.count_nonzero(want.weighted_adjacency)
    np.testing.assert_allclose(given.weighted_adjacency, want.weighted_adjacency, atol=1e-9)
    np.testing.assert_array_equal(given.dag.to_numpy(), want.dag.to_numpy())
    own = calm(data, standardize=True, **limits)
    assert (given.dag.to_numpy() != own.dag.to_numpy()).any()  # the data's covariance is not used
