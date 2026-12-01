"""Explicit lag values of a time-lag grid, and a covariance given with ``standardize``."""

from __future__ import annotations

import numpy as np
import pytest

from andrey.api._marks import directed_marks
from andrey.core.structure import GraphStructure, TemporalStructure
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


def test_a_given_covariance_is_standardized_as_the_data_would_be():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((300, 4)) * np.array([1.0, 20.0, 0.05, 3.0])
    data[:, 1] += 5.0 * data[:, 0]
    centered = data - data.mean(axis=0)
    given = canonicalize(data, standardize=True, cov=centered.T @ centered / len(data))
    own = canonicalize(data, standardize=True)
    np.testing.assert_allclose(given.cov, own.cov, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.diagonal(given.cov), 1.0, rtol=1e-12)
