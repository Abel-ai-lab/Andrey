"""Routes of a partial-correlation test over data with missing values that take a block of rows:
the residual statistics and the search for columns that copy one another."""

from __future__ import annotations

import numpy as np
import pytest

from andrey.core import ci_missing
from andrey.core.ci import make_indep_test

NAMES = ["fisherz", "student_t", "normal_scores"]


def _data(copy: bool = False) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 5))
    x[:, 2] += 0.8 * x[:, 0]
    x[:, 4] += 0.6 * x[:, 2]
    if copy:
        x[:, 3] = 2.5 * x[:, 0] - 1.0
    x[rng.random(x.shape) < 0.1] = np.nan
    return x


@pytest.mark.parametrize("name", NAMES)
def test_a_residual_query_is_the_test_on_the_rows_its_columns_share(name):
    x = _data()
    test = make_indep_test(name, x)
    queries = [(0, 1, [2, 4]), (4, 1, [0, 2]), (2, 3, [])]
    for a, b, cond in queries:
        got_r, got_p = test.residual_statistic_pvalues(
            x, np.array([a]), np.array([b]), np.array([cond], dtype=np.intp)
        )
        columns = sorted({a, b, *cond})
        block = x[~np.isnan(x[:, columns]).any(axis=1)][:, columns]
        at = {c: i for i, c in enumerate(columns)}
        first, second = sorted((at[a], at[b]))
        want_r, want_p = make_indep_test(name, block).residual_statistic_pvalues(
            block,
            np.array([first]),
            np.array([second]),
            np.array([[at[c] for c in cond]], dtype=np.intp),
        )
        np.testing.assert_allclose((got_r[0], got_p[0]), (want_r[0], want_p[0]), rtol=1e-12)


def test_residual_queries_answer_in_the_order_asked():
    x = _data()
    test = make_indep_test("fisherz", x)
    xs, ys, conds = np.array([0, 1, 2]), np.array([1, 4, 3]), np.array([[2, 4], [0, 2], [0, 1]])
    r, p = test.residual_statistic_pvalues(x, xs, ys, conds)
    for k in range(3):
        one = test.residual_statistic_pvalues(x, xs[k : k + 1], ys[k : k + 1], conds[k : k + 1])
        np.testing.assert_allclose((r[k], p[k]), (one[0][0], one[1][0]), rtol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_columns_that_copy_one_another_on_their_shared_rows_are_found(name):
    assert make_indep_test(name, _data(copy=True)).copies() == ((0, 3),)
    assert make_indep_test(name, _data()).copies() == ()


@pytest.mark.parametrize("name", NAMES)
def test_a_pair_seen_together_on_two_rows_or_constant_there_is_no_copy(name):
    x = _data()
    x[:, 3] = 2.5 * x[:, 0] - 1.0
    together = np.flatnonzero(~np.isnan(x[:, 0]))
    x[together[2:], 3] = np.nan  # the copy and its source share two rows
    assert make_indep_test(name, x).copies() == ()
    y = _data()
    y[:, 3] = np.where(np.isnan(y[:, 1]), 1.0, np.nan)  # constant wherever it is observed
    y[:5, 3] = 1.0
    assert make_indep_test(name, y).copies() == ()


def test_the_gaussian_deletion_finds_the_groups_of_the_pair_by_pair_comparison():
    x = _data(copy=True)
    fast = make_indep_test("fisherz", x)
    assert type(fast) is ci_missing.GaussianDeletion
    exact = ci_missing.PartialCorrelationDeletion.copies(make_indep_test("fisherz", x))
    assert fast.copies() == exact == ((0, 3),)
