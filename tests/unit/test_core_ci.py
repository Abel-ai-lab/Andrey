"""Fisher-Z and Student-t conditional-independence tests: equivalence, error, and known values.

Covers the contract both tests share through :class:`PartialCorrelationTest`: exact agreement of
the scalar, batched, many-query, canonical, all-pairs, and first-order paths, argument-order
independence, no per-query state retained, and fail-fast error paths. :class:`FisherZ` adds an
independently derived closed-form p-value for the empty conditioning set and a small inline
baseline pinning current outputs. The numpy path is pinned as the exact float64 oracle.
:class:`StudentT` reports the same partial correlation with a Student-t p-value, checked against a
direct scipy computation.
"""

from __future__ import annotations

import math
import re
import sys
import warnings
from itertools import combinations

import numpy as np
import pytest
from scipy import stats
from scipy.special import ndtr

import andrey
from andrey.core import ci
from andrey.core.ci import FisherZ, NormalScores, StudentT
from andrey.data import sample_scm


@pytest.fixture(autouse=True)
def force_numpy(monkeypatch):
    """numpy is the exact float64 oracle for the correlation matrix and every p-value."""
    monkeypatch.setenv("ANDREY_DEVICE", "numpy")


PARTIAL_CORRELATION_TESTS = [FisherZ, StudentT]


@pytest.fixture
def data():
    """A moderate Gaussian sample: enough rows to invert every submatrix up to |S| = 3."""
    rng = np.random.default_rng(3)
    return rng.standard_normal((200, 6))


# ---- scalar-vs-batched agreement --------------------------------------------------------


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("seed", range(15))
def test_batched_matches_scalar_exactly(test_class, seed):
    # Separate instances exercise each path's arithmetic without sharing any computed p-values.
    data = np.random.default_rng(seed).standard_normal((200, 10))
    rng = np.random.default_rng(11)
    n_features = data.shape[1]
    # Group random queries by (x, y) so each batched_call receives several conditioning sets and
    # takes the vectorized _pvalues path; a length-1 batch would route back through scalar __call__.
    queries: dict[tuple[int, int], list[tuple[int, ...]]] = {}
    for _ in range(400):
        x, y = (int(v) for v in rng.choice(n_features, size=2, replace=False))
        pool = [c for c in range(n_features) if c not in (x, y)]
        k = int(rng.integers(0, 4))  # |S| in {0, 1, 2, 3}
        cond = tuple(sorted(int(c) for c in rng.choice(pool, size=k, replace=False)))
        queries.setdefault((x, y), []).append(cond)

    scalar_test = test_class(data)
    batched_test = test_class(data)
    scalar_p: list[float] = []
    batched_p: list[float] = []
    for (x, y), conds in queries.items():
        scalar_p.extend(scalar_test(x, y, c) for c in conds)
        batched_p.extend(batched_test.batched_call(x, y, conds))

    np.testing.assert_array_equal(batched_p, scalar_p)


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
@pytest.mark.parametrize(
    "conds",
    [
        [(2, 3, 4), (2, 5, 9), (3, 4, 8)],
        [(4, 3, 2), (9, 2, 5), (8, 4, 3)],
        np.array([(4, 3, 2), (9, 2, 5), (8, 4, 3)]),
        [(2, 2, 3), (2, 5, 9), (3, 4, 8)],
        [(), (), ()],
    ],
    ids=["sorted", "unsorted", "array", "repeated-member", "empty"],
)
def test_batched_sets_of_one_size_match_scalar_exactly(test_class, conds):
    # A batch of one set size is sorted as one array; a repeated member sends it down the per-set
    # path, which drops the repeat. Either way each p-value is the scalar call's.
    test = test_class(np.random.default_rng(0).standard_normal((200, 10)))
    assert test.batched_call(1, 0, conds) == [test(1, 0, c) for c in conds]


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("seed", range(15))
def test_prescreen_pvalues_match_canonical_scalar_exactly(test_class, seed):
    data = np.random.default_rng(seed).standard_normal((200, 10))
    test = test_class(data)
    marginal = test.marginal_pvalues()
    for x, y in combinations(range(data.shape[1]), 2):
        assert marginal[x, y] == test(x, y)
        zs = [z for z in range(data.shape[1]) if z not in (x, y)]
        np.testing.assert_array_equal(
            test.first_order_pvalues(x, y, zs), [test(x, y, (z,)) for z in zs]
        )


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("seed", range(5))
def test_many_query_path_matches_scalar_exactly(test_class, seed):
    # Each row has its own pair (in either order) and conditioning set (unsorted); the statistic
    # and the p-value of row i equal the scalar answer for that row, bit for bit, and so does the
    # canonical path's p-value given the row's pair ordered and its set sorted.
    data = np.random.default_rng(seed).standard_normal((120, 9))
    test = test_class(data)
    rng = np.random.default_rng(50 + seed)
    for size in range(5):
        rows = []
        for _ in range(60):
            x, y, *cond = (int(v) for v in rng.permutation(9)[: 2 + size])
            rows.append((x, y, cond))
        x = np.array([row[0] for row in rows])
        y = np.array([row[1] for row in rows])
        conditions = np.array([row[2] for row in rows], dtype=np.intp).reshape(len(rows), size)
        statistics, pvalues = test.statistic_pvalues(x, y, conditions)
        canonical = test._canonical_pvalues(
            np.minimum(x, y), np.maximum(x, y), np.sort(conditions, axis=1)
        )
        scalar = [test.statistic_pvalue(*row) for row in rows]
        np.testing.assert_array_equal(statistics, [r for r, _ in scalar])
        np.testing.assert_array_equal(pvalues, [p for _, p in scalar])
        np.testing.assert_array_equal(canonical, [p for _, p in scalar])


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_many_query_path_error_paths(test_class):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 0]
    one = np.array([1])
    with pytest.raises(ValueError, match="singular"):
        test_class(X).statistic_pvalues(one, one + 1, np.array([[0, 4]]))
    with pytest.raises(ValueError, match="degrees of freedom"):
        test_class(X[:3]).statistic_pvalues(one, one + 1, np.array([[0, 3]]))


def _loop_until_separated(test, x, y, conditions, alpha):
    """The p-values of scalar calls that stop at the first one above ``alpha``: the reference."""
    out = []
    for a, b, condition_set in zip(x.tolist(), y.tolist(), conditions.tolist(), strict=True):
        out.append(test(a, b, condition_set))
        if out[-1] > alpha:
            break
    return out


def _stack(rows):
    """The arrays of ``(x, y, condition_set)`` rows whose sets share one size."""
    size = len(rows[0][2])
    x = np.array([row[0] for row in rows], dtype=np.intp)
    y = np.array([row[1] for row in rows], dtype=np.intp)
    return x, y, np.array([row[2] for row in rows], dtype=np.intp).reshape(len(rows), size)


def _outcome(run):
    """What ``run`` returns, or the type and message of the error it raises, and every warning."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            value = run()
        except Exception as error:
            value = (type(error), str(error))
    return value, [str(w.message) for w in caught]


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
@pytest.mark.parametrize("size", [0, 1, 2, 3])
@pytest.mark.parametrize("alpha", [-1.0, 0.0, 0.05, 0.5, 1.0])
def test_pvalues_until_separated_is_the_scalar_loops_prefix_bit_for_bit(test_class, size, alpha):
    """The p-values up to and including the first above ``alpha``, or all of them when none is, are
    the scalar loop's, bit for bit, for conditioning sets of each size, from a first query that
    separates to none that does."""
    test = test_class(sample_scm(graph="erdos_renyi", d=12, n=250, seed=4, density=3.0).data)
    rng = np.random.default_rng(size)
    rows = []
    for _ in range(40):
        y, *cond = (int(v) for v in rng.permutation(np.arange(1, 12))[: 1 + size])
        rows.append((0, y, cond))
    x, y, conditions = _stack(rows)
    got = test.pvalues_until_separated(x, y, conditions, alpha)
    want = _loop_until_separated(test, x, y, conditions, alpha)
    assert got.tolist() == want
    assert len(want) == {-1.0: 1, 1.0: len(rows)}.get(alpha, len(want))


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
def test_a_p_value_equal_to_alpha_does_not_end_the_prefix(test_class):
    """Orthogonal columns give every query the p-value 1 exactly, which ``alpha`` 1 does not
    exceed, so all the queries answer; the float below 1 ends the prefix at the first."""
    columns = [  # four rows of an 8 x 8 Hadamard matrix, with no constant row
        [1, -1, 1, -1, 1, -1, 1, -1],
        [1, 1, -1, -1, 1, 1, -1, -1],
        [1, -1, -1, 1, 1, -1, -1, 1],
        [1, 1, 1, 1, -1, -1, -1, -1],
    ]
    test = test_class(np.array(columns, dtype=float).T)
    x, y, conditions = _stack([(0, 1, [2]), (0, 3, [2]), (0, 2, [1])])
    assert test.pvalues_until_separated(x, y, conditions, 1.0).tolist() == [1.0, 1.0, 1.0]
    below = float(np.nextafter(1.0, 0.0))
    assert test.pvalues_until_separated(x, y, conditions, below).tolist() == [1.0]


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
@pytest.mark.parametrize("alpha", [-1.0, 1.0])
def test_a_stack_with_a_singular_row_answers_as_the_scalar_loop_does(test_class, alpha):
    """A stacked call that raises on a singular row is replaced by scalar calls that stop at the
    first separating query: the rows before it answer, and the error is that of a row the scalar
    loop reaches (column 4 repeats column 1, so a set of columns 1 and 4 is singular)."""
    X = np.random.default_rng(2).standard_normal((200, 5))
    X[:, 4] = X[:, 1]
    test = test_class(X)
    x, y, conditions = _stack([(0, 2, [1, 3]), (0, 2, [1, 4]), (0, 3, [2, 1])])
    got = _outcome(lambda: test.pvalues_until_separated(x, y, conditions, alpha).tolist())
    want = _outcome(lambda: _loop_until_separated(test, x, y, conditions, alpha))
    assert got == want
    # With alpha -1 the first row separates and the singular row is never asked; with 1, none does.
    assert isinstance(got[0], list) == (alpha == -1.0)
    if alpha != -1.0:
        assert got[0][0] is ci.SingularCorrelationError


@pytest.mark.parametrize("alpha", [-1.0, 0.05, 1.0])
def test_a_stack_that_divides_by_zero_answers_as_the_scalar_loop_does(alpha):
    """NormalScores' first-order query of a copy divides by zero: a scalar call raises
    ``ZeroDivisionError``, and the stack gives NaN with a warning. The stacked answer is the scalar
    loop's, the first row alone and without a warning when it separates (column 0 repeats column 2,
    so the second row, ``0`` and ``1`` given ``2``, divides by zero)."""
    X = np.random.default_rng(1).standard_normal((150, 4))
    X[:, 0] = X[:, 2] - 3.0
    test = NormalScores(X)
    x, y, conditions = _stack([(0, 2, [1]), (0, 1, [2])])
    assert _outcome(lambda: test(0, 1, [2]))[0][0] is ZeroDivisionError
    got = _outcome(lambda: test.pvalues_until_separated(x, y, conditions, alpha).tolist())
    want = _outcome(lambda: _loop_until_separated(test, x, y, conditions, alpha))
    assert got == want
    assert got[1] == []
    assert isinstance(got[0], list) == (alpha == -1.0)


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_from_corr_rebuilds_an_equal_test_of_the_same_class(test_class, data):
    test = test_class(data)
    rebuilt = test_class.from_corr(*test.to_seed())
    assert type(rebuilt) is test_class
    for query in [(0, 1, ()), (1, 4, (2,)), (4, 2, (0, 1, 3))]:
        assert rebuilt(*query) == test(*query)
    np.testing.assert_array_equal(rebuilt.marginal_pvalues(), test.marginal_pvalues())


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_no_per_query_state_is_retained(test_class, data):
    # A skeleton search issues one query per conditioning subset it visits -- combinatorially many
    # at large d -- so the test object must hold exactly the same state after answering them as
    # before (the correlation matrix and the sample size). Any per-query memo would grow with the
    # subsets visited and take the search's memory with it.
    test = test_class(data)

    def footprint() -> dict[str, tuple[type, int]]:
        return {
            name: (type(value), getattr(value, "nbytes", None) or sys.getsizeof(value))
            for name, value in vars(test).items()
        }

    before = footprint()
    n_features = data.shape[1]
    for x, y in combinations(range(n_features), 2):
        pool = [c for c in range(n_features) if c not in (x, y)]
        conds = [s for k in range(4) for s in combinations(pool, k)]
        test.batched_call(x, y, conds)
        for s in conds[:5]:
            test(x, y, s)
    assert footprint() == before


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_empty_batch_returns_empty_list(test_class, data):
    assert test_class(data).batched_call(0, 1, []) == []


# ---- argument-order independence ---------------------------------------------------------


def test_p_value_independent_of_argument_order(data):
    # (x, y) is sorted and the condition set is canonicalized to sorted-unique, so swapping the pair
    # and reordering the conditioning columns must give the identical p-value.
    test = FisherZ(data)
    assert test(0, 1, (2, 3)) == test(1, 0, (3, 2))
    assert test(4, 2, (0, 1, 5)) == test(2, 4, (5, 1, 0))


def test_duplicate_condition_columns_canonicalized(data):
    # A repeated conditioning column collapses to the sorted-unique set, matching the deduplicated
    # query exactly.
    test = FisherZ(data)
    assert test(0, 1, (2, 2, 3)) == test(0, 1, (2, 3))


# ---- fail-fast error paths ---------------------------------------------------------------


def test_singular_correlation_raises_value_error():
    # A duplicated column makes the [x, y, *S] correlation submatrix exactly singular. The duplicate
    # pair must sit inside that submatrix with |S| >= 2 so the inversion actually runs -- |S| <= 1
    # takes the closed-form partial correlation and never inverts -- and the LinAlgError surfaces as
    # a ValueError, not a raw LinAlgError.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 0]
    test = FisherZ(X)
    with pytest.raises(ValueError, match="singular"):
        test(1, 2, (0, 4))


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_the_residual_path_gives_the_inverse_paths_partial_correlation(test_class, data):
    # On a well-conditioned design both paths compute the same residual correlation.
    test = test_class(data)
    x, y = np.array([0, 1, 2]), np.array([3, 4, 5])
    conditions = np.array([[1, 2], [0, 5], [1, 3]])
    r, p = test.statistic_pvalues(x, y, conditions)
    r_res, p_res = test.residual_statistic_pvalues(data, x, y, conditions)
    np.testing.assert_allclose(r_res, r, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_res, p, rtol=1e-9)


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_the_residual_path_answers_a_query_whose_conditions_are_collinear(test_class):
    # A conditioning column that repeats another makes the submatrix singular; the residuals are
    # those of the fit on the distinct columns, so the partial correlation is that one's, and the
    # degrees of freedom still count every conditioning column.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5))
    X[:, 1] += 0.5 * X[:, 0]
    X[:, 4] = 2.0 * X[:, 0] + 1.0  # an affine copy of column 0
    test = test_class(X)
    with pytest.raises(ci.SingularCorrelationError):
        test.statistic_pvalues(np.array([1]), np.array([2]), np.array([[0, 4]]))
    r, p = test.residual_statistic_pvalues(X, np.array([1]), np.array([2]), np.array([[0, 4]]))
    r_one, _ = test.statistic_pvalues(np.array([1]), np.array([2]), np.array([[0]]))
    np.testing.assert_allclose(r, r_one, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(p, test._pvalue(r, test._degrees_of_freedom(2)))


def test_the_residual_path_refuses_a_column_in_the_span_of_its_conditions():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 4))
    X[:, 0] = X[:, 2] - 3.0 * X[:, 3]
    test = StudentT(X)
    with pytest.raises(ci.SingularCorrelationError, match="span"):
        test.residual_statistic_pvalues(X, np.array([0]), np.array([1]), np.array([[2, 3]]))


# ---- one conditioning set shared by many candidates ---------------------------------------


def _shared_set_cases(seed: int, d: int = 60):
    """Random ``(target, candidates, set)`` queries over ``d`` columns, sets of 2 to 12 columns."""
    rng = np.random.default_rng(seed)
    for _ in range(8):
        order = rng.permutation(d)
        size = int(rng.integers(2, 13))
        yield int(order[0]), order[1 + size :], order[1 : 1 + size]


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
@pytest.mark.parametrize("seed", range(6))
def test_a_shared_set_agrees_with_each_query_to_rounding(test_class, seed):
    """From one factor of the set's block, every candidate's partial correlation agrees with the
    per-query inversion to 1e-12, every p-value above 1e-300 to 1e-9 relative and on the same side
    of 0.05, and the call counts one test per candidate."""
    x = sample_scm(graph="erdos_renyi", d=60, n=300, seed=seed, density=3.0).data
    test = test_class(x)
    for target, ys, cond in _shared_set_cases(seed):
        with ci.counting_tests() as counted:
            r, p = test.statistic_pvalues_given(target, ys.tolist(), cond.tolist())
        want_r, want_p = test.statistic_pvalues(
            np.full(len(ys), target), ys, np.tile(cond, (len(ys), 1))
        )
        assert counted.n == len(ys)
        np.testing.assert_allclose(r, want_r, rtol=0.0, atol=1e-12)
        above = want_p > 1e-300
        np.testing.assert_allclose(p[above], want_p[above], rtol=1e-9, atol=0.0)
        assert ((p <= 0.05) == (want_p <= 0.05)).all()


def test_a_shared_set_counts_a_repeated_column_once():
    """A repeated column of the set gives the answers of the set without the repeat, as the
    per-query path canonicalizes it."""
    test = FisherZ(_forty_columns())
    ys = [y for y in range(1, 40) if y not in (2, 3, 5)]
    r, p = test.statistic_pvalues_given(0, ys, [5, 2, 3, 2, 5])
    want_r, want_p = test.statistic_pvalues(
        np.zeros(len(ys), dtype=int), np.array(ys), [[2, 3, 5]] * len(ys)
    )
    np.testing.assert_allclose(r, want_r, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(p, want_p, rtol=1e-9, atol=0.0)
    for y, got in zip(ys, p):
        np.testing.assert_allclose(got, test(0, y, [5, 2, 3, 2, 5]), rtol=1e-9, atol=0.0)


def _not_quite_symmetric(test_class, scale, seed=0):
    """A test over 60 columns whose correlation matrix has ``scale`` noise below the diagonal."""
    x = sample_scm(graph="erdos_renyi", d=60, n=300, seed=seed, density=3.0).data
    corr = np.corrcoef(x, rowvar=False)
    noise = np.random.default_rng(seed).standard_normal(corr.shape)
    return test_class.from_corr(corr + scale * np.tril(noise, -1), 300)


@pytest.mark.parametrize("test_class", [FisherZ, StudentT, NormalScores])
def test_a_shared_set_on_a_matrix_that_is_not_quite_symmetric_agrees_with_each_query(test_class):
    """At rounding-size asymmetry, the factor's answers agree with each query as on a symmetric
    matrix."""
    test = _not_quite_symmetric(test_class, 1e-15)
    for target, ys, cond in _shared_set_cases(3):
        r, p = test.statistic_pvalues_given(target, ys.tolist(), cond.tolist())
        want_r, want_p = test.statistic_pvalues(
            np.full(len(ys), target), ys, np.tile(cond, (len(ys), 1))
        )
        np.testing.assert_allclose(r, want_r, rtol=0.0, atol=1e-12)
        above = want_p > 1e-300
        np.testing.assert_allclose(p[above], want_p[above], rtol=1e-9, atol=0.0)


def test_a_shared_set_gives_a_pair_one_answer_whichever_column_is_the_target():
    """The factor reads each pair of columns in one order, so with a visibly asymmetric matrix a
    pair has the same answer from either endpoint, and equals the one on the matrix that copies
    its upper triangle below the diagonal."""
    test = _not_quite_symmetric(FisherZ, 1e-3)
    upper = np.triu(test._corr) + np.triu(test._corr, 1).T
    mirrored = FisherZ.from_corr(upper, 300)
    cond = [10, 20, 30, 40]
    others = [y for y in range(60) if y not in cond]
    for a, b in [(5, 50), (12, 3), (45, 55)]:
        ys_a = [b] + [y for y in others if y not in (a, b)]
        ys_b = [a] + [y for y in others if y not in (a, b)]
        from_a = test.statistic_pvalues_given(a, ys_a, cond)
        from_b = test.statistic_pvalues_given(b, ys_b, cond)
        same = mirrored.statistic_pvalues_given(a, ys_a, cond)
        np.testing.assert_allclose(from_a[0][0], from_b[0][0], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(from_a[1][0], from_b[1][0], rtol=1e-9, atol=0.0)
        np.testing.assert_allclose(from_a[0], same[0], rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(from_a[1], same[1], rtol=1e-9, atol=0.0)


@pytest.mark.parametrize(
    "ys, cond", [([1, 2, 4], []), ([1, 2, 4], [3]), ([4], [3, 5]), ([1, 2, 4], [3, 5])]
)
def test_a_shared_set_too_small_to_factor_is_the_per_query_answer_bit_for_bit(ys, cond, data):
    """A set of fewer than two columns, a single candidate, or too few candidates for the factor
    to pay (:data:`~andrey.core.ci.MIN_SHARED_FACTOR_WORK`) takes the per-query path."""
    test = FisherZ(data)
    r, p = test.statistic_pvalues_given(0, ys, cond)
    sets = np.array([cond] * len(ys), dtype=int).reshape(len(ys), len(cond))
    want_r, want_p = test.statistic_pvalues(np.zeros(len(ys), dtype=int), np.array(ys), sets)
    assert r.tobytes() == want_r.tobytes() and p.tobytes() == want_p.tobytes()


def test_the_shared_scan_setting_moves_the_cutoff_in_both_directions(monkeypatch):
    """``ANDREY_SHARED_SCAN_MIN_WORK`` sets the work from which a scan is answered from one factor:
    ``0`` factors a scan the default leaves to the per-query path, and a huge value leaves a large
    scan to it."""
    test = FisherZ(_forty_columns())
    cond = [3, 4, 5]
    every = [y for y in range(1, 40) if y not in cond]
    small, large = every[:8], every  # work 40 and 180, either side of the default
    factored = []
    real = ci.PartialCorrelationTest._schur_partial_correlations
    monkeypatch.setattr(
        ci.PartialCorrelationTest,
        "_schur_partial_correlations",
        lambda *args: factored.append(len(args[2])) or real(*args),
    )
    for setting, scan, expected in [
        (None, small, []),
        ("0", small, [8]),
        (None, large, [len(large)]),
        (str(10**9), large, []),
    ]:
        factored.clear()
        if setting is None:
            monkeypatch.delenv("ANDREY_SHARED_SCAN_MIN_WORK", raising=False)
        else:
            monkeypatch.setenv("ANDREY_SHARED_SCAN_MIN_WORK", setting)
        test.statistic_pvalues_given(0, scan, cond)
        assert factored == expected, (setting, len(scan))


def test_a_declined_factor_runs_the_per_query_path_in_chunks(monkeypatch):
    """A large scan whose factor is declined is answered by ``statistic_pvalues`` in chunks of at
    most ``FALLBACK_STACK_ENTRIES`` submatrix entries, with the bits of one call over the whole
    scan."""
    test = FisherZ(_forty_columns())
    cond = [3, 4, 5]
    ys = [y for y in range(1, 40) if y not in cond]
    monkeypatch.setattr(ci.PartialCorrelationTest, "_schur_partial_correlations", lambda *a: None)
    monkeypatch.setattr(ci, "FALLBACK_STACK_ENTRIES", 5 * 25)  # five candidates of block size 5
    calls = []
    real = ci.PartialCorrelationTest.statistic_pvalues
    monkeypatch.setattr(
        ci.PartialCorrelationTest,
        "statistic_pvalues",
        lambda self, x, y, c: calls.append(len(y)) or real(self, x, y, c),
    )
    r, p = test.statistic_pvalues_given(0, ys, cond)
    assert calls == [5] * (len(ys) // 5) + ([len(ys) % 5] if len(ys) % 5 else [])
    want_r, want_p = real(
        test, np.zeros(len(ys), dtype=np.intp), np.array(ys), np.tile(cond, (len(ys), 1))
    )
    assert r.tobytes() == want_r.tobytes() and p.tobytes() == want_p.tobytes()


def test_a_bad_shared_scan_setting_raises_naming_the_variable(monkeypatch):
    monkeypatch.setenv("ANDREY_SHARED_SCAN_MIN_WORK", "many")
    with pytest.raises(ValueError, match="ANDREY_SHARED_SCAN_MIN_WORK must be an integer"):
        FisherZ(_forty_columns()).statistic_pvalues_given(0, [1, 2, 6], [3, 4, 5])


def _forty_columns(copy=None):
    """Forty Gaussian columns over 300 rows; ``copy`` builds column 39 from the others."""
    X = np.random.default_rng(1).standard_normal((300, 40))
    if copy is not None:
        X[:, 39] = copy(X)
    return X


def test_a_shared_set_near_the_singular_threshold_is_the_per_query_answer_bit_for_bit():
    """A candidate that nearly repeats the target leaves its block nonsingular by the eigenvalue
    test but too close to it for the factor's bound, so the call gives the per-query bits."""
    noise = 1e-5 * np.random.default_rng(2).standard_normal(300)
    test = FisherZ(_forty_columns(lambda X: X[:, 0] + noise))
    cond = [3, 4, 5]
    ys = [y for y in range(1, 40) if y not in cond]
    r, p = test.statistic_pvalues_given(0, ys, cond)
    n = len(ys)
    want_r, want_p = test.statistic_pvalues(np.zeros(n, dtype=int), np.array(ys), [cond] * n)
    assert r.tobytes() == want_r.tobytes() and p.tobytes() == want_p.tobytes()
    assert abs(r[-1]) > 0.99


@pytest.mark.parametrize(
    "copy, cond",
    [
        (lambda X: 2.0 * X[:, 0] + 1.0, [2, 3]),  # a candidate repeats the target
        (lambda X: -X[:, 2], [2, 3]),  # a candidate repeats a member of the set
        (lambda X: X[:, 2] - X[:, 3], [2, 3]),  # a candidate in the span of the set
        (lambda X: 3.0 * X[:, 2] - 2.0, [2, 3, 39]),  # two members repeat each other
    ],
)
def test_a_shared_set_raises_where_each_query_raises(copy, cond):
    """A block that the per-query rule calls singular raises the same error, message, and groups."""
    test = FisherZ(_forty_columns(copy))
    ys = [y for y in range(1, 40) if y not in cond]
    n = len(ys)
    with pytest.raises(ci.SingularCorrelationError) as shared:
        test.statistic_pvalues_given(0, ys, cond)
    with pytest.raises(ci.SingularCorrelationError) as each:
        test.statistic_pvalues(np.zeros(n, dtype=int), np.array(ys), [cond] * n)
    assert str(shared.value) == str(each.value)
    assert shared.value.groups == each.value.groups


def test_a_shared_set_with_too_few_rows_raises_the_degrees_of_freedom_error():
    X = np.random.default_rng(0).standard_normal((6, 70))
    with pytest.raises(ValueError) as shared:
        FisherZ(X).statistic_pvalues_given(0, list(range(7, 70)), [3, 4, 5, 6])
    with pytest.raises(ValueError) as each:
        FisherZ(X)(0, 1, [3, 4, 5, 6])
    assert str(shared.value) == str(each.value)


def test_a_singular_submatrix_raises_the_singular_error_type():
    # Callers catch the type to answer such a query another way; it stays a ValueError.
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 0]
    with pytest.raises(ci.SingularCorrelationError):
        StudentT(X).statistic_pvalues(np.array([1]), np.array([2]), np.array([[0, 4]]))
    assert issubclass(ci.SingularCorrelationError, ValueError)


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_a_singular_submatrix_from_copies_names_every_group(test_class):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 8))
    X[:, 2] = 2.0 * X[:, 1] + 1.0
    X[:, 7] = -X[:, 1]
    X[:, 5] = 3.0 * X[:, 3] - 2.0
    test = test_class(X)
    for query in (lambda: test(0, 4, [1, 2]), lambda: test.batched_call(0, 4, [[1, 2], [3, 6]])):
        with pytest.raises(ci.SingularCorrelationError) as error:
            query()
        assert error.value.groups == ((1, 2, 7), (3, 5))
        assert re.search(r"\b2 and 7 repeat 1\b", str(error.value))
        assert re.search(r"\b5 repeats 3\b", str(error.value))
        assert "keep one column" in str(error.value)


def test_a_singular_submatrix_without_copies_names_no_group():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 2] - X[:, 3]
    with pytest.raises(ci.SingularCorrelationError, match="singular") as error:
        StudentT(X)(0, 1, [2, 3, 4])
    assert error.value.groups == ()


def test_pc_names_copies_by_column_name_before_a_test_meets_them():
    pd = pytest.importorskip("pandas")
    rng = np.random.default_rng(0)
    x = rng.standard_normal(1000)
    b = x + rng.standard_normal(1000)
    y = x + b + rng.standard_normal(1000)
    frame = pd.DataFrame({"x": x, "b": b, "y": y, "b2": 2.0 * b + 1.0})
    with pytest.raises(ValueError, match=r"'b2' repeats 'b'"):
        andrey.pc(frame)


def test_too_few_samples_raises_value_error():
    # With n - |S| - 3 < 0 the Fisher-Z degrees of freedom go negative; the test refuses rather than
    # taking a square root of a negative number.
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError):
        FisherZ(rng.standard_normal((2, 4)))(0, 1)
    with pytest.raises(ValueError):
        FisherZ(rng.standard_normal((4, 4)))(0, 3, (1, 2))


def test_nonfinite_data_rejected_at_construction():
    with pytest.raises(ValueError, match="NaN or Inf"):
        FisherZ(np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]))
    with pytest.raises(ValueError, match="NaN or Inf"):
        FisherZ(np.array([[1.0, np.inf], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0], [8.0, 9.0]]))


def test_wrong_ndim_rejected_at_construction():
    with pytest.raises(ValueError, match="2-D"):
        FisherZ(np.arange(10.0))


def test_variable_in_condition_set_is_assertion_error(data):
    # x or y appearing in the conditioning set is a caller contract violation, surfaced as an
    # AssertionError rather than a silent wrong answer -- on both the scalar and batched paths.
    test = FisherZ(data)
    with pytest.raises(AssertionError, match="condition_set"):
        test(0, 1, (0, 2))
    with pytest.raises(AssertionError, match="condition_set"):
        test.batched_call(0, 1, [(2,), (1, 3)])
    with pytest.raises(AssertionError, match="condition_set"):
        test.batched_call(0, 1, [(2, 3), (1, 3)])


# ---- singularity guard -------------------------------------------------------------------


def _equicorrelation(size: int, smallest: float) -> np.ndarray:
    """A unit-diagonal correlation matrix whose smallest eigenvalue is ``smallest``.

    ``(1 - a) I + a J`` has the eigenvalue ``1 - a`` (``size - 1`` times) and ``1 + a (size - 1)``.
    """
    a = -(1.0 - smallest) / (size - 1)
    return (1.0 - a) * np.eye(size) + a * np.ones((size, size))


def _eigenvalue_checks(monkeypatch) -> list[np.ndarray]:
    """Record every stack the guard hands to its eigenvalue test."""
    seen: list[np.ndarray] = []
    check = ci._raise_if_singular

    def spy(stack):
        seen.append(stack.copy())
        check(stack)

    monkeypatch.setattr(ci, "_raise_if_singular", spy)
    return seen


def _second_order_reference(corr, lo, hi, s1, s2):
    """The second-order partial correlation of ``lo`` and ``hi`` given ``s1`` and ``s2`` by the
    first-order recursion in plain floats, or ``None`` when the bound on the inverse of the block,
    ``g + (1 + 2 g) / lambda``, is not below 1e3."""
    c = corr.tolist()
    d1 = 1.0 - c[s1][s2] * c[s1][s2]
    ax, ay = 1.0 - c[lo][s1] * c[lo][s1], 1.0 - c[hi][s1] * c[hi][s1]
    if not (d1 > 0.0 and ax > 0.0 and ay > 0.0):
        return None
    rxy1 = (c[lo][hi] - c[lo][s1] * c[hi][s1]) / math.sqrt(ax * ay)
    rx21 = (c[lo][s2] - c[lo][s1] * c[s1][s2]) / math.sqrt(ax * d1)
    ry21 = (c[hi][s2] - c[hi][s1] * c[s1][s2]) / math.sqrt(ay * d1)
    bx, by = 1.0 - rx21 * rx21, 1.0 - ry21 * ry21
    if not (bx > 0.0 and by > 0.0):
        return None
    r = (rxy1 - rx21 * ry21) / math.sqrt(bx * by)
    pxx, pyy = ax * bx, ay * by
    smallest = pxx * pyy * (1.0 - r * r) / (pxx + pyy)
    if not smallest > 0.0:
        return None
    g = 2.0 / d1
    return r if g + (1.0 + 2.0 * g) / smallest < 1e3 else None


def _partial_correlation_reference(corr, lo, hi, cond):
    """The partial correlation of one canonical query as the shipped arithmetic gives it, restated
    from its documentation on public NumPy: the second-order recursion for two conditioners, else
    the last row of the Cholesky factor of ``[*S, lo, hi]``, settled when the factor of the block
    less ``BOUND_MARGIN * SINGULAR_RTOL * k`` on the diagonal exists; a block neither settles takes
    the inverse."""
    if len(cond) == 2:
        r = _second_order_reference(corr, lo, hi, *cond)
        if r is not None:
            return r
    else:
        order = [*cond, lo, hi]
        block = corr[np.ix_(order, order)]
        try:
            low = np.linalg.cholesky(block)
            tau = ci.BOUND_MARGIN * ci.SINGULAR_RTOL * len(order)
            shifted = np.linalg.cholesky(block - tau * np.eye(len(order)))
        except np.linalg.LinAlgError:
            pass
        else:
            if shifted[-1, -1] > 0.0 and low[-1, -1] > 0.0:
                l21, l22 = low[-1, -2].item(), low[-1, -1].item()
                return l21 / math.sqrt(l21 * l21 + l22 * l22)
    order = [lo, hi, *cond]
    inv = np.linalg.inv(corr[np.ix_(order, order)])
    return -inv[0, 1] / math.sqrt(abs(inv[0, 0] * inv[1, 1]))


def _eigenvalues_first(corr, x, y, conditions):
    """Whether the eigenvalue test rejects some query row, else the rows' partial correlations as
    :func:`_partial_correlation_reference` gives them, each from its own row."""
    var = np.column_stack([np.minimum(x, y), np.maximum(x, y), np.sort(conditions, axis=1)])
    stack = corr[var[:, :, None], var[:, None, :]]
    w = np.linalg.eigvalsh(stack)
    if (w[:, 0] <= w[:, -1] * 1e-12).any():
        return True, None
    r = np.array(
        [
            _partial_correlation_reference(corr, int(row[0]), int(row[1]), row[2:].tolist())
            for row in var
        ]
    )
    return False, np.clip(r, -ci.ONE_MINUS_EPS, ci.ONE_MINUS_EPS)


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("kind", ["duplicate", "combination"])
@pytest.mark.parametrize("scale", [0.0, 1e-13, 1e-9, 1e-5, 1e-3])
def test_guard_raises_exactly_when_the_eigenvalues_find_a_singular_row(test_class, kind, scale):
    # A column that duplicates another or combines three others, plus noise of relative size
    # `scale`: exactly singular (an inversion that raises, or one that returns huge finite values),
    # rejected, or near-singular but accepted. Small batches mix singular and healthy rows. A batch
    # raises the singular ValueError, never a LinAlgError, exactly when the eigenvalue test rejects
    # one of its rows; otherwise it returns the partial correlations of the inverse. Each row on
    # the scalar path decides on its own.
    rng = np.random.default_rng(7)
    X = rng.standard_normal((150, 7))
    base = X[:, 2] if kind == "duplicate" else X[:, 1] + 2.0 * X[:, 3] - 0.5 * X[:, 5]
    noisy = base + scale * np.std(base) * rng.standard_normal(150)
    test = test_class(np.column_stack([X, noisy]))
    corr = test.to_seed()[0]
    outcomes = set()
    for size in (2, 3, 4):
        for _ in range(15):
            rows = np.array([rng.permutation(8)[: size + 2] for _ in range(4)])
            x, y, conditions = rows[:, 0], rows[:, 1], rows[:, 2:]
            raises, r = _eigenvalues_first(corr, x, y, conditions)
            outcomes.add(raises)
            if raises:
                with pytest.raises(ValueError, match="singular") as info:
                    test.statistic_pvalues(x, y, conditions)
                assert type(info.value) is ci.SingularCorrelationError
            else:
                np.testing.assert_array_equal(test.statistic_pvalues(x, y, conditions)[0], r)
            for row in rows:
                row_raises, row_r = _eigenvalues_first(corr, row[:1], row[1:2], row[None, 2:])
                if row_raises:
                    with pytest.raises(ValueError, match="singular") as info:
                        test.statistic_pvalue(row[0], row[1], row[2:])
                    assert type(info.value) is ci.SingularCorrelationError
                else:
                    assert test.statistic_pvalue(row[0], row[1], row[2:])[0] == row_r[0]
    assert outcomes == ({True, False} if scale <= 1e-9 else {False})


def test_guard_settles_healthy_rows_without_eigenvalues(monkeypatch, data):
    seen = _eigenvalue_checks(monkeypatch)
    test = StudentT(data)
    rng = np.random.default_rng(2)
    for size in (2, 3, 4):
        rows = np.array([rng.permutation(6)[: size + 2] for _ in range(30)])
        test.statistic_pvalues(rows[:, 0], rows[:, 1], rows[:, 2:])
        test.statistic_pvalue(rows[0, 0], rows[0, 1], rows[0, 2:])
    assert seen == []


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_guard_bound_edge(test_class, monkeypatch):
    # The largest entry of the equicorrelation inverse is about 1 / (size * smallest), so these two
    # matrices sit just inside and just outside the inverse bound. Only the outside one takes the
    # eigenvalue test; both pass it, since the bound stays far above the eigenvalue threshold.
    size = 4
    limit = 1.0 / (ci.BOUND_MARGIN * ci.SINGULAR_RTOL * size * size)
    edge = 1.0 / (size * limit)
    inside, outside = _equicorrelation(size, 1.1 * edge), _equicorrelation(size, 0.9 * edge)
    assert np.abs(np.linalg.inv(inside)).max() < limit < np.abs(np.linalg.inv(outside)).max()
    seen = _eigenvalue_checks(monkeypatch)
    stack = np.stack([inside, outside, inside])
    np.testing.assert_array_equal(ci._invert_nonsingular(stack), np.linalg.inv(stack))
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], outside[None])
    test_class.from_corr(inside, 100).statistic_pvalue(0, 1, (2, 3))
    assert len(seen) == 1
    test_class.from_corr(outside, 100).statistic_pvalue(0, 1, (2, 3))
    assert len(seen) == 2


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_guard_keeps_the_eigenvalue_threshold(test_class, monkeypatch):
    # Block-diagonal correlation: columns 0-3 are healthy, 4-7 have a smallest eigenvalue just above
    # the threshold, 8-11 just below it. Rows from the first two blocks pass; a batch holding a row
    # from the last block raises, whatever else it holds.
    size = 4
    largest = 1.0 + 1.0 / (size - 1)  # the largest eigenvalue, to within the smallest
    corr = np.zeros((3 * size, 3 * size))
    for block, smallest in enumerate((0.5, 2e-12 * largest, 0.5e-12 * largest)):
        span = slice(block * size, (block + 1) * size)
        corr[span, span] = _equicorrelation(size, smallest)
    test = test_class.from_corr(corr, 100)
    healthy, just_above, just_below = ([4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3] for b in range(3))
    seen = _eigenvalue_checks(monkeypatch)

    def query(*rows):
        rows = np.array(rows)
        return test.statistic_pvalues(rows[:, 0], rows[:, 1], rows[:, 2:])

    query(healthy, just_above, healthy)
    assert [len(stack) for stack in seen] == [1]
    for rows in [(just_below,), (healthy, just_below), (just_below, healthy, just_above)]:
        with pytest.raises(ValueError, match="singular"):
            query(*rows)
    with pytest.raises(ValueError, match="singular"):
        test.statistic_pvalue(just_below[0], just_below[1], just_below[2:])


def test_guard_decides_by_eigenvalues_whatever_the_inversion_returns(monkeypatch):
    # An exactly singular stack can make np.linalg.inv raise (an exactly zero pivot) or return the
    # huge inverse of a nearby nonsingular matrix, depending on the BLAS. Either way the guard
    # raises the singular ValueError; and when the inversion raises on a stack the eigenvalues
    # accept, the LinAlgError propagates.
    healthy = _equicorrelation(4, 0.5)
    singular = np.stack([healthy, _equicorrelation(4, 1e-15)])
    exact_inv = np.linalg.inv

    def raising_inv(a):
        raise np.linalg.LinAlgError("Singular matrix")

    monkeypatch.setattr(np.linalg, "inv", raising_inv)
    with pytest.raises(ValueError, match="singular") as info:
        ci._invert_nonsingular(singular)
    assert type(info.value) is ci.SingularCorrelationError
    with pytest.raises(np.linalg.LinAlgError):
        ci._invert_nonsingular(healthy[None])

    monkeypatch.setattr(np.linalg, "inv", lambda a: exact_inv(a + 1e-14 * np.eye(a.shape[-1])))
    with pytest.raises(ValueError, match="singular"):
        ci._invert_nonsingular(singular)


# ---- the inverse-free partial correlations -----------------------------------------------


def _scm_queries(size: int, n: int, seed: int, d: int = 30):
    """``n`` canonical queries of ``size`` conditioners over ``d`` columns: ``(lo, hi, conds)``."""
    rng = np.random.default_rng(seed)
    rows = np.array([rng.permutation(d)[: size + 2] for _ in range(n)])
    lo, hi = np.minimum(rows[:, 0], rows[:, 1]), np.maximum(rows[:, 0], rows[:, 1])
    return lo, hi, np.sort(rows[:, 2:], axis=1)


@pytest.fixture(scope="module")
def scm_columns():
    return andrey.data.sample_scm(graph="erdos_renyi", d=30, n=800, seed=3, density=4.0).data


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [2, 3, 4, 6, 9])
def test_inverse_free_partial_correlations_match_the_inverse_within_rounding(
    test_class, size, scm_columns
):
    # The second-order recursion and the Cholesky factor give the partial correlation the inverse
    # gives, to rounding: the settled blocks of well-conditioned data have an inverse of 2-norm
    # below 1e3, so the difference stays within about 1e3 times the unit roundoff. No decision at
    # the usual levels changes.
    test = test_class(scm_columns)
    lo, hi, conds = _scm_queries(size, 3000, size)
    r, p = test._canonical_statistic_pvalues(lo, hi, conds)
    var = np.column_stack([lo, hi, conds])
    inv = np.linalg.inv(test._corr[var[:, :, None], var[:, None, :]])
    want = np.clip(
        -inv[:, 0, 1] / np.sqrt(np.abs(inv[:, 0, 0] * inv[:, 1, 1])), -ci.ONE_MINUS_EPS, 1.0
    )
    assert np.abs(r - want).max() < 1e-12
    want_p = np.asarray(test._pvalue(want, test._degrees_of_freedom(size)))
    assert np.abs(p - want_p).max() < 1e-10
    for alpha in (0.01, 0.05, 0.1):
        assert ((p > alpha) == (want_p > alpha)).all()


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [2, 3, 5])
def test_every_path_and_every_cut_returns_the_same_bits(test_class, size, scm_columns, monkeypatch):
    # One query has one answer: alone, in a stack of any size, or in any batch, whichever side of
    # the row loop's limit the stack falls, and whether or not NumPy's private Cholesky gufunc
    # serves the factors.
    test = test_class(scm_columns)
    lo, hi, conds = _scm_queries(size, 70, 10 + size)
    r, p = test._canonical_statistic_pvalues(lo, hi, conds)
    for rows in (1, 2, ci.SECOND_ORDER_LOOP_ROWS, ci.SECOND_ORDER_LOOP_ROWS + 1, 33):
        for start in range(0, 70, rows):
            cut = slice(start, start + rows)
            got_r, got_p = test._canonical_statistic_pvalues(lo[cut], hi[cut], conds[cut])
            np.testing.assert_array_equal(got_r, r[cut])
            np.testing.assert_array_equal(got_p, p[cut])
    for i in range(0, 70, 3):
        assert test.statistic_pvalue(lo[i], hi[i], conds[i].tolist()) == (r[i], p[i])
    np.testing.assert_array_equal(test.statistic_pvalues(hi, lo, conds[:, ::-1])[1], p)
    sets = [c for c in conds.tolist() if 0 not in c and 1 not in c]
    assert len(sets) > 20
    pair = test.batched_call(0, 1, sets)
    assert pair == [test(0, 1, c) for c in sets]
    np.testing.assert_array_equal(
        pair,
        test._canonical_pvalues(np.zeros(len(sets), int), np.ones(len(sets), int), np.array(sets)),
    )
    monkeypatch.setattr(ci, "_CHOLESKY_LO", None)
    for rows in (1, 70):
        for start in range(0, 70, rows):
            cut = slice(start, start + rows)
            np.testing.assert_array_equal(
                test._canonical_statistic_pvalues(lo[cut], hi[cut], conds[cut])[0], r[cut]
            )


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [2, 3, 4])
def test_a_block_the_certificates_reject_takes_the_inverse_whatever_its_neighbors(test_class, size):
    # Three diagonal blocks of a correlation matrix: healthy, one whose smallest eigenvalue lies
    # between the eigenvalue threshold and the certificates' (accepted by the guard, but settled by
    # neither the recursion nor the Cholesky factor), and healthy again. The rejected block's
    # partial correlation is the inverse's bits, on the scalar path and in any stack, and a healthy
    # block's bits do not depend on whether a rejected one is in its stack.
    k = size + 2
    corr = np.zeros((3 * k, 3 * k))
    for block, smallest in enumerate((0.5, 1e-10, 0.4)):
        corr[block * k : (block + 1) * k, block * k : (block + 1) * k] = _equicorrelation(
            k, smallest
        )
    test = test_class.from_corr(corr, 200)
    queries = [[b * k + j for j in range(k)] for b in range(3)]
    rows = np.array(queries)
    x, y, conditions = rows[:, 0], rows[:, 1], rows[:, 2:]
    r, p = test.statistic_pvalues(x, y, conditions)
    for i, query in enumerate(queries):
        alone = test.statistic_pvalues(x[i : i + 1], y[i : i + 1], conditions[i : i + 1])
        assert (alone[0][0], alone[1][0]) == (r[i], p[i])
        assert test.statistic_pvalue(query[0], query[1], query[2:]) == (r[i], p[i])
    inv = np.linalg.inv(corr[np.ix_(queries[1], queries[1])])
    want = -inv[0, 1] / math.sqrt(abs(inv[0, 0] * inv[1, 1]))
    assert r[1] == np.clip(want, -ci.ONE_MINUS_EPS, ci.ONE_MINUS_EPS)
    for i in (0, 2):
        assert r[i] == _partial_correlation_reference(corr, *queries[i][:2], queries[i][2:])


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [2, 3])
@pytest.mark.parametrize("smallest", [1e-3, 1e-6, 1e-8, 1e-10, 1e-12, 1e-13])
def test_singular_decisions_are_the_eigenvalues_on_every_path(test_class, size, smallest):
    # The recursion and the Cholesky factor settle only blocks the eigenvalue test accepts, so a
    # block raises exactly when its smallest eigenvalue is at most 1e-12 of its largest -- on the
    # scalar path, alone in a stack, and next to healthy blocks -- as it did with the inverse.
    k = size + 2
    corr = np.zeros((2 * k, 2 * k))
    corr[:k, :k] = _equicorrelation(k, 0.5)
    corr[k:, k:] = _equicorrelation(k, smallest)
    test = test_class.from_corr(corr, 200)
    healthy, edge = list(range(k)), list(range(k, 2 * k))
    w = np.linalg.eigvalsh(corr[k:, k:])
    singular = w[0] <= w[-1] * 1e-12

    def stack(*queries):
        rows = np.array(queries)
        return test.statistic_pvalues(rows[:, 0], rows[:, 1], rows[:, 2:])

    for queries in ([edge], [healthy, edge], [edge, healthy, healthy]):
        if singular:
            with pytest.raises(ci.SingularCorrelationError):
                stack(*queries)
        else:
            stack(*queries)
    if singular:
        with pytest.raises(ci.SingularCorrelationError):
            test.statistic_pvalue(edge[0], edge[1], edge[2:])
    else:
        test.statistic_pvalue(edge[0], edge[1], edge[2:])
    stack(healthy, healthy)


def _decision_by_eigenvalues(block: np.ndarray) -> bool:
    """Whether the eigenvalue test finds ``block`` singular: its smallest eigenvalue is at most
    ``SINGULAR_RTOL`` times its largest."""
    w = np.linalg.eigvalsh(block)
    return bool(w[0] <= w[-1] * ci.SINGULAR_RTOL)


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [3, 4, 6, 30, 31])
@pytest.mark.parametrize(
    "smallest", [1e-3, 1e-8, 1e-10, 3e-11, 1e-11, 3e-12, 1e-12, 5e-13, 2e-13, 1e-13, 1e-14, 1e-16]
)
def test_the_certificates_never_move_a_singular_decision_from_the_eigenvalues(
    test_class, size, smallest
):
    # Sweeps the smallest eigenvalue across the three shifts of the factor (the bound's, the pass
    # certificate's and the singular certificate's) for blocks of three or more conditioners, and
    # asks the scalar path, the stack alone, and the stack beside healthy blocks for the same
    # decision as the eigenvalue test, with the error of the inverse path.
    k = size + 2
    corr = np.zeros((2 * k, 2 * k))
    corr[:k, :k] = _equicorrelation(k, 0.5)
    corr[k:, k:] = _equicorrelation(k, smallest)
    test = test_class.from_corr(corr, 400)
    healthy, edge = list(range(k)), list(range(k, 2 * k))
    singular = _decision_by_eigenvalues(corr[k:, k:])
    refused = None
    if singular:
        with pytest.raises(ci.SingularCorrelationError) as reference:
            test._invert(corr[np.ix_(edge, edge)][None])
        refused = reference.value

    def stack(*queries):
        rows = np.array(queries)
        return test.statistic_pvalues(rows[:, 0], rows[:, 1], rows[:, 2:])

    for call in (
        lambda: stack(edge),
        lambda: stack(healthy, edge),
        lambda: stack(edge, healthy, healthy),
        lambda: test.statistic_pvalue(edge[0], edge[1], edge[2:]),
    ):
        if singular:
            with pytest.raises(ci.SingularCorrelationError) as info:
                call()
            assert str(info.value) == str(refused)
            assert getattr(info.value, "groups", None) == getattr(refused, "groups", None)
        else:
            assert np.isfinite(np.asarray(call()[0])).all()
    assert np.isfinite(stack(healthy, healthy)[0]).all()


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("size", [3, 5])
def test_a_block_with_a_missing_correlation_gets_what_the_inverse_path_gives(test_class, size):
    # A NaN fails every shifted factor, as a singular block does, but it is not certified singular:
    # the block is left to the inverse and the eigenvalue test, which either way raise or return
    # what they did before the factor (here, on every path, the same as a stack of the inverse).
    k = size + 2
    corr = _equicorrelation(k, 0.5)
    corr[0, 2] = corr[2, 0] = np.nan
    test = test_class.from_corr(corr, 400)
    query = list(range(k))
    reference = _inverted_or_error(ci._invert_nonsingular, corr[None])
    for call in (
        lambda: test.statistic_pvalue(query[0], query[1], query[2:]),
        lambda: test.statistic_pvalues(
            np.array([query[0]]), np.array([query[1]]), np.array([query[2:]])
        ),
    ):
        try:
            got = call()
        except (ValueError, np.linalg.LinAlgError) as error:
            assert isinstance(reference, tuple)
            assert isinstance(error, reference[0])
        else:
            assert not isinstance(reference, tuple)
            assert np.isnan(np.asarray(got[0])).all()


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
def test_a_block_that_is_not_a_correlation_matrix_is_left_to_the_eigenvalue_test(test_class):
    # The singular certificate needs a largest eigenvalue of at least 1, as a diagonal of 1 gives.
    # A matrix scaled to a diagonal of 1e-3 and a smallest eigenvalue of 1e-14 of it is singular
    # by the eigenvalue test on every path, and one scaled to 1e-3 with a smallest eigenvalue of
    # 1e-10 of it is not, though both fail the shifted factor of 1e-13.
    k = 5
    for scaled, smallest in ((1e-3, 1e-14), (1e-3, 1e-10)):
        corr = scaled * _equicorrelation(k, smallest)
        test = test_class.from_corr(corr, 400)
        singular = _decision_by_eigenvalues(corr)
        for call in (
            lambda: test.statistic_pvalue(0, 1, (2, 3, 4)),
            lambda: test.statistic_pvalues(
                np.array([0, 0]), np.array([1, 1]), np.array([[2, 3, 4]] * 2)
            ),
        ):
            if singular:
                with pytest.raises(ci.SingularCorrelationError):
                    call()
            else:
                call()


def test_the_public_cholesky_route_gives_the_gufunc_its_bits(monkeypatch):
    # The factors of a stack in which a matrix is not positive definite: NaN for that matrix alone,
    # on either route, and the other matrices' factors are the same bits as when they are alone.
    gufunc = ci._private_cholesky()
    rng = np.random.default_rng(0)
    good = [np.cov(rng.standard_normal((30, k)), rowvar=False) for k in (4, 4, 4)]
    stack = np.stack(
        [
            good[0],
            np.array([[1.0, 2.0], [2.0, 1.0]]).repeat(2, 0).repeat(2, 1) - 3 * np.eye(4),
            good[2],
        ]
    )
    want = np.stack(
        [np.linalg.cholesky(good[0]), np.full((4, 4), np.nan), np.linalg.cholesky(good[2])]
    )
    with np.errstate(all="ignore"):
        for private in (gufunc, None):
            monkeypatch.setattr(ci, "_CHOLESKY_LO", private)
            np.testing.assert_array_equal(ci._cholesky_lower(stack), want)
            np.testing.assert_array_equal(ci._cholesky_lower(stack[0]), want[0])
            assert np.isnan(ci._cholesky_lower(stack[1])).all()


def _absolute_value_bound(inv: np.ndarray, limit: float) -> np.ndarray:
    """Which matrices of the stack the inverse bound leaves to the eigenvalue test, by the largest
    magnitude of each inverse read as the absolute value of its entries."""
    return ~(np.abs(inv).max(axis=(1, 2)) < limit)


def _absolute_value_invert(stack: np.ndarray) -> np.ndarray:
    """``_invert_nonsingular`` with the bound of :func:`_absolute_value_bound`."""
    try:
        inv = np.linalg.inv(stack)
    except np.linalg.LinAlgError:
        inv = None
    if inv is None:
        ci._raise_if_singular(stack)
        return np.linalg.inv(stack)
    size = stack.shape[-1]
    limit = 1.0 / (ci.BOUND_MARGIN * ci.SINGULAR_RTOL * size * size)
    unsettled = _absolute_value_bound(inv, limit)
    if unsettled.any():
        ci._raise_if_singular(stack[unsettled])
    return inv


def _crafted_inverses(size: int, limit: float) -> np.ndarray:
    """A stack of ``(size, size)`` matrices of small entries and one entry that is NaN, infinite,
    a zero of either sign, at the limit, one step either side of it, or huge, of either sign,
    placed in each corner, and elsewhere. The other entries are all positive, all negative, or of
    both signs."""
    below, above = np.nextafter(limit, 0.0), np.nextafter(limit, np.inf)
    values = [limit, below, above, 3.0 * limit, 1e300, 0.0, np.nan, np.inf]
    values += [-value for value in values[:-2]] + [-np.inf, -0.0]
    places = [(0, 0), (0, size - 1), (size - 1, 0), (size - 1, size - 1), (1, 2), (size // 2, 1)]
    rng = np.random.default_rng(size)
    stack = []
    for value in values:
        for i, j in places:
            for others in (
                np.full((size, size), 0.1 * limit),
                np.full((size, size), -0.1 * limit),
                rng.uniform(-0.5, 0.5, (size, size)) * limit,
            ):
                matrix = others.copy()
                matrix[i, j] = value
                stack.append(matrix)
    return np.array(stack)


@pytest.mark.parametrize("size", [3, 4, 5, 9, 14])
def test_the_inverse_bound_leaves_the_rows_the_absolute_value_bound_leaves(size):
    # The bound settles a matrix by the larger of the maximum and the negated minimum of its
    # inverse. It must leave a matrix to the eigenvalue test under the same condition as the
    # largest absolute value does: an entry at the limit or beyond it, of either sign, and a NaN
    # or an infinity anywhere; a zero of either sign and an entry one step inside the limit settle
    # it.
    limit = 1.0 / (ci.BOUND_MARGIN * ci.SINGULAR_RTOL * size * size)
    crafted = _crafted_inverses(size, limit)
    rng = np.random.default_rng(size)
    random = rng.standard_normal((400, size, size)) * 10.0 ** rng.integers(-3, 12, (400, 1, 1))
    holes = rng.random(random.shape)
    random[holes < 0.002] = np.nan
    random[(holes > 0.002) & (holes < 0.004)] = np.inf
    random[(holes > 0.004) & (holes < 0.006)] = -np.inf
    random[(holes > 0.006) & (holes < 0.008)] = -0.0
    for inv in (crafted, random, crafted[:1], random[:1]):
        np.testing.assert_array_equal(ci._unsettled(inv, limit), _absolute_value_bound(inv, limit))
    unsettled = ci._unsettled(crafted, limit)
    assert unsettled.any() and not unsettled.all()


def _healthy_and_singular_stacks() -> list[np.ndarray]:
    """Stacks of correlation submatrices of sizes 2 to 14 of data whose column 7 combines columns 3
    and 5 up to noise of relative size 1e-1 down to none, and whose column 11 copies column 2 when
    there is none. Each stack holds random sets of columns and sets that hold the combining columns,
    and is followed by its first matrix alone; an empty stack follows the data. Further stacks come
    from data with fewer rows than columns.
    """
    rng = np.random.default_rng(11)
    stacks = []
    for noise in (None, 1e-1, 1e-4, 1e-5, 1e-6, 1e-9, 1e-12, 0.0):
        X = rng.standard_normal((300, 16))
        if noise is not None:
            combined = X[:, 3] + 2.0 * X[:, 5]
            X[:, 7] = combined + noise * np.std(combined) * rng.standard_normal(300)
        if noise == 0.0:
            X[:, 11] = 3.0 * X[:, 2] + 1.0
        corr = np.corrcoef(X, rowvar=False)
        for size in (2, 3, 4, 5, 8, 14):
            index = [rng.permutation(16)[:size] for _ in range(40)]
            if size >= 3:
                others = [c for c in range(16) if c not in (3, 5, 7)]
                index += [[3, 5, 7, *rng.permutation(others)[: size - 3]] for _ in range(4)]
            index = np.array(index)
            stacks.append(corr[index[:, :, None], index[:, None, :]])
            stacks.append(stacks[-1][:1])
        stacks.append(np.empty((0, 4, 4)))
    fewer = np.corrcoef(rng.standard_normal((6, 10)), rowvar=False)
    for size in (3, 5, 6, 7, 9):
        index = np.array([rng.permutation(10)[:size] for _ in range(30)])
        stacks.append(fewer[index[:, :, None], index[:, None, :]])
    return stacks


def _inverted_or_error(invert, stack):
    """The inverse of ``stack`` by ``invert``, or the type and message of what it raises."""
    try:
        return invert(stack)
    except (ValueError, np.linalg.LinAlgError) as error:
        return type(error), str(error)


def test_the_guard_returns_and_raises_as_the_absolute_value_bound_did(monkeypatch):
    # Every stack gives the same bits, or the same error, and hands the same rows to the
    # eigenvalue test, as the guard did when it read the largest absolute value of the inverse.
    outcomes = set()
    for stack in _healthy_and_singular_stacks():
        handed = _eigenvalue_checks(monkeypatch)
        got = _inverted_or_error(ci._invert_nonsingular, stack)
        got_handed, handed[:] = list(handed), []
        want = _inverted_or_error(_absolute_value_invert, stack)
        assert len(handed) == len(got_handed)
        for a, b in zip(handed, got_handed, strict=True):
            np.testing.assert_array_equal(a, b)
        if isinstance(got, tuple):
            assert got == want
        else:
            assert got.tobytes() == want.tobytes()
        outcomes.add((isinstance(got, tuple), bool(got_handed)))
    # settled by the bound alone; handed to the eigenvalues and accepted; handed and rejected
    assert outcomes == {(False, False), (False, True), (True, True)}


def _near_collinear_corr(kind: str, columns: int = 9) -> np.ndarray:
    """The sample correlation of ``columns`` series whose pairs are mostly highly correlated (double
    random walks), or of independent columns."""
    noise = np.random.default_rng(5).standard_normal((300, columns))
    series = np.cumsum(np.cumsum(noise, axis=0), axis=0) if kind == "walk" else noise
    return np.corrcoef(series, rowvar=False)


def _every_second_order_query(columns: int) -> np.ndarray:
    """Every ``[x, y, s1, s2]`` of distinct columns with ``x < y`` and ``s1 < s2``."""
    rows = [
        [x, y, s1, s2]
        for x, y in combinations(range(columns), 2)
        for s1, s2 in combinations([c for c in range(columns) if c not in (x, y)], 2)
    ]
    return np.array(rows)


@pytest.mark.parametrize("kind", ["walk", "independent"])
@pytest.mark.parametrize("loop_rows", [0, ci.SECOND_ORDER_LOOP_ROWS, 10**6])
def test_the_closed_form_screens_settle_what_the_bound_settles(kind, loop_rows, monkeypatch):
    # The screens of the second-order closed form (the floor on 1 - r12^2 and the reach of the
    # bound from r12, r_x1 and r_y1) only skip blocks the bound would not settle: whichever way a
    # stack is cut into the candidates it computes one at a time and those it computes together,
    # each block settles exactly when the plain-float restatement of the bound says, with its bits.
    monkeypatch.setattr(ci, "SECOND_ORDER_LOOP_ROWS", loop_rows)
    corr = _near_collinear_corr(kind)
    rows = _every_second_order_query(len(corr))
    lo, hi, s1, s2 = rows.T
    r, settled = ci._second_order(corr, lo, hi, s1, s2)
    for i, row in enumerate(rows.tolist()):
        want = _second_order_reference(corr, *row)
        assert settled[i] == (want is not None)
        assert ci._second_order_float(corr, *row) == want
        if want is not None:
            assert r[i] == want
    assert settled.all() if kind == "independent" else 0 < settled.sum() < len(rows) / 2


def test_a_stack_of_two_conditioners_is_certified_row_by_row(monkeypatch):
    # Blocks of a correlation matrix with a smallest eigenvalue of 1e-10 (past the closed form's
    # reach, accepted by the eigenvalue test and above its pass certificate) are inverted without
    # the eigenvalue test; one at 3e-12 is handed to it, alone and whatever the stack around it.
    k = 4
    corr = np.zeros((3 * k, 3 * k))
    for block, smallest in enumerate((0.5, 1e-10, 3e-12)):
        corr[block * k : (block + 1) * k, block * k : (block + 1) * k] = _equicorrelation(
            k, smallest
        )
    test = FisherZ.from_corr(corr, 200)
    healthy, certified, handed = ([b * k + j for j in range(k)] for b in range(3))
    seen = _eigenvalue_checks(monkeypatch)

    def stack(*queries):
        rows = np.array(queries)
        return test.statistic_pvalues(rows[:, 0], rows[:, 1], rows[:, 2:])

    for rows in (1, 2, ci.SECOND_ORDER_LOOP_ROWS, ci.SECOND_ORDER_LOOP_ROWS + 1, 60):
        stack(*([certified] * rows + [healthy]))
        assert seen == []
        stack(*([handed] * rows + [certified, healthy]))
        assert len(seen) == 1
        np.testing.assert_array_equal(
            seen.pop(), corr[np.ix_(handed, handed)][None].repeat(rows, 0)
        )


@pytest.mark.parametrize("test_class", PARTIAL_CORRELATION_TESTS)
@pytest.mark.parametrize("columns", [4, 5, 8])
def test_a_block_the_bound_rejects_is_inverted_once_and_checked_on_that_inverse(
    test_class, columns, monkeypatch
):
    # A submatrix just outside the inverse bound takes one inversion, and the eigenvalue test reads
    # that submatrix; a block inside the bound takes no eigenvalue test. Likewise for the one-query
    # calls of two conditioners, which neither the closed form nor a factor settles.
    limit = 1.0 / (ci.BOUND_MARGIN * ci.SINGULAR_RTOL * columns * columns)
    edge = 1.0 / (columns * limit)
    seen = _eigenvalue_checks(monkeypatch)
    inversions = []
    invert = np.linalg.inv
    monkeypatch.setattr(np.linalg, "inv", lambda a: inversions.append(a.shape) or invert(a))
    for scale, handed in ((1.1, 0), (0.9, 1)):
        corr = _equicorrelation(columns, scale * edge)
        test = test_class.from_corr(corr, 100)
        calls = [lambda: test._invert_one(corr)]
        if columns == 4:
            calls += [
                lambda: test.statistic_pvalue(0, 1, [2, 3]),
                lambda: test.statistic_pvalues(np.array([0]), np.array([1]), np.array([[2, 3]])),
            ]
        for call in calls:
            seen.clear()
            inversions.clear()
            call()
            assert len(seen) == handed
            assert len(inversions) == 1
        if handed:
            np.testing.assert_array_equal(seen[0], corr[None])


# ---- independently verifiable known value ------------------------------------------------


def test_empty_condition_set_is_marginal_pearson(data):
    # With no conditioning the partial correlation reduces to the marginal Pearson r of columns
    # x and y, so p = 2 * Phi(-sqrt(n - 3) * |arctanh(r)|). This closed form is computed
    # straight from np.corrcoef and np.arctanh, independent of the test's internal inversion path.
    n = data.shape[0]
    for x, y in [(0, 1), (2, 5), (3, 4)]:
        r = np.corrcoef(data[:, x], data[:, y])[0, 1]
        expected = 2.0 * ndtr(-np.sqrt(n - 3) * abs(np.arctanh(r)))
        assert FisherZ(data)(x, y) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("condition_set", [(), (2,), (2, 3), (2, 3, 4)])
def test_statistic_is_the_residual_correlation_and_the_p_value_is_the_call(data, condition_set):
    # Each closed form (|S| = 0, 1) and the inversion path (|S| >= 2) gives the correlation of the
    # least-squares residuals of x and y on the conditioning columns, and the p-value of a call.
    test = FisherZ(data)
    design = np.column_stack([np.ones(len(data)), data[:, list(condition_set)]])
    residuals = [data[:, k] - design @ np.linalg.lstsq(design, data[:, k])[0] for k in (0, 5)]
    r, p = test.statistic_pvalue(5, 0, condition_set)
    assert r == pytest.approx(np.corrcoef(*residuals)[0, 1], abs=1e-12)
    assert p == test(0, 5, condition_set)


def test_independent_columns_give_large_p_dependent_give_small_p():
    # A strong linear dependence drives the p-value toward 0 (reject independence); an unrelated
    # column pair leaves it well above any usual threshold. Directional sanity.
    rng = np.random.default_rng(7)
    z = rng.standard_normal(500)
    dependent = np.column_stack([z, z + 0.01 * rng.standard_normal(500)])
    independent = rng.standard_normal((500, 2))
    assert FisherZ(dependent)(0, 1) < 1e-6
    assert FisherZ(independent)(0, 1) > 0.05


# ---- inline baseline -----------------------------------------------------------------------

# Fixed seed-3 standard-normal sample, shape (200, 6). Values captured from the current numpy-path
# outputs and cross-checked against the closed-form marginal test above; they pin the p-values so a
# regression is caught with no reference implementation on the path.
_BASELINE = {
    (1, 3, ()): 0.21578957156142087,
    (0, 1, (2, 3)): 0.32926308886248035,
    (2, 5, (0, 1, 3)): 0.2732338572135704,
}


def test_matches_inline_baseline(data):
    test = FisherZ(data)
    for (x, y, cond), expected in _BASELINE.items():
        assert test(x, y, cond) == pytest.approx(expected, abs=1e-12)


# ---- Student-t test -------------------------------------------------------------------------


def _residual_correlation(data, x, y, condition_set):
    """Correlation of the least-squares residuals of columns ``x`` and ``y`` on the conditions."""
    design = np.column_stack([np.ones(len(data)), data[:, list(condition_set)]])
    residuals = [data[:, k] - design @ np.linalg.lstsq(design, data[:, k])[0] for k in (x, y)]
    return np.corrcoef(*residuals)[0, 1]


@pytest.mark.parametrize(
    ("x", "y", "condition_set"),
    [(0, 1, ()), (2, 5, ()), (1, 4, (2,)), (5, 0, (3,)), (0, 1, (2, 3)), (4, 2, (0, 1, 3))],
)
def test_student_t_p_value_is_the_t_tail_of_the_residual_correlation(data, x, y, condition_set):
    r = _residual_correlation(data, x, y, condition_set)
    df = len(data) - len(condition_set) - 2
    expected = 2 * stats.t.sf(abs(r * np.sqrt(df / (1 - r * r))), df)
    statistic, p = StudentT(data).statistic_pvalue(x, y, condition_set)
    assert statistic == pytest.approx(r, abs=1e-12)
    assert p == pytest.approx(expected, rel=1e-10)
    assert StudentT(data)(x, y, condition_set) == p


def test_student_t_fast_paths_are_the_t_tail_of_the_partial_correlation(data):
    test = StudentT(data)
    n, d = data.shape

    def expected(x, y, condition_set):
        r = _residual_correlation(data, x, y, condition_set)
        df = n - len(condition_set) - 2
        return 2 * stats.t.sf(abs(r * np.sqrt(df / (1 - r * r))), df)

    sets = [(), (2,), (3,), (2, 3), (3, 4), (2, 3, 4)]
    np.testing.assert_allclose(
        test.batched_call(0, 1, sets), [expected(0, 1, s) for s in sets], rtol=1e-10
    )
    marginal = test.marginal_pvalues()
    first_order = test.first_order_pvalues(0, 5, [1, 2, 3, 4])
    for x, y in combinations(range(d), 2):
        assert marginal[x, y] == pytest.approx(expected(x, y, ()), rel=1e-10)
    np.testing.assert_allclose(
        first_order, [expected(0, 5, (z,)) for z in (1, 2, 3, 4)], rtol=1e-10
    )


def test_student_t_reports_the_statistic_fisher_z_reports(data):
    for x, y, condition_set in [(0, 1, ()), (1, 4, (2,)), (4, 2, (0, 1, 3))]:
        assert (
            StudentT(data).statistic_pvalue(x, y, condition_set)[0]
            == (FisherZ(data).statistic_pvalue(x, y, condition_set)[0])
        )


def test_student_t_p_value_is_independent_of_argument_order(data):
    test = StudentT(data)
    assert test(4, 1, (3, 2)) == test(1, 4, (2, 3, 3))


def test_student_t_needs_more_samples_than_conditions_plus_two():
    rng = np.random.default_rng(1)
    with pytest.raises(ValueError, match="degrees of freedom"):
        StudentT(rng.standard_normal((2, 4)))(0, 1)
    with pytest.raises(ValueError, match="degrees of freedom"):
        StudentT(rng.standard_normal((4, 4)))(0, 3, (1, 2))
    r, p = StudentT(rng.standard_normal((3, 4))).statistic_pvalue(0, 1)  # one degree of freedom
    assert abs(r) < 1 and 0 < p <= 1


def test_student_t_on_exactly_dependent_columns_gives_a_finite_tiny_p_value():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(50)
    for sign in (1.0, -1.0):
        r, p = StudentT(np.column_stack([x, sign * x, rng.standard_normal(50)])).statistic_pvalue(
            0, 1
        )
        assert abs(r) < 1 and np.isclose(abs(r), 1.0)
        assert 0 <= p < 1e-12


def test_student_t_shares_the_fisher_z_error_paths():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 0]
    with pytest.raises(ValueError, match="singular"):
        StudentT(X)(1, 2, (0, 4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        StudentT(np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]))
    with pytest.raises(AssertionError, match="condition_set"):
        StudentT(X)(0, 1, (0, 2))


def _latent_fork(rng, n, size):
    """Columns ``[x, y, *z]`` with ``x`` and ``y`` independent given the ``size`` columns ``z``."""
    z = rng.standard_normal((n, size))
    weights = rng.uniform(0.5, 1.0, (size, 2))
    x = z @ weights[:, 0] + rng.standard_normal(n)
    y = z @ weights[:, 1] + rng.standard_normal(n)
    return np.column_stack([x, y, z])


def test_normal_scores_p_values_do_not_change_under_increasing_transforms_of_columns():
    rng = np.random.default_rng(3)
    x = _latent_fork(rng, 150, 2)
    x[:, 1] += 0.4 * x[:, 0]
    transformed = np.column_stack([np.exp(x[:, 0]), x[:, 1] ** 3, 5.0 * x[:, 2] - 2.0, x[:, 3]])
    before, after = ci.NormalScores(x), ci.NormalScores(transformed)
    for a, b, cond in [(0, 1, ()), (0, 2, ()), (0, 1, (2,)), (0, 1, (2, 3)), (1, 3, (0, 2))]:
        assert after(a, b, cond) == before(a, b, cond)


def test_normal_scores_is_fisher_z_on_the_normal_scores_of_each_column():
    rng = np.random.default_rng(4)
    x = np.exp(_latent_fork(rng, 120, 2))
    x[:, 3] = np.round(x[:, 3])  # tied values share their average rank
    ranks = stats.rankdata(x, axis=0)
    scores = stats.norm.ppf(ranks / (len(x) + 1.0))
    for a, b, cond in [(0, 1, ()), (0, 1, (2,)), (0, 1, (2, 3))]:
        assert NormalScores(x)(a, b, cond) == pytest.approx(
            FisherZ(scores)(a, b, cond), rel=1e-12, abs=0
        )


def test_normal_scores_query_paths_return_the_scalar_p_values():
    rng = np.random.default_rng(5)
    x = np.exp(_latent_fork(rng, 200, 3))
    test = NormalScores(x)
    sets = [(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4), ()]
    assert test.batched_call(0, 1, sets) == [test(0, 1, s) for s in sets]


@pytest.mark.parametrize("size", [0, 2])
@pytest.mark.parametrize("transform", [np.exp, lambda v: v**3], ids=["exp", "cubic"])
def test_normal_scores_rejects_a_true_independence_at_about_the_level_on_monotone_marginals(
    size, transform
):
    rng = np.random.default_rng(6)
    n_data, n_rows, level = 400, 200, 0.05
    rejected = sum(
        ci.NormalScores(transform(_latent_fork(rng, n_rows, size)))(0, 1, tuple(range(2, 2 + size)))
        < level
        for _ in range(n_data)
    )
    # Four binomial standard deviations around the level.
    tolerance = 4 * np.sqrt(level * (1 - level) / n_data)
    assert abs(rejected / n_data - level) < tolerance


def test_normal_scores_finds_a_monotone_dependence_that_pearson_correlation_dilutes():
    rng = np.random.default_rng(7)
    latent = rng.standard_normal((300, 1))
    x = np.column_stack(
        [np.exp(3 * latent[:, 0]), np.exp(3 * (0.4 * latent[:, 0] + rng.standard_normal(300)))]
    )
    assert NormalScores(x)(0, 1) < 1e-4 < FisherZ(x)(0, 1)


def test_normal_scores_shares_the_fisher_z_error_paths():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    X[:, 4] = X[:, 0]
    with pytest.raises(ValueError, match="singular"):
        NormalScores(X)(1, 2, (0, 4))
    with pytest.raises(ValueError, match="NaN or Inf"):
        NormalScores(np.array([[1.0, np.nan], [2.0, 3.0], [4.0, 5.0]]))
    with pytest.raises(ValueError, match="2-D"):
        NormalScores(np.arange(5.0))
    with pytest.raises(ValueError, match="degrees of freedom"):
        NormalScores(X[:3])(0, 1, (2,))
