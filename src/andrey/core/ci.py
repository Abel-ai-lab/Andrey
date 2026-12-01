"""Conditional-independence test substrate: partial-correlation, chi-square, and mixed-data tests.

The constraint-based discovery family (PC / FCI / CDNOD) consumes a conditional-independence test
through the :class:`CITest` contract: an object constructed once over the data and called as
``test(x, y, condition_set)`` returning a p-value, where a larger p-value means more independent.

:class:`PartialCorrelationTest` is the base of the two partial-correlation tests. It precomputes
the sample correlation matrix once, then answers each query from the conditioned partial
correlation of columns ``x`` and ``y`` given ``condition_set``. Empty and single-element
conditioning sets -- the bulk of a constraint-based search -- use the closed-form (first-order)
partial correlation and need no matrix at all; a set of two takes the second-order closed form, and
larger sets the Cholesky factor of the correlation submatrix. A submatrix whose factor shows it well
conditioned is answered without the eigenvalue check (in a stack of sets of two, the factor of a
block the closed form leaves does the same), and one of three or more conditioners whose factor
shows it singular raises at once; any other goes to its inverse, which the eigenvalues check for
singularity. numpy float64 is the oracle. A query is canonicalized (``x``, ``y`` ordered, the
conditioning set sorted unique) so its p-value does not depend on argument order, and nothing is
memoized: a test object holds the correlation matrix and the sample size, whatever it is asked.
The scalar path, the batched path (:meth:`~PartialCorrelationTest.batched_call`), the all-pairs
and first-order closed forms, the many-query path
(:meth:`~PartialCorrelationTest.statistic_pvalues`), and the path for queries already canonical,
which the skeleton search and GFCI's separating-set search take, return the same p-values exactly.

The partial-correlation tests differ in how a partial correlation ``r`` and its degrees of freedom
become a p-value, and in the data they read. :class:`FisherZ` applies the normal distribution to
Fisher's z-transform of ``r``; :class:`StudentT` applies the Student-t distribution to
``t = r * sqrt(df / (1 - r**2))``. :class:`NormalScores` is :class:`FisherZ` on the normal scores of
each column, which makes it blind to monotone transformations of the columns.

:class:`ChiSquare` implements the Pearson chi-square and G-square tests on category codes: one
contingency table of ``x`` and ``y`` per observed configuration of the conditioning set, referred
to a chi-square law whose degrees of freedom are the statistic's mean under a shuffle of ``y``
within the configurations, so that sparse tables are not over-rejected. Its batched path,
all-pairs marginal path, and first-order path count many queries' tables together and return the
scalar p-values exactly.

:class:`DGTest` and :class:`CGTest` test mixed data, continuous and categorical columns marked by a
mask, by the likelihood ratio of the degenerate Gaussian and the conditional Gaussian models of
:mod:`andrey.core.mixed`. :class:`CGTest` has the same three many-query paths, fitting their
queries' sets together, with the scalar p-values exactly; :class:`DGTest` answers one query at a
time.

The registry at the end maps each ``indep_test`` name to a factory. The nonlinear tests live in
their own modules (KCI and RCoT in :mod:`andrey.core.ci_kernel`, CMIknn in
:mod:`andrey.core.ci_cmiknn`, GPDC in :mod:`andrey.core.ci_gpdc`, and GCM, wGCM, and PCM in
:mod:`andrey.core.ci_regression`) and are imported when first built. On data with ``NaN``,
:func:`make_indep_test` wraps the registered test in the test-wise deletion of
:mod:`andrey.core.ci_missing`, which answers each query on the rows observed in all of its columns.

References
----------
Spirtes, P., Glymour, C., and Scheines, R. (2000). Causation, Prediction, and Search, 2nd ed.
MIT Press.

Tsamardinos, I., Brown, L. E., and Aliferis, C. F. (2006). The max-min hill-climbing Bayesian
network structure learning algorithm. Machine Learning 65(1), 31-78.
https://doi.org/10.1007/s10994-006-6889-7

Tsamardinos, I., and Borboudakis, G. (2010). Permutation testing improves Bayesian network
learning. ECML PKDD 2010, Lecture Notes in Computer Science 6323, 322-337.
https://doi.org/10.1007/978-3-642-15939-8_21

Haldane, J. B. S. (1940). The mean and variance of chi-squared when used as a test of homogeneity,
when expectations are small. Biometrika 31(3-4), 346-355.

Andrews, B., Ramsey, J., and Cooper, G. F. (2018). Scoring Bayesian networks of mixed variables.
International Journal of Data Science and Analytics 6(1), 3-18.
https://doi.org/10.1007/s41060-017-0085-7

van der Waerden, B. L. (1952). Order tests for the two-sample problem and their power. Indagationes
Mathematicae 14, 453-458.

Liu, H., Lafferty, J., and Wasserman, L. (2009). The nonparanormal: semiparametric estimation of
high dimensional undirected graphs. Journal of Machine Learning Research 10, 2295-2328.

Harris, N., and Drton, M. (2013). PC algorithm for nonparanormal graphical models. Journal of
Machine Learning Research 14, 3365-3383.

Andrews, B., Ramsey, J., and Cooper, G. F. (2019). Learning high-dimensional directed acyclic
graphs with mixed data-types. Proceedings of Machine Learning Research 104, 4-21.
"""

from __future__ import annotations

import contextlib
import importlib
import math
from collections.abc import Callable, Generator, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache, partial
from typing import Any, NoReturn, Protocol, Self, cast, runtime_checkable

import numpy as np
import numpy.typing as npt
from scipy.linalg import get_lapack_funcs
from scipy.special import chdtrc, gammaln, ndtr, stdtr

from . import categorical, env, stats
from .categorical import BATCH_CELLS, DENSE_MIN, DENSE_ROWS
from .correlation import LazyCorrelation
from .mixed import ConditionalGaussian, DegenerateGaussian
from .score import copies_error, copies_message, copy_groups

__all__ = [
    "CITest",
    "FisherZ",
    "StudentT",
    "NormalScores",
    "register_indep_test",
    "available_indep_tests",
    "make_indep_test",
    "counting_tests",
    "count_tests",
]

# Partial correlations are clamped just inside (-1, 1) so Fisher's z-transform stays finite on
# deterministic or tiny-sample data.
ONE_MINUS_EPS = 1.0 - np.finfo(np.float64).eps

# A correlation submatrix is singular when its smallest eigenvalue is at most this fraction of its
# largest.
SINGULAR_RTOL = 1e-12
# How far the inverse bound in _invert_nonsingular stays above that threshold; the factor absorbs
# the rounding of the computed inverse and of the eigenvalues.
BOUND_MARGIN = 1e4
# How far above that threshold the factor of a shifted block certifies it nonsingular, in place of
# the eigenvalues, where the shift of BOUND_MARGIN rejects it (_cholesky_partial_correlations): a
# smaller margin than the bound's, since the rounding of a factor is far below the threshold.
NONSINGULAR_MARGIN = 10.0
# The shift, in units of SINGULAR_RTOL, of the factor whose failure certifies a block singular: a
# block of a unit diagonal has a largest eigenvalue of at least 1, so a smallest eigenvalue below
# this much of SINGULAR_RTOL is at most SINGULAR_RTOL times it. Used for blocks of at most
# SINGULAR_FACTOR_MAX columns, where the rounding of the factor, about k^2 times the machine
# epsilon, stays under half of the threshold.
SINGULAR_MARGIN = 0.1
SINGULAR_FACTOR_MAX = 32
# The message of the error a correlation submatrix that is singular to working precision raises.
SINGULAR_MESSAGE = "correlation matrix is singular; cannot run a partial-correlation test"
# The bound on the 2-norm of the inverse of a 4 x 4 block [x, y, s1, s2] below which the
# second-order closed form settles it as nonsingular: its smallest eigenvalue is then above 1e-3,
# orders above the threshold of the inverse bound, and the recursion loses at most about 1e-14 of
# the partial correlation to it.
SECOND_ORDER_LIMIT = 1e3
# A block whose conditioners [s1, s2] have 1 - r12^2 at most this is not settled by the closed form:
# the bound on the smallest eigenvalue of its Schur complement, det / trace, is at most 1 / 2, so
# the bound on its inverse, at least 5 g + 2 with g = 2 / (1 - r12^2), is above SECOND_ORDER_LIMIT.
SECOND_ORDER_FLOOR = 10.0 / SECOND_ORDER_LIMIT
# With ax = 1 - r_x1^2 and ay = 1 - r_y1^2, the variances of x and y given s1 bound the variances
# given s1 and s2, so det / trace is at most h = ax ay / (ax + ay) and the bound on the inverse is
# at least g + (1 + 2 g) / h, which needs r12, r_x1 and r_y1 only. A block at which that is not
# below this, SECOND_ORDER_LIMIT with a margin for rounding, is not settled.
SECOND_ORDER_REACH = SECOND_ORDER_LIMIT * (1.0 + 1e-9)
# The bound on the smallest eigenvalue of a settled block is at most each of its variances given s1
# and s2, and above 5 / SECOND_ORDER_LIMIT, since g is at least 2; a block with a variance at most
# half of that is not settled, and the scalar closed form stops there.
SECOND_ORDER_VARIANCE = 2.5 / SECOND_ORDER_LIMIT
# Stacks of at most this many conditioning sets of size 2 take the closed form one query at a time:
# up to about 30 queries the vector form's fixed cost per call is the larger.
SECOND_ORDER_LOOP_ROWS = 24
# The smallest number of candidates times the block size, len(ys) * (|S| + 2), that
# statistic_pvalues_given answers from one factor, unless ANDREY_SHARED_SCAN_MIN_WORK sets another.
# On one core the factor is slower than the per-query inversions below a work of about 64 and faster
# from 128 at every set size sampled (2 to 12).
MIN_SHARED_FACTOR_WORK = 128
# The most submatrix entries statistic_pvalues_given hands statistic_pvalues in one call when it
# does not factor, 8 MB of float64, so a large scan whose factor is declined runs in chunks.
FALLBACK_STACK_ENTRIES = 1 << 20
# The LAPACK Cholesky factor and triangular solve of statistic_pvalues_given, called directly: on
# the small scans it serves, the checks of scipy.linalg's wrappers would take most of the time.
_POTRF, _TRTRS = get_lapack_funcs(("potrf", "trtrs"), (np.empty((1, 1)),))


@dataclass(slots=True)
class CountedTests:
    """The running count of a :func:`counting_tests` block: ``n`` tests evaluated so far."""

    n: int = 0

    def add(self, k: int) -> None:
        """Add ``k`` tests evaluated elsewhere, such as the count a worker process returns."""
        self.n += k


#: The count of the innermost :func:`counting_tests` block, or ``None`` outside every block.
_TESTS: ContextVar[CountedTests | None] = ContextVar("andrey_counting_tests", default=None)


@contextlib.contextmanager
def counting_tests() -> Generator[CountedTests]:
    """Count the conditional-independence tests evaluated inside the block.

    One test is one query, ``x`` and ``y`` given a conditioning set, whose p-value a test computes.
    A many-query call counts each of its queries, and a query a batch computes past the point where
    the search stops reading, such as the sets after the first separating one, counts too, except in
    the shrink step of the blanket learners, which asks the members it has not visited at once and
    counts only the answers it reads. A query answered from a kept answer, as the chi-square tests
    keep their marginal answers, counts nothing, and so does a search step that reuses a run made
    before. A test-wise deletion test counts each query once, as the test it runs on the query's
    rows counts it, and counts none it does not test, for too few rows or zero degrees of freedom:
    those count only in ``metadata["not_tested"]``. The shipped tests count themselves; a test added
    with :func:`register_indep_test` counts what it reports through :func:`count_tests`. When the
    block ends, its count is added to the enclosing block's, so a search run inside another counts
    in both. The count is the calling process's: tests run in another process reach it only through
    :meth:`CountedTests.add`.
    """
    counter = CountedTests()
    token = _TESTS.set(counter)
    try:
        yield counter
    finally:
        _TESTS.reset(token)
        outer = _TESTS.get()
        if outer is not None:
            outer.n += counter.n


def count_tests(k: int = 1) -> None:
    """Add ``k`` evaluated tests to the running :func:`counting_tests` count, if one is running."""
    counter = _TESTS.get()
    if counter is not None:
        counter.n += k


@dataclass(slots=True)
class KeptAnswers:
    """The queries of a :func:`kept_answers` block that a test answers from answers it keeps, as
    the chi-square tests keep their marginal ones: ``asked`` holds each such query's pair, the lower
    variable first, whether its answer was kept or computed, and ``computed`` counts those the
    block computed, as no earlier query had."""

    asked: set[tuple[int, int]] = field(default_factory=set)
    computed: int = 0


#: The record of the innermost :func:`kept_answers` block, or ``None`` outside every block.
_KEPT: ContextVar[KeptAnswers | None] = ContextVar("andrey_kept_answers", default=None)


@contextlib.contextmanager
def kept_answers() -> Generator[KeptAnswers]:
    """Record the queries asked inside the block that a test answers from answers it keeps.

    A test counts such a query once, the first time it computes it (:func:`counting_tests`), so a
    block's count depends on what was asked before it; ``tests.n - kept.computed`` does not, and a
    new test asked the same queries counts that plus ``len(kept.asked)``. When the block ends, its
    record is added to the enclosing block's.
    """
    record = KeptAnswers()
    token = _KEPT.set(record)
    try:
        yield record
    finally:
        _KEPT.reset(token)
        outer = _KEPT.get()
        if outer is not None:
            outer.asked |= record.asked
            outer.computed += record.computed


def _note_kept(lo: Iterable[int], hi: Iterable[int], computed: int) -> None:
    """Add the pairs ``(lo[i], hi[i])`` of queries answered from kept answers, ``computed`` of
    them computed, to the running :func:`kept_answers` record, if one is running."""
    record = _KEPT.get()
    if record is not None:
        record.asked.update(zip(lo, hi, strict=True))
        record.computed += computed


def _private_cholesky() -> Callable[..., np.ndarray] | None:
    """NumPy's lower Cholesky gufunc, which gives each matrix that is not positive definite a factor
    of NaN instead of raising for the whole stack, or ``None`` when this NumPy does not have one
    that does (:func:`_cholesky_lower` then takes the public ``np.linalg.cholesky``)."""
    try:
        from numpy.linalg import _umath_linalg

        gufunc = _umath_linalg.cholesky_lo
        probe = np.stack([np.eye(2), np.array([[1.0, 2.0], [2.0, 1.0]]), 2.0 * np.eye(2)])
        with np.errstate(invalid="ignore"):
            factors = gufunc(probe, signature="d->d")
        if (
            np.isnan(factors[1]).all()
            and np.array_equal(factors[0], np.linalg.cholesky(probe[0]))
            and np.array_equal(factors[2], np.linalg.cholesky(probe[2]))
        ):
            return gufunc
    except Exception:  # noqa: BLE001 - a private API: any failure means the public route
        pass
    return None


_CHOLESKY_LO = _private_cholesky()


class SingularCorrelationError(ValueError):
    """A ``[x, y, *S]`` correlation submatrix is singular to working precision.

    Its smallest eigenvalue is at most ``SINGULAR_RTOL`` times its largest, so its inverse cannot
    give the partial correlation. :meth:`PartialCorrelationTest.residual_statistic_pvalues` gives it
    from the data instead. When the data hold columns that repeat others up to scale and shift,
    ``groups`` holds them as :func:`~andrey.core.score.copy_groups` returns them, and the message
    gives :func:`~andrey.core.score.copies_message` of those groups as the cause; otherwise
    ``groups`` is empty.
    """

    groups: tuple[tuple[int, ...], ...] = ()


@runtime_checkable
class CITest(Protocol):
    """A conditional-independence test callable over fixed data.

    An implementer is constructed once over the data matrix and invoked per query as
    ``test(x, y, condition_set)``, returning the test's p-value for ``x`` independent of ``y`` given
    ``condition_set``. A larger p-value indicates more independence.
    """

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float: ...


class PartialCorrelationTest:
    """Base of the partial-correlation tests; a subclass maps ``(r, df)`` to a p-value.

    ``__init__`` records the sample size and computes the column correlation matrix once
    (:func:`~andrey.core.correlation.correlation_matrix`). With ``lazy``, it computes none up front:
    a row of the matrix is computed when a query first reads it and kept
    (:class:`~andrey.core.correlation.LazyCorrelation`), equal bit for bit to the row of the whole
    matrix, so every query answers as it does without ``lazy``. A query given ``S`` reads the rows
    of ``S`` and of one of ``x`` and ``y``, and a search that tests a target against many
    candidates reads the target's row, not theirs. The queries that read every pair
    (:meth:`marginal_pvalues`, :meth:`statistic_pvalues_given_rest`, :meth:`to_seed`) compute the
    whole matrix and keep it. A lazy test checks each row it computes
    for copied columns instead of the whole matrix up front: a computed row that shows a column
    repeating another up to scale and shift raises
    :class:`~andrey.core.score.CopiedColumnsError`; copies among columns whose rows are never
    computed do not raise. Rows are computed on NumPy: when the backend selection
    (:func:`~andrey.core.stats.corrcoef_device`) picks a GPU for the data, ``lazy`` is ignored and
    the whole matrix is computed there.
    Each call forms the partial correlation ``r`` of ``x`` and ``y`` given the conditioning set --
    directly (``|S| == 0``), by the first-order closed form (``|S| == 1``), by the second-order
    closed form (``|S| == 2``), or from the Cholesky factor of the ``[*S, x, y]`` correlation
    submatrix (``|S| >= 3``) -- clamps it just inside ``(-1, 1)``, and reports the subclass's
    p-value for ``r`` on ``n - |S| - k`` degrees of freedom. The ``|S| <= 1`` closed forms look at
    no submatrix, so on exactly-collinear columns they return a finite (near-1) partial correlation
    where a path that checks the submatrix would instead raise on a singular matrix. For ``|S| >=
    2`` the closed form and the factor each settle a submatrix only when it is far from singular
    (:func:`_second_order`, :func:`_cholesky_partial_correlations`); any other submatrix takes the
    inverse and its eigenvalue test, so it raises :class:`SingularCorrelationError` exactly when
    its smallest eigenvalue is at most ``SINGULAR_RTOL`` times its largest. Each query's partial
    correlation depends on its own submatrix only, not on the other queries of its call. The two
    forms agree with the inverse to rounding: about ``1e-14`` in the partial correlation of a
    well-conditioned submatrix.

    Queries are canonicalized (``x``, ``y`` ordered, ``condition_set`` sorted unique), so the
    p-value is independent of argument order. No query is memoized: the skeleton tests each
    conditioning set of a pair once, so retained results would grow with the number of subsets
    visited. Later queries are recomputed.

    The scalar path, :meth:`batched_call`, :meth:`statistic_pvalues`, :meth:`marginal_pvalues`,
    :meth:`first_order_pvalues`, and ``_canonical_pvalues``, which the skeleton search, GFCI's
    separating-set search, and :meth:`batched_call` call with queries canonical as built, use
    identical partial-correlation, clip, and p-value arithmetic. Their p-values match exactly, so
    repeated queries take the same ``p > alpha`` decision across call paths, including at the
    threshold. :meth:`statistic_pvalues_given_rest` and :meth:`statistic_pvalues_given`, which
    answer the blanket learners' scans from one inverse or one factor, agree with them up to
    rounding.
    """

    # The data's groups of copies, set by the first singular inversion.
    _copies: tuple[tuple[int, ...], ...]
    # The inverse of the whole correlation matrix, None when it is singular, set by the first
    # statistic_pvalues_given_rest call.
    _inverse: np.ndarray | None
    # The correlation matrix, or the rows computed so far while lazy; set by __init__ or from_corr.
    _corr: np.ndarray
    _lazy: LazyCorrelation | None = None

    def __init__(self, data: np.ndarray, *, lazy: bool = False) -> None:
        arr = stats.checked_matrix(data, "run a partial-correlation test")
        self._n: int = arr.shape[0]
        if lazy and stats.corrcoef_device(arr.size, record=False) == "numpy":
            self._lazy = LazyCorrelation(arr)
        else:
            self._corr = np.asarray(stats.corrcoef(arr, rowvar=False), dtype=np.float64)

    def _matrix(self) -> np.ndarray:
        """The whole correlation matrix; a lazy test computes it here, checked for copies, and
        keeps it, so later queries read it."""
        lazy = self._lazy
        if lazy is not None:
            self._corr = lazy.matrix()
            self._lazy = None
            self._copies = ()  # the whole matrix was checked: it shows no copy
        return self._corr

    def _still_lazy(self) -> LazyCorrelation | None:
        """The lazy correlation while some row is not computed, else ``None``: once every row is,
        the test keeps them as the whole matrix and reads it as a test built without ``lazy``."""
        lazy = self._lazy
        if lazy is not None and lazy.computed == lazy.d:
            self._matrix()
            return None
        return lazy

    def correlation_rows(self) -> int:
        """The number of rows of the correlation matrix computed so far: every row unless lazy."""
        lazy = self._lazy
        return np.atleast_2d(self._corr).shape[0] if lazy is None else lazy.computed

    def _degrees_of_freedom(self, size: int) -> int:
        """The degrees of freedom of a test given ``size`` conditioners; raises when unusable."""
        raise NotImplementedError

    @staticmethod
    def _pvalue(r: np.ndarray | float, df: int) -> np.ndarray | float:
        """The p-value of the clamped partial correlation(s) ``r`` on ``df`` degrees of freedom."""
        raise NotImplementedError

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the p-value for ``x`` independent of ``y`` given ``condition_set``.

        ``condition_set`` is canonicalized to sorted unique ints; ``x`` and ``y`` are ordered so the
        p-value is independent of argument order. A larger p-value means more independence.
        """
        return self.statistic_pvalue(x, y, condition_set)[1]

    def statistic_pvalue(
        self, x: int, y: int, condition_set: Iterable[int] = ()
    ) -> tuple[float, float]:
        """Return the partial correlation and p-value of ``x`` and ``y`` given ``condition_set``.

        The p-value is the one :meth:`__call__` returns. The partial correlation is clamped just
        inside ``(-1, 1)`` and is symmetric in ``x`` and ``y``.
        """
        x_int, y_int, cond = _canonical(x, y, condition_set)
        df = self._degrees_of_freedom(len(cond))
        r = self._partial_correlation(x_int, y_int, cond)
        p = float(self._pvalue(r, df))
        count_tests()
        return r, p

    def _partial_correlation(self, x_int: int, y_int: int, cond: list[int]) -> float:
        """Partial correlation of columns ``x_int`` and ``y_int`` given ``cond``, clamped.

        The arguments are canonical (see :func:`_canonical`). The result lies just inside
        ``(-1, 1)``.
        """
        if self._still_lazy() is not None:
            r = self._lazy_partial_correlation(x_int, y_int, cond)
            return (
                -ONE_MINUS_EPS if r < -ONE_MINUS_EPS else ONE_MINUS_EPS if r > ONE_MINUS_EPS else r
            )
        corr = self._corr
        if not cond:
            r = float(corr[x_int, y_int])  # marginal correlation; no inversion
        elif len(cond) == 1:  # first-order partial correlation, closed form
            z_idx = cond[0]
            rxy = float(corr[x_int, y_int])
            rxz = float(corr[x_int, z_idx])
            ryz = float(corr[y_int, z_idx])
            r = (rxy - rxz * ryz) / math.sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz))
        else:
            r = self._second_or_higher_order(x_int, y_int, cond)
        return -ONE_MINUS_EPS if r < -ONE_MINUS_EPS else ONE_MINUS_EPS if r > ONE_MINUS_EPS else r

    def _lazy_partial_correlation(self, x: int, y: int, cond: list[int]) -> float:
        """:meth:`_partial_correlation`, unclamped, from the rows of ``cond`` and of ``x`` or
        ``y``, with the same values and arithmetic."""
        lazy = cast("LazyCorrelation", self._lazy)
        if not cond:
            return lazy.entry(x, y)
        lazy.need(cond)
        if len(cond) == 1:
            z_idx = cond[0]
            rxy = lazy.entry(x, y)
            rxz = lazy.entry(x, z_idx)
            ryz = lazy.entry(y, z_idx)
            return (rxy - rxz * ryz) / math.sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz))
        return self._higher_order_of_block(lazy.square(x, y, cond))

    def _higher_order_of_block(self, block: np.ndarray) -> float:
        """:meth:`_second_or_higher_order` of the ``[x, y, *cond]`` submatrix ``block``, with the
        same bits: the second-order closed form for two conditioners, else the Cholesky factor of
        the ``[*cond, x, y]`` block, and the inverse for a block those do not settle."""
        size = block.shape[0] - 2
        if size == 2:
            closed = _second_order_float(block, 0, 1, 2, 3)
            if closed is not None:
                return closed
            certified = False
        else:
            order = np.array((*range(2, size + 2), 0, 1), dtype=np.intp)
            factored, certified, singular = _cholesky_partial_correlation(
                block[order[:, None], order]
            )
            if factored is not None:
                return factored
            if singular:
                self._raise_singular()
        inv = self._invert_one(block, certified)
        return -inv.item(0, 1) / math.sqrt(abs(inv.item(0, 0) * inv.item(1, 1)))

    def _second_or_higher_order(self, x_int: int, y_int: int, cond: list[int]) -> float:
        """The unclamped partial correlation of ``x_int`` and ``y_int`` given the two or more
        columns of ``cond``, with the bits of a stack of one: the second-order closed form for two
        columns, else the Cholesky factor of ``[*cond, x, y]``. A block those do not settle as
        nonsingular takes the inverse (:meth:`_invert_one`), without the eigenvalue test when a
        smaller shift of the factor certifies it nonsingular."""
        corr = self._corr
        if len(cond) == 2:
            closed = _second_order_float(corr, x_int, y_int, cond[0], cond[1])
            if closed is not None:
                return closed
            certified = False
        else:
            order = np.array((*cond, x_int, y_int), dtype=np.intp)
            factored, certified, singular = _cholesky_partial_correlation(
                corr[order[:, None], order]
            )
            if factored is not None:
                return factored
            if singular:
                self._raise_singular()
        var = np.array((x_int, y_int, *cond), dtype=np.intp)
        inv = self._invert_one(corr[var[:, None], var], certified)
        return -inv.item(0, 1) / math.sqrt(abs(inv.item(0, 0) * inv.item(1, 1)))

    def copies(self) -> tuple[tuple[int, ...], ...]:
        """The groups of data columns that repeat one another up to scale and shift.

        :func:`~andrey.core.score.copy_groups` of the test's correlation matrix, found once per
        test; a single column's correlation is a scalar and has none. A lazy test finds none: a
        row it computes that shows a copy raises :class:`~andrey.core.score.CopiedColumnsError`
        instead, and copies among columns whose rows it never computes are not looked for.
        """
        if self._lazy is not None:
            return ()
        if not hasattr(self, "_copies"):
            self._copies = copy_groups(np.atleast_2d(self._corr), self._n)
        return self._copies

    def _invert(self, stack: np.ndarray, certified: np.ndarray | None = None) -> np.ndarray:
        """:func:`_invert_nonsingular` of ``stack``, without the eigenvalue test for the rows
        ``certified`` marks; a singular error names the data's copies."""
        try:
            return _invert_nonsingular(stack, certified)
        except SingularCorrelationError as error:
            self._raise_singular(error)

    def _raise_singular(self, error: SingularCorrelationError | None = None) -> NoReturn:
        """Raise ``error``, the error of a singular submatrix, or a new one, naming the data's
        copies when it has any."""
        error = error or SingularCorrelationError(SINGULAR_MESSAGE)
        copies = self.copies()
        if not copies:
            raise error
        named = SingularCorrelationError(
            f"correlation matrix is singular because {copies_message(copies)}"
        )
        named.groups = copies
        raise named from error

    def _invert_one(self, matrix: np.ndarray, certified: bool = False) -> np.ndarray:
        """:meth:`_invert` of the one ``(k, k)`` submatrix ``matrix``, with the bits of a stack of
        one: the same ``np.linalg.inv`` call and the same bound as :func:`_invert_nonsingular`. A
        matrix the bound does not settle takes the eigenvalue test on its own inverse, unless
        ``certified`` says it passes that test; a matrix ``np.linalg.inv`` rejects takes
        :meth:`_invert`. The inverse serves a submatrix that the closed form and the Cholesky
        factor do not settle (:meth:`_second_or_higher_order`).
        """
        try:
            inv = np.linalg.inv(matrix)
        except np.linalg.LinAlgError:
            return self._invert(matrix[None])[0]
        size = matrix.shape[0]
        if not (certified or abs(inv).max() < 1.0 / (BOUND_MARGIN * SINGULAR_RTOL * size * size)):
            try:
                _raise_if_singular(matrix[None])
            except SingularCorrelationError as error:
                self._raise_singular(error)
        return inv

    def batched_call(self, x: int, y: int, condition_sets: Iterable[Iterable[int]]) -> list[float]:
        """Return p-values for one ``(x, y)`` pair over many conditioning sets.

        The result list matches the order of ``condition_sets``. Each set is canonicalized as in
        :meth:`__call__`; queries are grouped by set size so each size is evaluated in one
        vectorized shot, and the p-values match :meth:`__call__` exactly. A single-set
        batch takes the scalar path. Nothing is retained once the list is returned.

        A batch of sets of one size, such as an ``(N, m)`` int array, is sorted as one array instead
        of one set at a time and goes to ``_canonical_pvalues`` whole; a batch with mixed sizes, a
        repeated member, or ``x`` or ``y`` in a set takes the per-set path, which canonicalizes it
        or raises.
        """
        if not isinstance(condition_sets, np.ndarray):
            condition_sets = list(condition_sets)
        n = len(condition_sets)
        if n == 0:
            return []
        if n == 1:
            return [self(x, y, condition_sets[0])]

        x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
        try:
            same_size = np.sort(np.asarray(condition_sets, dtype=np.intp), axis=1)
        except (TypeError, ValueError):  # sets of mixed sizes, or members that are not numbers
            same_size = None
        if (
            same_size is not None
            and same_size.ndim == 2
            and not (same_size[:, 1:] == same_size[:, :-1]).any()
            and not ((same_size == x_int) | (same_size == y_int)).any()
        ):
            xs = np.full(n, x_int, dtype=np.intp)
            return self._canonical_pvalues(xs, np.full_like(xs, y_int), same_size).tolist()

        results: list[float | None] = [None] * n
        groups: dict[int, list[tuple[int, list[int]]]] = {}
        for i, condition_set in enumerate(condition_sets):
            cond = sorted(set(int(c) for c in condition_set))
            assert x_int not in cond and y_int not in cond, "x, y cannot be in condition_set."
            groups.setdefault(len(cond), []).append((i, cond))

        for members in groups.values():
            pvals = self._pvalues(x_int, y_int, [cond for _, cond in members])
            for (idx, _), p in zip(members, pvals):
                results[idx] = float(p)

        return cast("list[float]", results)

    def separating_prefix(
        self, x: int, y: int, condition_sets: Sequence[Iterable[int]], alpha: float
    ) -> list[float]:
        """Return the p-values of ``condition_sets``, in order, up to and including the first above
        ``alpha``: the answers a loop of scalar calls that stops at the first separating set gets.

        The sets are evaluated together (:func:`_separating_prefix`); each p-value equals
        :meth:`__call__`'s.
        """
        return _separating_prefix(self, x, y, condition_sets, alpha)

    def pvalues_until_separated(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray, alpha: float
    ) -> np.ndarray:
        """Return the p-values of the stacked queries of :meth:`statistic_pvalues`, in order, up to
        and including the first above ``alpha``: the answers a loop of scalar calls that stops at
        the first separating query gets.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
        :meth:`statistic_pvalues`. The queries are evaluated together, and those after the first
        separating one are computed and dropped. When the stacked call raises, or divides by zero,
        overflows, or makes an invalid value, where a scalar call raises or answers otherwise, the
        queries are tested one scalar call at a time, stopping at the first separating one, so an
        error surfaces only from a query that loop reaches. Each p-value equals :meth:`__call__`'s.
        """
        return _pvalues_until_separated(self, x, y, conditions, alpha)

    def _pvalues(self, x_int: int, y_int: int, conds: list[list[int]]) -> np.ndarray:
        """P-values for stacked queries on one pair sharing one conditioning-set size.

        ``conds`` are sorted-unique int lists of equal length.
        """
        size = len(conds[0])
        cond_array = np.asarray(conds, dtype=np.intp).reshape(len(conds), size)
        x = np.full(len(conds), x_int, dtype=np.intp)
        return self.statistic_pvalues(x, np.full_like(x, y_int), cond_array)[1]

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Partial correlations and p-values of many queries sharing one conditioning-set size.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array whose
        row ``i`` is the conditioning set of query ``i``: distinct columns that exclude ``x[i]``
        and ``y[i]``. Entry ``i`` of each result matches ``statistic_pvalue(x[i], y[i],
        conditions[i])`` exactly. Empty and single conditioners use the closed-form partial
        correlation; two conditioners use the second-order closed form; larger sets factor the
        ``(N, m + 2, m + 2)`` stack of correlation submatrices ``[*S, x, y]`` once. A submatrix
        neither shows to be well conditioned is inverted. Raises :class:`ValueError` when the
        degrees of freedom are unusable or any submatrix is singular.
        """
        x = np.asarray(x, dtype=np.intp)
        y = np.asarray(y, dtype=np.intp)
        lo, hi = np.minimum(x, y), np.maximum(x, y)
        conds = np.sort(np.asarray(conditions, dtype=np.intp), axis=1)
        return self._canonical_statistic_pvalues(lo, hi, conds)

    def _canonical_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> np.ndarray:
        """P-values of many canonical queries sharing one conditioning-set size.

        ``x`` and ``y`` are ``(N,)`` int arrays with ``x[i] < y[i]``, and ``conditions`` the
        ``(N, m)`` int array whose row ``i`` is sorted and distinct and excludes ``x[i]`` and
        ``y[i]``, as the skeleton searches build their queries. Nothing is reordered or checked;
        entry ``i`` matches ``self(x[i], y[i], conditions[i])`` exactly.
        """
        return self._canonical_statistic_pvalues(x, y, conditions)[1]

    def _canonical_statistic_pvalues(
        self, lo: np.ndarray, hi: np.ndarray, conds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`statistic_pvalues` of canonical queries, ``lo[i] < hi[i]`` and each row of
        ``conds`` sorted."""
        df = self._degrees_of_freedom(conds.shape[1])
        lazy = self._still_lazy()
        if lazy is None:
            corr = self._corr

            def pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                return corr[a, b]

            def given(a: np.ndarray, z: np.ndarray) -> np.ndarray:
                return corr[a, z]

            def stack(var: np.ndarray) -> np.ndarray:
                return corr[var[:, :, None], var[:, None, :]]
        else:
            lazy.load(np.unique(conds))
            lazy.cover(lo, hi)
            pair, stack = lazy.pairs, lazy.squares

            def given(a: np.ndarray, z: np.ndarray) -> np.ndarray:
                return lazy.read(z, a)  # the rows of the conditioning set are computed

        if conds.shape[1] == 0:
            r = pair(lo, hi)
        elif conds.shape[1] == 1:
            z_idx = conds[:, 0]
            rxz = given(lo, z_idx)
            ryz = given(hi, z_idx)
            r = (pair(lo, hi) - rxz * ryz) / np.sqrt((1.0 - rxz * rxz) * (1.0 - ryz * ryz))
        elif lazy is None:
            r = self._second_or_higher_order_stack(lo, hi, conds)
        else:
            var = np.empty((len(lo), 2 + conds.shape[1]), dtype=np.intp)
            var[:, 0] = lo
            var[:, 1] = hi
            var[:, 2:] = conds
            r = np.array([self._higher_order_of_block(block) for block in stack(var)])
        r = np.clip(r, -ONE_MINUS_EPS, ONE_MINUS_EPS)
        p = np.asarray(self._pvalue(r, df))
        count_tests(len(lo))
        return r, p

    def statistic_pvalues_given_rest(
        self, x: int, ys: Sequence[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Partial correlations and p-values of ``x`` and each of ``ys`` given every other column.

        Entry ``i`` is :meth:`statistic_pvalue` of ``x`` and ``ys[i]`` given all the columns but
        those two, up to rounding: its partial correlation is ``-P[x, y] / sqrt(P[x, x] P[y, y])``
        with ``P`` the inverse of the whole correlation matrix, which the first call computes and
        the test keeps, so every later ``x`` reads the same inverse. Each query counts as one test.
        When that matrix is singular, each query takes :meth:`statistic_pvalue`, which raises
        where it raises.
        """
        ys = [int(y) for y in ys]
        corr = np.atleast_2d(self._matrix())
        d = corr.shape[0]
        df = self._degrees_of_freedom(d - 2)
        if not hasattr(self, "_inverse"):
            try:
                self._inverse = _invert_nonsingular(corr[None])[0]
            except (ValueError, np.linalg.LinAlgError):
                self._inverse = None
        inv = self._inverse
        if inv is None:
            answers = [
                self.statistic_pvalue(x, y, [z for z in range(d) if z not in (x, y)]) for y in ys
            ]
            r, p = np.array(answers, dtype=np.float64).reshape(-1, 2).T
            return r, p
        lo, hi = np.minimum(x, ys), np.maximum(x, ys)
        r = -inv[lo, hi] / np.sqrt(np.abs(inv[lo, lo] * inv[hi, hi]))
        r = np.clip(r, -ONE_MINUS_EPS, ONE_MINUS_EPS)
        p = np.asarray(self._pvalue(r, df), dtype=np.float64)
        count_tests(len(ys))
        return r, p

    def _second_or_higher_order_stack(
        self, lo: np.ndarray, hi: np.ndarray, conds: np.ndarray
    ) -> np.ndarray:
        """The unclamped partial correlations of canonical queries whose conditioning sets hold two
        or more columns, each with the bits of :meth:`_second_or_higher_order`: the second-order
        closed form for two columns (row by row up to ``SECOND_ORDER_LOOP_ROWS`` queries), else the
        Cholesky factors of the ``[*S, x, y]`` blocks. The queries those do not settle as
        nonsingular take the inverse (:meth:`_invert`) together, which raises when one is singular,
        except that the eigenvalue test leaves out the blocks that a smaller shift of the factor
        certifies nonsingular.
        """
        corr = self._corr
        size = conds.shape[1]
        if len(lo) == 1:  # the scalar path has the bits of a stack of one and fewer fixed costs
            return np.array(
                [self._second_or_higher_order(lo.item(0), hi.item(0), conds[0].tolist())]
            )
        r: np.ndarray | None = None
        rest: np.ndarray | None = None  # the rows the closed form or the factor leaves; None: all
        certified = None
        if size == 2 and len(lo) <= SECOND_ORDER_LOOP_ROWS:
            unsettled = []
            for i, (x, y, s1, s2) in enumerate(
                zip(lo.tolist(), hi.tolist(), conds[:, 0].tolist(), conds[:, 1].tolist())
            ):
                closed = _second_order_float(corr, x, y, s1, s2)
                if closed is None:
                    unsettled.append(i)
                else:
                    if r is None:
                        r = np.empty(len(lo), dtype=np.float64)
                    r[i] = closed
            if r is not None:
                rest = np.array(unsettled, dtype=np.intp)
        elif size == 2:
            r, settled = _second_order(corr, lo, hi, conds[:, 0], conds[:, 1])
            if settled.any():
                rest = np.flatnonzero(~settled)
        else:
            order = np.empty((len(lo), size + 2), dtype=np.intp)
            order[:, :size] = conds
            order[:, size] = lo
            order[:, size + 1] = hi
            r, settled, nonsingular, singular = _cholesky_partial_correlations(
                corr[order[:, :, None], order[:, None, :]]
            )
            if singular:
                self._raise_singular()
            rest = np.flatnonzero(~settled)
            if len(rest) == len(lo):
                certified, rest = nonsingular, None
            else:
                certified = nonsingular[rest]
        if rest is not None and not len(rest):
            return cast(np.ndarray, r)
        var = np.empty((len(lo) if rest is None else len(rest), size + 2), dtype=np.intp)
        if rest is None:
            var[:, 0], var[:, 1], var[:, 2:] = lo, hi, conds
        else:
            var[:, 0], var[:, 1], var[:, 2:] = lo[rest], hi[rest], conds[rest]
        blocks = corr[var[:, :, None], var[:, None, :]]
        if size == 2:
            certified = _certified_nonsingular(blocks)
        inv = self._invert(blocks, certified)
        left = -inv[:, 0, 1] / np.sqrt(np.abs(inv[:, 0, 0] * inv[:, 1, 1]))
        if rest is None:
            return left
        cast(np.ndarray, r)[rest] = left
        return cast(np.ndarray, r)

    def statistic_pvalues_given(
        self, x: int, ys: Sequence[int], condition_set: Iterable[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Partial correlations and p-values of ``x`` and each of ``ys`` given one conditioning set.

        Entry ``i`` is :meth:`statistic_pvalue` of ``x`` and ``ys[i]`` given ``condition_set``, up
        to rounding; a repeated column of the set counts once. For a set ``S`` of two or more
        columns and two or more candidates whose ``len(ys) * (|S| + 2)`` reaches
        ``MIN_SHARED_FACTOR_WORK`` (128, or the ``ANDREY_SHARED_SCAN_MIN_WORK`` that overrides it;
        ``0`` factors every such scan), one Cholesky factor ``L`` of the set's correlation block
        ``R_SS`` serves every candidate: with ``w_a = L^-1 R_Sa``, the Schur complement
        ``P_ab = R_ab - w_a . w_b`` gives the partial correlation ``P_xy / sqrt(P_xx P_yy)``, where
        :meth:`statistic_pvalue` takes each ``[x, y, *S]`` block on its own. The two agree to about
        ``1e-10`` relative in the p-value, so a p-value on a rounding boundary can differ in its
        ninth significant digit, and a candidate's last bits can change with the other candidates of
        the call. Every entry of the correlation matrix is read as ``corr[min, max]`` of its two
        columns, so a matrix that is not exactly symmetric gives each pair one answer whichever
        column is ``x``. Each query counts as one test.

        Other calls use :meth:`statistic_pvalues` in chunks of at most ``FALLBACK_STACK_ENTRIES``
        submatrix entries: smaller sets, fewer candidates, or any block not demonstrably well inside
        the nonsingular range of :func:`_invert_nonsingular`; they return or raise as that method
        does, so blocks classified as singular, such as a candidate copying ``x`` or a set member,
        raise the same error. ``ys`` excludes ``x`` and set members.
        """
        cols = np.asarray(ys, dtype=np.intp).reshape(-1)
        cond = np.unique(np.fromiter(condition_set, dtype=np.intp))
        min_work = env.SHARED_SCAN_MIN_WORK.read()
        if min_work is None:
            min_work = MIN_SHARED_FACTOR_WORK
        if len(cond) >= 2 and len(cols) >= 2 and len(cols) * (len(cond) + 2) >= min_work:
            df = self._degrees_of_freedom(len(cond))
            r = self._schur_partial_correlations(int(x), cols, cond)
            if r is not None:
                r = np.clip(r, -ONE_MINUS_EPS, ONE_MINUS_EPS)
                p = np.asarray(self._pvalue(r, df), dtype=np.float64)
                count_tests(len(cols))
                return r, p
        xs = np.full(len(cols), x, dtype=np.intp)
        sets = np.tile(cond, (len(cols), 1))
        step = max(1, FALLBACK_STACK_ENTRIES // (len(cond) + 2) ** 2)
        if len(cols) <= step:
            return self.statistic_pvalues(xs, cols, sets)
        parts = [
            self.statistic_pvalues(xs[i : i + step], cols[i : i + step], sets[i : i + step])
            for i in range(0, len(cols), step)
        ]
        return np.concatenate([r for r, _ in parts]), np.concatenate([p for _, p in parts])

    def _schur_partial_correlations(
        self, x: int, ys: np.ndarray, cond: np.ndarray
    ) -> np.ndarray | None:
        """The unclamped partial correlations of :meth:`statistic_pvalues_given` from the Schur
        complements of the block ``R_SS`` of the sorted distinct set ``cond``, or ``None`` when a
        block ``A = [x, y, *S]`` may not pass :func:`_invert_nonsingular`.

        The inverse of ``A`` is ``diag(R_SS^-1, 0) + [V; -I] M^-1 [V; -I]^T``, with ``M`` the 2 x 2
        Schur complement of ``x`` and ``y`` and ``V = R_SS^-1 R_S[x, y]``, whose squared norm is at
        most ``2 g`` on a unit diagonal, where ``g = ||L^-1||_F^2 >= ||R_SS^-1||_2``. So
        ``||A^-1||_2 <= g + (1 + 2 g) / lambda_min(M)``. Below ``1 / (BOUND_MARGIN * SINGULAR_RTOL *
        k)``, with ``k = |S| + 2 >= lambda_max(A)``, every block has ``lambda_min > BOUND_MARGIN *
        SINGULAR_RTOL * lambda_max`` and the eigenvalue test passes; a NaN fails the comparison.
        """
        lazy = self._still_lazy()
        if lazy is None:
            corr = self._corr

            def at(a: npt.ArrayLike, b: npt.ArrayLike) -> np.ndarray:
                return corr[np.minimum(a, b), np.maximum(a, b)]
        else:
            lazy.load(np.append(cond, x))
            at = lazy.read  # every first argument below is x or in cond, whose rows are computed
        size, n = len(cond), len(ys)
        factor, info = _POTRF(at(cond[:, None], cond), lower=0)  # the upper triangle; cond sorted
        if info != 0:
            return None
        rhs = np.empty((size, n + 1 + size))
        rhs[:, 0] = at(cond, x)
        rhs[:, 1 : n + 1] = at(cond[:, None], ys)
        rhs[:, n + 1 :] = np.eye(size)
        w, info = _TRTRS(factor, rhs, lower=0, trans=1)
        if info != 0:
            return None
        g = np.einsum("ij,ij->", w[:, n + 1 :], w[:, n + 1 :])
        squares = np.einsum("ij,ij->j", w[:, : n + 1], w[:, : n + 1])
        pxx = at(x, x) - squares[0]
        pyy = (corr[ys, ys] if lazy is None else lazy.unit[ys]) - squares[1:]
        pxy = at(x, ys) - np.einsum("i,ij->j", w[:, 0], w[:, 1 : n + 1])
        smallest = 0.5 * (pxx + pyy) - np.hypot(0.5 * (pxx - pyy), pxy)  # lambda_min(M) per y
        if not (smallest > 0.0).all():
            return None
        bound = g + (1.0 + 2.0 * g) / smallest
        if not (bound < 1.0 / (BOUND_MARGIN * SINGULAR_RTOL * (size + 2))).all():
            return None
        return pxy / np.sqrt(pxx * pyy)

    def residual_statistic_pvalues(
        self, data: np.ndarray, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Partial correlations and p-values of many queries, from least-squares residuals.

        ``data`` is the matrix the test was built from, and ``x``, ``y``, and ``conditions`` are
        as in :meth:`statistic_pvalues`. Each column is centered and scaled to unit variance; the
        partial correlation is the correlation of the residuals of ``x`` and of ``y`` after a
        least-squares fit on the conditioning columns, clamped just inside ``(-1, 1)``, and the
        p-value uses the degrees of freedom of :meth:`statistic_pvalues`. Without rounding it
        equals the partial correlation :meth:`statistic_pvalues` takes from the correlation
        submatrix. It stays defined when the conditioning columns are collinear, where that
        submatrix has no inverse, because the residuals of a least-squares fit do not depend
        on which of the equivalent solutions it returns. Raises :class:`SingularCorrelationError`
        when the residual norm of ``x`` or ``y`` is at most ``eps * max(n, k)`` times the column's
        norm, for ``n`` rows, ``k`` conditioning columns, and the float64 machine epsilon
        ``eps``: the rank cutoff of the least-squares fit, below which the residual is rounding
        and the column lies in the span of the conditioning columns.
        """
        arr = np.asarray(data, dtype=np.float64)
        x = np.asarray(x, dtype=np.intp)
        y = np.asarray(y, dtype=np.intp)
        conds = np.asarray(conditions, dtype=np.intp).reshape(len(x), -1)
        df = self._degrees_of_freedom(conds.shape[1])
        r = np.empty(len(x), dtype=np.float64)
        # Columns are scaled to a squared norm of n, so a residual's squared norm at the cutoff is
        # n * (eps * max(n, k))**2.
        cutoff = len(arr) * (np.finfo(np.float64).eps * max(len(arr), conds.shape[1])) ** 2
        for k in range(len(x)):
            columns = arr[:, [int(x[k]), int(y[k]), *conds[k].tolist()]]
            columns = columns - columns.mean(axis=0)
            columns = columns / np.sqrt((columns * columns).mean(axis=0))
            pair, fit = columns[:, :2], columns[:, 2:]
            residual = pair - fit @ np.linalg.lstsq(fit, pair, rcond=None)[0]
            spread = (residual * residual).sum(axis=0)
            if not (spread > cutoff).all():
                raise SingularCorrelationError(
                    "a tested column lies in the span of its conditioning columns; cannot run a "
                    "partial-correlation test"
                )
            r[k] = (residual[:, 0] @ residual[:, 1]) / math.sqrt(spread[0] * spread[1])
        r = np.clip(r, -ONE_MINUS_EPS, ONE_MINUS_EPS)
        p = np.asarray(self._pvalue(r, df))
        count_tests(len(x))
        return r, p

    def marginal_pvalues(self) -> np.ndarray:
        """All-pairs marginal (``|S| == 0``) p-values as a ``(d, d)`` matrix.

        Vectorizes the marginal closed form over the whole correlation matrix in one shot;
        upper-triangle entry ``[x, y]`` matches ``self(x, y, ())`` exactly, using the same clip
        and p-value arithmetic. The lower triangle can inherit rounding asymmetry from the
        correlation matrix. The diagonal is self-correlation and is not meaningful.
        """
        df = self._degrees_of_freedom(0)
        r = np.clip(self._matrix(), -ONE_MINUS_EPS, ONE_MINUS_EPS)
        p = np.asarray(self._pvalue(r, df))
        d = p.shape[0] if p.ndim else 1
        count_tests(d * (d - 1) // 2)
        return p

    def first_order_pvalues(self, x: int, y: int, zs: Iterable[int]) -> np.ndarray:
        """First-order (``|S| == 1``) p-values for pair ``(x, y)`` over single conditioners ``zs``.

        One vectorized evaluation of the first-order partial-correlation closed form. For
        ``x < y``, the ``i``-th entry matches ``self(x, y, (zs[i],))`` exactly. Pairs are evaluated
        in their supplied order; ``zs`` must exclude ``x`` and ``y``.
        """
        conds = [[int(z)] for z in zs]
        if not conds:
            return np.empty(0, dtype=np.float64)
        return self._pvalues(int(x), int(y), conds)

    @classmethod
    def from_corr(cls, corr: np.ndarray, n_samples: int) -> Self:
        """Build a test from a precomputed correlation matrix and sample size, re-reading no data.

        The parallel skeleton search seeds each worker with the parent's exact ``_corr`` float64
        bytes, so every process feeds identical values into the closed forms and stays bit-identical
        to the serial oracle. ``corr`` must be a square ``(d, d)`` sample-correlation matrix and
        ``n_samples`` its observation count.
        """
        obj = cls.__new__(cls)
        obj._n = int(n_samples)
        obj._corr = np.asarray(corr, dtype=np.float64)
        obj._lazy = None
        return obj

    def to_seed(self) -> tuple[np.ndarray, int]:
        """The ``(correlation_matrix, n_samples)`` reconstructing this test via :meth:`from_corr`.

        The parallel skeleton search seeds workers with this rather than pickling the whole test:
        a worker rebuilds an equivalent test over the parent's exact correlation bytes.
        """
        return self._matrix(), self._n


class FisherZ(PartialCorrelationTest):
    """Fisher-Z partial-correlation conditional-independence test.

    Applies Fisher's z-transform to the partial correlation ``r`` and reports
    ``p = 2 * Phi(-sqrt(n - |S| - 3) * |z|)`` with ``z = atanh(r)`` and ``Phi`` the standard-normal
    CDF. The upper tail is computed directly, so a strong dependence keeps a positive p-value far
    below ``1e-16``. A query needs ``n >= |S| + 3``. See :class:`PartialCorrelationTest` for the
    partial correlation, the query paths, and their exact agreement.
    """

    def _degrees_of_freedom(self, size: int) -> int:
        df = self._n - size - 3
        if df < 0:
            raise ValueError(
                f"Fisher-Z degrees of freedom is negative (n={self._n}, |S|={size}); "
                "need n > |S| + 3"
            )
        return df

    @staticmethod
    def least_rows(size: int, **options: object) -> int:
        """The fewest rows given ``size`` conditioning variables: ``size + 4``, so
        ``n - size - 3 >= 1`` leaves degrees of freedom."""
        return size + 4

    @staticmethod
    def _pvalue(r: np.ndarray | float, df: int) -> np.ndarray | float:
        z = 0.5 * np.log((1.0 + r) / (1.0 - r))
        return 2.0 * ndtr(-np.sqrt(df) * np.abs(z))


class StudentT(PartialCorrelationTest):
    """Student-t partial-correlation conditional-independence test.

    Reports the same partial correlation ``r`` as :class:`FisherZ` with an exact Student-t p-value
    on ``df = n - |S| - 2`` degrees of freedom: ``t = r * sqrt(df / (1 - r**2))`` and
    ``p = 2 * P(T_df > |t|)``. Its p-values differ slightly from Fisher-Z's. ``r`` is clamped just
    inside ``(-1, 1)``, so a deterministic relation gives a tiny finite p-value. A query needs
    ``n > |S| + 2``. See :class:`PartialCorrelationTest` for the query paths.
    """

    def _degrees_of_freedom(self, size: int) -> int:
        df = self._n - size - 2
        if df <= 0:
            raise ValueError(
                f"Student-t degrees of freedom is not positive (n={self._n}, |S|={size}); "
                "need n > |S| + 2"
            )
        return df

    @staticmethod
    def least_rows(size: int, **options: object) -> int:
        """The fewest rows given ``size`` conditioning variables: ``size + 3``, so
        ``n - size - 2 >= 1`` leaves degrees of freedom."""
        return size + 3

    @staticmethod
    def _pvalue(r: np.ndarray | float, df: int) -> np.ndarray | float:
        t = r * np.sqrt(df / (1.0 - r * r))
        return 2.0 * stdtr(df, -np.abs(t))


# The margins of a batch of tables: ``n_sx`` and ``n_sy`` per configuration, and its total ``n_s``.
_Margins = tuple[np.ndarray, np.ndarray, np.ndarray]


def _null_means(n_sx: np.ndarray, n_sy: np.ndarray, n_s: np.ndarray, g_square: bool) -> np.ndarray:
    """The null mean of each configuration's statistic, the degrees of freedom of its reference.

    ``n_sx`` and ``n_sy`` hold the margins of ``m`` tables, one row each, and ``n_s`` their totals.
    Given the margins, independence leaves every arrangement of ``y`` within the configuration
    equally likely, and the statistic's mean over them is the degrees of freedom the p-value uses.
    For Pearson's statistic it is ``n_s * (r_x - 1) * (r_y - 1) / (n_s - 1)``, with ``r_x`` and
    ``r_y`` the values present [Haldane 1940]; for G-square, the sum over the cells of the mean of
    ``2 * T * log(T * n_s / (n_sx * n_sy))`` with ``T`` hypergeometric (:func:`_cell_g_means`).
    A configuration with one value of ``x`` or of ``y`` has mean ``0``.
    """
    return _null_means_batch([(n_sx, n_sy, n_s)], g_square)[0]


def _null_means_batch(margins: Sequence[_Margins], g_square: bool) -> list[np.ndarray]:
    """:func:`_null_means` of each ``(n_sx, n_sy, n_s)`` in ``margins``.

    G-square gathers the cells of all the tables and evaluates their means in one pass
    (:func:`_g_means`), which costs far less than a pass per entry of ``margins``. A table's cells
    keep their order and are summed on their own, so each mean equals the one a separate call
    returns, bit for bit.
    """
    if not margins:
        return []
    if not g_square:
        return [_pearson_means(*entry) for entry in margins]
    found = [_g_cells(*entry) for entry in margins]
    start = np.concatenate(([0], np.cumsum([len(entry[2]) for entry in margins])))
    table = np.concatenate([cells[0] + at for cells, at in zip(found, start[:-1], strict=True)])
    n, r, c = (np.concatenate([cells[part] for cells in found]) for part in (1, 2, 3))
    total = np.bincount(table, weights=_g_means(n, r, c), minlength=int(start[-1]))
    return [total[a:b] for a, b in zip(start[:-1], start[1:], strict=True)]


def _nonempty_dofs(n_sx: np.ndarray, n_sy: np.ndarray, n_s: np.ndarray) -> np.ndarray:
    """The degrees of freedom of each configuration's table with its empty rows and columns struck.

    ``(r_x - 1) * (r_y - 1)``, with ``r_x`` and ``r_y`` the values of ``x`` and ``y`` present in the
    configuration; ``0`` when either has one value. Cells in empty rows or columns have no expected
    counts; removing them and their fitted margins exactly reduces the degrees of freedom [Spirtes
    et al. 1993, Section 5.5; Bishop, Fienberg and Holland 1975]. Unused ``n_s`` preserves the
    margins' shape of :func:`_null_means`.
    """
    present_x, present_y, informative = _informative(n_sx, n_sy)
    return np.where(informative, (present_x - 1) * (present_y - 1), 0).astype(np.float64)


def _informative(n_sx: np.ndarray, n_sy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The values of ``x`` and of ``y`` present in each configuration, and whether both vary."""
    present_x = np.einsum("sx->s", (n_sx > 0).view(np.int8), dtype=np.int64)
    present_y = np.einsum("sy->s", (n_sy > 0).view(np.int8), dtype=np.int64)
    return present_x, present_y, (present_x > 1) & (present_y > 1)


def _pearson_means(n_sx: np.ndarray, n_sy: np.ndarray, n_s: np.ndarray) -> np.ndarray:
    """:func:`_null_means` for Pearson's statistic."""
    present_x, present_y, informative = _informative(n_sx, n_sy)
    out = np.zeros(len(n_s))
    n = n_s[informative].astype(np.float64)
    out[informative] = n * ((present_x - 1) * (present_y - 1))[informative] / (n - 1.0)
    return out


def _g_cells(
    n_sx: np.ndarray, n_sy: np.ndarray, n_s: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The cells :func:`_null_means` sums for G-square, as ``(table, n, r, c)`` with ``r <= c``.

    A cell is a pair of values present in an informative configuration; ``table`` is the
    configuration's row, ``n`` its total, and ``r`` and ``c`` the margins of the pair.
    """
    informative = _informative(n_sx, n_sy)[2]
    table, x, y = np.nonzero(
        informative[:, None, None] & (n_sx[:, :, None] > 0) & (n_sy[:, None, :] > 0)
    )
    r, c = n_sx[table, x], n_sy[table, y]
    return table, n_s[table], np.minimum(r, c), np.maximum(r, c)


def _g_means(n: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """:func:`_cell_g_means`, read from a table where ``n <= _MEANS_N``.

    The table holds the mean of every ``(n, r, c)`` with ``1 <= r <= c <= n <= _MEANS_N``, at most
    ``_MEANS_N * (_MEANS_N + 1) * (_MEANS_N + 2) / 6`` floats: 357,760 (2.9 MB) for ``128``. Its
    rows, one per ``(n, c)``, are filled by one call of :func:`_cell_g_means` when a lookup first
    needs them, and filling all of it takes under half a second. A value is the one
    :func:`_cell_g_means` returns for its triple, so the table changes no bits.
    """
    out = np.empty(len(n))
    small = n <= _MEANS_N
    if small.any():
        out[small] = _table_means(n[small], r[small], c[small])
    if not small.all():
        large = ~small
        out[large] = _cell_g_means(n[large], r[large], c[large])
    return out


def _table_means(n: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The entries of the table of :func:`_g_means` at ``(n, r, c)``, filling the rows they need."""
    side = _MEANS_N + 1
    missing = ~_MEANS_FILLED[n, c]
    if missing.any():
        rows = np.unique(n[missing] * side + c[missing])
        row_n, row_c = np.divmod(rows, side)
        fill_n, fill_c = np.repeat(row_n, row_c), np.repeat(row_c, row_c)
        fill_r = np.arange(len(fill_n)) - np.repeat(np.cumsum(row_c) - row_c, row_c) + 1
        _MEANS_TABLE[_table_slot(fill_n, fill_r, fill_c)] = _cell_g_means(fill_n, fill_r, fill_c)
        _MEANS_FILLED[row_n, row_c] = True
    return _MEANS_TABLE[_table_slot(n, r, c)]


def _table_slot(n: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The position of ``(n, r, c)``, ``1 <= r <= c <= n``, in the table: the pairs ``(r, c)`` of
    one ``n`` are stored together, by ``c`` and then ``r``."""
    return (n - 1) * n * (n + 1) // 6 + c * (c - 1) // 2 + r - 1


def _cell_g_means(n: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """The mean of ``2 * T * log(T * n / (r * c))`` for ``T`` hypergeometric, per ``(n, r, c)``.

    ``T`` is the count of a cell whose row and column hold ``r`` and ``c`` of ``n`` observations,
    ``r <= c``, drawn without replacement: the cell's count when ``y`` is shuffled within its
    configuration. With ``mu = r * c / n`` below ``_SERIES_MEAN`` the mean is the sum over the
    support, cut to ``8 * sqrt(mu) + 8`` counts around ``mu``, which leaves out less than
    ``1e-8`` of the probability. From ``_SERIES_MEAN`` on it is the expansion of the term about
    ``mu`` through the fourth central moment, ``m2 / mu - m3 / (3 mu**2) + m4 / (6 mu**3)``, whose
    error is below ``2e-3``. A term depends on its ``(n, r, c)`` alone, so each distinct triple is
    evaluated once, and a cell's value is the same whichever cells are evaluated with it.
    """
    out = np.zeros(len(n))
    if not len(n):
        return out
    base = int(n.max()) + 1  # n >= r, c, so (n, r, c) is the number n * base**2 + r * base + c
    key, inverse = np.unique((n * base + r) * base + c, return_inverse=True)
    nn, rr, cc = (
        part.astype(np.float64) for part in (key // base**2, key // base % base, key % base)
    )
    mean = rr * cc / nn
    value = np.zeros(len(key))
    dense = mean >= _SERIES_MEAN
    value[dense] = _g_series(nn[dense], rr[dense], cc[dense])
    keep = ~dense
    nn, rr, cc, mean = nn[keep], rr[keep], cc[keep], mean[keep]
    reach = 8.0 * np.sqrt(mean) + 8.0
    first = np.maximum(np.maximum(rr + cc - nn, 1.0), np.floor(mean - reach))
    last = np.minimum(rr, np.ceil(mean + reach))
    length = np.maximum(last - first + 1.0, 0.0).astype(np.int64)
    log_first = (  # log P(T = first)
        gammaln(rr + 1.0)
        + gammaln(nn - rr + 1.0)
        + gammaln(cc + 1.0)
        + gammaln(nn - cc + 1.0)
        - gammaln(nn + 1.0)
        - gammaln(first + 1.0)
        - gammaln(rr - first + 1.0)
        - gammaln(cc - first + 1.0)
        - gammaln(nn - rr - cc + first + 1.0)
    )
    sparse = np.zeros(len(nn))
    # A row is padded to a power of two, so its sum is the same whichever rows share its chunk.
    pad = 1 << np.ceil(np.log2(np.maximum(length, 1))).astype(np.int64)
    chunks = [
        part
        for width in np.unique(pad)
        for part in np.array_split(
            np.flatnonzero(pad == width), -(-int((pad == width).sum()) * int(width) // _MEAN_TERMS)
        )
    ]
    for rows in chunks:
        width = int(pad[rows[0]])
        t = first[rows, None] + np.arange(width)
        n_, r_, c_ = nn[rows, None], rr[rows, None], cc[rows, None]
        inside = np.arange(width) < length[rows, None]
        # P(T = t + 1) / P(T = t), kept to 1 past the end of a row so its logarithm is finite.
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(
                inside, (r_ - t) * (c_ - t) / ((t + 1.0) * (n_ - r_ - c_ + t + 1.0)), 1.0
            )
            steps = np.concatenate([np.zeros((len(t), 1)), np.log(ratio[:, :-1])], axis=1)
            log_pmf = log_first[rows, None] + np.cumsum(steps, axis=1)
            terms = np.where(inside, 2.0 * t * np.log(t / mean[rows, None]) * np.exp(log_pmf), 0.0)
        sparse[rows] = np.sum(terms, axis=1)
    value[keep] = sparse
    return value[inverse.reshape(-1)]


def _g_series(n: np.ndarray, r: np.ndarray, c: np.ndarray) -> np.ndarray:
    """:func:`_cell_g_means` for cells with a large mean: the expansion through the fourth moment.

    The central moments of the hypergeometric count are its variance, skewness, and excess
    kurtosis in closed form (``K = r`` successes, ``c`` draws from ``n``).
    """
    mean = r * c / n
    m2 = mean * (n - r) * (n - c) / (n * (n - 1.0))
    spread = r * c * (n - r) * (n - c)
    skew = (n - 2.0 * r) * (n - 2.0 * c) * np.sqrt(n - 1.0) / (np.sqrt(spread) * (n - 2.0))
    excess = (
        (n - 1.0) * n**2 * (n * (n + 1.0) - 6.0 * r * (n - r) - 6.0 * c * (n - c))
        + 6.0 * spread * (5.0 * n - 6.0)
    ) / (spread * (n - 2.0) * (n - 3.0))
    m3 = skew * m2**1.5
    m4 = (excess + 3.0) * m2**2
    return m2 / mean - m3 / (3.0 * mean**2) + m4 / (6.0 * mean**3)


class NormalScores(FisherZ):
    """Fisher-Z test on the normal scores of each column: a rank-based test for monotone effects.

    Each column is replaced by its normal scores ``Phi^-1(rank / (n + 1))`` (van der Waerden), with
    tied values sharing their average rank, and the :class:`FisherZ` test runs on the scores. The
    scores depend on a column only through its ranks, so the p-value of every query is unchanged by
    a strictly increasing transformation of any column. For data whose columns are monotone
    transformations of jointly Gaussian variables, a Gaussian copula or nonparanormal model
    (Liu, Lafferty and Wasserman 2009), the scores correlate as the latent Gaussian variables do,
    and the partial correlation of the scores tests the latent conditional independence. Where
    every column is Gaussian the scores lose little: the test has asymptotic relative efficiency 1
    against Fisher-Z there.

    A query reads the ranks of the data this test was built over. Under test-wise deletion
    (:mod:`andrey.core.ci_missing`), the test of a query is built over the rows its columns observe,
    so the ranks are taken within them. See :class:`FisherZ` for the p-value and
    :class:`PartialCorrelationTest` for the query paths.

    Notes
    -----
    The scores estimate the latent correlation without the sine transformation of Spearman's rho
    that Harris and Drton (2013) use for the same model. On the grid measured for this test, the
    sine-transformed Spearman estimate rejected a true null more often than the nominal level
    (0.06 to 0.09 at 0.05 for n = 200 and 500, 2,000 runs per cell), which the scores did not.

    The scores keep the level where Fisher-Z loses it. Each cell below is the fraction of 1,000
    simulated data sets in which a true conditional independence is rejected at level 0.05. The
    columns are jointly Gaussian variables, passed through the identity (``gauss``), ``exp``,
    ``x**3``, or a heavy-tailed monotone map (``heavy``); the pair is independent given ``|S|``
    common causes::

        n     |S|   fisherz (gauss, exp, cubic, heavy)   normal_scores (gauss, exp, cubic, heavy)
        200   0     0.051 0.042 0.045 0.064              0.048 0.045 0.054 0.058
        200   2     0.042 0.238 0.285 0.312              0.046 0.054 0.058 0.044
        500   0     0.042 0.041 0.055 0.056              0.045 0.052 0.048 0.053
        500   2     0.050 0.325 0.437 0.460              0.048 0.050 0.042 0.056
        2000  0     0.048 0.057 0.048 0.053              0.046 0.040 0.037 0.056
        2000  2     0.041 0.517 0.558 0.535              0.041 0.036 0.051 0.057

    On ``pc`` at its default level, over 10 random DAGs per row with expected degree 3, the paired
    difference in skeleton errors (normal_scores minus fisherz; negative favors normal_scores), with
    a 95% interval, is::

        d    n      Gaussian        exp             mixed monotone
        10   500    -0.1 +- 0.2     -4.2 +- 1.9     -1.9 +- 1.3
        10   2000   +0.0 +- 0.0     -3.2 +- 2.3     -2.9 +- 1.9
        20   500    +0.1 +- 0.2     -13.2 +- 3.0    -8.9 +- 2.8
        20   2000   +0.2 +- 0.5     -16.7 +- 4.6    -11.0 +- 2.5

    The test is as fast as Fisher-Z: a fit on 10 to 20 columns and 500 to 2,000 rows takes between
    4 and 20 milliseconds for both. Its p-values are the same whatever the marginals, as the ranks
    do not see them.

    **Limitations.** Ranks measure monotone dependence: a relation that is not monotone, such as
    ``y = x**2`` for a symmetric ``x``, has zero rank correlation, and the test finds nothing where
    ``"kci"``, ``"rcot"``, ``"cmiknn"``, and ``"gpdc"`` do. Conditioning removes only the monotone
    part of a dependence. The p-value is the Fisher-Z one, which holds asymptotically. The model
    is one distribution: ranked over the rows of several environments that change a variable, a
    column mixes their distributions, and its scores are no longer Gaussian; ranked within each
    environment, every column is centered and scaled in each, so none depends on the environment.
    The methods whose tests always read several environments do not offer the test, and the others
    refuse it with an ``env``, as they refuse the rank-based score.
    """

    def __init__(self, data: np.ndarray, *, lazy: bool = False) -> None:
        arr = np.asarray(data, dtype=np.float64)
        scores = arr
        if arr.ndim == 2 and np.isfinite(arr).all():
            scores = stats.normal_scores(arr)
        super().__init__(scores, lazy=lazy)


#: The degrees-of-freedom rules of :class:`ChiSquare`: ``"mean"``, the null mean of the statistic,
#: and ``"nonempty"``, each configuration's table with its empty rows and columns struck.
DEGREES_OF_FREEDOM: tuple[str, ...] = ("mean", "nonempty")


def _nonempty_rule(degrees_of_freedom: str) -> bool:
    """Whether ``degrees_of_freedom`` is the ``"nonempty"`` rule; ``ValueError`` when it is not one
    of :data:`DEGREES_OF_FREEDOM`."""
    if degrees_of_freedom not in DEGREES_OF_FREEDOM:
        raise ValueError(
            f"degrees_of_freedom must be one of {DEGREES_OF_FREEDOM}, got {degrees_of_freedom!r}"
        )
    return degrees_of_freedom == "nonempty"


# A joint table of at most this many cells is counted densely; a larger one counts only the cells
# that occur, so memory stays proportional to the rows whatever the cardinalities.
_DENSE_CELLS = 1 << 20
# The most terms of the hypergeometric sums that one evaluation of the G-square null mean holds,
# and the cell mean from which the sum gives way to an expansion.
_MEAN_TERMS = 1 << 21
_SERIES_MEAN = 10.0
# The G-square cell means for a configuration of at most this many rows come from a table
# (:func:`_g_means`); a larger one is evaluated.
_MEANS_N = 128
_MEANS_TABLE = np.empty(_MEANS_N * (_MEANS_N + 1) * (_MEANS_N + 2) // 6)
_MEANS_FILLED = np.zeros((_MEANS_N + 1, _MEANS_N + 1), dtype=bool)  # by n and c
# A block of tests counted by :meth:`ChiSquare._given`: the positions of its tests in the scan,
# their table bounds, their statistics, and the margins of their tables.
_Counted = tuple[np.ndarray, np.ndarray, np.ndarray, _Margins]


def _segment_sums(values: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """``np.sum(values[cuts[i]:cuts[i + 1]])`` for each ``i``.

    When every segment has one length, as each query's tables in a scan do, the segments are summed
    as the rows of one array with ``np.sum(axis=1)``, which adds each row's values in the order
    ``np.sum`` adds a segment's, so every sum is the one a call per segment returns, bit for bit;
    otherwise each segment is summed alone.
    """
    bounds = cuts.tolist()
    if len(bounds) > 2 and all(b - a == bounds[1] - bounds[0] for a, b in zip(bounds, bounds[1:])):
        rows = values[bounds[0] : bounds[-1]].reshape(len(bounds) - 1, bounds[1] - bounds[0])
        return np.sum(rows, axis=1)
    return np.array([np.sum(values[a:b]) for a, b in zip(bounds[:-1], bounds[1:])])


class ChiSquare:
    """Pearson chi-square or G-square test of conditional independence on category codes.

    ``__init__`` re-encodes each column to the codes ``0..k-1`` (see
    :func:`~andrey.core.categorical.encode`), so any finite values work, each distinct value of a
    column one category. Each call counts the joint table of ``x`` and ``y`` in every configuration
    of ``condition_set`` that occurs in the data, and compares it with the table expected under
    independence within that configuration, ``n_sx * n_sy / n_s``. The statistic is Pearson's
    ``sum (O - E)**2 / E`` or, with ``g_square``, ``2 * sum O * log(O / E)``, summed over the
    configurations [1]_ [2]_.

    The p-value is the chi-square survival function of the statistic on ``dof`` degrees of freedom,
    and ``dof`` is the mean of the statistic when ``y`` is shuffled among the rows of each
    configuration, which keeps the margins of its table, summed over the configurations. For large
    counts that mean is ``(r_x - 1) * (r_y - 1)`` per configuration, with ``r_x`` and ``r_y`` the
    values of ``x`` and ``y`` present in it, the usual degrees of freedom [2]_. With few rows in a
    configuration it is larger, and the statistic is larger with it: for Pearson's, the mean is
    ``n_s * (r_x - 1) * (r_y - 1) / (n_s - 1)`` for ``n_s`` rows [3]_, and for G-square, the sum
    over the cells of the mean of ``2 * O * log(O / E)`` with ``O`` hypergeometric: summed over the
    support when the cell's expected count is below 10, and expanded about it through the fourth
    central moment above, which is within ``2e-3`` per cell. This is the semiparametric test of
    Tsamardinos and Borboudakis [4]_ with the mean worked out where they estimate it by shuffling.
    With ``degrees_of_freedom="nonempty"``, ``dof`` is instead ``(r_x - 1) * (r_y - 1)`` summed over
    the configurations, each table's empty rows and columns struck: the degrees of freedom of
    Spirtes et al. [1]_, less one for each cell with no expected count, in the exact form for cells
    of an empty row or column [6]_. The two rules differ only on sparse tables, and the statistic
    is the same under both: ``"mean"`` favors a level near the nominal one and, for G-square,
    gives up time and rejects below the nominal rate in the sparsest tables; ``"nonempty"`` favors
    the degrees of freedom of Spirtes et al. [1]_, read from the table alone, and gives up the
    level (see Limitations; their time and their power were not measured against each other).
    With zero degrees of freedom the p-value is :attr:`zero_dof_pvalue`, ``1`` by default: the rows
    hold no evidence for or against independence, and the answer reads as independence.

    **Limitations.** Referring the statistic to ``(r_x - 1) * (r_y - 1)`` degrees of freedom
    over-rejects a true independence once the table is sparse, G-square more than Pearson [5]_.
    Over 35,808 true independences of random discrete networks, with 3 to 5 categories, conditioning
    sets of 0 to 3 variables, and 500 to 5,000 rows, a test at level 0.05 rejected 11.1% (Pearson)
    and 21.7% (G-square) on those degrees of freedom, and 4.9% and 3.8% on the mean; with 5
    categories and 3 conditioning variables, a table of 3,125 cells, 48% and 83% against 3.2% and
    0.8%. One mean is not the whole distribution: in the sparsest tables the p-values come out too
    large, G-square's more than Pearson's, so G-square loses power there, while Pearson's rejection
    stays near 5%. The mean of G-square costs more to compute, a sum of hypergeometric terms for
    every cell of every table (about 1.3 million for ``pc`` on 37 variables and 5,000 rows), and
    ``pc`` took 2 to 5 times as long with G-square as with Pearson's on discrete networks and
    generated tables of 500 to 5,000 rows. On the same fits, the graph found with G-square was no
    farther from the truth than with Pearson's in all 16 settings and nearer in 3. Shuffling the
    rows and counting the statistics above the observed one (a permutation test [4]_) rejected 4.6%
    to 5.0% in the same tables, at about a hundred times the cost; Andrey does not offer it.

    Queries are canonicalized as :class:`FisherZ`'s are. The statistic and p-value of each pair's
    marginal (``|S| == 0``) query are kept once computed, so a pair asked again, as IAMB and MMPC
    ask each pair from both ends, is not counted again; they take two ``(d, d)`` float arrays,
    kept when there are no more columns than rows. No other query's result is memoized. The
    mean of a G-square cell is a function of its configuration's rows and the two margins alone, so
    the means of configurations of at most 128 rows are read from a table that every test in the
    process shares: at most 358 thousand floats (2.9 MB), filled by rows when a lookup first needs
    them, in under half a second for all of them.

    :meth:`batched_call`, :meth:`first_order_pvalues`, :meth:`marginal_pvalues`, and
    :meth:`pvalues_given` answer many queries at once and return the p-values of :meth:`__call__`
    exactly. They count the tables of many queries together, with ``bincount`` over the
    configurations that occur, or, for the marginal tables of all pairs, one product of the
    category-indicator matrix with itself, whose integer counts are exact in float64.
    :meth:`pvalues_given` numbers the configurations of one conditioning set once and counts the
    tables of all its candidates of one shape in one ``bincount``, and :meth:`statistic_pvalues`
    answers its queries that share a conditioning set the same way, and queries of one pair over
    many conditioning sets as :meth:`batched_call` does. For G-square, the cell means of
    every table of such a scan are evaluated in one call. Every step after the counting is
    elementwise on the tables, except the sum of a query's statistic over its cells, which is
    ``np.sum`` over that query's cells in the order :meth:`__call__` sums them, so the sum, and a
    decision on the p-value, does not depend on how the queries are batched.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Finite values; each distinct value of a column is one category.
    g_square : bool, default=False
        Use the G-square (likelihood-ratio) statistic instead of Pearson's chi-square.
    degrees_of_freedom : {"mean", "nonempty"}, default="mean"
        The degrees of freedom the p-value uses: ``"mean"``, the mean of the statistic when ``y``
        is shuffled within each configuration; ``"nonempty"``, ``(r_x - 1) * (r_y - 1)`` per
        configuration over the values present.

    Raises
    ------
    ValueError
        If ``degrees_of_freedom`` is not one of :data:`DEGREES_OF_FREEDOM`.

    References
    ----------
    .. [1] Spirtes, P., Glymour, C., and Scheines, R. (2000). Causation, Prediction, and Search,
       2nd ed. MIT Press.
    .. [2] Tsamardinos, I., Brown, L. E., and Aliferis, C. F. (2006). The max-min hill-climbing
       Bayesian network structure learning algorithm. Machine Learning 65(1), 31-78.
    .. [3] Haldane, J. B. S. (1940). The mean and variance of chi-squared when used as a test of
       homogeneity, when expectations are small. Biometrika 31(3-4), 346-355.
    .. [4] Tsamardinos, I., and Borboudakis, G. (2010). Permutation testing improves Bayesian
       network learning. ECML PKDD 2010, Lecture Notes in Computer Science 6323, 322-337.
    .. [5] Koehler, K. J., and Larntz, K. (1980). An empirical investigation of goodness-of-fit
       statistics for sparse multinomials. Journal of the American Statistical Association
       75(370), 336-344.
    .. [6] Bishop, Y. M. M., Fienberg, S. E., and Holland, P. W. (1975). Discrete Multivariate
       Analysis: Theory and Practice. MIT Press.
    """

    #: The p-value of a query with zero degrees of freedom. Test-wise deletion sets it to
    #: :data:`~andrey.core.ci_missing.NOT_TESTED` on the test of each block.
    zero_dof_pvalue: float = 1.0

    def __init__(
        self, data: np.ndarray, *, g_square: bool = False, degrees_of_freedom: str = "mean"
    ) -> None:
        nonempty = _nonempty_rule(degrees_of_freedom)
        arr = stats.checked_matrix(data, "run a chi-square test", dtype=None)
        codes, cardinalities = categorical.encode(arr)
        self._set_codes(codes, cardinalities, g_square, nonempty)

    @classmethod
    def _from_codes(
        cls,
        codes: np.ndarray,
        cardinalities: np.ndarray,
        *,
        g_square: bool = False,
        degrees_of_freedom: str = "mean",
    ) -> Self:
        """The test over data that is already encoded, as :func:`~andrey.core.categorical.encode`
        encodes it.

        Parameters
        ----------
        codes : ndarray of int64, shape (n_samples, n_features)
            Column ``j`` holds each row's category, ``0..k_j-1``, every one of them present.
        cardinalities : ndarray of int64, shape (n_features,)
            ``k_j``, the number of categories of column ``j``.
        g_square : bool, default=False
            Use the G-square (likelihood-ratio) statistic instead of Pearson's chi-square.
        degrees_of_freedom : {"mean", "nonempty"}, default="mean"
            The degrees of freedom the p-value uses, as in the constructor.

        Returns
        -------
        ChiSquare
            The test the constructor builds over the data that ``codes`` encodes: every query
            answers as that test answers it.

        Raises
        ------
        ValueError
            If ``degrees_of_freedom`` is not one of :data:`DEGREES_OF_FREEDOM`.
        """
        nonempty = _nonempty_rule(degrees_of_freedom)
        test = cls.__new__(cls)
        test._set_codes(codes, cardinalities, g_square, nonempty)
        return test

    def _set_codes(
        self, codes: np.ndarray, cardinalities: np.ndarray, g_square: bool, nonempty: bool
    ) -> None:
        """Set the test over the encoded data, for the constructor and :meth:`_from_codes`."""
        self._n: int = codes.shape[0]
        self._codes, self._cardinalities = codes, cardinalities
        # Each column's codes as one contiguous row, for the batched counts and for numbering
        # configurations, which read a column at a time; int32 halves the memory those counts
        # stream through.
        self._rows = self._codes.T.astype(np.int32 if self._n < 2**31 else np.int64, order="C")
        self._g_square = bool(g_square)
        self._nonempty = nonempty
        # The marginal queries' statistics and p-values, by pair, and which pairs are known.
        self._marginals: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the p-value for ``x`` independent of ``y`` given ``condition_set``.

        ``condition_set`` is canonicalized to sorted unique ints; ``x`` and ``y`` are ordered so the
        p-value is independent of argument order. A larger p-value means more independence.
        """
        return self._statistic_pvalue(x, y, condition_set)[1]

    def _marginal_memo(self) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The kept marginal answers ``(known, statistics, p_values)``, each ``(d, d)`` and read at
        ``[x, y]`` for ``x < y``; ``None`` when there are more columns than rows."""
        d = self._codes.shape[1]
        if self._marginals is None and d <= self._n:
            self._marginals = (np.zeros((d, d), dtype=bool), np.empty((d, d)), np.empty((d, d)))
        return self._marginals

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The chi-square or G-square statistics and p-values of many queries, one per row.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
        conditioning sets; entry ``i`` holds query ``i``'s statistic and :meth:`__call__`'s p-value.
        Queries of one pair are answered together as :meth:`batched_call` answers them; otherwise
        the queries that share a conditioning set are (:meth:`pvalues_given`).
        """
        xs = np.asarray(x, dtype=np.intp)
        ys = np.asarray(y, dtype=np.intp)
        conds = np.sort(np.asarray(conditions, dtype=np.intp).reshape(len(xs), -1), axis=1)
        lo, hi = np.minimum(xs, ys), np.maximum(xs, ys)
        if len(xs) > 1 and (lo == lo[0]).all() and (hi == hi[0]).all():
            sets = [_canonical(lo[0], hi[0], row)[2] for row in conds.tolist()]
            return self._pair_statistics(int(lo[0]), int(hi[0]), sets)
        groups: dict[tuple[int, ...], list[int]] = {}
        for k, row in enumerate(conds.tolist()):
            groups.setdefault(tuple(row), []).append(k)
        statistics = np.empty(len(xs), dtype=np.float64)
        p_values = np.empty(len(xs), dtype=np.float64)
        for key, members in groups.items():
            at = np.array(members, dtype=np.intp)
            statistics[at], p_values[at] = self._given(xs[at], ys[at], sorted(set(key)))
        return statistics, p_values

    def pvalues_given(
        self, target: int, xs: Iterable[int], condition_set: Iterable[int] = ()
    ) -> np.ndarray:
        """The p-values of ``target`` and each of ``xs`` given one ``condition_set``.

        Entry ``i`` equals ``self(target, xs[i], condition_set)`` bit for bit. The configurations of
        the conditioning set are numbered once, and the tables of the candidates that share a
        shape are counted together, so a scan of many candidates costs a fraction of as many calls.
        """
        xs = np.fromiter((int(x) for x in xs), dtype=np.intp)
        ys = np.full(len(xs), int(target), dtype=np.intp)
        return self._given(xs, ys, sorted(set(int(c) for c in condition_set)))[1]

    def _given(
        self, xs: np.ndarray, ys: np.ndarray, cond: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """The statistics and p-values of the pairs ``(xs[i], ys[i])`` given the sorted ``cond``.

        Each pair is ordered as :meth:`__call__` orders it. The pairs whose tables over the
        configurations of ``cond`` have at most ``_DENSE_CELLS`` cells are counted together, in
        blocks of at most ``BATCH_CELLS`` row indices and table cells, a block per table shape;
        the others, and a single pair, take the scalar path. The blocks of a scan are counted
        first, and their degrees of freedom are evaluated together (:func:`_null_means_batch`),
        for as many blocks as hold ``BATCH_CELLS`` table cells at once. Without ``cond``, the
        pairs answered before are read from the kept answers (:meth:`_marginal_memo`).
        """
        a, b = np.minimum(xs, ys), np.maximum(xs, ys)
        assert not np.isin(np.concatenate([a, b]), cond).any(), "x, y cannot be in condition_set."
        memo = None if cond else self._marginal_memo()
        if memo is not None:
            known, kept_statistics, kept_p_values = memo
            new = np.flatnonzero(~known[a, b])
            _note_kept(a.tolist(), b.tolist(), len(new))
            if len(new):
                found = self._counted_given(a[new], b[new], cond)
                kept_statistics[a[new], b[new]], kept_p_values[a[new], b[new]] = found
                known[a[new], b[new]] = True
            return kept_statistics[a, b], kept_p_values[a, b]
        return self._counted_given(a, b, cond)

    def _counted_given(
        self, a: np.ndarray, b: np.ndarray, cond: list[int]
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`_given` of the ordered pairs ``a[i] < b[i]``, every one counted."""
        statistics = np.empty(len(a), dtype=np.float64)
        p_values = np.empty(len(a), dtype=np.float64)
        n, cards = self._n, self._cardinalities
        scan = len(a) > 1 and n > 0
        layer, m = categorical.configurations(self._rows.T, cards, cond) if scan else (a, 0)
        shapes = cards[a] * (int(cards.max(initial=0)) + 1) + cards[b]
        counted: list[_Counted] = []
        held = 0
        for shape in np.unique(shapes):
            members = np.flatnonzero(shapes == shape)
            kx, ky = int(cards[a[members[0]]]), int(cards[b[members[0]]])
            cells = kx * ky
            if not scan or m * cells > _DENSE_CELLS:
                for i in members:
                    statistics[i], p_values[i] = self._counted_statistic_pvalue(
                        int(a[i]), int(b[i]), cond
                    )
                continue
            step = max(1, BATCH_CELLS // max(n, m * cells))
            # Each row's first cell in its configuration. A block's tables hold at most
            # max(BATCH_CELLS, _DENSE_CELLS) cells, so its indices are built in place in the
            # rows' dtype.
            dtype = self._rows.dtype
            first = (layer * cells).astype(dtype)
            for at in range(0, len(members), step):
                part = members[at : at + step]
                index = self._rows[a[part]]
                index *= dtype.type(ky)
                index += self._rows[b[part]]  # each row's (x, y) cell
                index += first
                index += (np.arange(len(part), dtype=dtype) * dtype.type(m * cells))[:, None]
                tables = np.bincount(index.ravel(), minlength=len(part) * m * cells)
                bounds = np.arange(len(part) + 1) * m
                counted.append(
                    (part, bounds, *self._table_sums(tables.reshape(-1, kx, ky), bounds))
                )
                held += tables.size
                if held >= BATCH_CELLS:
                    self._refer(counted, statistics, p_values)
                    counted, held = [], 0
        self._refer(counted, statistics, p_values)
        return statistics, p_values

    def _dofs(self, margins: Sequence[_Margins]) -> list[np.ndarray]:
        """The degrees of freedom of each configuration's table, per entry of ``margins``: the null
        means (:func:`_null_means_batch`) or the nonempty rows and columns
        (:func:`_nonempty_dofs`)."""
        if self._nonempty:
            return [_nonempty_dofs(*entry) for entry in margins]
        return _null_means_batch(margins, self._g_square)

    def _refer(
        self,
        counted: list[_Counted],
        statistics: np.ndarray,
        p_values: np.ndarray,
    ) -> None:
        """Store the statistics and p-values of the counted blocks of :meth:`_given` at their
        ``part``, the degrees of freedom of all the blocks evaluated together."""
        means = self._dofs([block[3] for block in counted])
        for (part, bounds, statistic, _), per_table in zip(counted, means, strict=True):
            statistics[part], p_values[part] = (
                statistic,
                self._table_pvalue(statistic, bounds, per_table),
            )
        count_tests(sum(len(block[0]) for block in counted))

    def _statistic_pvalue(
        self, x: int, y: int, condition_set: Iterable[int]
    ) -> tuple[float, float]:
        """The statistic and p-value of one query."""
        x_int, y_int, cond = _canonical(x, y, condition_set)
        memo = None if cond else self._marginal_memo()
        if memo is not None:
            known, kept_statistics, kept_p_values = memo
            _note_kept([x_int], [y_int], int(not known[x_int, y_int]))
            if not known[x_int, y_int]:
                found = self._counted_statistic_pvalue(x_int, y_int, cond)
                kept_statistics[x_int, y_int], kept_p_values[x_int, y_int] = found
                known[x_int, y_int] = True
            return float(kept_statistics[x_int, y_int]), float(kept_p_values[x_int, y_int])
        return self._counted_statistic_pvalue(x_int, y_int, cond)

    def _counted_statistic_pvalue(
        self, x_int: int, y_int: int, cond: list[int]
    ) -> tuple[float, float]:
        """:meth:`_statistic_pvalue` of the canonical query ``x_int < y_int`` given ``cond``,
        counted."""
        rows = self._rows
        kx = int(self._cardinalities[x_int])
        ky = int(self._cardinalities[y_int])
        layer, m = categorical.configurations(rows.T, self._cardinalities, cond)
        xs = layer * kx + rows[x_int]  # (configuration, x) cell of each row
        ys = layer * ky + rows[y_int]
        n_sx = np.bincount(xs, minlength=m * kx).reshape(m, kx)
        n_sy = np.bincount(ys, minlength=m * ky).reshape(m, ky)
        n_s = n_sx.sum(axis=1)
        cells = xs * ky + rows[y_int]
        if m * kx * ky <= _DENSE_CELLS:
            table = np.bincount(cells, minlength=m * kx * ky)
            occupied = np.flatnonzero(table)
            observed = table[occupied]
        else:
            occupied, observed = np.unique(cells, return_counts=True)
        s, rest = np.divmod(occupied, kx * ky)
        sx, sy = np.divmod(rest, ky)
        expected = n_sx[s, sx] * n_sy[s, sy] / n_s[s]
        if self._g_square:
            statistic = 2.0 * float(np.sum(observed * np.log(observed / expected)))
        else:
            # Each configuration's expected counts sum to its observed ones, so Pearson's sum over
            # every cell, empty ones included, equals this sum over the occupied cells.
            statistic = float(np.sum(observed * (observed / expected))) - float(self._n)
        per_table = self._dofs([(n_sx, n_sy, n_s)])[0]
        dof = float(np.sum(per_table))
        count_tests()
        if dof == 0.0:
            return statistic, self.zero_dof_pvalue
        return statistic, float(chdtrc(dof, max(statistic, 0.0)))

    def batched_call(self, x: int, y: int, condition_sets: Iterable[Iterable[int]]) -> list[float]:
        """Return p-values for one ``(x, y)`` pair over many conditioning sets.

        The result list matches the order of ``condition_sets``, and each p-value equals
        :meth:`__call__`'s. A conditioning set is canonicalized as in :meth:`__call__`. The tables
        of the sets are counted together (see :class:`ChiSquare`); a set with more than
        ``max(4 * n, 65536)`` possible cells, and a single-set batch, take the scalar path.
        """
        condition_sets = list(condition_sets)
        if len(condition_sets) <= 1:
            return [self(x, y, condition_set) for condition_set in condition_sets]
        x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
        conds = [_canonical(x_int, y_int, condition_set)[2] for condition_set in condition_sets]
        return self._pair_statistics(x_int, y_int, conds)[1].tolist()

    def separating_prefix(
        self, x: int, y: int, condition_sets: Sequence[Iterable[int]], alpha: float
    ) -> list[float]:
        """Return the p-values of ``condition_sets``, in order, up to and including the first above
        ``alpha``: the answers a loop of scalar calls that stops at the first separating set gets.

        The sets are evaluated together (:func:`_separating_prefix`); each p-value equals
        :meth:`__call__`'s.
        """
        return _separating_prefix(self, x, y, condition_sets, alpha)

    def first_order_pvalues(self, x: int, y: int, zs: Iterable[int]) -> np.ndarray:
        """First-order (``|S| == 1``) p-values for pair ``(x, y)`` over single conditioners ``zs``.

        Entry ``i`` equals ``self(x, y, (zs[i],))``; ``zs`` must exclude ``x`` and ``y``.
        """
        x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
        return self._pair_statistics(x_int, y_int, [[int(z)] for z in zs])[1]

    def marginal_pvalues(self) -> np.ndarray:
        """All-pairs marginal (``|S| == 0``) p-values as a symmetric ``(d, d)`` matrix.

        Entry ``[x, y]`` equals ``self(x, y, ())``; the diagonal is ``0``. With the categories of
        all columns stacked, column ``v``'s category ``c`` at ``offsets[v] + c``, the Gram matrix of
        the rows' category indicators holds every pair's table: entry ``[i, j]`` counts the rows in
        categories ``i`` and ``j``. Its rows are computed for a few columns ``x`` at a time,
        accumulated over blocks of rows. The counts are integers below ``2**53``, so the float64
        products and sums are exact in any order. A column whose rows of the Gram matrix alone
        exceed the block size takes the scalar path.
        """
        d = self._codes.shape[1]
        out = np.zeros((d, d))
        cards = self._cardinalities
        offsets = np.cumsum(cards) - cards
        total = int(cards.sum())
        x = 0
        while x < d - 1:
            if self._n == 0 or int(cards[x]) * total > BATCH_CELLS:
                out[x, x + 1 :] = [self(x, y) for y in range(x + 1, d)]
                x += 1
                continue
            stop = x + 1
            while stop < d - 1 and int(cards[x : stop + 1].sum()) * total <= BATCH_CELLS:
                stop += 1
            self._marginal_block(out, x, stop, offsets, total)
            x = stop
        return out + out.T

    def _marginal_block(
        self, out: np.ndarray, start: int, stop: int, offsets: np.ndarray, total: int
    ) -> None:
        """Fill ``out[x, y]`` for the columns ``start <= x < stop`` and every ``y > x``."""
        n, d = self._codes.shape
        cards = self._cardinalities
        first = int(offsets[start])
        gram = np.zeros((int(offsets[stop - 1] + cards[stop - 1]) - first, total))
        step = max(1, BATCH_CELLS // total)
        for row in range(0, n, step):
            codes = self._codes[row : row + step]
            indicators = np.zeros((len(codes), total))
            indicators[np.arange(len(codes))[:, None], codes + offsets] = 1.0
            gram += indicators[:, first : first + len(gram)].T @ indicators
        xs, ys = np.triu_indices(d, 1)
        keep = (xs >= start) & (xs < stop)
        xs, ys = xs[keep], ys[keep]
        shapes = cards[xs] * (int(cards.max()) + 1) + cards[ys]
        for shape in np.unique(shapes):
            pairs = np.flatnonzero(shapes == shape)
            kx, ky = int(cards[xs[pairs[0]]]), int(cards[ys[pairs[0]]])
            for at in range(0, pairs.size, max(1, BATCH_CELLS // (kx * ky))):
                part = pairs[at : at + max(1, BATCH_CELLS // (kx * ky))]
                rows = offsets[xs[part], None, None] - first + np.arange(kx)[:, None]
                cols = offsets[ys[part], None, None] + np.arange(ky)
                tables = gram[rows, cols].astype(np.int64)
                out[xs[part], ys[part]] = self._table_pvalues(tables, np.arange(part.size + 1))

    def _pair_statistics(
        self, x: int, y: int, conds: list[list[int]]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Statistics and p-values of the pair ``x < y`` given each canonical set in ``conds``.

        The sets whose tables have at most ``max(4 * n, 65536)`` possible cells are counted in
        blocks, grouped by size (:meth:`_block_statistics`); the others take the scalar path.
        """
        statistics = np.empty(len(conds))
        p_values = np.empty(len(conds))
        n = self._n
        cards = self._cardinalities
        kx, ky = int(cards[x]), int(cards[y])
        cells = kx * ky
        limit = max(DENSE_ROWS * n, DENSE_MIN)
        by_size: dict[int, list[int]] = {}
        configurations = [math.prod(int(cards[c]) for c in cond) for cond in conds]
        for i, cond in enumerate(conds):
            if n == 0 or configurations[i] * cells > limit:
                statistics[i], p_values[i] = self._statistic_pvalue(x, y, cond)
            else:
                by_size.setdefault(len(cond), []).append(i)
        if not by_size:
            return statistics, p_values
        target = self._rows[x] * ky + self._rows[y]  # each row's (x, y) cell
        rows_per_block = max(1, BATCH_CELLS // n)
        for size, members in by_size.items():
            start = 0
            while start < len(members):
                stop, held = start + 1, configurations[members[start]] * cells
                while stop < len(members) and stop - start < rows_per_block:
                    held += configurations[members[stop]] * cells
                    if held > BATCH_CELLS:
                        break
                    stop += 1
                block = members[start:stop]
                statistics[block], p_values[block] = self._block_statistics(
                    target, cells, kx, ky, [conds[i] for i in block], size
                )
                start = stop
        return statistics, p_values

    def _block_statistics(
        self, target: np.ndarray, cells: int, kx: int, ky: int, conds: list[list[int]], size: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Statistics and p-values of one block of conditioning sets of equal ``size``, counted
        together.

        Row ``r`` of set ``i`` falls in configuration ``offset[i] + code``, with ``code`` the
        mixed-radix code of its conditioning categories, the first column most significant: the
        order :func:`~andrey.core.categorical.configurations` numbers them in, and in each
        configuration in cell ``target[r]``. Only the tables of the configurations that occur are
        kept, in that order: when every configuration's table together holds no more cells than
        the block has rows, all are counted and the empty ones dropped; otherwise the occurring
        configurations are numbered first and only their tables counted.
        """
        sets = np.array(conds, dtype=np.intp).reshape(len(conds), size)
        radix = self._cardinalities[sets]
        q = radix.prod(axis=1)
        offset = np.cumsum(q) - q
        total = int(q.sum())
        dtype = self._rows.dtype if total * cells < 2**31 else np.dtype(np.int64)
        if size:
            code = self._rows[sets[:, 0]].astype(dtype, copy=False)
            for j in range(1, size):
                code *= radix[:, j, None].astype(dtype)
                code += self._rows[sets[:, j]]
            code += offset[:, None].astype(dtype)
        else:
            code = np.repeat(offset[:, None].astype(dtype), self._n, axis=1)
        if total * cells <= code.size:
            code *= dtype.type(cells)
            code += target
            tables = np.bincount(code.ravel(), minlength=total * cells).reshape(total, cells)
            occurs = np.einsum("sc->s", tables) > 0
            # rank[c] counts the configurations up to c that occur.
            rank = np.cumsum(occurs)
            if rank[-1] < total:
                tables = tables[occurs]
        else:
            rank = np.cumsum(np.bincount(code.ravel(), minlength=total) > 0)
            index = rank.astype(dtype, copy=False)[code]
            index -= dtype.type(1)
            index *= dtype.type(cells)
            index += target
            tables = np.bincount(index.ravel(), minlength=int(rank[-1]) * cells)
        bounds = np.concatenate(([0], rank[offset + q - 1]))
        return self._table_statistics(tables.reshape(-1, kx, ky), bounds)

    def _table_pvalues(self, tables: np.ndarray, bounds: np.ndarray) -> np.ndarray:
        """P-values of the tests whose ``(kx, ky)`` tables are stacked in ``tables``
        (:meth:`_table_statistics`)."""
        return self._table_statistics(tables, bounds)[1]

    def _table_statistics(
        self, tables: np.ndarray, bounds: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Statistics and p-values of the tests whose ``(kx, ky)`` tables are stacked in ``tables``.

        Test ``i`` owns ``tables[bounds[i]:bounds[i + 1]]``, one table per configuration that
        occurs, in :meth:`__call__`'s order. Each step repeats :meth:`__call__`'s arithmetic on the
        same integer counts, and each test's statistic is ``np.sum`` over its own cells in the order
        :meth:`__call__` visits them, so every p-value equals :meth:`__call__`'s.
        """
        statistic, margins = self._table_sums(tables, bounds)
        per_table = self._dofs([margins])[0]
        p_values = self._table_pvalue(statistic, bounds, per_table)
        count_tests(len(bounds) - 1)
        return statistic, p_values

    def _table_sums(self, tables: np.ndarray, bounds: np.ndarray) -> tuple[np.ndarray, _Margins]:
        """The test statistics and table margins of :meth:`_table_statistics`; :meth:`_dofs` derives
        the degrees of freedom from the margins."""
        m, kx, ky = tables.shape
        n_sx = np.einsum("sxy->sx", tables)
        n_sy = np.einsum("sxy->sy", tables)
        n_s = np.einsum("sx->s", n_sx)
        flat = tables.reshape(-1)
        occupied = np.flatnonzero(flat)
        observed = flat[occupied]
        row = occupied // ky  # the cell's (configuration, x) row of n_sx
        s = row // kx
        expected = n_sx.reshape(-1)[row] * n_sy.reshape(-1)[s * ky + occupied - row * ky] / n_s[s]
        if self._g_square:
            values = observed * np.log(observed / expected)
        else:
            values = observed * (observed / expected)
        sums = _segment_sums(values, np.searchsorted(occupied, bounds * (kx * ky)))
        statistic = 2.0 * sums if self._g_square else sums - float(self._n)
        return statistic, (n_sx, n_sy, n_s)

    def _table_pvalue(
        self, statistic: np.ndarray, bounds: np.ndarray, per_table: np.ndarray
    ) -> np.ndarray:
        """The p-values of tests with ``statistic`` and the null means ``per_table`` of their
        tables, test ``i`` owning ``per_table[bounds[i]:bounds[i + 1]]``."""
        dof = _segment_sums(per_table, bounds)
        out = np.full(len(dof), self.zero_dof_pvalue)
        live = dof != 0
        out[live] = chdtrc(dof[live], np.maximum(statistic[live], 0.0))
        return out


# A conditional covariance's eigenvalue, on the scale of unit-variance columns, at or below this
# marks a direction the conditioning set determines.
_RANK_TOL = 1e-10
# The most bytes of correlation blocks one stacked evaluation of the degenerate Gaussian test holds.
_DG_STACK = 1 << 22
# The conditioning sets whose regressions one degenerate Gaussian test keeps.
_DG_SETS = 4096


class DGTest:
    """Degenerate Gaussian likelihood-ratio test of conditional independence on mixed data.

    The columns are embedded as :class:`~andrey.core.mixed.DegenerateGaussian` describes: a
    categorical variable with ``k`` categories becomes the indicators of ``k - 1`` of them, and
    every embedded column is treated as Gaussian [1]_. The test of ``x`` and ``y`` given ``S`` is
    the likelihood ratio of the linear model of ``x``'s columns on ``y``'s and ``S``'s against the
    one on ``S``'s alone [2]_: ``-n * sum log(1 - rho_i**2)``, with ``rho_i`` the canonical
    correlations of ``x``'s and ``y``'s columns after the linear regression on ``S``'s. Its degrees
    of freedom are the product of the two variables' numbers of columns, and its p-value is the
    chi-square survival function. A direction of ``x`` or ``y`` that ``S`` determines exactly
    carries no information and adds no degree of freedom; with none left, the p-value is ``1``,
    which reads as independence without evidence. On continuous columns only, the statistic is
    ``-n log(1 - r**2)`` with ``r`` the partial correlation.

    The statistic does not depend on the columns' units, and queries are canonicalized as
    :class:`FisherZ`'s are, so the p-value does not depend on the argument order.

    :meth:`batched_call` and the skeleton's stacked scan answer many queries at once and return
    :meth:`__call__`'s p-values exactly. Each conditioning set's eigendecomposition is computed
    once for every query that conditions on it, and the last few thousand sets' are kept for the
    calls after, scalar ones included. The queries are then grouped by shape: the numbers
    of columns of ``x``, ``y``, and ``S``, and the directions kept. A group's products, whiteners,
    and singular values are stacked calls: a stacked NumPy product or decomposition runs, on each
    query's matrix, the BLAS or LAPACK call that query's own call runs, on the same values with the
    same memory layout, so every float operation and its order are those of :meth:`__call__`.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Finite values; categorical columns hold their categories as numbers, each distinct value of
        a column one category.
    categorical : array-like of bool, shape (n_features,), optional
        Marks the categorical columns; ``None`` marks none.

    References
    ----------
    .. [1] Andrews, B., Ramsey, J., and Cooper, G. F. (2019). Learning high-dimensional directed
       acyclic graphs with mixed data-types. Proceedings of Machine Learning Research 104, 4-21.
    .. [2] Andrews, B., Ramsey, J., and Cooper, G. F. (2018). Scoring Bayesian networks of mixed
       variables. International Journal of Data Science and Analytics 6(1), 3-18.
    """

    #: The p-value of a query with zero degrees of freedom, ``1``: the rows hold no evidence for or
    #: against independence. Test-wise deletion sets it to
    #: :data:`~andrey.core.ci_missing.NOT_TESTED` on the test of each block.
    zero_dof_pvalue: float = 1.0

    def __init__(self, data: np.ndarray, categorical: npt.ArrayLike | None = None) -> None:
        self._dg = DegenerateGaussian(data, categorical)
        sd = np.sqrt(np.diag(self._dg.cov))
        self._corr = self._dg.cov / np.outer(sd, sd)
        # Each variable's embedded columns are the consecutive ones from _start, _width of them.
        self._width = np.array([g.size for g in self._dg.groups], dtype=np.intp)
        self._start = np.array([g[0] if g.size else 0 for g in self._dg.groups], dtype=np.intp)
        self._regression = lru_cache(_DG_SETS)(self._fit_regression)

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the p-value for ``x`` independent of ``y`` given ``condition_set``.

        ``condition_set`` is canonicalized to sorted unique ints; ``x`` and ``y`` are ordered so the
        p-value is independent of argument order. A larger p-value means more independence.
        """
        return self._statistic_pvalue(x, y, condition_set)[1]

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The likelihood-ratio statistics and p-values of many queries, one per row.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
        conditioning sets; entry ``i`` holds query ``i``'s statistic and :meth:`__call__`'s p-value.
        """
        return per_query(self._statistic_pvalue, x, y, conditions)

    def _statistic_pvalue(
        self, x: int, y: int, condition_set: Iterable[int]
    ) -> tuple[float, float]:
        """The statistic and p-value of one query."""
        x_int, y_int, cond = _canonical(x, y, condition_set)
        groups = self._dg.groups
        both = np.concatenate([groups[x_int], groups[y_int]])
        block = self._corr[both[:, None], both]
        regression = self._regression(tuple(cond))
        if regression is not None:
            cs, basis, scale = regression
            cross = self._corr[both[:, None], cs] @ basis
            block = block - (cross / scale) @ cross.T
        out = self._block_statistic_pvalue(block, groups[x_int].size)
        count_tests()
        return out

    def batched_call(self, x: int, y: int, condition_sets: Iterable[Iterable[int]]) -> list[float]:
        """Return p-values for one ``(x, y)`` pair over many conditioning sets.

        The result list matches the order of ``condition_sets``, and each p-value equals
        :meth:`__call__`'s. A conditioning set is canonicalized as in :meth:`__call__`.
        """
        x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
        conds = [tuple(_canonical(x_int, y_int, s)[2]) for s in condition_sets]
        return self._pvalues([x_int] * len(conds), [y_int] * len(conds), conds).tolist()

    def separating_prefix(
        self, x: int, y: int, condition_sets: Sequence[Iterable[int]], alpha: float
    ) -> list[float]:
        """Return the p-values of ``condition_sets``, in order, up to and including the first above
        ``alpha``: the answers a loop of scalar calls that stops at the first separating set gets.

        The sets are evaluated together (:func:`_separating_prefix`); each p-value equals
        :meth:`__call__`'s.
        """
        return _separating_prefix(self, x, y, condition_sets, alpha)

    def _canonical_pvalues(
        self, xs: np.ndarray, ys: np.ndarray, conditions: np.ndarray
    ) -> np.ndarray:
        """P-values of the canonical queries ``(xs[i], ys[i], conditions[i])``, in order:
        ``xs[i] < ys[i]``, each row of ``conditions`` sorted and distinct."""
        conds = [tuple(c) for c in conditions.tolist()]
        return self._pvalues(xs.tolist(), ys.tolist(), conds)

    def _pvalues(self, xs: list[int], ys: list[int], conds: list[tuple[int, ...]]) -> np.ndarray:
        """P-values of canonical queries, stacked by shape (see :class:`DGTest`).

        When the stacked evaluation raises, each query takes :meth:`__call__` in order, so the error
        is the one the scalar calls raise.
        """
        try:
            return self._stacked_pvalues(xs, ys, conds)
        except Exception:
            return np.array([self(x, y, c) for x, y, c in zip(xs, ys, conds)], dtype=np.float64)

    def _stacked_pvalues(
        self, xs: list[int], ys: list[int], conds: list[tuple[int, ...]]
    ) -> np.ndarray:
        """:meth:`_pvalues`: each conditioning set regressed once, each shape stacked."""
        out = np.empty(len(xs))
        if not xs:
            return out
        sets: dict[tuple[int, ...], int] = {}
        zid = np.array([sets.setdefault(c, len(sets)) for c in conds], dtype=np.intp)
        regressions = [self._regression(c) for c in sets]
        columns = np.array([0 if r is None else r[0].size for r in regressions], dtype=np.intp)
        kept = np.array([0 if r is None else r[2].size for r in regressions], dtype=np.intp)
        x_arr, y_arr = np.array(xs, dtype=np.intp), np.array(ys, dtype=np.intp)
        px, py = self._width[x_arr], self._width[y_arr]
        keys = np.stack([px, py, columns[zid], kept[zid]], axis=1)
        shapes, group = np.unique(keys, axis=0, return_inverse=True)
        group = group.reshape(-1)
        for g, (gx, gy, gc, gk) in enumerate(shapes.tolist()):
            rows = np.flatnonzero(group == g)
            if not gx or not gy or (gc and not gk):
                # An empty variable, or a set with no direction kept: the scalar calls.
                out[rows] = [self(xs[i], ys[i], conds[i]) for i in rows.tolist()]
                continue
            step = max(1, _DG_STACK // (8 * (gx + gy) * (gx + gy + gc)))
            for at in range(0, rows.size, step):
                part = rows[at : at + step]
                out[part] = self._shape_pvalues(x_arr[part], y_arr[part], zid[part], regressions)
        return out

    def _shape_pvalues(
        self,
        xs: np.ndarray,
        ys: np.ndarray,
        zid: np.ndarray,
        regressions: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None],
    ) -> np.ndarray:
        """P-values of queries of one shape: the same numbers of columns of ``x``, ``y``, and the
        conditioning set, and of its directions kept. ``zid`` indexes each query's set in
        ``regressions``. Each stacked operand has the memory layout of its operand in
        :meth:`__call__` and :func:`_whitener`, so each query's BLAS and LAPACK calls are its
        own."""
        corr = self._corr
        px, py = int(self._width[xs[0]]), int(self._width[ys[0]])
        both = np.concatenate(
            (self._start[xs, None] + np.arange(px), self._start[ys, None] + np.arange(py)), axis=1
        )
        block = corr[both[:, :, None], both[:, None, :]]
        if regressions[zid[0]] is not None:
            sets, inverse = np.unique(zid, return_inverse=True)
            inverse = inverse.reshape(-1)
            parts = [cast("tuple[np.ndarray, ...]", regressions[z]) for z in sets.tolist()]
            cs = np.stack([p[0] for p in parts])[inverse]
            # Each basis column-major, as u[:, keep] is.
            basis = np.swapaxes(np.stack([p[1].T for p in parts])[inverse], 1, 2)
            scale = np.stack([p[2] for p in parts])[inverse]
            cross = corr[both[:, :, None], cs[:, None, :]] @ basis
            block = block - (cross / scale[:, None, :]) @ np.swapaxes(cross, 1, 2)
        values_x, vectors_x = np.linalg.eigh(block[:, :px, :px])
        values_y, vectors_y = np.linalg.eigh(block[:, px:, px:])
        out = np.empty(len(xs))
        full = (values_x > _RANK_TOL).all(axis=1) & (values_y > _RANK_TOL).all(axis=1)
        for i in np.flatnonzero(~full).tolist():
            out[i] = self._block_pvalue(block[i], px)
        count_tests(len(xs))
        if not full.any():
            return out
        # wx.T row-major and wy column-major, as _whitener's column-major whiteners give them.
        wx = vectors_x[full] / np.sqrt(values_x[full])[:, None, :]
        wy = vectors_y[full] / np.sqrt(values_y[full])[:, None, :]
        wx_t = np.ascontiguousarray(np.swapaxes(wx, 1, 2))
        wy = np.swapaxes(np.ascontiguousarray(np.swapaxes(wy, 1, 2)), 1, 2)
        rho = np.linalg.svd(wx_t @ block[full][:, :px, px:] @ wy, compute_uv=False)
        rho = np.minimum(rho, ONE_MINUS_EPS)
        statistic = -self._dg.n * np.sum(np.log1p(-(rho * rho)), axis=1)
        out[full] = chdtrc(px * py, np.maximum(statistic, 0.0))
        return out

    def _fit_regression(
        self, cond: tuple[int, ...]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The embedded columns of the conditioning set ``cond``, the eigen-directions of their
        correlation matrix that are kept, and those directions' eigenvalues; ``None`` when the set
        has no columns. ``_regression`` keeps the results of the last ``_DG_SETS`` sets."""
        cs = self._dg.columns(cond)
        if not cs.size:
            return None
        # Regress on the conditioning columns through their nonzero eigen-directions, so collinear
        # conditioning columns need no inverse.
        w, u = np.linalg.eigh(self._corr[np.ix_(cs, cs)])
        keep = w > _RANK_TOL * w[-1]
        return cs, u[:, keep], w[keep]

    def _block_pvalue(self, block: np.ndarray, px: int) -> float:
        """The p-value from the correlation ``block`` of ``x``'s first ``px`` columns and ``y``'s,
        after the regression on the conditioning set."""
        return self._block_statistic_pvalue(block, px)[1]

    def _block_statistic_pvalue(self, block: np.ndarray, px: int) -> tuple[float, float]:
        """The statistic and p-value of :meth:`_block_pvalue`."""
        wx = _whitener(block[:px, :px])
        wy = _whitener(block[px:, px:])
        dof = wx.shape[1] * wy.shape[1]
        if dof == 0:
            return 0.0, self.zero_dof_pvalue
        rho = np.linalg.svd(wx.T @ block[:px, px:] @ wy, compute_uv=False)
        rho = np.minimum(rho, ONE_MINUS_EPS)
        statistic = -self._dg.n * float(np.sum(np.log1p(-(rho * rho))))
        return statistic, float(chdtrc(dof, max(statistic, 0.0)))


def _whitener(cov: np.ndarray) -> np.ndarray:
    """Map ``cov``'s columns onto unit-variance, uncorrelated ones, dropping null directions."""
    w, u = np.linalg.eigh(cov)
    keep = w > _RANK_TOL
    return u[:, keep] / np.sqrt(w[keep])


# The most pairs one marginal pass of the conditional Gaussian test fits together.
_CG_PAIRS = 4096


class CGTest:
    """Conditional Gaussian likelihood-ratio test of conditional independence on mixed data.

    The variables are fit as :class:`~andrey.core.mixed.ConditionalGaussian` describes: the rows
    split into the cells of the categorical variables' joint categories, the continuous variables
    Gaussian within each cell, with a covariance shrunk toward that of all rows [1]_. With ``l(A)``
    the log-likelihood of the set ``A`` and ``k(A)`` its parameter count, the test of ``x`` and
    ``y`` given ``S`` compares the model of ``x`` given ``y`` and ``S`` with the model of ``x``
    given ``S`` [1]_:

    ``2 * (l(x, y, S) - l(y, S) - l(x, S) + l(S))``

    on ``k(x, y, S) - k(y, S) - k(x, S) + k(S)`` degrees of freedom, a chi-square survival function
    p-value. The expression is symmetric in ``x`` and ``y``. On categorical columns only, the
    statistic is the G-square statistic of :class:`ChiSquare`, with ``(r_x - 1) * (r_y - 1)``
    degrees of freedom for every joint category of ``S``, whether it occurs or not; on continuous
    columns only, it is ``-n log(1 - r**2)`` with ``r`` the partial correlation, on one degree of
    freedom.

    Log-likelihoods are memoized by set, and queries are canonicalized as :class:`FisherZ`'s are.
    :meth:`batched_call`, :meth:`first_order_pvalues`, and :meth:`marginal_pvalues` fit the sets of
    many queries in one :meth:`~andrey.core.mixed.ConditionalGaussian.loglik_many` call and return
    :meth:`__call__`'s p-values exactly.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Finite values; categorical columns hold their categories as numbers, each distinct value of
        a column one category.
    categorical : array-like of bool, shape (n_features,), optional
        Marks the categorical columns; ``None`` marks none.

    References
    ----------
    .. [1] Andrews, B., Ramsey, J., and Cooper, G. F. (2018). Scoring Bayesian networks of mixed
       variables. International Journal of Data Science and Analytics 6(1), 3-18.
    """

    #: The p-value of a query with zero degrees of freedom, ``1``: the rows hold no evidence for or
    #: against independence. Test-wise deletion sets it to
    #: :data:`~andrey.core.ci_missing.NOT_TESTED` on the test of each block.
    zero_dof_pvalue: float = 1.0

    @staticmethod
    def least_rows(size: int, **options: object) -> int:
        """The fewest rows a query given ``size`` conditioning variables is tested on, ``size + 3``:
        the rows that fit ``x``, ``y``, and the set when all are continuous."""
        return size + 3

    def __init__(self, data: np.ndarray, categorical: npt.ArrayLike | None = None) -> None:
        self._cg = ConditionalGaussian(data, categorical)
        self._d: int = np.shape(data)[1]

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the p-value for ``x`` independent of ``y`` given ``condition_set``.

        ``condition_set`` is canonicalized to sorted unique ints; ``x`` and ``y`` are ordered so the
        p-value is independent of argument order. A larger p-value means more independence.
        """
        return self._statistic_pvalue(x, y, condition_set)[1]

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The likelihood-ratio statistics and p-values of many queries, one per row.

        ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
        conditioning sets; entry ``i`` holds query ``i``'s statistic and :meth:`__call__`'s p-value.
        """
        return per_query(self._statistic_pvalue, x, y, conditions)

    def _statistic_pvalue(
        self, x: int, y: int, condition_set: Iterable[int]
    ) -> tuple[float, float]:
        """The statistic and p-value of one query."""
        x_int, y_int, cond = _canonical(x, y, condition_set)
        cg = self._cg
        sets = ([x_int, y_int, *cond], [y_int, *cond], [x_int, *cond], cond)
        ll = [cg.loglik(s) for s in sets]
        k = [cg.dof(s) for s in sets]
        statistic = 2.0 * (ll[0] - ll[1] - ll[2] + ll[3])
        dof = k[0] - k[1] - k[2] + k[3]
        count_tests()
        if dof == 0:
            return statistic, self.zero_dof_pvalue
        return statistic, float(chdtrc(dof, max(statistic, 0.0)))

    def batched_call(self, x: int, y: int, condition_sets: Iterable[Iterable[int]]) -> list[float]:
        """Return p-values for one ``(x, y)`` pair over many conditioning sets.

        The result list matches the order of ``condition_sets``, and each p-value equals
        :meth:`__call__`'s: the four sets of every query are fit in one
        :meth:`~andrey.core.mixed.ConditionalGaussian.loglik_many` call, which gives each set the
        value it gets alone.
        """
        x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
        queries = [(x_int, y_int, _canonical(x_int, y_int, s)[2]) for s in condition_sets]
        return self._pvalues(queries).tolist()

    def separating_prefix(
        self, x: int, y: int, condition_sets: Sequence[Iterable[int]], alpha: float
    ) -> list[float]:
        """Return the p-values of ``condition_sets``, in order, up to and including the first above
        ``alpha``: the answers a loop of scalar calls that stops at the first separating set gets.

        The sets are evaluated together (:func:`_separating_prefix`); each p-value equals
        :meth:`__call__`'s.
        """
        return _separating_prefix(self, x, y, condition_sets, alpha)

    def first_order_pvalues(self, x: int, y: int, zs: Iterable[int]) -> np.ndarray:
        """First-order (``|S| == 1``) p-values for pair ``(x, y)`` over single conditioners ``zs``.

        Entry ``i`` equals ``self(x, y, (zs[i],))``; ``zs`` must exclude ``x`` and ``y``.
        """
        return np.asarray(self.batched_call(x, y, [(int(z),) for z in zs]), dtype=np.float64)

    def marginal_pvalues(self) -> np.ndarray:
        """All-pairs marginal (``|S| == 0``) p-values as a symmetric ``(d, d)`` matrix.

        Entry ``[x, y]`` equals ``self(x, y, ())``; the diagonal is ``0``. The pairs are fit
        together, a few thousand per :meth:`~andrey.core.mixed.ConditionalGaussian.loglik_many`
        call.
        """
        d = self._d
        out = np.zeros((d, d))
        xs, ys = np.triu_indices(d, 1)
        for at in range(0, xs.size, _CG_PAIRS):
            part = slice(at, at + _CG_PAIRS)
            queries = [(x, y, []) for x, y in zip(xs[part].tolist(), ys[part].tolist())]
            out[xs[part], ys[part]] = self._pvalues(queries)
        return out + out.T

    def _pvalues(self, queries: list[tuple[int, int, list[int]]]) -> np.ndarray:
        """P-values of canonical ``(x, y, conditioning set)`` queries, their sets fit together."""
        cg = self._cg
        sets = [s for x, y, c in queries for s in ([x, y, *c], [y, *c], [x, *c], c)]
        ll = cg.loglik_many(sets)
        k = [cg.dof(s) for s in sets]
        quads = range(0, len(sets), 4)
        statistic = [2.0 * (ll[i] - ll[i + 1] - ll[i + 2] + ll[i + 3]) for i in quads]
        dof = np.array([k[i] - k[i + 1] - k[i + 2] + k[i + 3] for i in quads], dtype=np.float64)
        count_tests(len(statistic))
        p = np.asarray(chdtrc(dof, np.maximum(statistic, 0.0)), dtype=np.float64).reshape(-1)
        return np.where(dof == 0, self.zero_dof_pvalue, p)


# The module and class of each nonlinear test. Building one imports only its own module: GPDC's
# loads scikit-learn, which takes a second or more.
NONLINEAR_CLASSES: dict[str, tuple[str, str]] = {
    "kci": ("ci_kernel", "KCI"),
    "rcot": ("ci_kernel", "RCoT"),
    "cmiknn": ("ci_cmiknn", "CMIknn"),
    "gpdc": ("ci_gpdc", "GPDC"),
    "gcm": ("ci_regression", "GCM"),
    "wgcm": ("ci_regression", "WGCM"),
    "pcm": ("ci_regression", "PCM"),
}
NONLINEAR_INDEP_TESTS: tuple[str, ...] = tuple(NONLINEAR_CLASSES)
#: The tests that draw random numbers, which ``seed`` fixes: RCoT's random features, the random
#: tie keys and permutations of CMIknn and GPDC, and the cross-validation folds, forests, sample
#: splits, and multipliers of GCM, wGCM, and PCM. The other tests draw none.
STOCHASTIC_INDEP_TESTS: tuple[str, ...] = ("rcot", "cmiknn", "gpdc", "gcm", "wgcm", "pcm")


def _nonlinear(name: str, data: np.ndarray, **options: Any) -> CITest:
    """Build the nonlinear test ``name`` over ``data`` with ``options``."""
    module, cls = NONLINEAR_CLASSES[name]
    test = getattr(importlib.import_module(f"{__package__}.{module}"), cls)
    return test(data, **options)


# The indep_test registry: a name maps to a factory building a :class:`CITest` over the data. The
# constraint facades resolve their ``indep_test`` argument through :func:`make_indep_test`, and
# :func:`register_indep_test` lets a downstream test or plugin add another under the same Protocol.
# The discrete tests read category codes and the mixed tests a mask of the categorical columns as
# well; the facades check both before a fit.
SHIPPED_INDEP_TESTS: tuple[str, ...] = (
    "fisherz",
    "student_t",
    "normal_scores",
    "chisq",
    "gsq",
    "degen_gauss",
    "cond_gauss",
    *NONLINEAR_INDEP_TESTS,
)
DISCRETE_INDEP_TESTS: tuple[str, ...] = ("chisq", "gsq")
#: The rank-based tests, which rank each column over every row they read; a method whose tests
#: always read several environments does not offer them, as the ranks would mix the environments.
RANK_INDEP_TESTS: tuple[str, ...] = ("normal_scores",)
MIXED_INDEP_TESTS: tuple[str, ...] = ("degen_gauss", "cond_gauss")
#: The tests not yet supported, as the status column of the API reference marks them; the quality
#: gate checks the other nonlinear tests. ``"normal_scores"`` is supported except in ``lpcmci``,
#: whose ``indep_test`` entry says it is experimental there. ``"degen_gauss"`` and ``"cond_gauss"``
#: are supported in ``pc`` and ``fci``, where they were measured, and experimental in the other
#: methods.
EXPERIMENTAL_INDEP_TESTS: tuple[str, ...] = ("gcm",)
#: The shipped tests of continuous data: the partial-correlation and the nonlinear tests.
CONTINUOUS_INDEP_TESTS: tuple[str, ...] = tuple(
    name
    for name in SHIPPED_INDEP_TESTS
    if name not in DISCRETE_INDEP_TESTS and name not in MIXED_INDEP_TESTS
)
_CI_REGISTRY: dict[str, Callable[..., CITest]] = {
    "fisherz": FisherZ,
    "student_t": StudentT,
    "normal_scores": NormalScores,
    "chisq": ChiSquare,
    "gsq": partial(ChiSquare, g_square=True),
    "degen_gauss": DGTest,
    "cond_gauss": CGTest,
    **{name: partial(_nonlinear, name) for name in NONLINEAR_INDEP_TESTS},
}


def is_partial_correlation_test(name: str) -> bool:
    """Whether the test registered as ``name`` is a shipped partial-correlation test, whose degrees
    of freedom are the rows less the size of the conditioning set and a constant."""
    return _CI_REGISTRY.get(name) in (FisherZ, StudentT, NormalScores)


def register_indep_test(name: str, factory: Callable[[np.ndarray], CITest]) -> None:
    """Register a :class:`CITest` factory under ``name`` for selection via ``indep_test``.

    ``factory`` maps a ``(n_samples, n_features)`` data matrix to a ``CITest`` (a callable
    ``test(x, y, condition_set) -> p-value``), and takes the keyword settings
    :func:`make_indep_test` passes, if any. Overwrites any existing entry for ``name``. A variant
    of a shipped test with other settings is ``partial(make_indep_test, "cmiknn", k_cmi=5)``.

    That call alone is enough for every search with an ``indep_test``, the PCMCI family included.
    The family also reads each query's statistic, to order its candidate conditions. A test with a
    many-query ``statistic_pvalues(x, y, conditions) -> (statistics, p_values)``, as the shipped
    tests have, reports its own; for a test without one the family asks the call one query at a
    time and ranks the candidates by p-value, smallest first (:class:`PValueTest`), which it
    reports as the statistic ``-log10(p)``.

    Every index a test is queried with is a column position of the matrix its factory received, and
    a search can call the factory again for the same columns in another order: by default the
    possible-d-separation step of FCI, FCI-JCI, and GFCI visits the variables in
    :func:`~andrey.core.ties.tie_ranks` order and builds its test over the matrix in that order
    (``possible_dsep="order_free"``). A test computed from its matrix needs nothing more. A test
    that does not read its matrix, such as a :class:`~andrey.data.latent.DSepOracle`, must find
    which variable each column of the matrix it receives holds::

        def factory(columns):
            nodes = [
                next(j for j in range(data.shape[1]) if np.array_equal(c, data[:, j]))
                for c in columns.T
            ]
            return DSepOracle(dag, nodes=nodes)

    With ``possible_dsep="fast"`` the step keeps the columns in data order.

    A fit's ``metadata["n_tests"]`` counts a registered test's queries only as the test reports
    them, by calling :func:`count_tests` once per query it computes (:func:`counting_tests`).
    """
    _CI_REGISTRY[name] = factory


def available_indep_tests() -> tuple[str, ...]:
    """The ``indep_test`` names currently resolvable, sorted (shipped plus any registered)."""
    return tuple(sorted(_CI_REGISTRY))


def make_indep_test(
    name: str,
    data: np.ndarray,
    *,
    categorical: npt.ArrayLike | None = None,
    seed: int | None = None,
    degrees_of_freedom: str = "mean",
    lazy: bool = False,
    **options: Any,
) -> CITest:
    """Construct the registered ``indep_test`` ``name`` over ``data``.

    ``options`` are keyword settings for the test's class, such as
    ``make_indep_test("cmiknn", data, k_cmi=5)``; a setting the test lacks raises ``TypeError``.
    ``seed`` reaches the tests that draw random numbers (:data:`STOCHASTIC_INDEP_TESTS`), which
    otherwise use ``ANDREY_SEED``; the other tests ignore it. ``degrees_of_freedom`` reaches the
    categorical tests (:data:`DISCRETE_INDEP_TESTS`, :class:`ChiSquare`); the other tests ignore it.
    ``categorical``, a boolean mask of the categorical columns, reaches the mixed tests
    (:data:`MIXED_INDEP_TESTS`) only; another test given one raises ``ValueError``. Raises
    :class:`NotImplementedError` when ``name`` is not registered, listing what is available. A
    :class:`PartialCorrelationTest` raises :class:`~andrey.core.score.CopiedColumnsError`, naming
    every group of :meth:`~PartialCorrelationTest.copies`, when ``data`` holds columns that repeat
    others up to scale and shift: its tests cannot tell such columns apart.

    ``lazy`` builds a shipped partial-correlation test (``"fisherz"``, ``"student_t"``,
    ``"normal_scores"``) on complete data with lazy correlation, unless ``ANDREY_LAZY_CORRELATION``
    is ``0``: each row of its correlation matrix is computed when a query first reads it, with the
    same values as the whole matrix, and the copied-column check runs on the rows computed, so it
    raises when a query reads one, not here. The other tests ignore it, and so does a backend
    selection that puts the correlation matrix on a GPU (:func:`~andrey.core.stats.corrcoef`).

    ``data`` holding ``NaN`` gives a :class:`~andrey.core.ci_missing.TestwiseDeletion` of the test
    instead: each query reads only the rows observed in all of its columns, and raises where a
    complete-data test raises before any query, such as on copies among its columns.
    """
    try:
        factory = _CI_REGISTRY[name]
    except KeyError:
        raise NotImplementedError(
            f"unknown indep_test {name!r}; registered: {available_indep_tests()}"
        ) from None
    if seed is not None and name in STOCHASTIC_INDEP_TESTS:
        options["seed"] = seed
    if name in DISCRETE_INDEP_TESTS:
        options["degrees_of_freedom"] = degrees_of_freedom
    mixed = name in MIXED_INDEP_TESTS
    if not mixed and categorical is not None:
        raise ValueError(f"indep_test {name!r} reads no column types; categorical must be None")
    if _has_nan(data):
        from .ci_missing import testwise_deletion

        return testwise_deletion(name, factory, data, categorical, options, mixed=mixed)
    if mixed:
        return factory(data, categorical, **options)
    lazily = (
        lazy
        and factory in (FisherZ, StudentT, NormalScores)
        and env.LAZY_CORRELATION.read() is not False
    )
    test = factory(data, lazy=True, **options) if lazily else factory(data, **options)
    if isinstance(test, PartialCorrelationTest) and test.copies():
        raise copies_error(test.copies())
    return test


def _has_nan(data: np.ndarray) -> bool:
    """Whether ``data``, a float array, holds a ``NaN``; any other array holds none."""
    arr = np.asarray(data)
    return arr.dtype.kind == "f" and bool(np.isnan(arr).any())


def pins_blas(test: CITest) -> bool:
    """Whether a skeleton search runs ``test`` with BLAS pinned to one thread.

    A test that sets ``pin_blas`` decides for itself. Otherwise a test whose p-values come from
    matrix algebra, the partial-correlation and the mixed-data tests, is pinned: it then gives the
    same bits whatever the host's thread count, and the partial-correlation tests match the
    one-thread parallel skeleton workers; the chi-square tests call no BLAS. The nonlinear tests set
    it: KCI is unpinned from 2,000 rows, where its kernel products run faster on every BLAS thread
    and its p-values are reproducible for a fixed thread count; RCoT, CMIknn, GPDC, GCM, wGCM, and
    PCM are pinned.
    """
    pin = getattr(test, "pin_blas", None)
    if pin is not None:
        return bool(pin)
    return callable(getattr(test, "to_seed", None)) or isinstance(test, (DGTest, CGTest))


def _second_order(
    corr: np.ndarray, lo: np.ndarray, hi: np.ndarray, s1: np.ndarray, s2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The partial correlations of columns ``lo`` and ``hi`` of ``corr`` given ``s1`` and ``s2`` by
    the first-order recursion, from the six correlations of each block ``[x, y, s1, s2]``, and
    which blocks the result settles as nonsingular.

    ``r_xy.s1``, ``r_x2.s1`` and ``r_y2.s1`` are first-order partial correlations, and
    ``r_xy.s1s2 = (r_xy.s1 - r_x2.s1 r_y2.s1) / sqrt((1 - r_x2.s1^2) (1 - r_y2.s1^2))``. A block
    is settled when the bound ``g + (1 + 2 g) / lambda`` on ``||A^-1||_2`` is below
    ``SECOND_ORDER_LIMIT``, where ``A`` is the block, ``g = 2 / (1 - r12^2)`` bounds the inverse of
    its ``[s1, s2]`` block, and ``lambda = det(M) / trace(M)`` bounds the smallest eigenvalue of the
    2 x 2 Schur complement ``M`` of ``[x, y]``, whose diagonal is ``Var(x | s1, s2)`` and
    ``Var(y | s1, s2)`` (the argument of ``_schur_partial_correlations``). A block whose inverse has
    a 2-norm below ``SECOND_ORDER_LIMIT`` has a smallest eigenvalue far above the threshold of
    :func:`_invert_nonsingular`, so it passes the eigenvalue test; a NaN or a nonpositive variance
    fails the comparison. Unsettled entries of the result are not to be read. The blocks whose
    ``1 - r12^2`` is above ``SECOND_ORDER_FLOOR`` and whose bound on the inverse from ``r12``,
    ``r_x1`` and ``r_y1`` alone is below ``SECOND_ORDER_REACH`` are the only ones that can settle;
    when there are at most ``SECOND_ORDER_LOOP_ROWS`` of them, they are the only ones computed, one
    at a time by :func:`_second_order_float`, which has the same bits.
    """
    r12 = corr[s1, s2]
    with np.errstate(all="ignore"):
        d1 = 1.0 - r12 * r12
        rx1, ry1 = corr[lo, s1], corr[hi, s1]
        ax = 1.0 - rx1 * rx1
        ay = 1.0 - ry1 * ry1
        g = 2.0 / d1
        reach = (d1 > SECOND_ORDER_FLOOR) & (
            g + (1.0 + 2.0 * g) * (ax + ay) / (ax * ay) < SECOND_ORDER_REACH
        )
        if np.count_nonzero(reach) <= SECOND_ORDER_LOOP_ROWS:
            candidates = np.flatnonzero(reach)
            r = np.empty(len(d1), dtype=np.float64)
            settled = np.zeros(len(d1), dtype=bool)
            for i, x, y, a, b in zip(
                candidates.tolist(),
                lo[candidates].tolist(),
                hi[candidates].tolist(),
                s1[candidates].tolist(),
                s2[candidates].tolist(),
            ):
                closed = _second_order_float(corr, x, y, a, b)
                if closed is not None:
                    r[i] = closed
                    settled[i] = True
            return r, settled
        rxy, rx2, ry2 = corr[lo, hi], corr[lo, s2], corr[hi, s2]
        rxy1 = (rxy - rx1 * ry1) / np.sqrt(ax * ay)
        rx21 = (rx2 - rx1 * r12) / np.sqrt(ax * d1)
        ry21 = (ry2 - ry1 * r12) / np.sqrt(ay * d1)
        bx = 1.0 - rx21 * rx21
        by = 1.0 - ry21 * ry21
        r = (rxy1 - rx21 * ry21) / np.sqrt(bx * by)
        pxx = ax * bx
        pyy = ay * by
        smallest = pxx * pyy * (1.0 - r * r) / (pxx + pyy)
        bound = g + (1.0 + 2.0 * g) / smallest
        settled = (
            (d1 > 0.0)
            & (ax > 0.0)
            & (ay > 0.0)
            & (bx > 0.0)
            & (by > 0.0)
            & (smallest > 0.0)
            & (bound < SECOND_ORDER_LIMIT)
        )
    return r, settled


def _second_order_float(corr: np.ndarray, x: int, y: int, s1: int, s2: int) -> float | None:
    """:func:`_second_order` of the one block ``[x, y, s1, s2]`` of ``corr``, read as Python floats,
    with its bits: the partial correlation, or ``None`` when the block is not settled."""
    r12 = corr.item(s1, s2)
    d1 = 1.0 - r12 * r12
    if not d1 > SECOND_ORDER_FLOOR:
        return None
    rx1 = corr.item(x, s1)
    ry1 = corr.item(y, s1)
    ax = 1.0 - rx1 * rx1
    ay = 1.0 - ry1 * ry1
    if not (ax > 0.0 and ay > 0.0):
        return None
    g = 2.0 / d1
    if not g + (1.0 + 2.0 * g) * (ax + ay) / (ax * ay) < SECOND_ORDER_REACH:
        return None
    rxy1 = (corr.item(x, y) - rx1 * ry1) / math.sqrt(ax * ay)
    rx21 = (corr.item(x, s2) - rx1 * r12) / math.sqrt(ax * d1)
    ry21 = (corr.item(y, s2) - ry1 * r12) / math.sqrt(ay * d1)
    bx = 1.0 - rx21 * rx21
    by = 1.0 - ry21 * ry21
    pxx = ax * bx
    pyy = ay * by
    if not (pxx > SECOND_ORDER_VARIANCE and pyy > SECOND_ORDER_VARIANCE):
        return None
    r = (rxy1 - rx21 * ry21) / math.sqrt(bx * by)
    smallest = pxx * pyy * (1.0 - r * r) / (pxx + pyy)
    if not smallest > 0.0:
        return None
    if not g + (1.0 + 2.0 * g) / smallest < SECOND_ORDER_LIMIT:
        return None
    return r


def _cholesky_lower(blocks: np.ndarray) -> np.ndarray:
    """The lower Cholesky factors of a ``(k, k)`` matrix or an ``(N, k, k)`` stack, with every entry
    of NaN for a matrix that is not positive definite. Each factor is that of its matrix alone.
    The caller ignores the invalid-value warning that NumPy's gufunc raises for such a matrix."""
    if _CHOLESKY_LO is not None:
        return _CHOLESKY_LO(blocks, signature="d->d")
    try:
        return np.linalg.cholesky(blocks)
    except np.linalg.LinAlgError:
        flat = blocks.reshape(-1, *blocks.shape[-2:])
        out = np.empty_like(flat)
        for i, matrix in enumerate(flat):
            try:
                out[i] = np.linalg.cholesky(matrix)
            except np.linalg.LinAlgError:
                out[i] = np.nan
        return out.reshape(blocks.shape)


def _cholesky_partial_correlations(
    blocks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """The partial correlations of the last two variables given the others, from each block's
    Cholesky factor, which blocks the factor settles as nonsingular, which blocks are certified to
    pass the eigenvalue test, and whether a block is certified singular.

    ``blocks`` is an ``(N, k, k)`` stack of correlation submatrices ordered ``[*S, x, y]``. The
    last row of the factor ``L`` of a block holds the factor of the 2 x 2 Schur complement of ``x``
    and ``y`` given ``S`` in its last two entries, ``l21`` and ``l22``, so ``r = l21 / sqrt(l21^2 +
    l22^2)``. A block is settled when the factor of the block less ``tau I`` exists, with ``tau =
    BOUND_MARGIN * SINGULAR_RTOL * k``, and its own factor has a positive last pivot: a Cholesky
    factor that exists certifies a positive definite matrix up to rounding far below ``tau``, so the
    smallest eigenvalue is above ``tau``, which is ``BOUND_MARGIN * SINGULAR_RTOL`` times a bound
    of the largest eigenvalue, ``k``, and the block passes the eigenvalue test of
    :func:`_invert_nonsingular`. A block that is not positive definite, or that the shift rejects,
    is unsettled, and its own factor is not taken. An unsettled block is certified when the factor
    of the block less ``NONSINGULAR_MARGIN * SINGULAR_RTOL * k I`` exists: its smallest eigenvalue
    is above that, so it passes the eigenvalue test as well, which a certified block is spared.
    The factor of an unsettled block less ``SINGULAR_MARGIN * SINGULAR_RTOL I`` that does not exist
    certifies it singular, when the block has at most ``SINGULAR_FACTOR_MAX`` columns, a unit
    diagonal and finite entries: the eigenvalue test rejects it, as it rejects a stack that holds
    it. Any other unsettled block is left to that test. Each result depends on its own block only.
    Unsettled entries of the partial correlations are not to be read.
    :func:`_cholesky_partial_correlation` computes the same bits for one block.
    """
    k = blocks.shape[-1]
    with np.errstate(all="ignore"):
        factored = _cholesky_lower(blocks - _shift(k, BOUND_MARGIN))[:, k - 1, k - 1] > 0.0
        if factored.all():
            r, settled = _last_row_correlation(_cholesky_lower(blocks), k)
            if settled.all():
                return r, settled, settled, False
            certified = settled.copy()
        elif factored.any():
            r = np.empty(len(blocks), dtype=np.float64)
            settled = factored
            rows = np.flatnonzero(factored)
            r[rows], settled[rows] = _last_row_correlation(_cholesky_lower(blocks[rows]), k)
            certified = settled.copy()
        else:
            r, settled, certified = (
                np.empty(len(blocks), dtype=np.float64),
                factored,
                factored.copy(),
            )
        rest = np.flatnonzero(~settled)
        unsettled = blocks if len(rest) == len(blocks) else blocks[rest]
        shifts = _shifts(k)
        passed = _cholesky_lower(unsettled[None] - shifts[:, None])[..., k - 1, k - 1] > 0.0
        certified[rest] = passed[0]
        singular = (
            len(shifts) == 2 and not passed[1].all() and _certifies_singular(unsettled[~passed[1]])
        )
        return r, settled, certified, singular


def _certified_nonsingular(blocks: np.ndarray) -> np.ndarray:
    """Which blocks of the ``(N, k, k)`` stack ``blocks`` are certified to pass the eigenvalue test
    of :func:`_invert_nonsingular`: those whose factor less ``NONSINGULAR_MARGIN * SINGULAR_RTOL *
    k I`` exists, in any order of the columns (the last pivot is NaN for a matrix that has none), as
    :func:`_cholesky_partial_correlations` certifies an unsettled block. Each entry depends on its
    own block only."""
    k = blocks.shape[-1]
    with np.errstate(all="ignore"):
        return _cholesky_lower(blocks - _shift(k, NONSINGULAR_MARGIN))[:, k - 1, k - 1] > 0.0


def _certifies_singular(blocks: np.ndarray) -> bool:
    """Whether ``blocks``, the unsettled blocks whose factor less ``SINGULAR_MARGIN *
    SINGULAR_RTOL I`` does not exist, hold one that the eigenvalue test rejects: some block, and
    every entry finite with a trace of at least ``k`` less ``1e-8 k``, so the factor failed on the
    smallest eigenvalue and not on a NaN, and the largest eigenvalue, at least the mean of the
    diagonal, is at least 1 less ``1e-8``."""
    if not len(blocks):
        return False
    k = blocks.shape[-1]
    return bool(
        math.isfinite(blocks.sum()) and (blocks.trace(axis1=1, axis2=2) >= k * (1.0 - 1e-8)).all()
    )


def _last_row_correlation(low: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """The partial correlations that the last rows of the ``(N, k, k)`` Cholesky factors ``low`` of
    ``[*S, x, y]`` blocks give, and which of them have a positive last pivot."""
    l21 = low[:, k - 1, k - 2]
    l22 = low[:, k - 1, k - 1]
    return l21 / np.sqrt(l21 * l21 + l22 * l22), l22 > 0.0


@lru_cache(maxsize=64)
def _shift(k: int, margin: float) -> np.ndarray:
    """The ``k x k`` matrix ``margin * SINGULAR_RTOL * k * I``, which the shifted factors of
    :func:`_cholesky_partial_correlations` take off a block (read only)."""
    shift = margin * SINGULAR_RTOL * k * np.eye(k)
    shift.flags.writeable = False
    return shift


@lru_cache(maxsize=64)
def _shifts(k: int) -> np.ndarray:
    """The shifts of the factors that tell an unsettled block of ``k`` columns from one that
    passes the eigenvalue test and from a singular one, as a ``(2, k, k)`` stack, or the first alone
    as a ``(1, k, k)`` stack when ``k`` is above ``SINGULAR_FACTOR_MAX`` (read only)."""
    shifts = [_shift(k, NONSINGULAR_MARGIN)]
    if k <= SINGULAR_FACTOR_MAX:
        shifts.append(SINGULAR_MARGIN * SINGULAR_RTOL * np.eye(k))
    stack = np.stack(shifts)
    stack.flags.writeable = False
    return stack


def _cholesky_partial_correlation(block: np.ndarray) -> tuple[float | None, bool, bool]:
    """:func:`_cholesky_partial_correlations` of one ``(k, k)`` block, with its bits: the partial
    correlation of a settled block as a float, ``None`` when it is not settled, whether the block is
    certified to pass the eigenvalue test, and whether it is certified singular."""
    k = block.shape[0]
    with np.errstate(all="ignore"):
        if _cholesky_lower(block - _shift(k, BOUND_MARGIN)).item(k - 1, k - 1) > 0.0:
            low = _cholesky_lower(block)
            l21 = low.item(k - 1, k - 2)
            l22 = low.item(k - 1, k - 1)
            if l22 > 0.0:
                return l21 / math.sqrt(l21 * l21 + l22 * l22), True, False
        shifts = _shifts(k)
        passed = _cholesky_lower(block[None] - shifts)[:, k - 1, k - 1] > 0.0
        singular = len(shifts) == 2 and not passed[1] and _certifies_singular(block[None])
        return None, bool(passed[0]), bool(singular)


def _invert_nonsingular(stack: np.ndarray, certified: np.ndarray | None = None) -> np.ndarray:
    """Invert a ``(N, k, k)`` stack of correlation submatrices; raise if any is singular.

    A submatrix is singular when its smallest eigenvalue is at most ``SINGULAR_RTOL`` times its
    largest; :class:`ValueError` reports it. ``np.linalg.inv`` alone does not decide this: it raises
    only on an exactly zero pivot, which OpenBLAS reaches on a duplicated column while Apple
    Accelerate can return a finite inverse instead. The eigenvalues decide on every backend.

    Most rows are settled from the inverse without eigenvalues. Each submatrix ``A`` is a principal
    submatrix of a sample correlation matrix: unit diagonal, positive semidefinite up to rounding.
    So ``lambda_max(A) <= trace(A) <= k``. The eigenvalue of smallest magnitude is
    ``1 / ||A^-1||_2 >= 1 / (k * max |A^-1_ij|)``, and when that is far above the rounding it is
    positive, so it is ``lambda_min(A)``. With ``c = BOUND_MARGIN * SINGULAR_RTOL``, a row whose
    inverse has every entry below ``1 / (c * k**2)`` thus has ``lambda_min > c * lambda_max`` and
    passes the eigenvalue test. The bound reads every entry of the computed inverse, not only its
    trace or diagonal, so a NaN, an infinity, or a single huge entry fails it. The LU inverse is
    backward stable on every LAPACK, so the computed inverse of a nearly singular matrix has
    entries of order ``1 / lambda_min`` and fails the bound. ``BOUND_MARGIN`` absorbs the rounding
    of the inverse and the eigenvalues.

    The rows that fail the bound take the eigenvalue test, except the rows that ``certified`` marks:
    the caller has shown that they pass it. When ``np.linalg.inv`` raises, the whole stack takes
    it, and the inversion raises again if no row is singular.
    """
    try:
        inv = np.linalg.inv(stack)
    except np.linalg.LinAlgError:
        inv = None
    if inv is None:
        _raise_if_singular(stack)
        return np.linalg.inv(stack)
    size = stack.shape[-1]
    limit = 1.0 / (BOUND_MARGIN * SINGULAR_RTOL * size * size)
    if certified is not None and certified.all():
        return inv
    unsettled = _unsettled(inv, limit)
    if certified is not None:
        unsettled &= ~certified
    if unsettled.any():
        _raise_if_singular(stack[unsettled])
    return inv


def _unsettled(inv: np.ndarray, limit: float) -> np.ndarray:
    """Which matrices of the ``(N, k, k)`` stack of inverses ``inv`` the bound of
    :func:`_invert_nonsingular` leaves to the eigenvalue test: those with an entry of magnitude at
    least ``limit``, a NaN, or an infinity.

    The largest magnitude of a matrix is the larger of its largest entry and its negated smallest,
    which are read in place; the absolute value of the stack would be a second array of its size.
    """
    return ~(np.maximum(inv.max(axis=(1, 2)), -inv.min(axis=(1, 2))) < limit)  # NaN fails too


def _raise_if_singular(stack: np.ndarray) -> None:
    """Raise :class:`ValueError` if a matrix of the ``(N, k, k)`` stack is singular.

    A matrix is singular when its smallest eigenvalue is at most ``SINGULAR_RTOL`` times its
    largest.
    """
    w = np.linalg.eigvalsh(stack)  # (N, k), ascending per row
    if (w[:, 0] <= w[:, -1] * SINGULAR_RTOL).any():
        raise SingularCorrelationError(SINGULAR_MESSAGE)


def _separating_prefix(
    test: Any, x: int, y: int, condition_sets: Sequence[Iterable[int]], alpha: float
) -> list[float]:
    """``test``'s p-values of ``condition_sets`` up to and including the first above ``alpha``.

    One ``batched_call`` evaluates every set; the sets after the first separating one are computed
    and dropped. When that call raises, the sets are tested one scalar call at a time, stopping at
    the first separating one, so an error surfaces only from a set the scalar loop reaches.
    """
    try:
        pvalues = list(test.batched_call(x, y, condition_sets))
    except Exception:
        pvalues = None
    if pvalues is not None:
        for i, p in enumerate(pvalues):
            if p > alpha:
                return pvalues[: i + 1]
        return pvalues
    out: list[float] = []
    for condition_set in condition_sets:
        out.append(test(x, y, condition_set))
        if out[-1] > alpha:
            break
    return out


def _pvalues_until_separated(
    test: Any, x: np.ndarray, y: np.ndarray, conditions: np.ndarray, alpha: float
) -> np.ndarray:
    """``test``'s p-values of the stacked queries ``x``, ``y``, and ``conditions`` up to and
    including the first above ``alpha``.

    One ``statistic_pvalues`` call evaluates every query, and the queries after the first
    separating one are computed and dropped. A call that raises, or that divides by zero,
    overflows, or makes an invalid value, where a scalar call raises or answers otherwise, is
    replaced by scalar calls that stop at the first separating query.
    """
    x = np.asarray(x, dtype=np.intp)
    y = np.asarray(y, dtype=np.intp)
    conditions = np.asarray(conditions, dtype=np.intp).reshape(len(x), -1)
    try:
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            pvalues = np.asarray(test.statistic_pvalues(x, y, conditions)[1], dtype=np.float64)
    except Exception:
        pvalues = None
    if pvalues is not None:
        above = np.flatnonzero(pvalues > alpha)
        return pvalues[: above[0] + 1] if above.size else pvalues
    out: list[float] = []
    for a, b, condition_set in zip(x.tolist(), y.tolist(), conditions.tolist(), strict=True):
        out.append(test(a, b, condition_set))
        if out[-1] > alpha:
            break
    return np.array(out, dtype=np.float64)


def _canonical(x: int, y: int, condition_set: Iterable[int]) -> tuple[int, int, list[int]]:
    """Canonicalize a query to ordered ints and a sorted-unique conditioning set."""
    cond = sorted(set(map(int, condition_set)))
    x_int, y_int = (int(x), int(y)) if x < y else (int(y), int(x))
    assert x_int not in cond and y_int not in cond, "x, y cannot be in condition_set."
    return x_int, y_int, cond


def _canonical_ranked(
    x: int, y: int, condition_set: Iterable[int], rank: Sequence[int]
) -> tuple[int, int, list[int]]:
    """:func:`_canonical` of a query to a test that holds data column ``j`` at index ``rank[j]``."""
    return _canonical(rank[x], rank[y], [rank[c] for c in condition_set])


def per_query(
    answer: Callable[[int, int, list[int]], tuple[float, float]],
    x: npt.ArrayLike,
    y: npt.ArrayLike,
    conditions: npt.ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """The statistics and p-values of many queries, ``answer(x, y, condition_set)`` one at a time.

    ``x`` and ``y`` are ``(N,)`` int arrays and ``conditions`` the ``(N, m)`` int array of
    conditioning sets.
    """
    xs = np.asarray(x, dtype=np.intp)
    ys = np.asarray(y, dtype=np.intp)
    conds = np.asarray(conditions, dtype=np.intp).reshape(len(xs), -1)
    statistics = np.empty(len(xs), dtype=np.float64)
    p_values = np.empty(len(xs), dtype=np.float64)
    for k in range(len(xs)):
        statistics[k], p_values[k] = answer(int(xs[k]), int(ys[k]), conds[k].tolist())
    return statistics, p_values


_TINY = float(np.finfo(np.float64).tiny)


def p_value_statistic(p_values: npt.ArrayLike) -> np.ndarray:
    """The statistic of a test that reports only p-values: ``-log10`` of the p-value.

    It is ``0`` for a p-value of ``1`` and grows as the p-value shrinks, so a search that ranks
    candidates by the absolute statistic, largest first, ranks them by p-value, smallest first. A
    p-value below the smallest normal float reads as that float, which keeps the statistic finite.
    """
    return np.abs(np.log10(np.clip(np.asarray(p_values, dtype=np.float64), _TINY, 1.0)))


def p_value_statistics(
    test: CITest, x: npt.ArrayLike, y: npt.ArrayLike, conditions: npt.ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """The statistics and p-values of many queries to a test that reports only p-values.

    Each query is asked alone as ``test(x, y, condition_set)``, and its statistic is
    :func:`p_value_statistic` of the p-value. ``x`` and ``y`` are ``(N,)`` int arrays and
    ``conditions`` the ``(N, m)`` int array of conditioning sets.
    """

    def answer(a: int, b: int, condition_set: list[int]) -> tuple[float, float]:
        p = float(test(a, b, condition_set))
        return float(p_value_statistic(p)), p

    return per_query(answer, x, y, conditions)


class PValueTest:
    """A test that reports only p-values, with the many-query ``statistic_pvalues`` of the shipped
    tests.

    The PCMCI family asks ``statistic_pvalues(x, y, conditions)`` for the statistics and p-values
    of many queries at once and orders its candidate conditions by the statistic. This adapter
    answers that call from ``test(x, y, condition_set)`` one query at a time
    (:func:`p_value_statistics`), so a test registered with :func:`register_indep_test` that
    implements the :class:`CITest` call alone works there; the family then ranks candidates by
    p-value, smallest first.
    """

    def __init__(self, test: CITest) -> None:
        self.test = test

    def __call__(self, x: int, y: int, condition_set: Iterable[int] = ()) -> float:
        """Return the wrapped test's p-value for ``x`` independent of ``y`` given
        ``condition_set``."""
        return self.test(x, y, condition_set)

    def statistic_pvalues(
        self, x: npt.ArrayLike, y: npt.ArrayLike, conditions: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray]:
        """Statistics and p-values of many queries, as :func:`p_value_statistics` gives them."""
        return p_value_statistics(self.test, x, y, conditions)
