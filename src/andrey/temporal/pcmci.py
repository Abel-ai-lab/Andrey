"""PCMCI: the lagged causal links of a multivariate time series.

PCMCI runs two steps over the lagged copies ``X^i_{t-tau}`` of the variables, ``tau = 1 ..
tau_max``:

1. **PC1 condition selection.** For each variable ``X^j_t``, every lagged variable starts as a
   candidate parent. Round ``p = 0, 1, ...`` tests each candidate against ``X^j_t`` given the ``p``
   strongest other candidates, then drops the candidates whose p-value exceeds ``pc_alpha``. A
   candidate's strength is the smallest absolute test statistic it has had so far; the survivors
   are re-sorted by it, strongest first, after each round. Strengths equal to ``KEY_DP`` decimals
   are ordered by :func:`~andrey.core.ties.tie_ranks` of their variables, then by lag, so the
   order follows the variables when the columns are reordered. The rounds stop when no candidate
   has ``p`` others left to condition on.
2. **MCI.** Every link ``X^i_{t-tau} -> X^j_t`` is tested given the selected parents of ``X^j_t``
   (without ``X^i_{t-tau}``) and the selected parents of ``X^i_t`` shifted ``tau`` steps back. The
   link is significant when its p-value is at most ``alpha_level``. With ``fdr_method="fdr_bh"``,
   the p-values of all the links are first corrected together
   (:func:`~andrey.core.fdr.corrected_pvalues`), and a link is significant when its corrected
   p-value is at most ``alpha_level``.

Every test reads one lagged design matrix: column ``lag * n + i`` holds ``X^i_{t-lag}`` for ``lag =
0 .. 2 * tau_max``, over the ``T - 2 * tau_max`` time steps where all those lags exist, so every
test uses the same samples, unless the series has missing values: then each test reads the design
rows observed in all of its columns (:func:`design_test`). ``indep_test`` names any registered
conditional-independence test (:func:`~andrey.core.ci.make_indep_test`) built over the design, its
categorical mask repeated for every lag. A PC1 round tests all of a target's candidates in one call,
and MCI tests all links into a target together, grouped by conditioning-set size. Any object with
``statistic_pvalues(x, y, conditions) -> (statistics, p_values)`` over the design's column indices
can drive :func:`pc1` and :func:`mci`: a candidate's strength is its test statistic: the partial
correlation, the chi-square or G-square statistic, the likelihood ratio of the mixed-data tests,
CMIknn's estimate of the conditional mutual information, GPDC's squared distance correlation, RCoT's
statistic, or KCI's relative to its mean under independence. A registered test that reports only
p-values is asked one query at a time and its candidates are ranked by p-value, smallest first
(:class:`~andrey.core.ci.PValueTest`).

A partial correlation is the correlation of the residuals of ``x`` and ``y`` after a least-squares
fit on the conditioning columns. The partial-correlation tests, ``"student_t"``
(:class:`~andrey.core.ci.StudentT`) and ``"fisherz"`` (:class:`~andrey.core.ci.FisherZ`), take it
from the ``[x, y, *S]`` correlation submatrix, by the closed form for two conditioners and the
Cholesky factor for more, or by its inverse where it is nearly singular; when that submatrix is
singular to working precision, as lagged copies of a strongly autocorrelated series can make it,
:class:`DesignTest` takes it from the residuals of the design instead (:func:`design_test`).

References
----------
Runge, J., Nowack, P., Kretschmer, M., Flaxman, S., and Sejdinovic, D. (2019). Detecting and
quantifying causal associations in large nonlinear time series datasets. Science Advances 5(11),
eaau4996. https://doi.org/10.1126/sciadv.aau4996
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import numpy as np

from andrey.core import backend
from andrey.core.ci import (
    FisherZ,
    PartialCorrelationTest,
    PValueTest,
    SingularCorrelationError,
    StudentT,
    make_indep_test,
)
from andrey.core.ci_missing import (
    NOT_TESTED,
    PartialCorrelationDeletion,
    RowCounts,
    TestwiseDeletion,
    not_tested,
    testwise_deletion,
)
from andrey.core.fdr import check_fdr_method, corrected_pvalues
from andrey.core.score import CopiedColumnsError, copies_error
from andrey.core.ties import KEY_DP, tie_ranks

if TYPE_CHECKING:
    from andrey.core.knowledge import LaggedConstraints

# A lagged variable ``(i, lag)``: variable ``i`` at time ``t - lag``.
Link = tuple[int, int]


class LinkTest(Protocol):
    """A conditional-independence test that reports its statistics with the p-values.

    Built once over the lagged design matrix and called with its column indices. A larger p-value
    means more independence; a larger absolute statistic means a stronger dependence.
    """

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Test ``x[i]`` against ``y[i]`` given the columns ``conditions[i]``, for every row.

        ``x`` and ``y`` have shape ``(N,)`` and ``conditions`` shape ``(N, m)``: every query has
        ``m`` conditioners. Returns the ``(N,)`` statistics and p-values.
        """
        ...


# The partial-correlation tests, which a :class:`DesignTest` answers where their correlation
# submatrix is singular.
PARTIAL_CORRELATION_TESTS: dict[str, type[PartialCorrelationTest]] = {
    "student_t": StudentT,
    "fisherz": FisherZ,
}


@dataclass(frozen=True)
class PCMCIResult:
    """The PC1 parents and the MCI results of one PCMCI run.

    ``parents[j]`` holds the ``(i, lag)`` parents PC1 selected for variable ``j``, strongest first.
    ``statistics``, ``p_values``, and ``graph`` have shape ``(tau_max, n, n)``: entry
    ``[lag - 1, i, j]`` belongs to the link ``X^i_{t-lag} -> X^j_t``, and ``graph`` is
    ``p_values <= alpha_level``. A link the knowledge forbids reads statistic 0 and p-value 1, and
    a required one 1 and 0. With ``fdr_method``, ``p_values`` holds the corrected p-values
    (:func:`~andrey.core.fdr.corrected_pvalues`).
    """

    parents: tuple[tuple[Link, ...], ...]
    statistics: np.ndarray
    p_values: np.ndarray
    graph: np.ndarray


class DesignTest:
    """A partial-correlation test over a lagged design that answers every query it can.

    A call goes to ``test.statistic_pvalues`` first. When it raises
    :class:`~andrey.core.ci.SingularCorrelationError`, each query of that call is asked alone, and a
    query whose ``[x, y, *S]`` correlation submatrix is singular gets its partial correlation from
    the least-squares residuals of ``design``
    (:meth:`~andrey.core.ci.PartialCorrelationTest.residual_statistic_pvalues`). A call that does
    not raise returns ``test``'s results unchanged.
    """

    def __init__(
        self, test: PartialCorrelationTest | PartialCorrelationDeletion, design: np.ndarray
    ) -> None:
        self.test = test
        self.design = design

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Test ``x[i]`` against ``y[i]`` given the columns ``conditions[i]``, for every row."""
        try:
            return self.test.statistic_pvalues(x, y, conditions)
        except SingularCorrelationError:
            pass
        statistics = np.empty(len(x), dtype=np.float64)
        p_values = np.empty(len(x), dtype=np.float64)
        for k in range(len(x)):
            query = (x[k : k + 1], y[k : k + 1], conditions[k : k + 1])
            try:
                statistic, p_value = self.test.statistic_pvalues(*query)
            except SingularCorrelationError:
                statistic, p_value = self.test.residual_statistic_pvalues(self.design, *query)
            statistics[k], p_values[k] = statistic[0], p_value[0]
        return statistics, p_values

    def conditionable(
        self, x: int, y: int, ordered: Iterable[int], limit: int | None = None
    ) -> list[int]:
        """:func:`conditionable` of ``test``."""
        return conditionable(self.test, x, y, ordered, limit)

    def count_not_tested(self, x: int, y: int, queries: int) -> None:
        """:func:`count_not_tested` of ``test``."""
        count_not_tested(self.test, x, y, queries)


def design_test(
    indep_test: str,
    data: np.ndarray,
    tau_max: int,
    *,
    categorical: np.ndarray | None = None,
    seed: int | None = None,
    degrees_of_freedom: str = "mean",
    rows: np.ndarray | None = None,
) -> LinkTest:
    """The ``indep_test`` test over the lagged design of ``data``.

    A partial-correlation test (:data:`PARTIAL_CORRELATION_TESTS`) comes as a :class:`DesignTest`.
    Any other name is built by :func:`~andrey.core.ci.make_indep_test` over the design, with
    ``categorical``, the mask of the categorical columns of ``data``, repeated for every lag, and
    ``seed``, which the randomized tests take, and ``degrees_of_freedom``, which the categorical
    tests take. A registered test that reports no statistics, one
    without ``statistic_pvalues``, is asked one query at a time
    (:class:`~andrey.core.ci.PValueTest`) and ranks the candidates by p-value, smallest first.
    Raises :class:`NotImplementedError` when ``indep_test`` is not registered and, for a
    partial-correlation test, :class:`~andrey.core.score.CopiedColumnsError` when design columns
    repeat others up to scale and shift: a variable that copies another, at the same step or some
    lags apart. A copy at one step repeats at every lag of the design, so the error names each
    group that holds a lag-0 column, by :func:`design_column_name`.

    A series with ``NaN`` gets a design with ``NaN`` in every row that reads a missing value, and
    the test deletes rows per test (:mod:`andrey.core.ci_missing`): each query reads the design
    rows observed in all of its columns. Two columns are then copies when they repeat each other on
    the rows where both are observed.

    ``rows`` masks design rows (time steps ``2 * tau_max`` to ``T - 1``): tests read marked effect
    steps with lagged values from every earlier step.
    """
    mask = None if categorical is None else np.tile(categorical, 2 * tau_max + 1)
    design = lagged_design(data, 2 * tau_max)
    if rows is not None:
        design = design[rows]
    return column_test(
        indep_test,
        design,
        data.shape[1],
        categorical=mask,
        seed=seed,
        degrees_of_freedom=degrees_of_freedom,
    )


class RankedDesignTest:
    """A test over the lagged design of the data's columns in rank order, asked in data columns.

    ``by_rank[k]`` is the data column at position ``k`` of the test's data. A query's design column
    ``lag * n + i`` reaches ``test`` as ``lag * n + back[i]``, where ``back`` inverts ``by_rank``,
    each conditioning set sorted, so every column order of the data asks ``test`` the same queries
    over the same matrix and gets the same bits back.
    """

    def __init__(self, test: LinkTest, by_rank: np.ndarray) -> None:
        self.test = test
        self.n_vars = len(by_rank)
        self.back = np.argsort(by_rank)

    def _moved(self, columns: np.ndarray) -> np.ndarray:
        lag, i = np.divmod(np.asarray(columns, dtype=np.intp), self.n_vars)
        return lag * self.n_vars + self.back[i]

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Test ``x[i]`` against ``y[i]`` given the columns ``conditions[i]``, for every row."""
        moved = np.sort(self._moved(conditions), axis=1)
        return self.test.statistic_pvalues(self._moved(x), self._moved(y), moved)

    def conditionable(
        self, x: int, y: int, ordered: Iterable[int], limit: int | None = None
    ) -> list[int]:
        """:func:`conditionable` of ``test``, asked and answered in data columns."""
        ordered = list(ordered)
        moved = self._moved(np.array([x, y, *ordered], dtype=np.intp)).tolist()
        back = dict(zip(moved[2:], ordered))
        return [back[c] for c in conditionable(self.test, moved[0], moved[1], moved[2:], limit)]

    def count_not_tested(self, x: int, y: int, queries: int) -> None:
        """:func:`count_not_tested` of ``test``, asked in data columns."""
        moved = self._moved(np.array([x, y], dtype=np.intp)).tolist()
        count_not_tested(self.test, moved[0], moved[1], queries)


def ranked_design_test(
    indep_test: str,
    data: np.ndarray,
    tau_max: int,
    ranks: Sequence[int],
    *,
    categorical: np.ndarray | None = None,
    seed: int | None = None,
    degrees_of_freedom: str = "mean",
) -> RankedDesignTest:
    """:func:`design_test` over ``data``'s columns sorted by ``ranks``, their
    :func:`~andrey.core.ties.tie_ranks`, asked in ``data``'s columns (:class:`RankedDesignTest`).
    ``categorical``, ``seed``, and ``degrees_of_freedom`` are :func:`design_test`'s.

    The copies error names ``data``'s design columns. On data with missing values, the queries
    count in :func:`~andrey.core.ci_missing.rows_tested` by the pairs of ``data``'s design columns
    (:meth:`~andrey.core.ci_missing.TestwiseDeletion.from_columns`).
    """
    by_rank = np.argsort(np.asarray(ranks), kind="stable")
    mask = None if categorical is None else np.asarray(categorical)[by_rank]
    n_vars = len(by_rank)
    try:
        test = design_test(
            indep_test,
            np.ascontiguousarray(data[:, by_rank]),
            tau_max,
            categorical=mask,
            seed=seed,
            degrees_of_freedom=degrees_of_freedom,
        )
    except CopiedColumnsError as error:
        moved = [
            sorted((c // n_vars) * n_vars + int(by_rank[c % n_vars]) for c in group)
            for group in error.groups
        ]
        raise copies_error(sorted(moved), design_column_name(n_vars)) from None
    if (deletion := _deletion(test)) is not None:
        lags, ranked = np.divmod(np.arange(n_vars * (2 * tau_max + 1)), n_vars)
        deletion.from_columns(lags * n_vars + by_rank[ranked])
    return RankedDesignTest(test, by_rank)


def column_test(
    indep_test: str,
    design: np.ndarray,
    n_vars: int,
    *,
    categorical: np.ndarray | None = None,
    n_lagged: int | None = None,
    seed: int | None = None,
    degrees_of_freedom: str = "mean",
) -> LinkTest:
    """The ``indep_test`` test over the columns of ``design``, as :func:`design_test` builds it.

    ``categorical`` masks the columns of ``design``, and the copies error covers the groups that
    hold one of its first ``n_vars`` columns, the lag-0 columns of a lagged design. ``n_lagged``
    counts the columns of the lagged design when more follow it; the error ignores those.
    """
    if indep_test not in PARTIAL_CORRELATION_TESTS:
        built = make_indep_test(
            indep_test,
            design,
            categorical=categorical,
            seed=seed,
            degrees_of_freedom=degrees_of_freedom,
        )
        if not callable(getattr(built, "statistic_pvalues", None)):
            built = PValueTest(built)
        return cast("LinkTest", built)
    test: PartialCorrelationTest | PartialCorrelationDeletion
    if np.isnan(design).any():
        test = cast(
            "PartialCorrelationDeletion",  # a partial-correlation test gives its deletion this kind
            testwise_deletion(
                indep_test,
                PARTIAL_CORRELATION_TESTS[indep_test],
                design,
                None,
                {},
                mixed=False,
                check_copies=False,
            ),
        )
    else:
        test = PARTIAL_CORRELATION_TESTS[indep_test](design)
    width = design.shape[1] if n_lagged is None else n_lagged
    lagged = [tuple(column for column in group if column < width) for group in test.copies()]
    groups = [group for group in lagged if len(group) > 1 and group[0] < n_vars]
    if groups:
        raise copies_error(groups, design_column_name(n_vars))
    return DesignTest(test, design)


def design_column_name(n_vars: int, name: Callable[[int], str] = str) -> Callable[[int], str]:
    """Name design column ``lag * n_vars + i`` as ``name(i)``, with ``at lag {lag}`` from lag 1."""

    def column(j: int) -> str:
        lag, i = divmod(j, n_vars)
        return name(i) if lag == 0 else f"{name(i)} at lag {lag}"

    return column


def lagged_design(series: np.ndarray, n_lags: int, *, first: int = 0) -> np.ndarray:
    """Return the lagged design of a ``(T, n)`` series over lags ``first`` to ``n_lags``.

    Column ``(lag - first) * n + i`` holds variable ``i`` at ``t - lag``, row by row for ``t =
    n_lags .. T - 1``, so the design has ``T - n_lags`` rows and ``n * (n_lags - first + 1)``
    columns.
    """
    n_steps = series.shape[0]
    return np.hstack([series[n_lags - lag : n_steps - lag] for lag in range(first, n_lags + 1)])


def _column(link: Link, n_vars: int) -> int:
    """The design column of the lagged variable ``link``."""
    i, lag = link
    return lag * n_vars + i


def _strongest_others(columns: np.ndarray, p: int) -> np.ndarray:
    """Row ``k`` holds the first ``p`` entries of ``columns`` without ``columns[k]``."""
    others = np.broadcast_to(columns[:p], (len(columns), p)).copy()
    for k in range(min(p, len(columns))):  # these rows lose one of the first p entries
        others[k] = np.delete(columns[: p + 1], k)
    return others


def _deletion(test: object) -> TestwiseDeletion | None:
    """The :class:`~andrey.core.ci_missing.TestwiseDeletion` that ``test`` is or wraps through
    wrapper ``test`` attributes, or ``None``."""
    while not isinstance(test, TestwiseDeletion):
        test = getattr(test, "test", None)
        if test is None:
            return None
    return test


def flagged_links(
    rows: RowCounts | None,
    output_adjacency: np.ndarray,
    undecided: np.ndarray | None,
    required: np.ndarray | None = None,
) -> np.ndarray:
    """The links of ``output_adjacency[lag, i, j]`` a conditioning set not tested might have
    separated, as a boolean array shaped as ``output_adjacency``, a lag-0 link at both ``[0, i, j]``
    and ``[0, j, i]``.

    A link in the result is flagged when a query of its ends, the design columns ``lag * n + i`` and
    ``j``, was not tested in ``rows`` and another was
    (:meth:`~andrey.core.ci_missing.RowCounts.possibly_separable`), or when an end shares its
    variable with an end of a link ``undecided[lag, i, j]`` marks: no test conditions on a node an
    undecided link joins, and a test of the link can shift that node next to its end. A link
    ``required`` marks is never tested, so no set could separate it, and it is not flagged. None is
    flagged without ``rows`` or when every query was tested, as on complete data.
    """
    flagged = np.zeros(output_adjacency.shape, dtype=bool)
    if rows is None or not rows.total_not_tested():
        return flagged
    n = output_adjacency.shape[1]
    joined: set[int] = set()
    if undecided is not None and undecided.any():
        _, sources, targets = np.nonzero(undecided)
        joined = set(sources.tolist()) | set(targets.tolist())
    for lag, i, j in zip(*np.nonzero(output_adjacency)):
        lag, i, j = int(lag), int(i), int(j)
        a, b = sorted((lag * n + i, j))
        if (a, b) in rows.not_tested and (a, b) in rows.largest:
            flagged[lag, i, j] = True
        elif (i in joined or j in joined) and not (
            required is not None and (required[lag, i, j] or (lag == 0 and required[0, j, i]))
        ):
            flagged[lag, i, j] = True
    flagged[0] |= flagged[0].T
    return flagged


def deletes_rows(test: object) -> bool:
    """Whether ``test`` is or wraps a test that deletes rows per test (:func:`_deletion`)."""
    return _deletion(test) is not None


def count_not_tested(test: object, x: int, y: int, queries: int = 1) -> None:
    """Count ``queries`` unasked conditioning sets of ``x`` and ``y`` as untested for lack of rows
    (:meth:`~andrey.core.ci_missing.TestwiseDeletion.count_not_tested`); wrappers use their own
    ``count_not_tested`` in their columns."""
    method = getattr(test, "count_not_tested", None)
    if method is not None:
        method(x, y, queries)
    elif (inner := getattr(test, "test", None)) is not None:
        count_not_tested(inner, x, y, queries)


def conditionable(
    test: object, x: int, y: int, ordered: Iterable[int], limit: int | None = None
) -> list[int]:
    """Columns from ``ordered``, strongest first, for conditioning ``x`` and ``y``: on missing data,
    those keeping the block testable
    (:meth:`~andrey.core.ci_missing.TestwiseDeletion.conditionable`), excluding columns never
    observed together; all on complete data. Wrappers use their own ``conditionable`` in their
    columns. With ``limit``, the first ``limit`` of those columns, found without scanning the rest
    of ``ordered``; a wrapper's ``conditionable`` takes ``limit`` only when one is given."""
    method = getattr(test, "conditionable", None)
    if method is None:
        return list(ordered)[:limit]
    return method(x, y, ordered) if limit is None else method(x, y, ordered, limit)


def _conditionable_others(
    test: LinkTest, columns: np.ndarray, p: int, target: int
) -> tuple[np.ndarray, np.ndarray]:
    """Row ``k`` holds the first ``p`` entries of ``columns`` without ``columns[k]`` that a test of
    ``columns[k]`` and ``target`` conditions on (:func:`conditionable`), and the mask of the rows
    that have ``p`` of them; a row without them holds zeros. A row whose entries are not the first
    ``p`` of the others counts their set as not tested (:func:`count_not_tested`)."""
    others = np.zeros((len(columns), p), dtype=np.intp)
    has = np.ones(len(columns), dtype=bool)
    listed = columns.tolist()
    for k, column in enumerate(listed):
        ordered = [c for c in listed if c != column]
        kept = conditionable(test, column, target, ordered, p)[:p]
        if kept != ordered[:p]:
            count_not_tested(test, column, target)
        if len(kept) < p:
            has[k] = False
        else:
            others[k] = kept
    return others, has


def pc1(
    test: LinkTest,
    n_vars: int,
    target: int,
    tau_max: int,
    pc_alpha: float,
    ranks: Sequence[int],
    constraints: LaggedConstraints | None = None,
    max_depth: int | None = None,
    undecided: list[Link] | None = None,
) -> tuple[Link, ...]:
    """Select the lagged parents of variable ``target`` with the PC1 rounds; strongest first.

    Candidates start in variable-major order, ``(0, 1), (0, 2), ..., (1, 1), ...``. Each round
    re-sorts the survivors by strength rounded to ``KEY_DP`` decimals, strongest first, and equal
    ones by ``ranks[i]``, then by lag, for the candidate ``(i, lag)``; ``ranks`` holds each
    variable's :func:`~andrey.core.ties.tie_ranks`. Each round is one ``test`` call over all
    remaining candidates. A test that was not tested
    (:data:`~andrey.core.ci_missing.NOT_TESTED`) neither removes its candidate nor sets its
    strength. A candidate whose first test, given no condition, was not tested has no tested
    result, as no later test, given more, can run on more rows: it leaves the candidates after
    that round, so no test conditions on it, and is no parent; with ``undecided``, it is appended
    there. On data with missing values, the ``p`` others of a candidate are the strongest that
    keep the test's block testable (:func:`conditionable`), so the block does not mix columns no
    row observes together; a candidate with fewer than ``p`` such others has no test in that
    round, and one whose others are not the ``p`` strongest counts that set as not tested
    (:func:`count_not_tested`). With ``constraints``, a forbidden link is no candidate, and a
    required one is never tested: it stays, with the strength of a partial correlation of ``1``.
    With ``max_depth``, the rounds stop after ``p = max_depth``, so no test conditions on more.
    """
    columns = np.array(
        [_column((i, lag), n_vars) for i in range(n_vars) for lag in range(1, tau_max + 1)],
        dtype=np.intp,
    )
    if constraints is not None:
        columns = columns[~constraints.forbidden[columns // n_vars, columns % n_vars, target]]
    tie = np.asarray(ranks, dtype=np.intp)[columns % n_vars] * (tau_max + 1) + columns // n_vars
    strength = np.full(len(columns), math.inf)
    deleting = deletes_rows(test)
    p = 0
    while len(columns) - 1 >= p and (max_depth is None or p <= max_depth):
        y = np.full_like(columns, target)
        if deleting:
            conditions, has = _conditionable_others(test, columns, p, target)
        else:
            conditions, has = _strongest_others(columns, p), None
        asked = slice(None) if has is None or has.all() else has
        statistics = np.full(len(columns), NOT_TESTED)
        p_values = np.full(len(columns), NOT_TESTED)
        if has is not None and not has.any():
            pass  # no candidate has p others to condition on: no test this round
        elif constraints is None:
            statistics[asked], p_values[asked] = test.statistic_pvalues(
                columns[asked], y[asked], conditions[asked]
            )
        else:
            statistics[asked], p_values[asked] = _known_links_pvalues(
                test,
                constraints.required[columns // n_vars, columns % n_vars, target][asked],
                columns[asked],
                y[asked],
                conditions[asked],
            )
        strength = np.fmin(strength, np.abs(statistics))
        kept = np.flatnonzero(~(p_values > pc_alpha))
        if p == 0:  # a candidate with no tested result conditions no test
            untested = not_tested(p_values[kept])
            if undecided is not None:
                undecided.extend(
                    (int(c) % n_vars, int(c) // n_vars) for c in columns[kept[untested]]
                )
            kept = kept[~untested]
        kept = kept[np.lexsort((tie[kept], -np.round(strength[kept], KEY_DP)))]
        columns, strength, tie = columns[kept], strength[kept], tie[kept]
        p += 1
    return tuple((int(c) % n_vars, int(c) // n_vars) for c in columns)


def _known_links_pvalues(
    test: LinkTest, required: np.ndarray, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``test`` the rows that are not ``required``; a required row reads statistic 1, p-value 0."""
    statistics = np.ones(len(x), dtype=np.float64)
    p_values = np.zeros(len(x), dtype=np.float64)
    free = ~required
    if free.any():
        statistics[free], p_values[free] = test.statistic_pvalues(
            x[free], y[free], conditions[free]
        )
    return statistics, p_values


def mci(
    test: LinkTest,
    n_vars: int,
    parents: tuple[tuple[Link, ...], ...],
    tau_max: int,
    constraints: LaggedConstraints | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the MCI test on every link; return ``(statistics, p_values)``, each ``(tau_max, n, n)``.

    The links into each ``X^j_t`` are tested together (:func:`mci_target`), ``j`` in order.
    """
    statistics = np.zeros((tau_max, n_vars, n_vars))
    p_values = np.ones((tau_max, n_vars, n_vars))
    for j in range(n_vars):
        statistics[:, :, j], p_values[:, :, j] = mci_target(
            test, n_vars, parents, tau_max, j, constraints
        )
    return statistics, p_values


def mci_target(
    test: LinkTest,
    n_vars: int,
    parents: tuple[tuple[Link, ...], ...],
    tau_max: int,
    target: int,
    constraints: LaggedConstraints | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the MCI test on the links into ``X^target_t``; return ``(statistics, p_values)``, each
    ``(tau_max, n)``, entry ``[lag - 1, i]`` for the link from ``X^i_{t-lag}``.

    The link ``X^i_{t-lag} -> X^j_t`` is tested given ``parents[j]`` without ``(i, lag)`` and
    ``parents[i]`` shifted ``lag`` steps back; on data with missing values, only those, strongest
    first, that keep the test's block testable (:func:`conditionable`), and a test that leaves
    some out counts its whole set as not tested (:func:`count_not_tested`). The links are tested
    one ``test`` call per conditioning-set size. With ``constraints``, no test runs on a forbidden
    link, which reads statistic 0 and p-value 1, or on a required one, which reads 1 and 0.
    """
    j = target
    statistics = np.zeros((tau_max, n_vars))
    p_values = np.ones((tau_max, n_vars))
    if constraints is not None:
        statistics[constraints.required[1:, :, j]] = 1.0
        p_values[constraints.required[1:, :, j]] = 0.0
    groups: dict[int, list[tuple[int, int, list[int]]]] = {}
    for i in range(n_vars):
        for lag in range(1, tau_max + 1):
            if constraints is not None and (
                constraints.forbidden[lag, i, j] or constraints.required[lag, i, j]
            ):
                continue
            ordered = [c for c in parents[j] if c != (i, lag)]
            ordered += [(k, s + lag) for k, s in parents[i] if (k, s + lag) not in ordered]
            cause = _column((i, lag), n_vars)
            columns = sorted(conditionable(test, cause, j, [_column(c, n_vars) for c in ordered]))
            if len(columns) < len(ordered):
                count_not_tested(test, cause, j)
            groups.setdefault(len(columns), []).append((i, lag, columns))
    for size, group in groups.items():
        causes = np.array([i for i, _, _ in group], dtype=np.intp)
        lags = np.array([lag for _, lag, _ in group], dtype=np.intp)
        x = lags * n_vars + causes
        conditions = np.array([columns for _, _, columns in group], dtype=np.intp)
        group_statistics, group_p_values = test.statistic_pvalues(
            x, np.full_like(x, j), conditions.reshape(len(group), size)
        )
        statistics[lags - 1, causes] = group_statistics
        p_values[lags - 1, causes] = group_p_values
    return statistics, p_values


def pcmci(
    data: np.ndarray,
    *,
    tau_max: int = 1,
    pc_alpha: float = 0.2,
    alpha_level: float = 0.05,
    fdr_method: str = "none",
    indep_test: str = "student_t",
    constraints: LaggedConstraints | None = None,
    max_depth: int | None = None,
    categorical: np.ndarray | None = None,
    seed: int | None = None,
    degrees_of_freedom: str = "mean",
    rows: np.ndarray | None = None,
) -> PCMCIResult:
    """Run PC1 and MCI on a ``(T, n)`` series with the ``indep_test`` test.

    ``fdr_method`` corrects the MCI p-values of all the links together before ``alpha_level``
    decides which are significant (:func:`~andrey.core.fdr.corrected_pvalues`); ``"none"`` leaves
    them as tested.

    With ``constraints``, background knowledge over lags ``0`` to ``tau_max``, PC1 and MCI test no
    forbidden or required link (:func:`pc1`, :func:`mci`): a forbidden link is not in the graph and
    a required one is. ``max_depth`` caps PC1's conditioning sets. ``categorical``, the mask of the
    categorical columns for a mixed-data test, ``seed``, and ``degrees_of_freedom`` reach
    :func:`design_test`, which raises
    on an ``indep_test`` it cannot build. ``rows`` keeps only the marked design rows
    (:func:`design_test`).
    """
    check_fdr_method(fdr_method)
    data = np.asarray(data, dtype=np.float64)
    n_vars = data.shape[1]
    test = design_test(
        indep_test,
        data,
        tau_max,
        categorical=categorical,
        seed=seed,
        degrees_of_freedom=degrees_of_freedom,
        rows=rows,
    )
    ranks = tie_ranks(data, categorical).tolist()
    from andrey.temporal._parallel_pcmci import pooled_pcmci

    pooled = pooled_pcmci(
        test, indep_test, n_vars, tau_max, pc_alpha, ranks, constraints, max_depth
    )
    if pooled is not None:
        parents, statistics, p_values = pooled
    else:
        with backend.one_blas_thread():  # the stacked kernels then give the same bits on any host
            parents = tuple(
                pc1(test, n_vars, j, tau_max, pc_alpha, ranks, constraints, max_depth)
                for j in range(n_vars)
            )
            statistics, p_values = mci(test, n_vars, parents, tau_max, constraints)
    p_values = corrected_pvalues(
        p_values, fdr_method, None if constraints is None else constraints.forbidden[1:]
    )
    return PCMCIResult(
        parents=parents, statistics=statistics, p_values=p_values, graph=p_values <= alpha_level
    )
