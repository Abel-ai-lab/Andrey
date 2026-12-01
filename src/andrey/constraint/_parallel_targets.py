"""Answers for many targets over one :class:`~andrey.constraint.blanket.LocalSearch`, in this
process or on worker processes.

One search answers every target, so a run or a spouse step that two targets read is made once.
Each run depends only on the data, the settings, and its variable, so an answer is the one a search
of its own would give, and its count of tests is the one such a search computes
(:func:`~andrey.constraint.blanket.read_tests`): its own tests and those of every step it read,
whichever answer made the step. A test that keeps answers, as the chi-square tests keep their
marginal answers and count a kept one as no test, counts each pair the answer or its steps asked
of them once, as a new search computes it the first time it is asked.

A test-wise deletion test counts the rows each test reads, the queries it does not test, and the
pairs no test decided (:func:`~andrey.core.ci_missing.rows_tested`). Its targets are answered in
this process with the one search, which keeps each run's rows with the run
(:meth:`~LocalSearch.keep_rows`), so each answer counts the rows of the runs it read, as a call
for that target alone counts them. A learner that asks for a search of its own for each target
(``separate``), and a chi-square deletion test, whose blocks each keep their own marginal answers,
get one, so each answer counts what a call for that target alone counts.

With more than one worker, at least two targets, and a FisherZ, StudentT, or NormalScores test
(:func:`~andrey.constraint._skeleton.canonical_capable`), the targets are cut into contiguous
chunks that the workers answer in turn. Each worker rebuilds the caller's search, as made before
any step ran, from its settings and its test's correlation matrix (one shared copy where
:class:`~andrey.search._parallel.PoolMatrix` makes one), and pins BLAS to one thread, as the
caller's search does inside :meth:`~LocalSearch.pinned`. The answers come back in the order of the
targets. These tests keep no answers, so each kept step computes the same tests in any process,
and each answer's count of tests (:func:`~andrey.constraint.blanket.read_tests`) is the one a
search of its own computes, whatever the number of workers, and the caller's count of tests
(:func:`~andrey.constraint.blanket.first_reads`) is the one a single search computes. Any other
test answers in this process with the one search.

A full-graph fit of IAMB, Inter-IAMB, or MMPC (:meth:`~LocalSearch.structure`) runs the search of
every variable: with more than one worker, a test of that kind, and at least
:data:`MIN_POOL_BLANKET_WORK` target and candidate pairs, or the
``ANDREY_BLANKET_PARALLEL_MIN_WORK`` that overrides it, the runs are made on the workers the same
way and come back in the order of the variables (:func:`pooled_runs`). The pruning of spouses and
the collider tests of that fit stay in this process.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, TypeVar, cast

from andrey.constraint._skeleton import canonical_capable
from andrey.constraint.blanket import (
    LazyTieRanks,
    LocalSearch,
    Reading,
    Step,
    first_reads,
    read_tests,
)
from andrey.core import backend, env
from andrey.core.ci import count_tests, counting_tests
from andrey.core.ci_missing import PartialCorrelationDeletion, TestwiseDeletion, rows_tested

if TYPE_CHECKING:
    import numpy as np

    from andrey.constraint.blanket import RunSepsets
    from andrey.core.ci import PartialCorrelationTest
    from andrey.core.knowledge import Constraints
    from andrey.search._parallel import SharedMatrix

T = TypeVar("T")

#: The default for the fewest target and candidate pairs, ``d * (d - 1)`` over the ``d`` variables
#: of the data, a full-graph fit of IAMB, Inter-IAMB, or MMPC needs to make its runs on the worker
#: pool; a smaller fit makes them in the caller's process. ``ANDREY_BLANKET_PARALLEL_MIN_WORK``
#: overrides it (0 sends every fit to the pool), and a fit with workers warns once on the default
#: when it nears it; ``andrey calibrate --method blanket`` measures the value for a machine. On an
#: Intel Xeon Gold 6542Y server with 2, 4, and 8 workers, a fit on the first pool of its process,
#: the start included, beat the serial fit of each learner from about 120,000 pairs (Inter-IAMB) to
#: about 280,000 (MMPC on 2 workers), and at 359,400 pairs, 600 variables, every case took 0.26 to
#: 0.84 of the serial time. The first pool of a process starts in about 1.4 s, a later one in about
#: 0.05 s. The default stays above the crossovers.
MIN_POOL_BLANKET_WORK: int = 350_000

#: Chunks per worker: smaller chunks balance targets of unequal cost, and a worker keeps its search
#: from one chunk to the next, so only steps two workers both need are made twice.
CHUNKS_PER_WORKER = 4

_WORKER_SEARCH: LocalSearch | None = None
_WORKER_BLAS: object = None  # a held threadpoolctl controller capping this worker's BLAS


def _seed(search: LocalSearch, corr: np.ndarray | SharedMatrix) -> tuple:
    """What a worker rebuilds ``search`` from (:func:`_rebuild`), with ``corr`` standing for its
    test's correlation matrix: the test's class, sample count, and groups of copies when found, and
    the search's settings."""
    test = cast("PartialCorrelationTest", search.test)
    return (
        type(test),
        corr,
        test.to_seed()[1],
        getattr(test, "_copies", None),
        search.ranks,
        search.alpha,
        search.max_depth,
        search.constraints,
        search.levels,
        search.n,
        search.total_alpha,
    )


def _rebuild(
    test_class: type[PartialCorrelationTest],
    corr: np.ndarray,
    n_samples: int,
    copies: tuple[tuple[int, ...], ...] | None,
    ranks: Sequence[int],
    alpha: float,
    max_depth: int | None,
    constraints: Constraints | None,
    levels: np.ndarray | None,
    n: int,
    total_alpha: float,
) -> LocalSearch:
    """The search :func:`_seed` describes, over ``corr``, a read-only map of the shared copy in a
    worker where there is one."""
    test = test_class.from_corr(corr, n_samples)
    if copies is not None:
        test._copies = copies
    return LocalSearch(
        test,
        ranks,
        alpha,
        max_depth=max_depth,
        constraints=constraints,
        levels=levels,
        n=n,
        total_alpha=total_alpha,
    )


def _init_worker(shared_scan_min_work: int | None, *seed) -> None:
    """Rebuild the caller's search from its :func:`_seed` and keep it, with BLAS on one thread and
    the NumPy backend, for the life of the worker.

    ``shared_scan_min_work`` is the caller's ``ANDREY_SHARED_SCAN_MIN_WORK`` (``None``: unset). It
    chooses between two paths whose p-values differ in the last bits, so the worker reads the value
    the caller reads, not the one the forkserver started with.
    """
    global _WORKER_SEARCH, _WORKER_BLAS
    from threadpoolctl import threadpool_limits

    if shared_scan_min_work is None:
        os.environ.pop(env.SHARED_SCAN_MIN_WORK.name, None)
    else:
        os.environ[env.SHARED_SCAN_MIN_WORK.name] = str(shared_scan_min_work)
    _WORKER_BLAS = threadpool_limits(limits=1)
    backend.config.backend = "numpy"
    search = _WORKER_SEARCH = _rebuild(*seed)
    if isinstance(search.ranks, LazyTieRanks):  # a forked worker inherits the caller's limits
        search.ranks.use_active_limits()


def _answer_chunk(answer: Callable[[LocalSearch, int], T], targets: list[int]) -> list[T]:
    """Worker side: each target's answer, in order."""
    search = _WORKER_SEARCH
    assert search is not None
    return [answer(search, t) for t in targets]


def _read(
    answer: Callable[[LocalSearch, int], T], search: LocalSearch, target: int
) -> tuple[T, Reading, list[tuple[Step, int]]]:
    """Worker side of :func:`answers`: the target's answer and reading, and the steps it ran first
    with their tests."""
    ran = len(search.step_tests)
    with search.reading() as reading:
        found = answer(search, target)
    return found, reading, list(search.step_tests.items())[ran:]


def answers(
    search_of: Callable[[], LocalSearch],
    answer: Callable[[LocalSearch, int], T],
    targets: Sequence[int],
    workers: int = 1,
    *,
    separate: bool = False,
) -> list[tuple[T, int, Counter[int]]]:
    """``answer(search, t)`` for each target ``t``, with the tests and the rows of every test it
    read (:func:`~andrey.core.ci_missing.rows_tested`), in the order of ``targets``.

    ``search_of`` makes a new search. An answer's tests and rows are those a search of its own would
    count, the steps an earlier answer made included and each pair asked of a chi-square test's
    kept answers once, so each answer counts what a call for that target alone counts, while the
    caller's :func:`~andrey.core.ci.counting_tests` count is the tests the call computed, each
    once. A test-wise deletion test answers every target in this process with the one search,
    which keeps each run's rows with the run (:meth:`~LocalSearch.keep_rows`); with ``separate``,
    or with a chi-square deletion test, it answers each with a search of its own, whose counts are
    a call for that target alone gives,
    the queries not tested and the pairs no test decided among them. ``answer`` is a module-level
    function when ``workers`` is above 1, so that it reaches the workers. The tests the workers
    compute are added to the caller's :func:`~andrey.core.ci.counting_tests` count. The rows are
    counted only in this process: a test-wise deletion test, the one test that counts them, answers
    here.
    """
    search = search_of()
    if isinstance(search.test, TestwiseDeletion):
        out = []
        # A chi-square deletion test keeps a marginal answer in each block's own test, so a step's
        # pairs of kept answers are not the data's pairs: its targets get a search of their own.
        if separate or not isinstance(search.test, PartialCorrelationDeletion):
            for i, t in enumerate(targets):
                own = search if i == 0 else search_of()
                with own.pinned(), counting_tests() as tests, rows_tested() as rows:
                    found = answer(own, t)
                out.append((found, tests.n, rows))
            return out
        search.keep_rows()
        with search.pinned():
            for t in targets:
                with search.reading() as reading:
                    found = answer(search, t)
                tests = read_tests(reading, search.step_tests, search.step_kept)
                out.append((found, tests, reading.rows))
        return out
    if workers > 1 and len(targets) > 1 and canonical_capable(search.test):
        return _answered(search, answer, targets, workers)
    out = []
    with search.pinned():
        for t in targets:
            with search.reading() as reading:
                found = answer(search, t)
            tests = read_tests(reading, search.step_tests, search.step_kept)
            out.append((found, tests, reading.rows))
    return out


def _answered(
    search: LocalSearch,
    answer: Callable[[LocalSearch, int], T],
    targets: Sequence[int],
    workers: int,
) -> list[tuple[T, int, Counter[int]]]:
    """:func:`answers` on ``workers`` processes: each answer's tests are those of the steps it read,
    and the caller's count is that of the steps each target is the first to read."""
    results = _pooled(search, partial(_read, answer), targets, workers)
    tests: dict[Step, int] = {}
    for _, _, steps in results:
        for step, n in steps:
            tests.setdefault(step, n)
    count_tests(sum(first_reads([reading for _, reading, _ in results], tests)))
    return [(found, read_tests(reading, tests), reading.rows) for found, reading, _ in results]


def _pooled(
    search: LocalSearch,
    answer: Callable[[LocalSearch, int], T],
    targets: Sequence[int],
    workers: int,
) -> list[T]:
    """``answer`` for each target on ``workers`` processes, in the order of ``targets``; the shared
    matrix is closed once the pool has."""
    from andrey.search._parallel import PoolMatrix, collect, even_chunks, pick_context

    chunks = even_chunks(len(targets), workers * CHUNKS_PER_WORKER)
    context = pick_context()
    corr, _ = cast("PartialCorrelationTest", search.test).to_seed()
    with (
        PoolMatrix(corr, context) as shared,
        ProcessPoolExecutor(
            max_workers=min(workers, len(chunks)),
            mp_context=context,
            initializer=_init_worker,
            initargs=(env.SHARED_SCAN_MIN_WORK.read(), *_seed(search, shared.payload)),
        ) as pool,
    ):
        futures = [
            pool.submit(_answer_chunk, answer, [int(targets[i]) for i in chunk]) for chunk in chunks
        ]
        results = collect(futures, ordered=True)
    return [found for chunk in results for found in chunk]


def _run(
    method: str, search: LocalSearch, target: int
) -> tuple[tuple[list[int], RunSepsets], int, int]:
    """Worker side of :func:`pooled_runs`: ``target``'s run by the learner ``method``, the tests it
    computed, and the queries it asked."""
    issued = search.counts.issued
    run = search.run(method, target)
    return run, search.step_tests["run", method, target], search.counts.issued - issued


def pooled_runs(
    search: LocalSearch, method: str, targets: Sequence[int]
) -> list[tuple[tuple[list[int], RunSepsets], int, int]] | None:
    """The runs of the learner ``method`` (:meth:`~LocalSearch.run`) for ``targets``, in order, each
    with the tests it computed and the queries it asked, made on the workers, or ``None`` when the
    fit makes them in this process.

    A fit makes them on the workers when it has more than one worker, at least two ``targets``, and
    a :func:`~andrey.constraint._skeleton.canonical_capable` test, the search keeps no trace of its
    queries, and ``len(targets) * (d - 1)`` target and candidate pairs reach
    :data:`MIN_POOL_BLANKET_WORK`, or the ``ANDREY_BLANKET_PARALLEL_MIN_WORK`` that overrides it.
    With more than one worker and the default cutoff, the first fit that reaches a tenth of it
    warns once. Each run is the one a search that makes it alone returns, so a fit
    gives the same sets and bits with any number of workers.
    """
    from andrey.search import calibrate
    from andrey.search._parallel import min_work

    workers = backend.worker_count()
    if (
        workers < 2
        or len(targets) < 2
        or search.counts.queries is not None
        or not canonical_capable(search.test)
    ):
        return None
    pairs = len(targets) * (search.d - 1)
    cutoff = min_work(env.BLANKET_PARALLEL_MIN_WORK, MIN_POOL_BLANKET_WORK)
    if pairs >= calibrate.WARN_FRACTION * cutoff and calibrate.cutoff_is_default("blanket"):
        calibrate.warn_default_cutoff("blanket", cutoff)
    if pairs < cutoff:
        return None
    return _pooled(search, partial(_run, method), targets, workers)
