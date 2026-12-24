"""The variables of PCMCI on worker processes.

PCMCI (:func:`~andrey.temporal.pcmci.pcmci`) selects each variable's parents from its own tests
(:func:`~andrey.temporal.pcmci.pc1`), then tests the links into each variable given the selected
parents of every variable (:func:`~andrey.temporal.pcmci.mci_target`). With more than one worker
(``andrey.config.n_jobs``), at least two variables, a test of :data:`POOLED_TESTS`, and ``n * n *
tau_max`` candidate links reaching :data:`MIN_POOL_PCMCI_WORK`, or the
``ANDREY_PCMCI_PARALLEL_MIN_WORK`` that overrides it, :func:`pooled_pcmci` runs PC1 for each
variable as one task, then MCI for each, on one pool. Each worker holds a copy of the calling
process's test and asks it the queries a fit in one process asks for that variable; an answer
depends only on its query, so the parents, statistics, and p-values are those of a fit in one
process. The results are read in the order of the variables, so the first error in that order
raises. On data with missing values, each task counts the rows its tests read
(:func:`~andrey.core.ci_missing.rows_tested`), and the counts join the calling process's counter as
they are read, PC1's before MCI's, as a fit in one process counts them. Each worker holds its own
copy of the test, the lagged design of ``T * n * (2 * tau_max + 1)`` values included, so a fit on
``k`` workers holds ``k + 1`` copies.

The tests of :data:`POOLED_TESTS` compute every query on NumPy unless the backend is pinned to a
torch device or one is live, and such a fit stays in the calling process. KCI, RCoT, CMIknn, and the
degenerate-Gaussian test keep caches that a worker cannot receive, and KCI and CMIknn can choose a
GPU for a query, so their fits stay in the calling process, as do fits of a test registered with
:func:`~andrey.core.ci.register_indep_test`, under a new name or in place of a shipped one.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np

from andrey.core import backend, ci, env
from andrey.core.ci_missing import RowCounts, reading_flags, rows_tested, running_counter
from andrey.search._parallel import ProcessPool

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from andrey.core.knowledge import LaggedConstraints
    from andrey.temporal.pcmci import Link, LinkTest

#: The default for the fewest candidate links, ``n * n * tau_max`` for ``n`` variables, a PCMCI fit
#: needs to run its variables on the worker pool; a smaller fit runs them in the caller's process.
#: ``ANDREY_PCMCI_PARALLEL_MIN_WORK`` overrides it (0 sends every fit of a test of
#: :data:`POOLED_TESTS` to the pool), and a fit with workers warns once on the default when it nears
#: it; ``andrey calibrate --method pcmci`` measures the value for a machine. The default is measured
#: on an AMD EPYC 7713 server with 2, 4, and 8 workers on the series of ``andrey calibrate`` (1,000
#: steps, ``tau_max=3``), each fit the first of a fresh process, so it includes the pool start, in
#: two runs: 160 variables (76,800 links) is the smallest size at which the pool ran faster than the
#: calling process on every worker count in both. In the second run, 140 variables (58,800 links)
#: did as well.
MIN_POOL_PCMCI_WORK: int = 76_800

#: The factories of the tests whose fits can run on the pool, as Andrey registers them: each test
#: pickles with the data it holds and computes every query on NumPy, unless the backend is pinned
#: to a torch device or one is live (:func:`_queries_on_numpy`).
SHIPPED_FACTORIES: dict[str, Any] = {
    "fisherz": ci.FisherZ,
    "student_t": ci.StudentT,
    "normal_scores": ci.NormalScores,
    "chisq": ci.ChiSquare,
    "gsq": partial(ci.ChiSquare, g_square=True),
    "cond_gauss": ci.CGTest,
    **{name: partial(ci._nonlinear, name) for name in ("gpdc", "gcm", "wgcm", "pcm")},
}
POOLED_TESTS = frozenset(SHIPPED_FACTORIES)

#: The environment variables a query reads: the covariance's GPU cutoff and its calibration, which a
#: test that deletes rows per test reads as it builds a test for a block, the choice of the shared
#: factor in a stacked scan, and the settings of the grouped sums of such a test. A worker the
#: forkserver started earlier does not see a value the caller set or removed since, so each fit
#: hands over the caller's.
ENVIRONMENT = (
    env.COV_GPU_THRESHOLD,
    env.GPU_CALIBRATE,
    env.SHARED_SCAN_MIN_WORK,
    env.TESTWISE_GROUP_BYTES,
    env.TESTWISE_GROUP_MAX_SCATTER,
    env.TESTWISE_GROUP_MAX_GROUPS,
    env.TESTWISE_GROUP_MAX_SHARED,
    env.TESTWISE_GROUP_MIN_COLUMNS,
    env.TESTWISE_GROUP_MIN_GAIN,
)


@dataclass(frozen=True)
class Fit:
    """What every task of one fit reads: the test and the settings of :func:`pc1` and
    :func:`mci_target`, whether the caller counts rows (:func:`rows_tested`), and whether it keeps
    the conditioning sets not tested (:func:`reading_flags`)."""

    test: LinkTest
    n_vars: int
    tau_max: int
    pc_alpha: float
    ranks: Sequence[int]
    constraints: LaggedConstraints | None
    max_depth: int | None
    counts: bool
    keeps_sets: bool


_WORKER_FIT: Fit | None = None


def _init_worker(
    fit: Fit,
    tie_break: str,
    numeric_backend: str,
    environment: tuple[tuple[str, str | None], ...],
) -> None:
    """Keep the caller's ``fit`` for the life of the worker, on one BLAS thread, with the caller's
    ``tie_break`` rule, which the regression tests read, numeric backend, and ``environment``
    (:data:`ENVIRONMENT`, as ``(name, value or None)``), and no workers of its own."""
    global _WORKER_FIT
    from andrey.search._parallel import pin_blas

    pin_blas()
    backend.config.n_jobs = 1
    backend.config.backend = numeric_backend
    backend.config.tie_break = tie_break
    for name, value in environment:
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    _WORKER_FIT = fit


@contextlib.contextmanager
def _counted(fit: Fit) -> Generator[RowCounts | None]:
    """The row counts of the block's tests when the caller counts them, else ``None``."""
    if not fit.counts:
        yield None
        return
    with rows_tested() as rows, reading_flags(fit.keeps_sets):
        yield rows


def _pc1(target: int) -> tuple[tuple[Link, ...], RowCounts | None]:
    """Worker side of :func:`pooled_pcmci`: the PC1 parents of ``target`` and its row counts."""
    from andrey.temporal.pcmci import pc1

    fit = _WORKER_FIT
    assert fit is not None  # _init_worker runs before any task
    with _counted(fit) as rows:
        parents = pc1(
            fit.test,
            fit.n_vars,
            target,
            fit.tau_max,
            fit.pc_alpha,
            fit.ranks,
            fit.constraints,
            fit.max_depth,
        )
    return parents, rows


def _mci(
    target: int, parents: tuple[tuple[Link, ...], ...]
) -> tuple[np.ndarray, np.ndarray, RowCounts | None]:
    """Worker side of :func:`pooled_pcmci`: the MCI results of the links into ``target`` and its
    row counts."""
    from andrey.temporal.pcmci import mci_target

    fit = _WORKER_FIT
    assert fit is not None  # _init_worker runs before any task
    with _counted(fit) as rows:
        statistics, p_values = mci_target(
            fit.test, fit.n_vars, parents, fit.tau_max, target, fit.constraints
        )
    return statistics, p_values, rows


def pooled_pcmci(
    test: LinkTest,
    indep_test: str,
    n_vars: int,
    tau_max: int,
    pc_alpha: float,
    ranks: Sequence[int],
    constraints: LaggedConstraints | None,
    max_depth: int | None,
) -> tuple[tuple[tuple[Link, ...], ...], np.ndarray, np.ndarray] | None:
    """The PC1 parents and the MCI statistics and p-values of a PCMCI fit, run on the workers, or
    ``None`` when the fit runs in this process.

    The arguments are :func:`~andrey.temporal.pcmci.pcmci`'s, with ``test`` built over the lagged
    design. A fit runs on the workers when it has more than one worker, at least two variables, an
    ``indep_test`` of :data:`POOLED_TESTS` with Andrey's factory, queries on NumPy
    (:func:`_queries_on_numpy`), and ``n_vars * n_vars * tau_max`` reaching
    :data:`MIN_POOL_PCMCI_WORK`, or the ``ANDREY_PCMCI_PARALLEL_MIN_WORK`` that overrides it. With
    more than one worker and the default cutoff, the first fit that reaches a tenth of it warns
    once. The pool starts here and shuts down before this returns or raises.
    """
    from andrey.search import calibrate
    from andrey.search._parallel import min_work

    workers = backend.worker_count()
    if workers < 2 or n_vars < 2 or not _shipped(indep_test) or not _queries_on_numpy():
        return None
    work = n_vars * n_vars * tau_max
    cutoff = min_work(env.PCMCI_PARALLEL_MIN_WORK, MIN_POOL_PCMCI_WORK)
    if work >= calibrate.WARN_FRACTION * cutoff and calibrate.cutoff_is_default("pcmci"):
        calibrate.warn_default_cutoff("pcmci", cutoff)
    if work < cutoff:
        return None
    from andrey.core.ci_missing import _keeps_sets

    counter = running_counter()
    fit = Fit(
        test,
        n_vars,
        tau_max,
        pc_alpha,
        ranks,
        constraints,
        max_depth,
        counts=counter is not None,
        keeps_sets=_keeps_sets(),
    )
    environment = tuple((setting.name, os.environ.get(setting.name)) for setting in ENVIRONMENT)
    initargs = (fit, backend.config.tie_break, backend.config.backend, environment)
    return _run(initargs, min(workers, n_vars), counter)


def _shipped(indep_test: str) -> bool:
    """Whether ``indep_test`` names a test of :data:`POOLED_TESTS` still registered with Andrey's
    factory, not one that :func:`~andrey.core.ci.register_indep_test` put in its place."""
    shipped = SHIPPED_FACTORIES.get(indep_test)
    factory = ci._CI_REGISTRY.get(indep_test)
    if isinstance(shipped, partial) and isinstance(factory, partial):
        return (shipped.func, shipped.args, shipped.keywords) == (
            factory.func,
            factory.args,
            factory.keywords,
        )
    return shipped is not None and factory is shipped


def _queries_on_numpy() -> bool:
    """Whether every query of a pooled test computes on NumPy, here and in a fresh worker: the
    backend is ``numpy``, or ``auto`` with no torch device live in this process. A test that deletes
    rows per test builds a test for each block as it queries, and that build can take a torch
    device on another backend."""
    preference = backend.config.backend
    if preference == "numpy":
        return True
    return preference == "auto" and not any(
        backend._is_live(device) for device in backend.TORCH_AUTO if device != "numpy"
    )


def _run(
    initargs: tuple, max_workers: int, counter: RowCounts | None
) -> tuple[tuple[tuple[Link, ...], ...], np.ndarray, np.ndarray]:
    """PC1 for every variable, then MCI for every variable, on one pool of ``max_workers`` started
    with ``initargs`` (:func:`_init_worker`); each task's row counts join ``counter`` as its result
    is read, in the order of the variables."""
    from andrey.search._parallel import collect, pick_context

    def read(futures: list) -> list:
        results = []
        for future in futures:
            result = collect([future], ordered=True)[0]
            if counter is not None:
                counter.merge(result[-1])
            results.append(result)
        return results

    fit: Fit = initargs[0]
    n_vars, tau_max = fit.n_vars, fit.tau_max
    pool = ProcessPool(
        max_workers=max_workers,
        mp_context=pick_context(),
        initializer=_init_worker,
        initargs=initargs,
    )
    try:
        selected = read([pool.submit(_pc1, j) for j in range(n_vars)])
        parents = tuple(found for found, _ in selected)
        tested = read([pool.submit(_mci, j, parents) for j in range(n_vars)])
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    statistics = np.zeros((tau_max, n_vars, n_vars))
    p_values = np.ones((tau_max, n_vars, n_vars))
    for j, (target_statistics, target_p_values, _) in enumerate(tested):
        statistics[:, :, j], p_values[:, :, j] = target_statistics, target_p_values
    return parents, statistics, p_values
