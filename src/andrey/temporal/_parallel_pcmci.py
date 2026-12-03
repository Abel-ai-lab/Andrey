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
they are read, PC1's before MCI's, as a fit in one process counts them.

The tests of :data:`POOLED_TESTS` compute every query on NumPy. KCI, RCoT, CMIknn, and the
degenerate-Gaussian test keep caches that a worker cannot receive, and KCI and CMIknn can choose a
GPU for a query, so their fits stay in the calling process, as do fits of a test registered outside
Andrey.
"""

from __future__ import annotations

import contextlib
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from andrey.core import backend, env
from andrey.core.ci_missing import RowCounts, reading_flags, rows_tested, running_counter

if TYPE_CHECKING:
    from collections.abc import Generator, Sequence

    from andrey.core.knowledge import LaggedConstraints
    from andrey.temporal.pcmci import Link, LinkTest

#: The default for the fewest candidate links, ``n * n * tau_max`` for ``n`` variables, a PCMCI fit
#: needs to run its variables on the worker pool; a smaller fit runs them in the caller's process.
#: ``ANDREY_PCMCI_PARALLEL_MIN_WORK`` overrides it (0 sends every fit of a test of
#: :data:`POOLED_TESTS` to the pool), and a fit with workers warns once on the default when it nears
#: it; ``andrey calibrate --method pcmci`` measures the value for a machine.
MIN_POOL_PCMCI_WORK: int = 20_000

#: The tests whose fits can run on the pool: each computes every query on NumPy from the data it
#: holds, and pickles with it.
POOLED_TESTS = frozenset(
    {
        "fisherz",
        "student_t",
        "normal_scores",
        "chisq",
        "gsq",
        "cond_gauss",
        "gpdc",
        "gcm",
        "wgcm",
        "pcm",
    }
)

#: The environment variables a query reads: the choice of the shared factor in a stacked scan and
#: the settings of the grouped sums of a test that deletes rows per test. A worker the forkserver
#: started earlier does not see a value the caller set or removed since, so each fit hands over the
#: caller's.
ENVIRONMENT = (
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


def _init_worker(fit: Fit, environment: tuple[tuple[str, str | None], ...]) -> None:
    """Keep the caller's ``fit`` for the life of the worker, on one BLAS thread and NumPy, with the
    caller's ``environment`` (:data:`ENVIRONMENT`, as ``(name, value or None)``), and no workers of
    its own."""
    global _WORKER_FIT
    from andrey.search._parallel import pin_blas

    pin_blas()
    backend.config.n_jobs = 1
    backend.config.backend = "numpy"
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
    ``indep_test`` of :data:`POOLED_TESTS`, and ``n_vars * n_vars * tau_max`` reaching
    :data:`MIN_POOL_PCMCI_WORK`, or the ``ANDREY_PCMCI_PARALLEL_MIN_WORK`` that overrides it. With
    more than one worker and the default cutoff, the first fit that reaches a tenth of it warns
    once. The pool starts here and shuts down before this returns or raises.
    """
    from andrey.search import calibrate
    from andrey.search._parallel import min_work

    workers = backend.worker_count()
    if workers < 2 or n_vars < 2 or indep_test not in POOLED_TESTS:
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
    return _run(fit, environment, min(workers, n_vars), counter)


def _run(
    fit: Fit,
    environment: tuple[tuple[str, str | None], ...],
    max_workers: int,
    counter: RowCounts | None,
) -> tuple[tuple[tuple[Link, ...], ...], np.ndarray, np.ndarray]:
    """PC1 for every variable, then MCI for every variable, on one pool of ``max_workers``; each
    task's row counts join ``counter`` as its result is read, in the order of the variables."""
    from andrey.search._parallel import collect, pick_context

    def read(futures: list) -> list:
        results = []
        for future in futures:
            result = collect([future], ordered=True)[0]
            if counter is not None:
                counter.merge(result[-1])
            results.append(result)
        return results

    n_vars, tau_max = fit.n_vars, fit.tau_max
    pool = ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=pick_context(),
        initializer=_init_worker,
        initargs=(fit, environment),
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
