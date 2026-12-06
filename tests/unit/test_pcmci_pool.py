"""PCMCI's variables on the worker pool.

A pooled fit gives the output a fit in one process gives, bit for bit, metadata included, uses the
pool only from its cutoff and with a test that can run there, and starts no pool inside the workers
of Regime-PCMCI. The pool is spied on in every test that claims it ran.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

import andrey
from andrey.core import backend, env
from andrey.search import _parallel as par
from andrey.search import calibrate as cal
from andrey.temporal import _parallel_pcmci as pp
from andrey.temporal import _parallel_rpcmci as pr
from andrey.temporal import pcmci as pm
from qa.identity import digest
from tests.unit.test_rpcmci_pool import _once
from tests.unit.test_rpcmci_pool import series as regime_series

VARIABLE = cal.METHODS["pcmci"].variable


@pytest.fixture(autouse=True)
def unset_settings(monkeypatch):
    """No cutoff or query setting from the environment, and no backend: a fit pinned to a torch
    device, as ``ANDREY_DEVICE=cpu`` pins it, stays in this process."""
    settings = (VARIABLE, cal.METHODS["rpcmci"].variable, *(s.name for s in pp.ENVIRONMENT))
    for name in (*settings, env.BACKEND.name, env.DEVICE.name):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def started(monkeypatch) -> list[int]:
    """The worker counts of the PCMCI pools started, in order; each starts its workers from the
    forkserver where the platform has one."""
    calls: list[int] = []
    real = pp.ProcessPool

    def spy(**kwargs):
        if "forkserver" in par.mp.get_all_start_methods():
            assert kwargs["mp_context"].get_start_method() == "forkserver"
        calls.append(kwargs["max_workers"])
        return real(**kwargs)

    monkeypatch.setattr(pp, "ProcessPool", spy)
    return calls


def missing(x: np.ndarray, share: float, seed: int, column: int | None = None) -> np.ndarray:
    """``x`` with a ``share`` of its values missing at random, or of ``column`` only."""
    x = x.copy()
    hit = np.random.default_rng(seed).random(x.shape) < share
    if column is not None:
        hit[:, np.arange(x.shape[1]) != column] = False
    x[hit] = np.nan
    return x


def coded(x: np.ndarray) -> np.ndarray:
    """``x`` cut into three levels per column, at -0.5 and 0.5."""
    return np.digitize(x, [-0.5, 0.5]).astype(np.float64)


X = cal.lagged_sample(5, rows=300)
SMALL = cal.lagged_sample(3, rows=100, seed=1)
PAIR = cal.lagged_sample(2, rows=60, seed=1)  # the regression tests fit a model per query
KNOWLEDGE = andrey.Knowledge(
    forbidden=[(0, 1, 1), (2, 3, 2)], required=[(1, 2, 1), (4, 4, 1), (3, 0, 2)]
)
MIXED = np.column_stack([X[:, :3], coded(X[:, 3:4])])


def near_copy(rows: int = 300, seed: int = 0) -> np.ndarray:
    """Two random walks and a series that moves by ``1e-6`` of its noise: its lagged copies are
    collinear to working precision, so some queries take the residuals of the design."""
    noise = np.random.default_rng(seed).standard_normal((rows, 3))
    x = np.zeros((rows, 3))
    for t in range(1, rows):
        x[t, 0] = x[t - 1, 0] + noise[t, 0]
        x[t, 1] = 0.5 * x[t - 1, 1] + 0.5 * x[t - 1, 0] + noise[t, 1]
        x[t, 2] = x[t - 1, 2] + 1e-6 * noise[t, 2] + 1e-3 * x[t - 1, 0]
    return x


NEAR_COPY = near_copy()

# Each case runs one pooled fit on 2 workers against one fit in this process.
CASES = {
    "student_t": (X, dict(tau_max=2, indep_test="student_t")),
    "fisherz and fdr": (X, dict(tau_max=2, indep_test="fisherz", fdr_method="fdr_bh")),
    "max_depth": (X, dict(tau_max=3, max_depth=1, fdr_method="none")),
    "knowledge": (X, dict(tau_max=2, knowledge=KNOWLEDGE)),
    # One variable is missing at most steps: some tests have too few rows, so the counts of queries
    # not tested, the undecided pairs, and the links flagged come back from the workers.
    "missing values, undecided pairs": (missing(missing(X, 0.05, 2), 0.9, 3, 2), dict(tau_max=2)),
    "missing values, flagged links": (missing(missing(X, 0.05, 3), 0.9, 4, 2), dict(tau_max=2)),
    "missing values and knowledge": (missing(X, 0.15, 4), dict(tau_max=2, knowledge=KNOWLEDGE)),
    # A test that deletes rows builds a normal-scores test for each block on the worker.
    "missing values and normal_scores": (
        missing(X, 0.15, 5),
        dict(tau_max=2, indep_test="normal_scores"),
    ),
    "normal_scores": (X, dict(tau_max=2, indep_test="normal_scores")),
    "chisq": (coded(X[:, :3]), dict(tau_max=1, indep_test="chisq")),
    "gsq": (coded(X[:, :3]), dict(tau_max=1, indep_test="gsq")),
    "cond_gauss": (MIXED, dict(tau_max=1, indep_test="cond_gauss", categorical=[3])),
    "gcm and a seed": (PAIR, dict(tau_max=1, indep_test="gcm", seed=3)),
    "wgcm and a seed": (PAIR, dict(tau_max=1, indep_test="wgcm", seed=3)),
    "pcm and a seed": (PAIR, dict(tau_max=1, indep_test="pcm", seed=3)),
    "gpdc and a seed": (SMALL, dict(tau_max=1, indep_test="gpdc", seed=3)),
    "a singular query": (NEAR_COPY, dict(tau_max=2, indep_test="student_t")),
}


def test_every_pooled_test_has_a_case():
    assert {kwargs.get("indep_test", "fisherz") for _, kwargs in CASES.values()} == pp.POOLED_TESTS


@pytest.mark.parametrize("name", CASES)
def test_a_pooled_fit_returns_the_bits_of_a_fit_in_one_process(name, started, monkeypatch):
    x, kwargs = CASES[name]
    with andrey.config(n_jobs=1):
        serial = andrey.pcmci(x, **kwargs)
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=3):
        pooled = andrey.pcmci(x, **kwargs)
    assert started == [min(3, x.shape[1])]
    assert digest(pooled) == digest(serial)
    assert repr(pooled.metadata) == repr(serial.metadata)  # in order; NaN reads alike
    if name.startswith("missing values,"):
        flagged = "undecided_pairs" if "undecided" in name else "possibly_separable"
        assert serial.metadata["not_tested"] > 0 and serial.metadata[flagged]


def test_the_singular_case_takes_the_residuals_of_the_design(monkeypatch):
    """The design reaches the workers with the test only if some query reads it."""
    called: list[int] = []
    real = pm.StudentT.residual_statistic_pvalues
    monkeypatch.setattr(
        pm.StudentT,
        "residual_statistic_pvalues",
        lambda self, *args: called.append(1) or real(self, *args),
    )
    with andrey.config(n_jobs=1):
        andrey.pcmci(NEAR_COPY, tau_max=2, indep_test="student_t")
    assert called


@pytest.mark.parametrize(
    "workers, cutoff, kwargs",
    [
        (2, None, {}),  # 5 * 5 * 2 candidate links, below the default
        (2, "51", {}),
        (1, "0", {}),
        (2, "0", dict(indep_test="cmiknn", seed=0)),
    ],
)
def test_a_fit_stays_in_this_process(workers, cutoff, kwargs, started, monkeypatch):
    if cutoff is not None:
        monkeypatch.setenv(VARIABLE, cutoff)
    with andrey.config(n_jobs=workers):
        andrey.pcmci(X[:80, :3] if kwargs else X, tau_max=2, **kwargs)
    assert started == []


def test_a_fit_of_exactly_the_cutoff_runs_on_the_pool(started, monkeypatch):
    monkeypatch.setenv(VARIABLE, "50")  # 5 * 5 * 2
    with andrey.config(n_jobs=2):
        andrey.pcmci(X, tau_max=2)
    assert started == [2]


@pytest.mark.parametrize("test", ["pcm", "gcm", "wgcm"])
def test_the_workers_read_the_callers_tie_break_rule(test, started, monkeypatch):
    """The regression tests order rows by the rule's ranks as they answer a query."""
    with andrey.config(n_jobs=1, tie_break="position"):
        serial = andrey.pcmci(PAIR, tau_max=1, indep_test=test, seed=3)
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=2, tie_break="position"):
        pooled = andrey.pcmci(PAIR, tau_max=1, indep_test=test, seed=3)
    assert started == [2]
    assert digest(pooled) == digest(serial)


def _settings() -> dict[str, str | None]:
    """Worker side: the values of the settings of :data:`pp.ENVIRONMENT`."""
    return {setting.name: os.environ.get(setting.name) for setting in pp.ENVIRONMENT}


def test_the_workers_read_the_settings_the_caller_holds(monkeypatch):
    """A worker reads the caller's settings of :data:`pp.ENVIRONMENT`, though the forkserver it
    starts from started before the caller set one."""
    initargs: list[tuple] = []
    real = pp.ProcessPool
    monkeypatch.setattr(pp, "ProcessPool", lambda **k: initargs.append(k["initargs"]) or real(**k))
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=2):
        andrey.pcmci(X, tau_max=1)  # the forkserver runs from here on
        monkeypatch.setenv(env.TESTWISE_GROUP_BYTES.name, "4096")
        andrey.pcmci(X, tau_max=1)
    expected = {setting.name: os.environ.get(setting.name) for setting in pp.ENVIRONMENT}
    assert expected[env.TESTWISE_GROUP_BYTES.name] == "4096"
    with real(
        max_workers=1,
        mp_context=par.pick_context(),
        initializer=pp._init_worker,
        initargs=initargs[-1],
    ) as pool:
        assert pool.submit(_settings).result() == expected


def test_a_fit_reads_only_the_settings_a_worker_is_given(monkeypatch):
    """Every setting a fit of a pooled test reads is held by ``andrey.config``, is the seed the call
    resolves before the fit, or is one of :data:`pp.ENVIRONMENT`, so a worker the forkserver
    started earlier cannot read a stale one."""
    read: set[str] = set()
    real = env.Setting.read
    monkeypatch.setattr(env.Setting, "read", lambda self: read.add(self.name) or real(self))
    with andrey.config(n_jobs=1):
        for x, kwargs in CASES.values():
            andrey.pcmci(x, **kwargs)
    held = {env.TIE_BREAK.name, env.BACKEND.name, env.DEVICE.name, env.N_JOBS.name, env.SEED.name}
    assert read - held <= {setting.name for setting in pp.ENVIRONMENT}


def test_a_test_registered_in_place_of_a_pooled_one_stays_in_this_process(started, monkeypatch):
    from andrey.core import ci

    monkeypatch.setitem(ci._CI_REGISTRY, "normal_scores", lambda data, **_: ci.NormalScores(data))
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=2):
        assert pp.pooled_pcmci(None, "normal_scores", 5, 2, 0.2, range(5), None, None) is None  # type: ignore[arg-type]
    assert started == []


@pytest.mark.parametrize("pinned", ["cpu", "cuda"])
def test_a_fit_pinned_to_a_torch_device_stays_in_this_process(pinned, started, monkeypatch):
    monkeypatch.setenv(VARIABLE, "0")
    monkeypatch.setattr(backend.config, "backend", pinned)
    monkeypatch.setattr(backend.config, "n_jobs", 2)
    assert pp.pooled_pcmci(None, "fisherz", 5, 2, 0.2, range(5), None, None) is None  # type: ignore[arg-type]
    assert started == []


@pytest.mark.parametrize("name", ["kci", "rcot", "cmiknn", "degen_gauss", "a registered test"])
def test_a_test_outside_the_pooled_tests_stays_in_this_process(name, started, monkeypatch):
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=2):
        assert pp.pooled_pcmci(None, name, 5, 2, 0.2, range(5), None, None) is None  # type: ignore[arg-type]
    assert started == []


def test_regime_pcmci_with_both_cutoffs_at_zero_returns_the_bits_of_one_process(monkeypatch):
    x, transitions = regime_series("sign", 300)
    kwargs = dict(n_starts=4, max_transitions=transitions + 2, seed=0)
    with andrey.config(n_jobs=1):
        serial = andrey.rpcmci(x, **kwargs)
    monkeypatch.setenv(VARIABLE, "0")
    monkeypatch.setenv(cal.METHODS["rpcmci"].variable, "0")
    regime_pools: list[int] = []
    real = pr.ProcessPool
    monkeypatch.setattr(pr, "ProcessPool", lambda **k: regime_pools.append(1) or real(**k))
    with andrey.config(n_jobs=2):
        pooled = andrey.rpcmci(x, **kwargs)
    assert regime_pools == [1]
    assert digest(pooled) == digest(serial)


def test_regime_pcmci_in_this_process_pools_its_pcmci_fits_on_their_rows(started, monkeypatch):
    """With its starts in this process, Regime-PCMCI fits PCMCI on each regime's rows on the pool;
    5 of its 12 starts fail, as in one process."""
    x, transitions = regime_series("sign", 300)
    kwargs = dict(n_starts=12, max_transitions=transitions, tau_max=1, seed=0)
    with andrey.config(n_jobs=1):
        serial = andrey.rpcmci(x, **kwargs)
    monkeypatch.setenv(VARIABLE, "0")
    with andrey.config(n_jobs=2):
        pooled = andrey.rpcmci(x, **kwargs)
    assert started and set(started) == {2}
    assert serial.metadata["failed_starts"] == 5
    assert digest(pooled) == digest(serial)


@pytest.mark.parametrize("n_rows", [4, 12])
def test_a_pooled_fit_on_some_rows_returns_or_raises_as_one_process(n_rows, started, monkeypatch):
    """On 4 rows a test has no degree of freedom: the error of the first variable in order that
    raises comes back from its worker, as Regime-PCMCI reads it."""
    rows = np.zeros(X.shape[0] - 2, dtype=bool)
    rows[:: (X.shape[0] - 2) // n_rows][:n_rows] = True

    def fit(workers: int):
        with andrey.config(n_jobs=workers):
            try:
                return digest(pm.pcmci(X, tau_max=1, rows=rows))
            except ValueError as error:
                return str(error)

    serial = fit(1)
    monkeypatch.setenv(VARIABLE, "0")
    assert fit(2) == serial
    assert started == [2]
    assert ("degrees of freedom" in serial) is (n_rows == 4)


def _pcmci_in_a_worker(x: np.ndarray) -> tuple[int, str]:
    """Worker side: the worker count and the digest of a PCMCI fit with the cutoff at 0, where
    starting a PCMCI pool raises."""

    def refuse(**kwargs: object) -> None:
        raise AssertionError("a PCMCI pool started inside a worker")

    os.environ[VARIABLE] = "0"
    pp.ProcessPool = refuse  # type: ignore[assignment,misc]
    return backend.worker_count(), digest(andrey.pcmci(x, tau_max=2))


def test_a_regime_pcmci_worker_fits_pcmci_without_a_pool():
    """A worker of Regime-PCMCI holds one worker, so its PCMCI fits start no pool of their own."""
    initargs = (None, backend.config.tie_break, "numpy", ())
    with ProcessPoolExecutor(
        max_workers=1, mp_context=par.pick_context(), initializer=pr._init_worker, initargs=initargs
    ) as pool:
        workers, found = pool.submit(_pcmci_in_a_worker, X).result()
    with andrey.config(n_jobs=1):
        assert (workers, found) == (1, digest(andrey.pcmci(X, tau_max=2)))


# --- the calibrator -------------------------------------------------------------------------------


def test_the_pcmci_timers_fit_serially_and_use_the_pool_only_in_the_pooled_arm(
    started, monkeypatch
):
    monkeypatch.setattr(cal, "_time", _once)
    serial, pooled, work = cal.pcmci_timers(workers=2)
    assert serial(4) > 0 and started == []
    assert pooled(4) > 0 and started == [2]
    assert work(4) == 4 * 4 * cal.PCMCI_TAU_MAX


def test_the_pcmci_timers_run_on_numpy_whatever_the_process_prefers(started, monkeypatch):
    """A process pinned to a torch device would run both arms in this process, and time nothing."""
    monkeypatch.setattr(cal, "_time", _once)
    _, pooled, _ = cal.pcmci_timers(workers=2)
    monkeypatch.setenv(env.DEVICE.name, "cpu")
    assert pooled(4) > 0
    with andrey.config(backend="cuda"):
        assert pooled(4) > 0
    assert started == [2, 2]
