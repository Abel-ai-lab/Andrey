"""The worker-pool cutoffs of GES, the skeleton search, and the possible-d-separation search, and
the first-use warning of every gate: the default warns once, explicit values do not, results hold.

Controlled inputs only; the calibrator's search runs on fake timing functions, and its real timers
run on the smallest passes.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import os
import warnings
from collections.abc import Callable

import numpy as np
import pytest

import andrey
from andrey.cli import calibration_report, main, render_calibration
from andrey.constraint._skeleton import scan_pairs
from andrey.core import backend
from andrey.fcm import _parallel as fp
from andrey.search import _parallel as par
from andrey.search import calibrate as cal
from andrey.temporal import _parallel_pcmci as pp
from andrey.temporal import _parallel_rpcmci as pr
from andrey.temporal import rpcmci as rp
from tests.recovery.helpers.cases import once as _once
from tests.unit.test_blanket_pool import PAIRS, SHARED_SCAN
from tests.unit.test_blanket_pool import _data as blanket_data
from tests.unit.test_fcm_pool import _location_scale, _nonlinear
from tests.unit.test_rpcmci_pool import GPU_VARIABLES, N_STARTS, N_STEPS, series
from tests.unit.test_rpcmci_pool import WORK as RPCMCI_WORK

pg = importlib.import_module("andrey.search._parallel_ges")
sk = importlib.import_module("andrey.constraint._parallel_skeleton")
tg = importlib.import_module("andrey.constraint._parallel_targets")
SKELETON_VARIABLE = cal.METHODS["skeleton"].variable

METHODS = {"ges": pg}


@pytest.fixture(autouse=True)
def unset_cutoffs(monkeypatch):
    for var in (*(m.variable for m in cal.METHODS.values()), SHARED_SCAN, *GPU_VARIABLES):
        monkeypatch.delenv(var, raising=False)


def _fit(method: str, workers: int, d: int = 6):
    with andrey.config(n_jobs=workers):
        return getattr(andrey, method)(cal.sample(d)).structure.to_numpy()


def _cutoff_warnings(caught):
    return [w for w in caught if w.category is andrey.PerformanceWarning]


@pytest.mark.parametrize("d, warns", [(20, False), (40, True)])
def test_the_default_cutoff_warns_once_the_largest_pass_reaches_a_tenth_of_it(d, warns):
    """On the built-in default, the warning follows the work the gate counts, not the size."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fit("ges", workers=2, d=d)
    reached = pg.largest_pass_work >= cal.WARN_FRACTION * pg.MIN_POOL_GES_WORK
    assert reached is warns  # the case lands on the side it names
    assert len(_cutoff_warnings(caught)) == int(reached)


def test_the_default_cutoff_warns_once_whatever_the_size():
    """The default cutoff depends on the number of variables; the warning still comes once."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _fit("ges", workers=2, d=120)
        _fit("ges", workers=2, d=150)
    assert len(_cutoff_warnings(caught)) == 1


@pytest.mark.parametrize("method, offset, pooled", [("ges", -1, True), ("ges", 0, None)])
def test_serial_and_pooled_fits_agree_around_a_forced_cutoff(method, offset, pooled, monkeypatch):
    """A first pass over d variables has work d * (d - 1); a cutoff one below it pools that pass.

    A later pass can count more work, for a target with many undirected neighbors, so at the cutoff
    only the results are compared.
    """
    d = 8
    created = []
    real = METHODS[method]._create_pool
    monkeypatch.setattr(METHODS[method], "_create_pool", lambda *a: created.append(a) or real(*a))
    monkeypatch.setenv(cal.METHODS[method].variable, str(d * (d - 1) + offset))
    parallel = _fit(method, workers=2, d=d)
    if pooled is not None:
        assert bool(created) is pooled
    np.testing.assert_array_equal(parallel, _fit(method, workers=1, d=d))


def test_the_gate_counts_the_targets_the_scan_enumerates_again(monkeypatch):
    """Below the cutoff, a fit with workers estimates every target on the first pass, then only the
    targets the last move touched."""
    d = 12
    sizes = []
    real = pg.forward_work_per_target
    monkeypatch.setattr(
        pg, "forward_work_per_target", lambda adj, *a: sizes.append(len(a[3])) or real(adj, *a)
    )
    monkeypatch.setattr(pg, "_create_pool", lambda *a: pytest.fail("a pass reached the pool"))
    monkeypatch.setenv(cal.METHODS["ges"].variable, str(10**12))
    parallel = _fit("ges", workers=2, d=d)
    assert sizes[0] == d and 0 < max(sizes[1:]) < d
    np.testing.assert_array_equal(parallel, _fit("ges", workers=1, d=d))


def test_a_pass_after_a_pooled_one_counts_the_targets_the_workers_left(monkeypatch):
    """A cutoff one below the first pass's work d * (d - 1) pools that pass. The in-process scan
    would then enumerate every target again, so the gate counts all of them and pools the next
    pass."""
    d = 12
    calls = []
    real = par.StableWorkerSet.dispatch
    monkeypatch.setattr(
        par.StableWorkerSet,
        "dispatch",
        lambda self, fn, *a: calls.append(fn.__name__) or real(self, fn, *a),
    )
    monkeypatch.setenv(cal.METHODS["ges"].variable, str(d * (d - 1) - 1))
    parallel = _fit("ges", workers=2, d=d)
    assert calls.count("_forward_task") >= 2
    np.testing.assert_array_equal(parallel, _fit("ges", workers=1, d=d))


def test_a_fit_that_cannot_pool_estimates_no_work(monkeypatch):
    """One worker, or a score the workers do not run, sends no pass to the work estimate."""
    monkeypatch.setattr(pg, "forward_work_per_target", lambda *a: pytest.fail("estimated"))
    monkeypatch.setattr(pg, "backward_work_per_target", lambda *a: pytest.fail("estimated"))
    _fit("ges", workers=1, d=12)
    rng = np.random.default_rng(0)
    with andrey.config(n_jobs=2):
        andrey.ges(rng.integers(0, 2, (300, 6)), score_func="bdeu")


def test_the_default_cutoff_is_at_least_one_candidate_per_pair(monkeypatch):
    """When unset, the cutoff over d variables is the built-in value or d * (d - 1), whichever is
    larger. An explicit value is used as given."""
    monkeypatch.delenv(cal.METHODS["ges"].variable, raising=False)
    assert pg._min_work(12) == pg.MIN_POOL_GES_WORK
    assert pg._min_work(1000) == 1000 * 999 > pg.MIN_POOL_GES_WORK
    monkeypatch.setenv(cal.METHODS["ges"].variable, "5")
    assert pg._min_work(1000) == 5


def test_a_sparse_fit_whose_first_pass_passes_the_built_in_value_runs_in_one_process(monkeypatch):
    """The first pass over 120 variables counts d * (d - 1) = 14,280, which exceeds the built-in
    value but not the default cutoff at that size. No later pass of a sparse fit reaches it."""
    monkeypatch.setattr(pg, "_create_pool", lambda *a: pytest.fail("a pass reached the pool"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", andrey.PerformanceWarning)
        parallel = _fit("ges", workers=2, d=120)
    assert pg.MIN_POOL_GES_WORK < pg.largest_pass_work <= 120 * 119
    np.testing.assert_array_equal(parallel, _fit("ges", workers=1, d=120))


def test_a_fit_on_the_default_cutoff_runs_in_one_process(monkeypatch):
    """No pass of a sparse fit over 64 variables reaches the default cutoff."""
    monkeypatch.setattr(pg, "_create_pool", lambda *a: pytest.fail("a pass reached the pool"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", andrey.PerformanceWarning)
        parallel = _fit("ges", workers=2, d=64)
    assert 0 < pg.largest_pass_work < pg.MIN_POOL_GES_WORK
    np.testing.assert_array_equal(parallel, _fit("ges", workers=1, d=64))


def test_the_calibrator_states_the_cutoff_in_the_largest_pass_work():
    """A size's work is the largest pass of its pooled fit; the first pass is a lower bound."""
    serial, pooled, work = cal.fit_timers("ges", workers=2)
    pooled(12)
    assert work(12) >= 12 * 11
    c = cal.bracket(lambda d: 2.0, lambda d: 1.0, grid=(16, 32), work=lambda d: 7 * d)
    assert c.cutoff == 7 * cal._MIN_D and c.work(cal._MIN_D) == 7 * cal._MIN_D


def _timers(serial_cost, pooled_cost, calls):
    def serial(d):
        calls.append(d)
        return serial_cost(d)

    return serial, lambda d: pooled_cost(d)


def test_bracket_finds_a_crossover_inside_the_grid():
    calls = []
    serial, pooled = _timers(lambda d: d * d * 1e-6, lambda d: 5e-3 + d * d * 1e-7, calls)
    c = cal.bracket(serial, pooled, grid=(16, 32, 64, 128))
    # serial = pooled at d = sqrt(5e-3 / 9e-7), about 74.5
    assert c.below < 74.5 < c.above
    assert c.above / c.below <= 2 ** (1 / 8) + 0.01  # three log bisections of (64, 128)
    assert c.cutoff == cal._round2((c.below * (c.below - 1) * c.above * (c.above - 1)) ** 0.5)
    assert all(cal._MIN_D <= d <= cal._MAX_D for d in calls)


def test_bracket_extends_below_the_grid():
    calls = []
    serial, pooled = _timers(lambda d: d * d * 1e-6, lambda d: 2e-5 + d * d * 1e-7, calls)
    c = cal.bracket(serial, pooled, grid=(16, 32, 64, 128))
    assert c.below is not None and c.above is not None
    assert c.below < 16 and c.below < 4.72 < c.above  # crossover at sqrt(2e-5 / 9e-7), about 4.7
    assert min(calls) >= cal._MIN_D


def test_bracket_extends_above_the_grid_and_stops_at_the_cap():
    calls = []
    serial, pooled = _timers(lambda d: 1.0, lambda d: 2.0, calls)  # the pool never pays
    c = cal.bracket(serial, pooled, grid=(16, 32, 64, 128))
    assert (c.below, c.above) == (cal._MAX_D, None)
    assert c.cutoff is None  # GES keeps its default, which grows with the variables
    assert max(calls) == cal._MAX_D


def test_a_never_faster_cutoff_keeps_the_slowest_measured_pass_off_the_pool(monkeypatch):
    """The skeleton search uses the pool at its cutoff, so a calibration that never finds the pool
    faster sets its cutoff one past the slowest pass measured. GES sets none: its default grows
    with the variables, and a set value is used as given."""
    ges = cal.Crossover(256, None, (), ((256, 2_000_000),), "ges")
    assert ges.cutoff is None
    p = cal.skeleton_pass(100, 2)
    assert p.tests > sk.MIN_POOL_QUERIES
    never = cal.Crossover(256, None, (), ((256, p.tests),), "skeleton")
    assert never.cutoff == p.tests + 1
    monkeypatch.setenv(SKELETON_VARIABLE, str(never.cutoff))
    monkeypatch.setattr(sk.SkeletonWorkerPool, "_ensure", lambda self: pytest.fail("pool started"))
    pool = sk.SkeletonWorkerPool(p.test, 2)
    assert pool.scan(p.pairs, p.neighbors, p.adjacency, p.size, 0.05) is None


def test_bracket_when_the_pool_wins_down_to_the_smallest_size():
    c = cal.bracket(lambda d: 2.0, lambda d: 1.0, grid=(16, 32))
    assert (c.below, c.above) == (None, cal._MIN_D)
    assert c.cutoff == cal._MIN_D * (cal._MIN_D - 1)


def test_fits_never_run_the_calibrator(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a fit started calibration")

    for name in (
        "bracket",
        "calibrate",
        "fit_timers",
        "skeleton_timers",
        "skeleton_pass",
        "dsep_timers",
        "dsep_test",
        "_time",
    ):
        monkeypatch.setattr(cal, name, refuse)
    for method in METHODS:
        _fit(method, workers=2)
    with andrey.config(n_jobs=2):
        andrey.pc(cal.sample(12))
        andrey.fci(cal.sample(8))


def test_calibrate_command_prints_the_settings(capsys, monkeypatch):
    seen = {}

    def fake(workers, methods):
        seen.update(workers=workers, methods=list(methods))
        return {m: cal.Crossover(32, 35, ((32, 0.2, 0.25), (35, 0.27, 0.26))) for m in methods}

    monkeypatch.setattr(cal, "calibrate", fake)
    assert main(["calibrate", "--workers", "4", "--method", "ges", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert seen == {"workers": 4, "methods": ["ges"]}
    assert report["settings"] == {"ANDREY_N_JOBS": "4", "ANDREY_GES_PARALLEL_MIN_WORK": "1100"}
    assert report["methods"]["ges"]["pool_faster_at"] == {"d": 35, "work": 1190}
    assert report["schema_version"] == "2"


def test_calibrate_prints_no_ges_value_when_the_pool_never_wins(capsys, monkeypatch):
    """A set GES cutoff replaces the default, which grows with the variables, at every size. A
    value from a probe where the pool never won would send larger sparse fits to the pool, so the
    command prints none for GES and says the default stays; the other cutoffs still print."""

    def fake(workers, methods):
        return {
            "ges": cal.Crossover(256, None, ((256, 0.52, 0.67),), ((256, 112_797),), "ges"),
            "skeleton": cal.Crossover(
                32, 35, ((32, 0.2, 0.25), (35, 0.27, 0.26)), method="skeleton"
            ),
        }

    monkeypatch.setattr(cal, "calibrate", fake)
    assert main(["calibrate", "--workers", "4", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["methods"]["ges"]["cutoff"] is None
    assert report["methods"]["ges"]["serial_faster_at"] == {"d": 256, "work": 112_797}
    assert set(report["settings"]) == {"ANDREY_N_JOBS", SKELETON_VARIABLE}
    text = render_calibration(report)
    assert "ANDREY_GES_PARALLEL_MIN_WORK=" not in text and f"export {SKELETON_VARIABLE}=" in text
    [ges_line] = [line for line in text.splitlines() if line.startswith("GES:")]
    assert "d=256" in ges_line and "default" in ges_line and cal.NOTE in text
    ges_only = render_calibration(calibration_report({"ges": fake(4, ["ges"])["ges"]}, 4))
    assert "MIN_WORK" not in ges_only.split("Set:")[1] and cal.NOTE not in ges_only


def test_calibrate_command_rejects_a_malformed_environment(capsys, monkeypatch):
    monkeypatch.setenv("ANDREY_N_JOBS", "many")
    assert main(["calibrate", "--workers", "4"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "invalid_configuration" and "ANDREY_N_JOBS" in error["message"]


@pytest.mark.parametrize("args", [["--workers", "1"], ["--method", "pc"], ["--method", "hc"]])
def test_calibrate_command_rejects_bad_options(args, capsys):
    assert main(["calibrate", *args]) == 2
    assert json.loads(capsys.readouterr().err)["error"]["code"] == "unsupported_value"


# --- the skeleton cutoff ---------------------------------------------------------------------
#
# A pass of the first probe, eight variables at conditioning size 2, holds C(8, 2) * C(6, 2) = 420
# tests. The pool's gate reads the cutoff when the pool is created, so a pass is scanned directly.


@pytest.fixture
def probe():
    return cal.skeleton_pass(8, 2)


def _scan(pool, p):
    return pool.scan(p.pairs, p.neighbors, p.adjacency, p.size, 0.05)


def test_the_skeleton_probe_counts_the_tests_the_gate_counts():
    assert cal.skeleton_pass(8, 2).tests == 420
    assert cal.skeleton_pass(4, 3).tests == 0  # a neighborhood of three offers no set of three
    assert cal.skeleton_pass(16, 2).tests > cal.skeleton_pass(8, 2).tests


@pytest.mark.parametrize("offset, pooled", [(0, True), (1, False)])
def test_the_skeleton_override_sets_the_pass_size_that_uses_the_pool(
    offset, pooled, probe, monkeypatch
):
    monkeypatch.setenv(SKELETON_VARIABLE, str(probe.tests + offset))
    pool = sk.SkeletonWorkerPool(probe.test, 2)
    try:
        removals = _scan(pool, probe)
    finally:
        pool.close()
    assert (removals is not None) is pooled
    if pooled:
        serial = scan_pairs(probe.test, probe.pairs, probe.neighbors, probe.size, 0.05)
        assert [r[:2] for r in removals] == [r[:2] for r in serial]


def test_a_bad_skeleton_override_fails_the_fit_before_any_pass(monkeypatch):
    monkeypatch.setenv(SKELETON_VARIABLE, "many")
    with andrey.config(n_jobs=2), pytest.raises(ValueError, match=SKELETON_VARIABLE):
        andrey.pc(cal.sample(6))


@pytest.mark.parametrize("variable", [m.variable for m in cal.METHODS.values()])
def test_the_command_line_rejects_a_bad_cutoff(variable, capsys, monkeypatch):
    monkeypatch.setenv(variable, "many")
    assert main(["config"]) == 2
    error = json.loads(capsys.readouterr().err)["error"]
    assert error["code"] == "invalid_configuration" and f"{variable} must be" in error["message"]


def test_a_pc_fit_warns_on_the_default_skeleton_cutoff_and_not_on_an_override(monkeypatch):
    """Forty sparse variables reach a size-2 pass; a default of 1 test warns and pools it."""
    monkeypatch.setattr(sk, "MIN_POOL_QUERIES", 1)
    x = cal.sample(40)
    with warnings.catch_warnings(record=True) as caught, andrey.config(n_jobs=2):
        warnings.simplefilter("always")
        warned = andrey.pc(x).structure.to_numpy()
    assert len(_cutoff_warnings(caught)) == 1
    monkeypatch.setenv(SKELETON_VARIABLE, "1")
    with warnings.catch_warnings(record=True) as caught, andrey.config(n_jobs=2):
        warnings.simplefilter("always")
        explicit = andrey.pc(x).structure.to_numpy()
    assert not _cutoff_warnings(caught)
    np.testing.assert_array_equal(warned, explicit)


# --- the skeleton calibrator -----------------------------------------------------------------


def test_the_skeleton_timers_pool_only_the_pooled_arm_and_restore_the_cutoff(monkeypatch):
    created = []
    real = sk.ProcessPool
    monkeypatch.setattr(sk, "ProcessPool", lambda *a, **k: created.append(k) or real(*a, **k))
    monkeypatch.setenv(SKELETON_VARIABLE, "123")
    serial, pooled, work = cal.skeleton_timers(workers=2, size=2)
    assert serial(8) > 0 and not created
    assert pooled(8) > 0 and created
    assert work(8) == 420
    assert os.environ[SKELETON_VARIABLE] == "123"


def test_the_skeleton_calibrator_measures_a_cutoff_and_the_pool_start(monkeypatch):
    """Run on the smallest passes: one timed run each, a probe that stops at 16 variables."""
    monkeypatch.setattr(cal, "_time", _once)
    monkeypatch.setattr(cal, "GRID", (8, 12))
    monkeypatch.setattr(cal, "_MAX_D", 16)
    monkeypatch.setattr(cal, "SKELETON_SIZES", {2: 6})
    c = cal.calibrate(2, ["skeleton"])["skeleton"]
    assert c.method == "skeleton" and c.cutoff > 0 and c.start_s > 0
    assert cal._MIN_D <= min(d for d, _, _ in c.timings) and max(d for d, _, _ in c.timings) <= 16
    assert SKELETON_VARIABLE not in os.environ


def test_the_skeleton_cutoff_is_the_largest_of_the_sizes(monkeypatch):
    """The pool wins from 50 variables at size 2 and from 20 at size 3; the cutoff is size 2's."""

    def timers(pool_wins_from):
        pooled = lambda d: 0.5 if d >= pool_wins_from else 2.0  # noqa: E731
        return (lambda d: 1.0), pooled, (lambda d: 10 * d)

    by_size = {2: timers(50), 3: timers(20)}
    cutoffs = {
        size: cal.bracket(t[0], t[1], work=t[2], method="skeleton").cutoff
        for size, t in by_size.items()
    }
    monkeypatch.setattr(cal, "SKELETON_SIZES", dict.fromkeys(by_size, 0))
    monkeypatch.setattr(cal, "skeleton_timers", lambda workers, size: by_size[size])
    assert cutoffs[3] < cutoffs[2]
    assert cal.calibrate(2, ["skeleton"])["skeleton"].cutoff == cutoffs[2]


def test_calibrate_command_measures_every_cutoff_by_default(capsys, monkeypatch):
    seen = {}

    def fake(workers, methods):
        seen["methods"] = list(methods)
        return {
            m: cal.Crossover(32, 35, ((32, 0.2, 0.25), (35, 0.27, 0.26)), method=m, start_s=0.12345)
            for m in methods
        }

    monkeypatch.setattr(cal, "calibrate", fake)
    assert main(["calibrate", "--workers", "4", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert seen["methods"] == list(cal.METHODS)
    assert set(report["settings"]) == {
        "ANDREY_N_JOBS",
        *(m.variable for m in cal.METHODS.values()),
    }
    assert report["methods"]["skeleton"]["variable"] == SKELETON_VARIABLE
    assert report["methods"]["skeleton"]["pool_start_s"] == 0.1235
    text = render_calibration(calibration_report(fake(4, ["skeleton"]), 4))
    assert (
        f"export {SKELETON_VARIABLE}=" in text and "Starting the pool takes about 0.12 s." in text
    )


def test_the_skeleton_cutoff_defaults_to_the_built_in_when_the_pool_never_wins():
    c = cal.bracket(lambda d: 1.0, lambda d: 2.0, grid=(16,), method="skeleton", work=lambda d: d)
    assert c.below == cal._MAX_D and c.above is None
    assert c.cutoff == sk.MIN_POOL_QUERIES  # the largest probe's work is far below the default


# --- the possible-d-separation cutoff -----------------------------------------------------------
#
# The probe over eight variables searches the pair 0 and 1 over six candidates, 63 subsets, none of
# which separates them. The gate reads the cutoff at the first search, so it is asked directly.

DSEP_VARIABLE = cal.METHODS["possible_dsep"].variable
DSEP_SUBSETS = 63


@pytest.fixture(scope="module")
def dsep_probe():
    return cal.dsep_test(8)


def test_the_possible_dsep_timers_test_every_subset_and_pool_only_the_pooled_arm(
    dsep_probe, monkeypatch
):
    from andrey.constraint._skeleton import CHUNK, blocks, first_separating_subset

    order = (block for size in range(1, 7) for block in blocks(6, size, CHUNK))
    assert first_separating_subset(dsep_probe, 0, 1, range(2, 8), (0, 0, 0), order, 0.05) is None
    created = []
    real = sk.ProcessPool
    monkeypatch.setattr(sk, "ProcessPool", lambda *a, **k: created.append(k) or real(*a, **k))
    serial, pooled, work = cal.dsep_timers(workers=2)
    assert serial(8) > 0 and not created
    assert pooled(8) > 0 and created
    assert work(8) == DSEP_SUBSETS


def test_the_possible_dsep_calibrator_measures_a_cutoff_in_subsets(monkeypatch):
    """Run on the smallest searches: one timed run each, a probe from four to ten variables."""
    monkeypatch.setattr(cal, "_time", _once)
    tiny = dataclasses.replace(cal.METHODS["possible_dsep"], sizes=((6, 8), 4, 10))
    monkeypatch.setitem(cal.METHODS, "possible_dsep", tiny)
    c = cal.calibrate(2, ["possible_dsep"])["possible_dsep"]
    assert c.method == "possible_dsep" and c.cutoff > 0 and c.start_s > 0
    sizes = [d for d, _, _ in c.timings]
    assert 4 <= min(sizes) and max(sizes) <= 10
    assert all(c.work(d) == 2 ** (d - 2) - 1 for d in sizes)


def test_bracket_stays_within_the_sizes_it_is_given():
    work = lambda d: 2 ** (d - 2) - 1  # noqa: E731
    never = cal.bracket(
        lambda d: 1.0, lambda d: 2.0, (14, 16), work=work, method="possible_dsep", largest=22
    )
    assert (never.below, never.above) == (22, None)
    assert never.cutoff == max(work(22) + 1, sk.MIN_POOL_DSEP_SUBSETS)
    always = cal.bracket(lambda d: 2.0, lambda d: 1.0, (14, 16), work=work, smallest=6)
    assert (always.below, always.above) == (None, 6)


def test_an_fci_fit_warns_on_the_default_possible_dsep_cutoff_and_not_on_an_override(monkeypatch):
    """Eight sparse variables reach searches of up to seven subsets; a default of 1 subset warns
    and pools them."""
    monkeypatch.setattr(sk, "MIN_POOL_DSEP_SUBSETS", 1)
    x = cal.sample(8)

    def fit():
        with warnings.catch_warnings(record=True) as caught, andrey.config(n_jobs=2):
            warnings.simplefilter("always")
            result = andrey.fci(x)
        named = [w for w in _cutoff_warnings(caught) if DSEP_VARIABLE in str(w.message)]
        return result.structure.to_numpy(), named

    warned, caught = fit()
    assert len(caught) == 1
    monkeypatch.setenv(DSEP_VARIABLE, "1")
    explicit, caught = fit()
    assert not caught
    np.testing.assert_array_equal(warned, explicit)


# --- the RCoT cutoff -------------------------------------------------------------------------
#
# The RCoT probe over six variables is a complete graph: 15 pairs of 6 tests at conditioning size
# 2, on cal.RCOT_ROWS rows.

RCOT_VARIABLE = cal.METHODS["rcot"].variable


@pytest.fixture(scope="module")
def rcot_probe():
    return cal.rcot_pass(6)


def _rcot(probe, rows=None):
    """A copy of the probe's test with empty caches, or one on its first ``rows`` rows."""
    from andrey.core.ci_kernel import RCoT

    if rows is None:
        return RCoT._from_state(*probe.test._state())
    return RCoT(cal.sample(6, rows=cal.RCOT_ROWS)[:rows])


def _rcot_scan(test, probe, workers=2):
    pool = sk.RCoTWorkerPool(test, workers)
    try:
        return _scan(pool, probe)
    finally:
        pool.close()


def test_the_rcot_probe_counts_tests_times_rows(rcot_probe):
    assert rcot_probe.tests == 15 * 6 * cal.RCOT_ROWS


@pytest.mark.parametrize("rows, pooled", [(cal.RCOT_ROWS, True), (cal.RCOT_ROWS // 2, False)])
def test_the_rcot_cutoff_weighs_each_test_by_the_rows(rows, pooled, rcot_probe, monkeypatch):
    """At a cutoff of the probe's work, the same tests on half the rows stay in this process."""
    monkeypatch.setenv(RCOT_VARIABLE, str(rcot_probe.tests))
    test = _rcot(rcot_probe, rows)
    removals = _rcot_scan(test, rcot_probe)
    assert (removals is not None) is pooled
    if pooled:
        with backend.one_blas_thread():  # as a fit's pass runs, and as a worker does
            serial = scan_pairs(_rcot(rcot_probe, rows), *_pass_args(rcot_probe))
        assert removals == serial  # every separating set and p-value, bit for bit


def _pass_args(p):
    return p.pairs, p.neighbors, p.size, 0.05


@pytest.mark.parametrize("offset, pooled", [(0, True), (1, False)])
def test_the_rcot_override_sets_the_pass_work_that_uses_the_pool(
    offset, pooled, rcot_probe, monkeypatch
):
    monkeypatch.setenv(RCOT_VARIABLE, str(rcot_probe.tests + offset))
    assert (_rcot_scan(_rcot(rcot_probe), rcot_probe) is not None) is pooled


def test_a_failing_rcot_share_falls_back_to_this_process(rcot_probe, monkeypatch):
    """A share that raises in a worker (here: a stale run token) leaves the stack to the caller's
    test, which returns the in-process p-values."""
    monkeypatch.setenv(RCOT_VARIABLE, "0")
    pool = sk.RCoTWorkerPool(_rcot(rcot_probe), 2)
    try:
        pool._ensure()
        pool._token = "another run"
        removals = _scan(pool, rcot_probe)
    finally:
        pool.close()
    assert removals == scan_pairs(_rcot(rcot_probe), *_pass_args(rcot_probe))


def test_each_test_gets_its_own_pool_or_none(rcot_probe):
    from andrey.core.ci import FisherZ, StudentT
    from andrey.core.ci_kernel import KCI, RCoT

    class _RCoT(RCoT):
        pass

    x = cal.sample(6)
    rcot = _rcot(rcot_probe)
    assert sk.skeleton_pool(rcot, 1) is None
    assert type(sk.skeleton_pool(rcot, 2)) is sk.RCoTWorkerPool
    assert type(sk.skeleton_pool(FisherZ(x), 2)) is sk.SkeletonWorkerPool
    assert type(sk.skeleton_pool(StudentT(x), 2)) is sk.SkeletonWorkerPool
    assert sk.skeleton_pool(_RCoT._from_state(*rcot._state()), 2) is None
    assert sk.skeleton_pool(KCI(x), 2) is None


def test_a_pooled_rcot_pass_warns_of_few_rows_in_the_caller(rcot_probe, monkeypatch):
    monkeypatch.setenv(RCOT_VARIABLE, "0")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert _rcot_scan(_rcot(rcot_probe, rows=300), rcot_probe) is not None
    assert [w for w in caught if w.category is andrey.SampleSizeWarning]


@pytest.mark.parametrize("method", ["pc", "fci"])
def test_rcot_fits_return_the_same_bits_with_one_and_two_workers(method, monkeypatch):
    from qa import identity

    monkeypatch.setenv(RCOT_VARIABLE, "0")
    x = cal.sample(6, rows=600)
    x[:, 1] += np.sin(2 * x[:, 0])
    outs = []
    for workers in (1, 2):
        with andrey.config(n_jobs=workers):
            outs.append(identity.digest(getattr(andrey, method)(x, indep_test="rcot")))
    assert outs[0] == outs[1]


# --- the first-use warning of every gate ----------------------------------------------------------
#
# Two runs on more than one worker warn once when the built-in cutoff is in force and the work of a
# run reaches a tenth of it. A gate is one row: where its built-in cutoff is, a run that stays below
# it, and the work the gate counts for that run. The run is called from this file, which the warning
# names.


@dataclasses.dataclass(frozen=True)
class Gate:
    module: object
    default: str  # the attribute of ``module`` that holds the built-in cutoff
    run: Callable[[object, int], object]  # one run of the probe on that many workers
    work: int | None = None  # the work of the run; the probe's tests when not given
    probe: str | None = None  # the fixture the run takes
    tenth: int = 10  # a built-in cutoff of this many runs warns
    explicit: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (10, 0))  # (runs, added work) to set
    text: str = ""  # what the warning also names


def _fit_on(workers, method, *args, backend=None, **kwargs):
    with andrey.config(n_jobs=workers, backend=backend):
        method(*args, **kwargs)


def _skeleton_pass(probe, workers):
    pool = sk.SkeletonWorkerPool(probe.test, workers)
    try:
        assert _scan(pool, probe) is None  # every case here keeps the pass in this process
    finally:
        pool.close()


def _dsep_search(test, workers):
    pool = sk.SkeletonWorkerPool(test, workers)
    try:
        assert not pool.takes_search(DSEP_SUBSETS)  # every case keeps it in this process
    finally:
        pool.close()


def _rcot_pass(probe, workers):
    assert _rcot_scan(_rcot(probe), probe, workers) is None  # the pass stays in this process


IN_PROCESS = ((2, 0), (8, 0))  # the pools above assert that the run stays in this process
GATES = {
    # The first pass of GES over 6 variables has work 30.
    "ges": Gate(pg, "MIN_POOL_GES_WORK", lambda _, workers: _fit("ges", workers), 30),
    "skeleton": Gate(
        sk, "MIN_POOL_QUERIES", _skeleton_pass, probe="probe", tenth=8, explicit=IN_PROCESS
    ),
    "possible_dsep": Gate(
        sk,
        "MIN_POOL_DSEP_SUBSETS",
        _dsep_search,
        DSEP_SUBSETS,
        probe="dsep_probe",
        tenth=8,
        explicit=IN_PROCESS,
    ),
    "rcot": Gate(
        sk, "MIN_POOL_RCOT_WORK", _rcot_pass, probe="rcot_probe", tenth=8, explicit=IN_PROCESS
    ),
    "blanket": Gate(
        tg,
        "MIN_POOL_BLANKET_WORK",
        lambda _, workers: _fit_on(workers, andrey.iamb, blanket_data(), alpha=0.1),
        PAIRS,
    ),
    "rpcmci": Gate(
        pr,
        "MIN_POOL_RPCMCI_WORK",
        lambda _, workers: _fit_on(
            workers,
            rp.rpcmci,
            series("sign", N_STEPS)[0],
            n_starts=N_STARTS,
            max_transitions=3,
            seed=0,
        ),
        RPCMCI_WORK,
        explicit=((1, 1), (10, 0)),
        text="Regime-PCMCI",
    ),
    # Four variables at lags 1 and 2 give PCMCI 32 candidate links. The fit runs on NumPy: one
    # pinned to a torch device, as ANDREY_DEVICE=cpu pins it, stays in this process before the gate.
    "pcmci": Gate(
        pp,
        "MIN_POOL_PCMCI_WORK",
        lambda _, workers: _fit_on(
            workers, andrey.pcmci, cal.lagged_sample(4, rows=200), tau_max=2, backend="numpy"
        ),
        32,
        explicit=((1, 1), (10, 0)),
        text="PCMCI",
    ),
    # Four variables give RESIT 9 regressions and three give CPCM 9 fits; the work is those by rows.
    "resit": Gate(
        fp,
        "MIN_POOL_RESIT_WORK",
        lambda _, workers: _fit_on(workers, andrey.resit, _nonlinear(4, 100)),
        9 * 100,
    ),
    "cpcm": Gate(
        fp,
        "MIN_POOL_CPCM_WORK",
        lambda _, workers: _fit_on(
            workers, andrey.cpcm_graph, _location_scale(3, 60), family="gaussian", seed=0
        ),
        9 * 60,
    ),
}


@pytest.fixture
def gate(request, monkeypatch):
    """``gate(name, runs)`` sets the built-in cutoff of a gate to that many runs' work and returns
    the work and ``warned(workers=2)``, the cutoff warnings of two runs."""

    def set_(name: str, runs: int):
        row = GATES[name]
        probe = request.getfixturevalue(row.probe) if row.probe else None
        work = probe.tests if row.work is None else row.work
        monkeypatch.setattr(row.module, row.default, runs * work)

        def warned(workers: int = 2):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for _ in range(2):
                    row.run(probe, workers)
            return _cutoff_warnings(caught)

        return work, warned

    return set_


@pytest.mark.parametrize("name", GATES)
def test_the_default_cutoff_warns_once_naming_the_setting_and_command(name, gate):
    work, warned = gate(name, GATES[name].tenth)  # a run reaches a tenth of it
    [warning] = warned()  # two runs, one warning
    message = str(warning.message)
    assert f"{cal.METHODS[name].variable}={GATES[name].tenth * work}" in message
    assert "`andrey calibrate`" in message and GATES[name].text in message
    assert warning.filename == __file__


@pytest.mark.parametrize("name", GATES)
@pytest.mark.parametrize("warns", [True, False])
def test_the_default_cutoff_warns_once_a_run_reaches_a_tenth_of_it(name, warns, gate):
    _, warned = gate(name, GATES[name].tenth if warns else 20)
    assert bool(warned()) is warns


@pytest.mark.parametrize(
    "name, runs, added", [(name, *value) for name, row in GATES.items() for value in row.explicit]
)
def test_an_explicit_cutoff_never_warns(name, runs, added, gate, monkeypatch):
    """Any set value counts, including one equal to the built-in default."""
    work, warned = gate(name, GATES[name].tenth)
    monkeypatch.setenv(cal.METHODS[name].variable, str(runs * work + added))
    assert not warned()


@pytest.mark.parametrize("name", GATES)
def test_a_serial_run_never_warns(name, gate):
    _, warned = gate(name, GATES[name].tenth)
    assert not warned(workers=1)


# --- every calibrator ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", [name for name in GATES if name != "ges"])
def test_the_calibrator_reads_the_built_in_cutoff(name, monkeypatch):
    row, method = GATES[name], cal.METHODS[name]
    assert method.variable == f"ANDREY_{name.upper()}_PARALLEL_MIN_WORK" and method.at_cutoff
    assert method.default() == getattr(row.module, row.default)
    monkeypatch.setattr(row.module, row.default, 123)
    assert method.default() == 123


# What a calibration measured, by gate: two sizes, the serial seconds and the work at each, and the
# cutoff the command prints.
MEASURED = {
    "possible_dsep": ((17, 18), (0.1, 0.3), (2**15 - 1, 2**16 - 1), "46000"),
    "blanket": ((100, 200), (0.1, 0.5), (9_900, 39_800), "20000"),
    "rpcmci": ((8, 16), (0.1, 0.5), (8_000, 16_000), "11000"),
    "pcmci": ((20, 40), (0.1, 0.5), (1_200, 4_800), "2400"),
    "resit": ((3, 4), (0.1, 0.5), (1_000, 4_000), "2000"),
    "cpcm": ((3, 4), (0.1, 0.5), (1_000, 4_000), "2000"),
}


@pytest.mark.parametrize("name", MEASURED)
def test_calibrate_command_measures_the_cutoff_in_the_work_of_the_gate(name, capsys, monkeypatch):
    """The pool takes 0.2 s at both sizes: it loses at the first and wins at the second."""
    sizes, serial_s, works, cutoff = MEASURED[name]

    def fake(workers, methods):
        timings = tuple((d, s, 0.2) for d, s in zip(sizes, serial_s, strict=True))
        crossover = cal.Crossover(*sizes, timings, tuple(zip(sizes, works, strict=True)), name)
        return dict.fromkeys(methods, crossover)

    monkeypatch.setattr(cal, "calibrate", fake)
    assert main(["calibrate", "--workers", "4", "--method", name, "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["settings"] == {"ANDREY_N_JOBS": "4", cal.METHODS[name].variable: cutoff}
    assert report["methods"][name]["pool_faster_at"] == {"d": sizes[1], "work": works[1]}
