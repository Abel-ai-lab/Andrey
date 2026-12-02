"""The timing arms `andrey calibrate` uses for the RCoT skeleton pool.

The calibrator compares one RCoT skeleton pass scanned in this process with the same pass scanned
by a started pool. These tests check that the serial arm starts no pool and the pooled arm starts
one whatever cutoff is set, that the caller's cutoff setting survives the measurement, and that each
serial scan starts from a test with no kept features.
"""

from __future__ import annotations

import importlib
import os

import pytest

from andrey.search import calibrate as cal

sk = importlib.import_module("andrey.constraint._parallel_skeleton")
skeleton = importlib.import_module("andrey.constraint._skeleton")

RCOT_VARIABLE = cal.METHODS["rcot"].variable


@pytest.fixture(autouse=True)
def small_pass(monkeypatch):
    """A pass of few rows, so each scan takes a fraction of a second."""
    monkeypatch.setattr(cal, "RCOT_ROWS", 500)
    monkeypatch.delenv(RCOT_VARIABLE, raising=False)


def _pools(monkeypatch) -> list[dict]:
    """The process pools the skeleton module starts from now on."""
    created: list[dict] = []
    real = sk.ProcessPoolExecutor
    monkeypatch.setattr(
        sk, "ProcessPoolExecutor", lambda *a, **k: created.append(k) or real(*a, **k)
    )
    return created


def test_the_rcot_timers_time_one_pass_in_this_process_and_in_a_pool(monkeypatch):
    created = _pools(monkeypatch)
    monkeypatch.setenv(RCOT_VARIABLE, "123")
    serial, pooled, work = cal.rcot_timers(workers=2, repeats=1)
    assert serial(8) > 0 and not created
    assert pooled(8) > 0 and created
    assert work(8) == cal.rcot_pass(8).tests
    assert os.environ[RCOT_VARIABLE] == "123"


def test_the_pooled_arm_uses_the_pool_whatever_cutoff_is_set(monkeypatch):
    created = _pools(monkeypatch)
    _, pooled, work = cal.rcot_timers(workers=2, repeats=1)
    monkeypatch.setenv(RCOT_VARIABLE, str(1000 * work(8)))  # a fit with this setting stays serial
    assert pooled(8) > 0 and created


def test_every_serial_scan_starts_from_a_test_with_no_kept_features(monkeypatch):
    """A scan that reused the features an earlier scan computed would be timed too short."""
    seen = []
    real = skeleton.scan_pairs

    def scan_pairs(test, *args):
        seen.append((test, _kept(test)))
        return real(test, *args)

    monkeypatch.setattr(skeleton, "scan_pairs", scan_pairs)
    serial, _, _ = cal.rcot_timers(workers=2, repeats=2)
    serial(8)
    tests = [test for test, _ in seen]
    assert len(seen) >= 2 and len({id(test) for test in tests}) == len(tests)
    assert all(held == 0 for _, held in seen)
    assert all(_kept(test) > 0 for test in tests)  # a scan does fill its own test


def _kept(test) -> int:
    """The residual fits ``test`` holds from its earlier queries."""
    return test._residual.cache_info().currsize
