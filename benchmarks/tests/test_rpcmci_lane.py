"""The Regime-PCMCI lane: its settings, the reference worker's, and a short Andrey-only run."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rpcmci_cpu
from rpcmci_agreement import MODELS

from andrey_bench import rundir
from andrey_bench.adapters import tigramite_rpcmci


def test_the_reference_worker_uses_the_settings_of_the_andrey_arms():
    ours, theirs = rpcmci_cpu.SETTINGS, tigramite_rpcmci.SETTINGS
    assert ours["tau_max"] == theirs["tau_max"] == tigramite_rpcmci.TAU_MAX
    assert ours["pc_alpha"] == theirs["pc_alpha"] == 0.2
    assert ours["alpha_level"] == theirs["alpha_level"] == 0.01
    assert ours["fdr_method"] == "none" and theirs["switch_thres"] == 0.5
    assert (rpcmci_cpu.SERIES, rpcmci_cpu.STEPS, rpcmci_cpu.FIRST_SEED) == (20, 3000, 4000)
    assert len(MODELS) == 6


def test_a_short_run_writes_one_record_per_fit_and_the_tables(tmp_path, capsys):
    out = tmp_path / "run"
    args = ["--out", str(out), "--models", "sign X1", "--series", "1", "--steps", "400"]
    rpcmci_cpu.main([*args, "--arms", "rpcmci,pcmci,pcmci_true_regimes"])
    records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
    assert [r["arm"] for r in records] == ["rpcmci", "pcmci", "pcmci_true_regimes"]
    assert all(r["status"] == "ok" and r["seed"] == 4000 for r in records)
    fit = np.load(out / "fits" / "rpcmci_m3_s4000.npz")
    assert fit["weights"].shape == (2, 400) and fit["graphs"].shape == (2, 3, 2, 2)
    printed = capsys.readouterr().out
    assert "| sign X1 | 1 |" in printed and "SHD PCMCI, whole series" in printed
    rpcmci_cpu.main([*args, "--arms", "rpcmci,pcmci,pcmci_true_regimes", "--resume"])
    assert len((out / "records.jsonl").read_text().splitlines()) == 3  # nothing fitted twice


def test_best5_needs_the_five_starts_it_is_compared_with(tmp_path, monkeypatch):
    monkeypatch.setenv(rpcmci_cpu.TIGRAMITE_ENV, "/envs/tigramite/bin/python")
    with pytest.raises(SystemExit):
        rpcmci_cpu.main(["--out", str(tmp_path), "--arms", "best5", "--starts", "3"])


def test_the_provenance_names_the_environment_of_the_reference_fits(tmp_path, monkeypatch):
    seen = {}

    def stop(out, **kwargs):
        seen.update(kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(rundir, "provenance_once", stop)
    monkeypatch.setenv(rpcmci_cpu.TIGRAMITE_ENV, "/envs/tigramite/bin/python")
    for arms, venvs in (("paired", {"tigramite": Path("/envs/tigramite")}), ("rpcmci", None)):
        with pytest.raises(KeyboardInterrupt):
            rpcmci_cpu.main(["--out", str(tmp_path / arms), "--arms", arms])
        assert seen["extra_venvs"] == venvs
