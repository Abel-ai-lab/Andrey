"""The LGES lane: the paper's settings, the arms, and the authors' CPDAG encoding.

The authors' code and generator run in their own environment (``start_lges.sh``), so these checks
cover what the driver decides on its own: which settings and arms a run holds, which reference arm
each position-tie arm must equal, and how a CPDAG becomes the authors' 0/1 matrix.
"""

from __future__ import annotations

from pathlib import Path

import lges_cpu
import numpy as np
import pytest

from andrey_bench import rundir
from andrey_bench.adapters import ejaz_lges


def test_the_lane_holds_the_papers_19_settings():
    cells = lges_cpu.CELLS
    assert len(set(cells)) == len(cells) == 19
    assert sorted({p for p, _, n in cells if n == 10_000}) == [10, 20, 50, 100, 150]
    assert {d for _, d, n in cells if n == 10_000} == {1, 2, 3}
    assert [(p, d) for p, d, n in cells if n == 1_000] == [(10, 2), (25, 2), (50, 2), (100, 2)]
    assert lges_cpu.parse_cell("20:2:10000") == (20, 2, 10_000)


def test_every_position_arm_names_the_reference_arm_it_must_equal():
    arms = {a[0]: a for a in lges_cpu.ANDREY_ARMS}
    assert len(arms) == len(lges_cpu.ANDREY_ARMS) == 12
    assert set(lges_cpu.MATCH) == {name for name in arms if name.startswith("pos_")}
    assert set(lges_cpu.MATCH.values()) == set(lges_cpu.REFERENCE_ARMS) == set(ejaz_lges.ARMS)
    for name, ref in lges_cpu.MATCH.items():
        _, tie, facade, kwargs = arms[name]
        assert (tie, facade) == ("position", "lges")
        assert ref.endswith(kwargs["insertion"])
        assert ref.startswith("ref1" if kwargs["schedule"] == "lges" else "ref0")
        assert arms[name.replace("pos_", "lges_")][1] == "rank"
    assert all(a[3]["ebic_gamma"] == 0.0 for a in arms.values() if a[2] == "lges")


def test_reference_seed_rule_holds_back_only_the_slow_arms():
    rule = lges_cpu.REFERENCE_SEEDS
    assert 50 not in rule and set(rule) == {100, 150}
    assert rule[100] == {"ref0": 10} and rule[150] == {"ref0": 10, "ref1": 10}


def test_a_cpdag_becomes_the_authors_matrix():
    from andrey.core import ARROW, TAIL

    marks = np.zeros((4, 4), dtype=np.int8)
    marks[0, 1], marks[1, 0] = TAIL, ARROW  # 0 -> 1
    marks[1, 2], marks[2, 1] = TAIL, TAIL  # 1 -- 2
    marks[2, 3], marks[3, 2] = ARROW, ARROW  # a bidirected conflict, 2 -- 3
    graph, bidirected = lges_cpu.to_authors(marks)
    assert graph[0, 1] == 1 and graph[1, 0] == 0
    assert graph[1, 2] == graph[2, 1] == 1
    assert graph[2, 3] == graph[3, 2] == 1
    assert bidirected == 1 and graph.sum() == 5


def test_the_worker_refuses_a_missing_checkout(monkeypatch):
    monkeypatch.delenv(ejaz_lges.CODE_ENV, raising=False)
    with pytest.raises(SystemExit, match=ejaz_lges.CODE_ENV):
        ejaz_lges._code()


def test_the_provenance_names_the_environment_of_the_authors_code(tmp_path, monkeypatch):
    seen = {}

    def stop(out, **kwargs):
        seen.update(kwargs)
        raise KeyboardInterrupt

    monkeypatch.setattr(rundir, "provenance_once", stop)
    monkeypatch.setenv(lges_cpu.LGES_ENV, str(tmp_path))
    monkeypatch.setenv(lges_cpu.LGES_PYTHON_ENV, "/envs/lges/bin/python")
    with pytest.raises(KeyboardInterrupt):
        lges_cpu.main(["--out", str(tmp_path / "run"), "--cells", "10:1:300"])
    assert seen["extra_venvs"] == {"lges": Path("/envs/lges")}
