"""The ``--shard`` option splits the collected tests into disjoint parts that together hold all."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tests.conftest import parse_shard, shard_of

ROOT = Path(__file__).resolve().parents[2]
IDS = [f"test_{name}.py::test_{case}[{p}]" for name in "abc" for case in "xy" for p in range(500)]


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_every_test_belongs_to_one_part_and_the_parts_are_of_similar_size(count):
    sizes = Counter(shard_of(nodeid, count) for nodeid in IDS)
    assert set(sizes) == set(range(1, count + 1))
    mean = len(IDS) / count
    assert all(abs(size - mean) < 0.1 * mean for size in sizes.values())


@pytest.mark.parametrize("spec", ["0/2", "3/2", "1", "a/b", "1/2/3", "", "-1/2"])
def test_a_malformed_part_is_a_usage_error(spec):
    with pytest.raises(pytest.UsageError, match="--shard takes K/N"):
        parse_shard(spec)


def _collected(*options: str) -> set[str]:
    """The ids of this file's tests that a collect-only run selects."""
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"]
        + [*options, str(Path(__file__))],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    return {line for line in run.stdout.splitlines() if "::" in line}


def test_the_parts_of_a_run_are_disjoint_and_together_hold_every_test():
    everything = _collected()
    parts = [_collected(f"--shard={k}/2") for k in (1, 2)]
    assert len(everything) > 2
    assert all(parts)
    assert set().union(*parts) == everything
    assert sum(len(part) for part in parts) == len(everything)


def _sharded_jobs() -> dict[str, dict]:
    """Every job of the workflows whose matrix has a ``shard`` axis, by ``workflow:job``."""
    jobs = {}
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        for name, job in yaml.safe_load(path.read_text())["jobs"].items():
            if "shard" in job.get("strategy", {}).get("matrix", {}):
                jobs[f"{path.name}:{name}"] = job
    return jobs


def test_every_sharded_job_runs_each_part_of_one_split():
    """A part missing from a matrix would leave its tests unrun with every job green."""
    jobs = _sharded_jobs()
    assert {"ci.yml:checks", "ci.yml:extras"} <= set(jobs)
    for name, job in jobs.items():
        listed = job["strategy"]["matrix"]["shard"]
        parts = [parse_shard(spec) for spec in listed]
        count = parts[0][1]
        assert sorted(parts) == [(k, count) for k in range(1, count + 1)], name
        sharded = [
            step for step in job["steps"] if "--shard ${{ matrix.shard }}" in step.get("run", "")
        ]
        assert sharded and all("if" not in step for step in sharded), name
        for step in job["steps"]:
            for spec in re.findall(r"matrix\.shard == '([^']*)'", step.get("if", "")):
                assert spec in listed, (name, step["name"])
