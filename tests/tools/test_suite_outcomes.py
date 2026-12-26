"""The outcomes plugin records every test of a run, and a split run that lost a test fails."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from qa import suite_outcomes as so

ROOT = Path(__file__).resolve().parents[2]
SUITE = {
    "test_one.py": """
import pytest

@pytest.mark.parametrize("case", ["a b", "[x]", "é"])
def test_passes(case): pass

@pytest.mark.skip(reason="no such\\n device")
def test_skips(): pass

@pytest.mark.xfail
def test_known(): assert False
""",
    "test_two.py": """
import pytest

@pytest.fixture
def broken(): raise RuntimeError

def test_fails(): assert False
def test_errors(broken): pass
""",
    "test_three.py": """
import pytest
pytest.importorskip("no_such_module")

def test_never(): pass
""",
}
OUTCOMES = {
    "test_one.py::test_passes[a b]": "passed",
    "test_one.py::test_passes[[x]]": "passed",
    "test_one.py::test_passes[\\xe9]": "passed",
    "test_one.py::test_skips": "skipped",
    "test_one.py::test_known": "xfailed",
    "test_two.py::test_fails": "failed",
    "test_two.py::test_errors": "error",
    "test_three.py": so.MODULE,
}


def _pytest(suite: Path, out: Path, *options: str) -> dict[str, tuple[str, str]]:
    command = [sys.executable, "-m", "pytest", "-p", "qa.suite_outcomes", "--outcomes", str(out)]
    command += ["-q", "-p", "no:cacheprovider", "--rootdir", str(suite), *options, str(suite)]
    run = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    assert out.exists(), run.stdout + run.stderr
    return so.read(out)


@pytest.fixture(scope="module")
def suite(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("suite")
    for name, text in SUITE.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory


@pytest.mark.parametrize("options", [(), ("-n", "2", "--dist", "loadfile")], ids=["one", "xdist"])
def test_the_plugin_records_every_outcome(suite, tmp_path, options) -> None:
    found = _pytest(suite, tmp_path / "out.tsv", *options)
    assert {name: outcome for name, (outcome, _) in found.items()} == OUTCOMES
    assert found["test_one.py::test_skips"][1].endswith("no such device")
    assert "no_such_module" in found["test_three.py"][1]


def test_a_collection_lists_the_ids_the_run_reports(suite, tmp_path) -> None:
    collected = _pytest(suite, tmp_path / "all.tsv", "--collect-only")
    assert collected.keys() == OUTCOMES.keys()
    assert {found for found, _ in collected.values()} == {"collected", so.MODULE}


NO_GPU = "Skipped: no CUDA/MPS accelerator on this machine"
NO_OPTION = "Skipped: fci_jci does not offer normal_scores"
NO_PACKAGE = "Skipped: could not import 'ablog': No module named 'ablog'"
COLLECTED = {name: ("collected", "") for name in "abcd"} | {"m.py": (so.MODULE, NO_GPU)}
JOBS = [
    {"a": ("passed", ""), "b": ("skipped", NO_OPTION), "m.py": (so.MODULE, NO_GPU)},
    {"c": ("passed", ""), "d": ("xfailed", ""), "m.py": (so.MODULE, NO_GPU)},
]


def _files(tmp_path: Path, collected: dict, jobs: list[dict]) -> list[str]:
    paths = [tmp_path / f"{k}.tsv" for k in range(len(jobs) + 1)]
    for path, outcomes in zip(paths, [collected, *jobs], strict=True):
        so.write(path, outcomes)
    first, *others = map(str, paths)
    return ["--collected", first, "--ran", *others, "-o", str(tmp_path / "suite.tsv")]


def test_the_jobs_of_a_whole_run_pass_and_merge(tmp_path, capsys) -> None:
    assert so.main(_files(tmp_path, COLLECTED, JOBS)) == 0
    assert so.read(tmp_path / "suite.tsv") == JOBS[0] | JOBS[1]
    assert "2 jobs, 4 tests: 1 module skipped, 2 passed, 1 skipped, 1 xfailed" in (
        capsys.readouterr().out
    )


@pytest.mark.parametrize(
    ("jobs", "message"),
    [
        (JOBS[:1], "2 collected tests did not run, the first c"),
        ([JOBS[0], {**JOBS[1], "a": ("passed", "")}], "1 tests ran in two jobs, the first a"),
        ([JOBS[0], {**JOBS[1], "e": ("passed", "")}], "not collected, the first e"),
        ([JOBS[0], {**JOBS[1], "d": ("failed", "")}], "1 tests failed, the first d"),
        ([JOBS[0], {**JOBS[1], "c": ("skipped", NO_PACKAGE)}], "not allowed, the first c"),
        ([JOBS[0], {**JOBS[1], "c": ("skipped", f"{NO_GPU} today")}], "not allowed, the first c"),
        ([JOBS[0], {**JOBS[1], "n.py": (so.MODULE, NO_PACKAGE)}], "not allowed, the first n.py"),
    ],
    ids=["missing job", "twice", "not collected", "failed", "skip", "longer reason", "module"],
)
def test_a_run_that_is_not_the_whole_suite_fails(jobs, message, tmp_path, capsys) -> None:
    assert so.main(_files(tmp_path, COLLECTED, jobs)) == 1
    assert message in capsys.readouterr().out


def test_jobs_that_collected_different_tests_fail(tmp_path, capsys) -> None:
    command = _files(tmp_path, COLLECTED, JOBS)
    same, less = tmp_path / "same.tsv", tmp_path / "less.tsv"
    so.write(same, COLLECTED)
    so.write(less, {name: found for name, found in COLLECTED.items() if name != "d"})
    assert so.main([*command[:2], str(same), *command[2:]]) == 0
    assert so.main([*command[:2], str(less), *command[2:]]) == 1
    assert "less.tsv collected other tests" in capsys.readouterr().out


def test_two_runs_compare_by_outcome_and_not_by_reason(tmp_path, capsys) -> None:
    one, other = tmp_path / "one.tsv", tmp_path / "other.tsv"
    so.write(one, JOBS[0])
    so.write(other, {**JOBS[0], "b": ("skipped", "another reason")})
    assert so.main(["--compare", str(one), str(other)]) == 0
    so.write(other, {"a": ("skipped", NO_GPU), "b": ("skipped", NO_OPTION)})
    assert so.main(["--compare", str(one), str(other)]) == 1
    out = capsys.readouterr().out
    assert "a: passed -> skipped" in out
    assert f"m.py: {so.MODULE} -> absent" in out
