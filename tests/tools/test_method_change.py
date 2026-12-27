"""The comparison of a method's results on two commits: its datasets, its rule, and its record."""

from __future__ import annotations

import copy
import itertools
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from andrey import metrics
from andrey.core.knowledge import resolve, violates
from qa import method_change as mc
from qa import quality_gate as qg

COUNT = len(mc.SEEDS)


def cell(old: list, new: list, graphs: bool = True) -> dict[str, Any]:
    """A setting of a record whose outputs differ, and whose graphs differ with ``graphs``."""
    return {
        "data": "data",
        "outputs": ["old", "new"],
        "graphs_changed": int(graphs),
        "parts_changed": ["graph" if graphs else "score"],
        "old_errors": old,
        "new_errors": new,
    }


SAME = cell([3] * COUNT, [3] * COUNT, graphs=False)
FEWER = cell([3] * COUNT, [1] * 30 + [3] * (COUNT - 30))
MORE = cell([3] * COUNT, [5] * 30 + [3] * (COUNT - 30))
#: As many datasets better as worse, by as much.
CHANCE = cell([3] * COUNT, [1] * 10 + [5] * 10 + [3] * (COUNT - 20))


def test_sign_flip_matches_every_choice_of_signs() -> None:
    differences = [3, -1, 0, 2, -5, 1, 0, -2]
    sums = [
        sum(s * abs(d) for s, d in zip(signs, differences) if d)
        for signs in itertools.product((-1, 1), repeat=len(differences))
    ]
    fewer = np.mean([s <= sum(differences) for s in sums])
    more = np.mean([s >= sum(differences) for s in sums])
    assert mc.sign_flip(differences) == pytest.approx((fewer, more), abs=1e-12)
    assert mc.sign_flip([0, 0]) == (1.0, 1.0)


@pytest.mark.parametrize(
    ("cells", "expected"),
    [
        ([{**SAME, "outputs": ["one", "one"]}] * 2, "equal"),
        ([SAME, SAME], "graphs equal"),
        ([SAME, FEWER], "fewer errors"),
        ([SAME, CHANCE], "no fewer errors"),
        ([FEWER, MORE], "worse"),
        # The old build fits every dataset and the new one loses one: a lost fit is never an error
        # count, and no gain elsewhere makes up for it.
        ([FEWER, cell([3] * COUNT, ["MemoryError"] + [3] * (COUNT - 1))], "worse"),
        ([FEWER, cell(["MemoryError"] + [3] * (COUNT - 1), [3] * COUNT)], "fewer errors"),
    ],
)
def test_the_rule(cells: list[dict], expected: str) -> None:
    record = {"settings": {str(k): c for k, c in enumerate(cells)}}
    assert mc.verdict(record)[0] == expected


def test_every_check_of_the_gate_has_settings_or_a_reason() -> None:
    for method in qg.CHECKS:
        if method in mc.REFUSED:
            with pytest.raises(ValueError, match="no settings"):
                mc.settings(method)
            continue
        settings = mc.settings(method)
        spec = mc.spec_of(method)
        parts = {part for part in mc.KNOWLEDGE.values() if spec and part in spec.knowledge}
        assert settings, method
        for dataset in {s.dataset for s in settings}:
            uses = {s.use for s in settings if s.dataset == dataset}
            assert "plain" in uses, method
            assert parts == {mc.KNOWLEDGE[use] for use in uses & set(mc.KNOWLEDGE)}, method


@pytest.mark.parametrize("method", ["BOSS", "FCI"])
@pytest.mark.parametrize("use", mc.KNOWLEDGE)
def test_the_true_graph_meets_the_knowledge(method: str, use: str) -> None:
    setting = next(s for s in mc.settings(method) if s.use == use)
    dataset, arguments = mc.problem(method, setting, 0)
    marks = mc.finest(dataset.truth, qg.SUPPORTED[method].target).to_numpy()
    knowledge = arguments["knowledge"]
    constraints = resolve(knowledge, len(marks), None, method="the test")
    assert knowledge != type(knowledge)()
    assert not violates(marks, constraints)
    listed = sum(len(tier) for tier in knowledge.tiers)
    assert listed == {"tiers": len(marks), "tiers-half": len(marks) // 2}.get(use, 0)


@pytest.mark.parametrize("use", mc.KNOWLEDGE)
def test_an_edge_the_knowledge_leaves_open_is_no_error(use: str) -> None:
    setting = next(s for s in mc.settings("BOSS") if s.use == use)
    added = 0
    for seed in range(5):
        dataset, arguments = mc.problem("BOSS", setting, seed)
        given = arguments["knowledge"]
        target = mc.determined(dataset.truth, "cpdag", given)
        assert mc.error(target, dataset, "cpdag", given) == 0
        assert qg.directed(target) <= qg.directed(dataset.truth)
        # The class without the knowledge misses exactly the directions the knowledge gives.
        plain = metrics.to_cpdag(dataset.truth)
        missed = len(qg.directed(target) - qg.directed(plain))
        assert mc.error(plain, dataset, "cpdag", given) == missed
        added += missed
    assert (added == 0) == use.startswith("allowed"), "allowed pairs direct nothing"


@pytest.mark.parametrize(
    "method", ["GES", "FCI", "GIES", "ICP", "AGES", "PCMCI", "Granger", "UT-IGSP targets"]
)
def test_a_dataset_and_its_errors_are_the_gates(method: str) -> None:
    setting, check = mc.settings(method)[0], qg.CHECKS[method]
    (record,) = qg.load_dataset(setting.dataset, count=1)
    dataset, _ = mc.problem(method, setting, record.seed)
    found = mc.fit(method, setting, record.seed)
    assert found["data"] == mc.identity.dataset_digest(record)
    expected = qg.errors(check.fit(record.data), record, check.target)
    assert mc.error(found["estimate"], dataset, check.target, None) == expected


def test_the_same_build_gives_equal_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mc, "SEEDS", range(2))
    setting = next(s for s in mc.settings("BOSS") if s.use == "allowed")
    rows = {(setting.name, seed): mc.fit("BOSS", setting, seed) for seed in mc.SEEDS}
    found = mc.judge_fits("BOSS", setting, rows, copy.deepcopy(rows))
    assert found["old_errors"] == found["new_errors"]
    assert all(isinstance(e, int) for e in found["old_errors"])
    assert mc.verdict({"settings": {setting.name: found}})[0] == "equal"


def test_a_failed_fit_is_recorded_by_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def fails(x: np.ndarray, **arguments: Any) -> None:
        raise MemoryError

    monkeypatch.setitem(qg.CHECKS, "GIES", replace(qg.CHECKS["GIES"], fit=fails))
    assert mc.fit("GIES", mc.settings("GIES")[0], 0)["failed"] == "MemoryError"


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A git repository in place of this one; the fixture's value commits the text of modules, and
    its ``git`` attribute runs git there."""

    def git(*args: str) -> str:
        who = ("-c", "user.name=t", "-c", "user.email=t@example.com")
        return subprocess.run(
            ["git", *who, *args], cwd=tmp_path, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(**modules: str) -> str:
        for name, text in modules.items():
            path = tmp_path / "src" / "andrey" / f"{name}.py"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-q", "--allow-empty", "-m", "a commit")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    monkeypatch.setattr(mc, "ROOT", tmp_path)
    return SimpleNamespace(commit=commit, git=git)


def test_the_check_ties_a_record_to_the_code(repository: SimpleNamespace) -> None:
    commit = repository.commit
    old = commit(a="def f():\n    return 1\n", b="x = 1\n")
    new = commit(a="def f():\n    return 2\n")
    size = len(mc.SEEDS)
    names = [setting.name for setting in mc.settings("BOSS")]
    settings = {name: {**SAME, "outputs": ["one", "one"]} for name in names}
    settings[names[0]] = cell([3] * size, [1] * size)
    record = {
        "method": "BOSS",
        "old": old,
        "new": new,
        "seeds": [mc.SEEDS.start, mc.SEEDS.stop],
        "settings": settings,
        "verdict": "fewer errors",
    }
    assert mc.check(record, old, new) == []

    documented = commit(a='def f():\n    """Say two."""\n    return 2  # two\n')
    assert mc.check(record, old, documented) == []

    edited = commit(a="def f():\n    return 3\n")
    assert any("run the command again" in line for line in mc.check(record, old, edited))

    altered = {**record, "settings": {**settings, names[1]: cell([1] * size, [3] * size)}}
    assert len(mc.check(altered, old, new)) == 2, "the verdict differs, and it does not pass"
    shorter = {**record, "settings": {names[0]: settings[names[0]]}}
    assert any("settings or seeds" in line for line in mc.check(shorter, old, new))

    rebased = {**record, "new": "0" * 40}
    assert any("gone from the history" in line for line in mc.check(rebased, old, new))

    repository.git("checkout", "-q", "-b", "release", old)
    release = commit(b="x = 2\n")
    repository.git("checkout", "-q", "-b", "pull-request", new)
    repository.git("merge", "-q", "--no-edit", release)
    assert mc.check(record, release, "HEAD") == [], "the merge changed another module"


# ---- the pull request's check ----

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "method-change.yml"


@pytest.mark.skipif(sys.platform == "win32", reason="the workflow's steps run in bash on Linux")
@pytest.mark.parametrize(
    ("changed", "checked", "notice"),
    [
        (["qa/method_changes/BOSS.json", "qa/method_changes/GES.json"], 2, False),
        (["qa/method_changes/BOSS.json", "tests/recovery/baselines/ges.json"], 1, False),
        (["tests/recovery/baselines/ges.json"], 0, True),
        (["qa/quality_baselines.json"], 0, True),
        (["src/andrey/a.py"], 0, False),
    ],
)
def test_the_job_checks_each_record_or_asks_for_one(
    repository: SimpleNamespace, tmp_path: Path, changed: list[str], checked: int, notice: bool
) -> None:
    git = repository.git
    repository.commit(a="x = 1\n")
    git("checkout", "-q", "-b", "pull-request")
    for name in changed:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("{}\n")
    head = repository.commit()
    git("checkout", "-q", "-")
    base = repository.commit(b="x = 2\n")
    git("merge", "-q", "--no-ff", "--no-edit", "pull-request")

    # ``uv`` writes down its arguments, with the two commits resolved, and fails as a check would.
    tools = tmp_path / "tools"
    tools.mkdir()
    uv = tools / "uv"
    uv.write_text(
        f'#!/bin/bash\necho "$(git rev-parse "$7" "$9")" "${{@: -1}}" >> {tools}/calls\nexit 1\n'
    )
    uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}"}
    env |= {"RUNNER_TEMP": str(tools), "GITHUB_OUTPUT": str(tools / "output")}

    def run(script: str) -> subprocess.CompletedProcess[str]:
        command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script]
        return subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)

    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check-records"]["steps"]
    find, check = (s["run"] for s in steps if s.get("name", "").startswith(("Records", "Each")))
    found = run(find)
    assert found.returncode == 0, found.stderr
    assert ("::notice::" in found.stdout) == notice
    assert (tools / "output").exists() == bool(checked)
    if checked:
        assert run(check).returncode != 0, "a record that fails fails the step"
        calls = (tools / "calls").read_text().split()
        records = [name for name in changed if name.startswith("qa/method_changes/")]
        assert calls == [word for name in records for word in (base, head, name)]


def test_the_check_is_not_run_on_the_release_pull_request() -> None:
    trigger = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"]["pull_request"]
    assert trigger["branches-ignore"] == ["main"]
    assert "qa/method_changes/**" in trigger["paths"]
