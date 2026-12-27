"""The comparison of a method's results on two commits: its datasets, its rule, and its record."""

from __future__ import annotations

import copy
import itertools
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from andrey.core.knowledge import resolve, violates
from qa import method_change as mc
from qa import quality_gate as qg

COUNT = len(mc.SEEDS)


def cell(old: list, new: list, graphs: bool = True) -> dict[str, Any]:
    """A setting of a record whose outputs differ, and whose graphs differ with ``graphs``."""
    return {
        "data": "data",
        "outputs": ["old", "new"],
        "outputs_changed": 1,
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
        ([FEWER, cell([3] * COUNT, ["TimeoutError"] + [3] * (COUNT - 1))], "worse"),
        ([FEWER, cell(["TimeoutError"] + [3] * (COUNT - 1), [3] * COUNT)], "fewer errors"),
    ],
)
def test_the_rule(cells: list[dict], expected: str) -> None:
    record = {"settings": {str(k): c for k, c in enumerate(cells)}}
    assert mc.verdict(record)[0] == expected


def test_every_kind_of_knowledge_a_method_takes_is_fitted_at_every_size() -> None:
    covered = 0
    for method in qg.SUPPORTED:
        try:
            settings = mc.settings(method)
        except ValueError:
            continue
        covered += 1
        parts = {part for part in mc.KNOWLEDGE.values() if part in mc.spec_of(method).knowledge}
        for size in {(s.regime, s.d) for s in settings}:
            uses = {s.use for s in settings if (s.regime, s.d) == size}
            assert parts == {mc.KNOWLEDGE[use] for use in uses & set(mc.KNOWLEDGE)}, method
    assert covered, "no method has settings"


@pytest.mark.parametrize("method", ["BOSS", "FCI"])
@pytest.mark.parametrize("use", mc.KNOWLEDGE)
def test_the_true_graph_meets_the_knowledge(method: str, use: str) -> None:
    setting = next(s for s in mc.settings(method) if s.use == use)
    dataset, arguments = mc.problem(method, setting, 0)
    marks = mc.finest(dataset.truth, qg.SUPPORTED[method].target).to_numpy()
    knowledge = arguments["knowledge"]
    constraints = resolve(knowledge, len(marks), None, method=mc.spec_of(method).name)
    assert knowledge != type(knowledge)()
    assert not violates(marks, constraints)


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

    monkeypatch.setitem(mc.identity.FITS, "BOSS", mc.identity.Fit(fails))
    assert mc.fit("BOSS", mc.Setting("linear_gauss_er", 5, 50), 0)["failed"] == "MemoryError"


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

    repository.git("checkout", "-q", "-b", "release", old)
    release = commit(b="x = 2\n")
    repository.git("checkout", "-q", "-b", "pull-request", new)
    repository.git("merge", "-q", "--no-edit", release)
    assert mc.check(record, release, "HEAD") == [], "the merge changed another module"
