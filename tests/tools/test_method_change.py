"""The comparison of a method's results on two commits: its datasets, its rule, and its record."""

from __future__ import annotations

import itertools
import json
import os
import pickle
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

import andrey
from andrey import GraphStructure, Knowledge
from andrey.constraint.fci import fci
from andrey.core import ARROW, CIRCLE, TAIL, ci
from andrey.core.knowledge import mpdag, resolve, violates
from andrey.data.latent import DSepOracle, causal_digraph, marginal
from qa import method_change as mc
from qa import quality_gate as qg

# ---- the rule ----

COUNT = len(mc.SEEDS)
ERRORS = [5] * COUNT


def after(*steps: tuple[int, int]) -> list[int]:
    """The errors of a build that makes ``by`` more than :data:`ERRORS` on the next ``count`` seeds,
    for each step ``(by, count)``."""
    added = [by for by, count in steps for _ in range(count)]
    return [a + b for a, b in itertools.zip_longest(ERRORS, added, fillvalue=0)]


def cell(old: list, new: list, **changed: int) -> dict[str, Any]:
    """A setting of a record, whose estimates differ where its errors do."""
    differ = sum(a != b for a, b in zip(old, new))
    changed = changed or ({"output": differ, "estimate": differ} if differ else {})
    return {"changed": changed, "old_errors": old, "new_errors": new}


SAME = cell(ERRORS, ERRORS)
SCORES = cell(ERRORS, ERRORS, output=9, ordering=9)
FEWER = cell(ERRORS, after((-1, 30)))
FAILED = ["ValueError"] * COUNT
#: More errors on 35 datasets and fewer on 15, not clear in any one of the settings.
SPREAD = [
    cell(ERRORS, np.roll(after((1, 35), (-1, 15)), 26 * k).tolist(), output=50, estimate=50)
    for k in range(15)
]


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
        ([SAME, SAME], "equal"),
        ([SAME, SCORES], "graphs equal"),
        ([SAME, FEWER], "fewer errors"),
        ([SAME, cell(ERRORS, after((-2, 10), (2, 10)))], "no fewer errors"),
        ([FEWER, cell(ERRORS, after((2, 30)))], "worse"),
        ([FEWER, *SPREAD], "worse"),
        ([SAME, *SPREAD], "worse"),
        # A fit that only the old build makes is lost, and no gain elsewhere makes up for it. One
        # that only the new build makes is no gain.
        ([FEWER, cell(ERRORS, ["ValueError", *ERRORS[1:]])], "worse"),
        ([FEWER, cell(["ValueError", *ERRORS[1:]], ERRORS)], "fewer errors"),
        ([SAME, cell(["ValueError"] * 30 + ERRORS[30:], ERRORS)], "no fewer errors"),
        # A setting without a dataset that both builds fit shows nothing.
        ([cell(FAILED, FAILED)] * 3, "incomplete"),
        ([FEWER, cell(FAILED, FAILED)], "incomplete"),
        ([FEWER, cell(ERRORS, FAILED)], "incomplete"),
        ([SAME, cell([None] * COUNT, [None] * COUNT)], "incomplete"),
    ],
)
def test_the_rule(cells: list[dict], expected: str) -> None:
    record = {"method": "BOSS", "settings": {str(k): c for k, c in enumerate(cells)}}
    assert mc.verdict(record)[0] == expected


def test_the_report_shows_what_the_rule_can_miss() -> None:
    old, new = [None, "ValueError", *ERRORS[2:]], [None, 5, *after((0, 2), (20, 5))[2:]]
    record = {"method": "BOSS", "settings": {"a": FEWER, "b": cell(old, new)}}
    found, (_, line, total) = mc.verdict(record)
    assert found == "fewer errors", "five losses of 20 errors are too few to be called"
    assert "more on   5 of 398, by  20 at most" in line
    assert "failed 1 -> 0 ValueError  no dataset for 1 seeds" in line
    assert "more on   5 of 400, by  19 at most" in total


def test_an_estimate_that_is_no_graph_is_not_called_one() -> None:
    lines = mc.verdict({"method": "VARMA-LiNGAM", "settings": {"a": FEWER}})[1]
    assert "30 outputs changed" in lines[0] and "graph" not in "".join(lines)


# ---- the settings and the errors ----


def test_every_check_of_the_gate_has_settings() -> None:
    for method in qg.CHECKS:
        settings, spec = mc.settings(method), mc.spec_of(method)
        parts = {use.split("-")[0] for use in mc.KNOWLEDGE} & {*(spec.knowledge if spec else ())}
        assert settings, method
        for dataset in {s.dataset for s in settings}:
            uses = {s.use for s in settings if s.dataset == dataset}
            assert "plain" in uses, method
            assert parts == {use.split("-")[0] for use in uses & {*mc.KNOWLEDGE}}, method


#: The dataset and target of every method that takes knowledge, once.
WITH_KNOWLEDGE = sorted(
    {
        (setting.dataset, qg.CHECKS[method].target)
        for method in qg.CHECKS
        for setting in mc.settings(method)
        if setting.use in mc.KNOWLEDGE
    }
)


def exact_pag(monkeypatch, dataset: Any, knowledge: Knowledge) -> GraphStructure:
    """FCI's answer under ``knowledge`` when every test tells the truth."""
    x, dag = dataset.data, causal_digraph(dataset.truth)
    column = {values.tobytes(): k for k, values in enumerate(x.T)}
    monkeypatch.setitem(
        ci._CI_REGISTRY,
        "exact",
        lambda columns: DSepOracle(dag, nodes=[column[values.tobytes()] for values in columns.T]),
    )
    constraints = resolve(knowledge, x.shape[1], None, method="the test")
    return fci(x, indep_test="exact", constraints=constraints)


@pytest.mark.parametrize(("dataset", "target"), WITH_KNOWLEDGE)
def test_what_the_data_and_the_knowledge_determine_has_no_errors(
    dataset: str, target: qg.Target, monkeypatch: pytest.MonkeyPatch
) -> None:
    method = next(m for m, c in qg.CHECKS.items() if c.target == target and dataset in c.datasets)
    for use in mc.KNOWLEDGE:
        planned = mc.Setting(dataset, use)
        record = mc.sample(planned, 1000)
        knowledge = Knowledge(**mc.arguments(method, planned, record)["knowledge"])
        constraints = resolve(knowledge, record.data.shape[1], None, method="the test")
        truth = marginal(record.truth) if target == "pag" else qg.target_truth(record.truth, target)
        if target == "pag":
            best = exact_pag(monkeypatch, record, knowledge)
        elif target == "cpdag":
            best = GraphStructure.from_numpy(mpdag(truth.to_numpy(), constraints), kind="cpdag")
            assert mc.error(record.truth, record, target, knowledge) == 0, "CALM returns a DAG"
        else:
            best = truth
        assert mc.error(best, record, target, knowledge) == 0, use
        assert not violates(best.to_numpy(), constraints), use
        # A lucky guess about a mark that nothing determines is no gain.
        marks, rng = best.to_numpy().copy(), np.random.default_rng(0)
        circles = marks == CIRCLE
        marks[circles] = rng.choice([ARROW, TAIL], size=circles.sum())
        guess = GraphStructure.from_numpy(marks, kind=best.kind)
        assert mc.error(guess, record, target, knowledge) == circles.sum(), use


def test_a_dag_that_breaks_the_knowledge_has_errors() -> None:
    truth, reversed_edge = (
        GraphStructure.from_numpy(np.array(marks), kind="dag")
        for marks in ([[0, TAIL], [ARROW, 0]], [[0, ARROW], [TAIL, 0]])
    )
    record = qg.Dataset(np.zeros((3, 2)), truth)
    assert mc.error(reversed_edge, record, "cpdag", None) == 0
    assert mc.error(reversed_edge, record, "cpdag", Knowledge(required=[(0, 1)])) == 2
    # The knowledge drawn from a graph without a directed edge sets nothing.
    assert mc.error(reversed_edge, record, "cpdag", Knowledge(required=[])) == 0


# ---- the steps ----


@pytest.mark.parametrize(
    "method",
    ["GES", "FCI", "GIES", "ICP", "AGES", "GIN", "PCMCI", "PCMCIplus", "Granger", "RPCMCI"]
    + ["J-PCMCI+", "UT-IGSP targets"],
)
def test_a_dataset_and_its_errors_are_the_gates(method: str) -> None:
    setting, check = mc.settings(method)[0], qg.CHECKS[method]
    (record,) = qg.load_dataset(setting.dataset, count=1)
    planned = mc.plan(method, setting, record.seed)
    assert planned[2] == mc.identity.dataset_digest(record)
    found = mc.fit(method, *planned)
    assert b"andrey.core" not in pickle.dumps([planned, found]), "a class of the package crosses"
    truth = qg.scored_truth(record, check.target)
    expected = qg.errors(check.fit(record.data), truth, check.target)
    assert mc.score(method, *planned, found, found) == (setting.name, [expected] * 2, [])


def test_a_fit_answers_or_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    setting = next(s for s in mc.settings("BOSS") if s.use == "required")
    planned = mc.plan("BOSS", setting, 1000)
    found = mc.fit("BOSS", *planned)
    assert found[1].keys() > {"output", "graph", "ordering"}
    other = (found[0], {**found[1], "output": "other", "ordering": "other"})
    assert mc.score("BOSS", *planned, found, other)[2] == ["output", "ordering"]
    # LGES takes no knowledge, as a build that no longer takes it would not.
    lost = mc.fit("LGES", *planned)
    assert lost == ("TypeError", {})
    _, (old, new), parts = mc.score("BOSS", *planned, found, lost)
    assert isinstance(old, int) and new == "TypeError" and {"output", "estimate"} <= {*parts}
    with pytest.raises(RuntimeError, match="generate different data"):
        mc.fit("BOSS", setting, 1001, *planned[2:])

    def raises(error: type[Exception]) -> None:
        def call(x: np.ndarray) -> None:
            raise error

        monkeypatch.setitem(qg.CHECKS, "GIES", replace(qg.CHECKS["GIES"], fit=call))

    planned = mc.plan("GIES", mc.settings("GIES")[0], 1000)
    raises(np.linalg.LinAlgError)
    assert mc.fit("GIES", *planned) == ("LinAlgError", {})
    for error in (ImportError, MemoryError, TypeError, AttributeError, NameError):
        raises(error)
        with pytest.raises(error):
            mc.fit("GIES", *planned)


@pytest.mark.parametrize(
    ("method", "dataset", "seed"),
    [
        ("RCD", "latent_lingam_er_d10", 1169),
        ("BottomUpParceLiNGAM", "latent_lingam_er_d15", 1047),
        ("J-PCMCI+", "jpcmciplus_half_m10_t100", 1003),
    ],
)
def test_a_seed_without_a_dataset_is_no_fit_of_either_side(method, dataset, seed) -> None:
    planned = mc.plan(method, mc.Setting(dataset), seed)
    assert planned[2] is None
    found = mc.fit(method, *planned)
    assert mc.score(method, *planned, found, found)[1:] == ([None, None], [])


def test_a_build_fits_what_the_old_one_planned(tmp_path: Path, monkeypatch) -> None:
    """The options of the new build's own method, which may have more, are not asked for."""
    planned = [mc.plan("BOSS", mc.settings("BOSS")[0], seed) for seed in (1000, 1001)]
    planned[1][3]["n_starts"] = 2
    (tmp_path / "plan.pickle").write_bytes(pickle.dumps(planned))
    monkeypatch.setattr(mc, "ProcessPoolExecutor", lambda jobs, **_: ThreadPoolExecutor(jobs))
    monkeypatch.setenv("PYTHONPATH", str(Path(andrey.__file__).parents[1]))
    mc.step("new", "BOSS", str(tmp_path), "1")
    fitted = pickle.loads((tmp_path / "new.pickle").read_bytes())
    assert [parts for _, parts in fitted] == [mc.fit("BOSS", *row)[1] for row in planned]


def test_both_sides_run_with_the_same_seeds_and_no_setting_of_the_shell(monkeypatch) -> None:
    seen: dict[str, str] = {}
    monkeypatch.setattr(mc.subprocess, "run", lambda *args, env, **kwargs: seen.update(env))
    for name, value in (("SEED", "1"), ("TIE_BREAK", "position"), ("DEVICE", "torch")):
        monkeypatch.setenv(f"ANDREY_{name}", value)
    mc.run_step("old", "BOSS", Path("package"), Path("folder"), 1)
    assert {name: seen[name] for name in seen if name.startswith("ANDREY_")} == {"ANDREY_SEED": "0"}
    assert seen["PYTHONHASHSEED"] == "0"
    assert seen["PYTHONPATH"] == "package"


# ---- the record ----


@pytest.fixture
def repository(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """A git repository in place of this one: ``commit`` writes files, by default modules of the
    package, and commits them, and ``git`` runs git there."""
    root = tmp_path / "repository"
    root.mkdir()

    def git(*args: str) -> str:
        who = ("-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false")
        return subprocess.run(
            ["git", *who, *args], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(files: dict[str, str]) -> str:
        for name, text in files.items():
            path = root / (name if "/" in name else f"src/andrey/{name}.py")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "a commit")
        return git("rev-parse", "HEAD")

    git("init", "-q", "-b", "release")
    monkeypatch.setattr(mc, "ROOT", root)
    return SimpleNamespace(commit=commit, git=git, root=root)


def record_of(old: str, new: str, **more: Any) -> dict[str, Any]:
    """A record of BOSS with fewer errors in its first setting."""
    names = [setting.name for setting in mc.settings("BOSS")]
    cells = {name: SAME for name in names} | {names[0]: FEWER}
    commits = {"old": old, "new": new, "seeds": [mc.SEEDS.start, mc.SEEDS.stop]}
    record = {"method": "BOSS", **commits, "machine": {}, "settings": cells}
    return {**record, "verdict": "fewer errors", **more}


def problems(record: Any, base: str, head: str) -> str:
    return "\n".join(mc.check(json.dumps(record).encode(), base, head)[1])


def test_the_check_ties_a_record_to_the_code(repository: SimpleNamespace) -> None:
    commit, git = repository.commit, repository.git
    old = commit({"a": "x = 1\n", "b": "y = 1\n", "café": "z = 1\n"})
    git("checkout", "-q", "-b", "change")
    new = commit({"a": "x = 2\n"})
    record = record_of(old, new)
    assert problems(record, "release", "change") == ""
    assert "old commit" in problems(record_of(new, new), "release", "change")
    for other in ("0" * 40, git("rev-parse", "HEAD^{tree}")):
        assert "new commit" in problems(record_of(old, other), "release", "change")

    commit({"docs/page.md": "text\n"})
    git("checkout", "-q", "release")
    commit({"b": "y = 2\n"})
    git("checkout", "-q", "change")
    git("merge", "-q", "--no-edit", "release")
    assert problems(record, "release", "change") == "", "the release's own commit is not a change"

    edits = [commit({"café": "z = 2\n"}), commit({"café": "z = 1\n"})]
    found = problems(record, "release", "change")
    assert all(git("rev-parse", "--short", edit) in found for edit in edits)
    git("checkout", "-q", "-b", "same-text", old)
    twin = commit({"a": "x = 2\n", "docs/page.md": "other\n"})
    assert "new commit" in problems(record_of(old, twin), "release", "change")
    with pytest.raises(SystemExit, match="no-such-branch"):
        mc.main(["--check", "no-such-branch"])


def test_the_old_commit_is_where_the_change_leaves_the_base(repository: SimpleNamespace) -> None:
    """A record credits a change with nothing the base did, and hides nothing it takes back."""
    commit, git = repository.commit, repository.git
    first = commit({"a": "x = 1\n"})
    git("checkout", "-q", "-b", "behind")
    behind = commit({"b": "y = 1\n"})
    git("checkout", "-q", "release")
    tip = commit({"a": "x = 2\n"})
    git("checkout", "-q", "-b", "reverts")
    reverts = commit({"a": "x = 1\n"})
    assert problems(record_of(tip, reverts), "release", "reverts") == ""
    assert "old commit" in problems(record_of(first, reverts), "release", "reverts")
    assert problems(record_of(first, behind), "release", "behind") == ""
    assert "old commit" in problems(record_of(tip, behind), "release", "behind")


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"verdict": "equal"}, "give the verdict 'fewer errors'"),
        ({"old": "--output=written"}, "no full commit name"),
        ({"method": ["BOSS"]}, "no check of the gate"),
        ({"method": "PC"}, "other settings"),
        ({"seeds": [0, 400]}, "other seeds"),
        ({"harness": "x"}, "other fields"),
        ({"settings": {"linear_gauss_er_d20 plain": SAME}}, "other settings"),
        ({"cell": {**SAME, "data": "x"}}, "other fields"),
        ({"cell": cell(ERRORS[1:], ERRORS[1:])}, "no valid result"),
        ({"cell": cell(ERRORS, after((-6, 30)))}, "no valid result"),
        ({"cell": cell(ERRORS, after((60 * 59, 30)))}, "no valid result"),
        ({"cell": cell([True] * COUNT, [False] * COUNT)}, "no valid result"),
        ({"cell": cell([0.5] * COUNT, ERRORS)}, "no valid result"),
        ({"cell": cell(ERRORS, ["\n::error::"] * COUNT)}, "no valid result"),
        ({"cell": cell(ERRORS, ["7"] * COUNT)}, "no valid result"),
        ({"cell": cell(["MemoryError"] * COUNT, ERRORS)}, "no valid result"),
        ({"cell": cell(["ModuleNotFoundError"] * COUNT, ERRORS)}, "no valid result"),
        ({"machine": None}, "no machine"),
        ({"cell": {**cell(ERRORS, ["ValueError"] * COUNT), "changed": {}}}, "contradict"),
        ({"cell": cell(["ValueError"] * COUNT, ["ValueError"] * COUNT, output=1)}, "contradict"),
        ({"cell": cell(ERRORS, after((-1, 400)), output=1, estimate=1)}, "contradict"),
        ({"cell": cell(ERRORS, ERRORS, estimate=400)}, "contradict"),
        ({"cell": cell(ERRORS, ERRORS, output=401)}, "contradict"),
        ({"cell": cell([None, *ERRORS[1:]], ERRORS)}, "contradict"),
        ({"cell": {**SAME, "changed": []}}, "contradict"),
        ({"cell": cell(ERRORS, after((1, 30)))}, "the verdict is 'worse'"),
    ],
)
def test_a_record_the_command_cannot_have_written_is_refused(
    change: dict, reason: str, repository: SimpleNamespace
) -> None:
    old = repository.commit({"a": "x = 1\n"})
    record = record_of(old, old)
    assert problems(record, old, old) == ""
    record["settings"] = dict(reversed(record["settings"].items()))
    assert problems(record, old, old) == "", "the order of the settings says nothing"
    if altered := change.pop("cell", None):
        record["settings"][mc.settings("BOSS")[1].name] = altered
    assert reason in problems({**record, **change}, old, old)
    assert not (repository.root / "written").exists()


def test_the_command_writes_a_record_that_passes_its_check(
    repository: SimpleNamespace, tmp_path: Path, monkeypatch, capsys
) -> None:
    folder = tmp_path / "steps"
    monkeypatch.setattr(mc.tempfile, "mkdtemp", lambda prefix: folder.mkdir() or str(folder))
    names = [setting.name for setting in mc.settings("BOSS")]
    rows = [(name, [3, 3], []) for name in names for _ in mc.SEEDS]
    rows[:30] = [(names[0], [3, 1], ["output", "estimate"])] * 30
    stop = []

    def run_step(name: str, method: str, package: Path, folder: Path, jobs: int) -> None:
        side = "new" if name == "new" else "old"
        assert (package / "andrey" / "a.py").read_text() == f"x = '{side}'\n"
        if name in stop:
            raise subprocess.CalledProcessError(1, name)
        (folder / f"{name}.pickle").write_bytes(pickle.dumps(rows))

    monkeypatch.setattr(mc, "run_step", run_step)
    repository.commit({"a": "x = 'old'\n"})
    repository.git("checkout", "-q", "-b", "change")
    repository.commit({"a": "x = 'new'\n"})
    repository.git("checkout", "-q", "release")
    repository.commit({"a": "x = 'newer than the change'\n"})
    repository.git("checkout", "-q", "change")
    records = repository.root / "qa" / "method_changes"
    assert mc.main(["BOSS", "--old", "release", "-o", str(records / "BOSS.json")]) == 0
    assert not folder.exists()
    assert json.loads((records / "BOSS.json").read_text())["verdict"] == "fewer errors"

    # Every record of the change is found, whatever its name, and nothing else is read as one.
    (records / "README.md").write_text("no record\n")
    (records / 'it\'s "é" .json').write_bytes((records / "BOSS.json").read_bytes())
    repository.commit({})
    capsys.readouterr()
    assert mc.main(["--check", "release"]) == 0
    report = capsys.readouterr().out
    assert "2 records added or changed" in report and report.count("\nBOSS, ") == 2
    repository.commit({"qa/method_changes/more/UT-IGSP targets.json": "{"})
    assert mc.main(["--check", "release"]) == 1

    for name, kept in (("old", False), ("score", True)):
        stop[:] = [name]
        with pytest.raises(subprocess.CalledProcessError):
            mc.main(["BOSS", "--old", "release", "-o", str(tmp_path / "x.json")])
        assert folder.exists() == kept
        assert (str(folder) in capsys.readouterr().err) == kept


# ---- the pull request's check ----

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "method-change.yml"


@pytest.mark.skipif(sys.platform == "win32", reason="the workflow's steps run in bash on Linux")
@pytest.mark.parametrize(
    ("changed", "checked", "notice"),
    [
        (["qa/method_changes/BOSS.json", "tests/recovery/baselines/ges.json"], True, False),
        (["tests/recovery/baselines/ges.json"], False, True),
        (["qa/quality_baselines.json"], False, True),
        (["src/andrey/a.py"], False, False),
    ],
)
def test_the_job_runs_the_bases_command_or_asks_for_a_record(
    repository: SimpleNamespace, tmp_path: Path, changed: list[str], checked: bool, notice: bool
) -> None:
    git, root = repository.git, repository.root
    repository.commit({"qa/method_change.py": "the base's\n"})
    git("checkout", "-q", "-b", "change")
    head = repository.commit(dict.fromkeys([*changed, "qa/method_change.py"], "the change's\n"))
    git("checkout", "-q", "release")
    base = repository.commit({"b": "x = 2\n"})
    git("merge", "-q", "--no-ff", "--no-edit", "change")

    # ``uv`` writes down its arguments, and fails as a check would.
    uv = tmp_path / "uv"
    uv.write_text(f'#!/bin/bash\necho "$@" >> {tmp_path}/calls\nexit 1\n')
    uv.chmod(0o755)
    output = tmp_path / "output"
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"}

    def run(step: dict, **more: str) -> subprocess.CompletedProcess[str]:
        command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]]
        both = {**env, "GITHUB_OUTPUT": str(output), **more}
        return subprocess.run(command, cwd=root, env=both, capture_output=True, text=True)

    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["check-records"]["steps"]
    assert steps[0]["with"] == {"fetch-depth": 0, "persist-credentials": False}
    find = next(step for step in steps if step.get("id") == "records")
    found = run(find)
    assert found.returncode == 0, found.stderr
    assert ("::notice::" in found.stdout) == notice
    assert all(step["if"] == "steps.records.outputs.head" for step in steps[2:])
    assert output.exists() == checked
    if checked:
        assert output.read_text() == f"head={head}\n"
        assert git("rev-parse", "HEAD") == base
        assert (root / "qa/method_change.py").read_text() == "the base's\n"
        assert steps[-1]["env"] == {"PR_HEAD": "${{ steps.records.outputs.head }}"}
        assert run(steps[-1], PR_HEAD=head).returncode != 0, "a record that fails fails the step"
        assert (tmp_path / "calls").read_text().endswith(f" --check HEAD --head {head}\n")


def test_the_check_is_not_run_on_the_release_pull_request() -> None:
    trigger = yaml.load(WORKFLOW.read_text(), Loader=yaml.BaseLoader)["on"]["pull_request"]
    assert trigger["branches-ignore"] == ["main"]
    assert "qa/method_changes/**" in trigger["paths"]
