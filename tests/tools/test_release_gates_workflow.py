"""The release gates workflow: its shell steps refuse what they should, and no job can drop out."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
GATES = yaml.safe_load((WORKFLOWS / "release-gates.yml").read_text(encoding="utf-8"))
PLATFORMS = yaml.safe_load((WORKFLOWS / "cross-platform.yml").read_text(encoding="utf-8"))
JOBS = GATES["jobs"]

bash = pytest.mark.skipif(sys.platform == "win32", reason="the gates' steps run in bash on Linux")


def _step(job: str, name: str) -> dict:
    (step,) = [s for s in JOBS[job]["steps"] if s.get("name") == name]
    return step


def _run(job: str, name: str, cwd: Path, **env: str) -> subprocess.CompletedProcess[str]:
    """Run a step's script as GitHub does, with files of ``cwd``'s parent as its outputs."""
    files = {v: str(cwd.parent / v) for v in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY")}
    script = _step(job, name)["run"]
    command = ["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", script]
    env = {**os.environ, "RUNNER_TEMP": str(cwd.parent), **files, **env}
    return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)


def _git(repo: Path, *args: str) -> str:
    names = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
    run = subprocess.run(
        ["git", "-C", str(repo), *names, *args], check=True, env=env, capture_output=True, text=True
    )
    return run.stdout.strip()


@pytest.fixture
def repo(tmp_path) -> Path:
    """A history of two commits, the first tagged v0.1.0, and a tag on a branch beside it."""
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "main")
    (path / "qa").mkdir()
    (path / "qa" / "identity_base.py").write_text('BASE = "0.1.0"\n')
    _git(path, "add", ".")
    _git(path, "commit", "-q", "-m", "first")
    _git(path, "tag", "v0.1.0")
    _git(path, "checkout", "-q", "-b", "side")
    _git(path, "commit", "-q", "--allow-empty", "-m", "beside")
    _git(path, "tag", "v0.1.1")
    _git(path, "checkout", "-q", "main")
    _git(path, "commit", "-q", "--allow-empty", "-m", "second")
    return path


# ---- the shape of the workflow ----


def test_the_verdict_reads_every_job() -> None:
    assert set(JOBS["verdict"]["needs"]) == JOBS.keys() - {"verdict"}
    condition = JOBS["verdict"]["if"]
    assert "!cancelled()" in condition, "a failed job would skip the verdict"
    assert "always()" not in condition, "a cancelled run would keep the verdict without its checks"


def test_a_pull_request_runs_the_first_job_alone() -> None:
    assert "if" not in JOBS["setup"]
    for name, job in JOBS.items():
        if name != "setup":
            assert "github.event_name == 'workflow_dispatch'" in job["if"], name


def test_no_step_puts_an_input_or_an_event_field_into_its_script() -> None:
    """Such a value would run as shell code; a step reads it from ``env``."""
    for workflow in (GATES, PLATFORMS):
        assert workflow["permissions"] == {"contents": "read"}
        for name, job in workflow["jobs"].items():
            assert "permissions" not in job, name
            for step in job.get("steps", []):
                expressions = re.findall(r"\$\{\{\s*(.*?)\s*\}\}", step.get("run", ""))
                assert all(e.startswith("matrix.") for e in expressions), (name, expressions)


def test_every_action_is_pinned_to_a_commit() -> None:
    for workflow in (GATES, PLATFORMS):
        uses = [
            s["uses"]
            for job in workflow["jobs"].values()
            for s in job.get("steps", [])
            if "uses" in s
        ]
        assert uses
        assert all(re.fullmatch(r"[\w-]+/[\w-]+@[0-9a-f]{40}", action) for action in uses), uses


def test_a_full_run_covers_macos_and_windows() -> None:
    full = {n for n, job in PLATFORMS["jobs"].items() if job.get("if") == "inputs.suite == 'full'"}
    assert full == {"full-suite", "identity"}
    for name in full:
        assert set(PLATFORMS["jobs"][name]["strategy"]["matrix"]["os"]) == {
            "macos-latest",
            "windows-latest",
        }


def test_the_verdict_downloads_what_the_jobs_upload() -> None:
    scripts = " ".join(step.get("run", "") for step in JOBS["verdict"]["steps"])
    read = set(re.findall(r"jobs/([a-z]+)-", scripts))
    uploads = {
        step["with"]["name"].split("-${{")[0]
        for name, job in JOBS.items()
        for step in job["steps"]
        if "upload-artifact" in step.get("uses", "") and name != "verdict"
    }
    assert read == uploads == {"suite", "lowest", "identity"}


# ---- its steps ----


@bash
@pytest.mark.parametrize(
    ("base", "commit"), [("v0.1.0", "v0.1.0"), ("control", "HEAD"), ("", "v0.1.0")]
)
def test_the_base_resolves_to_a_commit(base: str, commit: str, repo: Path) -> None:
    run = _run("setup", "Resolve the base", repo, BASE=base, GITHUB_REF_NAME="release/0.2.0")
    assert run.returncode == 0, run.stdout + run.stderr
    sha = _git(repo, "rev-parse", commit)
    assert (repo.parent / "GITHUB_OUTPUT").read_text() == f"sha={sha}\n"
    assert ("A control run" in run.stdout) is (base == "control")
    assert "A rehearsal" not in run.stdout


@bash
@pytest.mark.parametrize(
    "base",
    [
        "main",
        "HEAD",
        "v0.1",
        "v9.9.9",
        "v0.1.1",
        "0.1.0",
        "v0.1.0; touch x",
        "$(touch x)",
        "v0.1.0\n",
    ],
)
def test_a_base_that_is_no_earlier_release_fails(base: str, repo: Path) -> None:
    run = _run("setup", "Resolve the base", repo, BASE=base, GITHUB_REF_NAME="release/0.2.0")
    assert run.returncode
    assert not (repo.parent / "GITHUB_OUTPUT").exists()
    assert not (repo / "x").exists()


@bash
def test_only_a_control_run_takes_the_head_as_its_base(repo: Path) -> None:
    _git(repo, "tag", "v0.2.0")
    run = _run("setup", "Resolve the base", repo, BASE="v0.2.0", GITHUB_REF_NAME="release/0.2.0")
    assert run.returncode
    assert "v0.2.0 is the head itself" in run.stdout
    assert not (repo.parent / "GITHUB_OUTPUT").exists()


def test_every_comparison_is_told_of_a_control_run() -> None:
    assert GATES["env"]["CONTROL"] == "${{ inputs.base == 'control' && 'yes' || '' }}"
    scripts = [step.get("run", "") for job in JOBS.values() for step in job["steps"]]
    compared = [line for script in scripts for line in script.splitlines() if "qa.release" in line]
    assert len(compared) == 3
    assert all("--base-tree base ${CONTROL:+--control} " in line for line in compared)


@bash
def test_a_run_on_another_branch_says_so(repo: Path) -> None:
    run = _run("setup", "Resolve the base", repo, BASE="v0.1.0", GITHUB_REF_NAME="ci/topic")
    assert run.returncode == 0
    assert "A rehearsal: ci/topic" in run.stdout


@bash
@pytest.mark.parametrize("place", ["nowhere", "message", "trailer", "file", "before the base"])
def test_a_session_link_fails(place: str, repo: Path) -> None:
    link = "https://claude" + ".ai/code/session_1"
    message = {"message": f"change\n\n{link}", "trailer": "change\n\nClaude" + "-Session: 1"}
    if place in ("file", "before the base"):
        (repo / "notes.md").write_text(link)
        _git(repo, "add", ".")
    _git(repo, "commit", "-q", "--allow-empty", "-m", message.get(place, "change"))
    if place == "before the base":
        _git(repo, "rm", "-q", "notes.md")
        _git(repo, "commit", "-q", "-m", "remove")
    run = _run("repository", "No link to an AI tool's session", repo, BASE_SHA="v0.1.0")
    assert run.returncode == (0 if place in ("nowhere", "before the base") else 1), run.stdout


@bash
@pytest.mark.parametrize("base", ["no-commit", ""])
def test_a_session_scan_that_cannot_read_the_history_fails(base: str, repo: Path) -> None:
    run = _run("repository", "No link to an AI tool's session", repo, BASE_SHA=base)
    assert run.returncode


@bash
@pytest.mark.skipif(shutil.which("jq") is None, reason="needs jq")
@pytest.mark.parametrize("result", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize("job", sorted(JOBS.keys() - {"verdict"}))
def test_a_job_that_did_not_pass_fails_the_verdict(job: str, result: str, tmp_path) -> None:
    needs = {name: {"result": "success", "outputs": {}} for name in JOBS["verdict"]["needs"]}
    needs[job]["result"] = result
    (tmp_path / "cwd").mkdir()
    run = _run("verdict", "Every job passed", tmp_path / "cwd", NEEDS=json.dumps(needs))
    assert (run.returncode == 0) is (result == "success"), run.stderr
    assert f"- {job}: {result}" in run.stdout
