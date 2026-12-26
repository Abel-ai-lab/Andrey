"""The identity check of a release: its shares hold every fit, and each of its checks can fail."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from qa import identity, identity_base
from qa import release_identity as ri

ROOT = Path(__file__).resolve().parents[2]
HEAD, BASE = "a" * 40, "b" * 40
TREES = ri.Trees(ROOT / "base", BASE, HEAD)
CONTROL = ri.Trees(ROOT / "base", HEAD, HEAD)
BLAS = {
    "user_api": "blas",
    "internal_api": "openblas",
    "version": "0.3.30",
    "architecture": "SkylakeX",
    "filepath": "/some/where/libscipy_openblas64_.so",
}


# ---- the shares ----


@pytest.mark.parametrize("count", [1, 2, 5, 6, 8])
def test_the_shares_hold_every_part_of_every_fit_once(count: int) -> None:
    held = [share for k in range(1, count + 1) for share in ri.shard(k, count)]
    assert sorted(held, key=str) == sorted(ri.shares(), key=str)
    assert {share.method for share in held} == set(identity.FITS)
    for method, parts in ri.PARTS.items():
        assert {s.part for s in held if s.method == method} == {
            f"{k}/{parts}" for k in range(1, parts + 1)
        }


def test_every_part_holds_a_generated_dataset() -> None:
    for share in ri.shares():
        split = identity.parse_part(share.part) if share.part else None
        assert identity.row_keys([share.method], identity.COUNT, part=split), share.name


def test_the_recorded_times_name_fits() -> None:
    assert ri.SECONDS.keys() <= {share.name for share in ri.shares()}
    assert ri.PARTS.keys() <= set(identity.FITS)


def test_the_expected_differences_name_fits_and_datasets_of_the_check() -> None:
    fits = identity_base.EXPECTED.keys() | identity_base.HEAD_ONLY.keys()
    assert fits <= set(identity.FITS)
    datasets = {f"{d} {k}" for m in identity.FITS for d in identity.datasets(m) for k in (0, 1)}
    assert identity_base.EXPECTED_DATA.keys() <= datasets
    assert all(rule.kinds <= identity.KINDS.keys() for rule in identity_base.EXPECTED.values())


# ---- one fit's two manifests ----


def _manifest(side: str, method: str = "PC", *, trees: ri.Trees = TREES) -> dict:
    """The complete manifest of a fit, without fitting: every row has one hash."""
    keys = identity.row_keys([method], identity.COUNT, ri.SHUFFLE, ri.WORKERS)
    rows = [
        {
            **dict(zip(identity.KEY, key, strict=True)),
            "graph_hash": "g",
            "hash": "h",
            "parts": {"values": "v", "metadata.alpha": "1"},
            "ci_queries": 7,
        }
        for key in keys
    ]
    header = {
        "commit": HEAD,
        "uncommitted_changes": False,
        "andrey_commit": trees.commit(side),
        "andrey_path": "src/andrey",
        "blas": [BLAS],
        **dict.fromkeys(("cpu", "machine", "python", "numpy", "scipy"), "same"),
    }
    data = {f"{row['dataset']} {row['seed']}": "d" for row in rows}
    return {"header": header, "rows": rows, "datasets": data}


def _write(directory: Path, trees: ri.Trees = TREES) -> None:
    """The manifests every job of a passing check hands over."""
    for share in ri.shares():
        split = identity.parse_part(share.part) if share.part else None
        held = set(identity.row_keys([share.method], identity.COUNT, ri.SHUFFLE, ri.WORKERS, split))
        for side in ri.SIDES:
            manifest = _manifest(side, share.method, trees=trees)
            manifest["rows"] = [
                r for r in manifest["rows"] if tuple(r[k] for k in identity.KEY) in held
            ]
            path = directory / side / f"{share.name}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(manifest))


def test_equal_sides_pass() -> None:
    head, base = _manifest("head"), _manifest("base")
    assert ri.compare("PC", head, base, TREES) == []
    assert ri.side_problems("head", head["header"], TREES) == []
    assert ri.side_problems("base", base["header"], TREES) == []
    assert ri.row_problems("head", "PC", head["rows"]) == []


@pytest.mark.parametrize("name", ["cpu", "machine", "python", "numpy", "scipy"])
@pytest.mark.parametrize("value", ["another", None])
def test_sides_from_two_machines_or_environments_fail(name: str, value: str | None) -> None:
    head, base = _manifest("head"), _manifest("base")
    base["header"][name] = value
    assert f"same {name}" in "".join(ri.compare("PC", head, base, TREES))
    head["header"][name] = value  # a value neither side could read fails too
    assert bool(ri.compare("PC", head, base, TREES)) is (value is None)


@pytest.mark.parametrize("blas", [[], [{**BLAS, "architecture": "Zen"}]], ids=["none", "kernel"])
def test_sides_on_two_blas_kernels_fail(blas: list) -> None:
    head, base = _manifest("head"), _manifest("base")
    base["header"]["blas"] = blas
    assert "same BLAS kernel" in "".join(ri.compare("PC", head, base, TREES))


def test_a_side_that_imported_another_tree_fails() -> None:
    """Both sides on the head's package would agree in every row."""
    header = _manifest("head")["header"]
    assert "the base side imported Andrey at aaa" in ri.side_problems("base", header, TREES)[0]
    assert ri.side_problems("base", header, CONTROL) == []
    stale = {**header, "commit": BASE}
    assert "harness is not the head's" in ri.side_problems("head", stale, TREES)[0]
    changed = {**header, "uncommitted_changes": True}
    assert "harness is not the head's" in ri.side_problems("head", changed, TREES)[0]


def _changed(kind: str, method: str) -> tuple[dict, dict]:
    """A head and a base manifest that differ by one ``kind`` of :data:`qa.identity.KINDS`."""
    head, base = _manifest("head", method), _manifest("base", method)
    row = head["rows"][0]
    if kind == "graph":
        row |= {"graph_hash": "other", "hash": "other"}
    elif kind == "bits":
        row |= {"hash": "other", "parts": {"values": "other", "metadata.alpha": "1"}}
    elif kind == "metadata":
        row |= {"hash": "other", "parts": {"values": "v", "metadata.alpha": "2"}}
    elif kind == "only":
        head["rows"].pop()
    elif kind in ("rose", "fell"):
        row["ci_queries"] += 1 if kind == "rose" else -1
    elif kind == "data":
        head["datasets"][next(iter(head["datasets"]))] = "other"
    return head, base


@pytest.mark.parametrize("kind", ["graph", "bits", "metadata", "only", "rose", "fell", "data"])
@pytest.mark.parametrize("method", ["PC", "FCI-JCI", "GIES"])
def test_a_difference_fails_unless_the_release_expects_it(kind, method, capsys) -> None:
    head, base = _changed(kind, method)
    assert identity.differences(base, head)[kind]
    rule = identity_base.EXPECTED.get(method)
    first = next(iter(base["datasets"]))
    expected = (rule is not None and kind in rule.kinds) or (
        kind == "data" and first in identity_base.EXPECTED_DATA
    )
    found = ri.compare(method, head, base, TREES)
    assert bool(found) is not expected, found
    assert ("expected: " in capsys.readouterr().out) is expected
    base["header"]["andrey_commit"] = HEAD
    assert ri.compare(method, head, base, CONTROL), "a control run expects no difference"


# ---- the last job ----


def test_the_manifests_of_every_job_pass_together(tmp_path, capsys) -> None:
    _write(tmp_path)
    assert ri.check(tmp_path, TREES) == []
    out = capsys.readouterr().out
    n_rows = len(identity.row_keys(identity.FITS, identity.COUNT, ri.SHUFFLE, ri.WORKERS))
    assert f"{len(identity.FITS)} fits, {n_rows} rows on the head and {n_rows} on the base" in out


@pytest.mark.parametrize("side", ri.SIDES)
@pytest.mark.parametrize("name", ["PC", "SkewDMV-3-4"])
def test_a_missing_manifest_fails(side: str, name: str, tmp_path) -> None:
    _write(tmp_path)
    (tmp_path / side / f"{name}.json").unlink()
    found = ri.check(tmp_path, TREES)
    assert [line for line in found if line.startswith(f"{side} {name.split('-')[0]}: ")]


def test_a_missing_or_repeated_row_and_a_changed_one_fail(tmp_path) -> None:
    _write(tmp_path)
    path = tmp_path / "head" / "PC.json"
    manifest = json.loads(path.read_text())

    def problems(change) -> list[str]:
        changed = copy.deepcopy(manifest)
        change(changed["rows"])
        path.write_text(json.dumps(changed))
        return ri.check(tmp_path, TREES)

    assert "head PC: 1 rows missing" in problems(lambda rows: rows.pop())[0]
    assert "head PC: 1 rows too many" in problems(lambda rows: rows.append(rows[0]))[0]
    assert "PC: graph differs" in problems(lambda rows: rows[0].update(graph_hash="x"))[0]


def test_the_head_alone_needs_no_base_manifest(tmp_path) -> None:
    alone = ri.Trees(None, None, HEAD)
    _write(tmp_path)
    for path in (tmp_path / "base").iterdir():
        path.unlink()
    assert ri.check(tmp_path, alone) == []
    assert ri.check(tmp_path, TREES)
    (tmp_path / "head" / "PC.json").unlink()
    assert "head PC: " in ri.check(tmp_path, alone)[0]


# ---- the trees ----


def _tree(path: Path, version: str, numpy: str) -> Path:
    path.mkdir()
    (path / "pyproject.toml").write_text(f'[project]\nversion = "{version}"\n')
    pins = {name: numpy if name == "numpy" else "1" for name in ri.NUMERIC}
    (path / "uv.lock").write_text(
        "".join(f'[[package]]\nname = "{n}"\nversion = "{v}"\n' for n, v in pins.items())
    )
    git = ("git", "-C", str(path), "-c", "user.name=t", "-c", "user.email=t@example.com")
    for command in (("init", "-q"), ("add", "."), ("commit", "-q", "-m", "tree")):
        subprocess.run(
            [*git, *command], check=True, env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull}
        )
    return path


def test_only_the_named_release_with_the_same_numeric_packages_is_a_base(
    tmp_path, monkeypatch
) -> None:
    head = _tree(tmp_path / "head", "0.0.0", "2.4")
    monkeypatch.setattr(ri, "ROOT", head)
    base = _tree(tmp_path / "base", identity_base.BASE, "2.4")
    assert not ri.read_trees(base).control
    assert ri.read_trees(head).control
    with pytest.raises(ValueError, match="rewrite its stand-ins and expected differences"):
        ri.read_trees(_tree(tmp_path / "old", "0.0.1", "2.4"))
    with pytest.raises(ValueError, match="pins other numeric packages"):
        ri.read_trees(_tree(tmp_path / "locked", identity_base.BASE, "2.3"))
    (base / "pyproject.toml").write_text(f'[project]\nversion = "{identity_base.BASE}" # edited\n')
    with pytest.raises(ValueError, match="uncommitted changes"):
        ri.read_trees(base)


def test_every_dependency_is_numeric_or_named_as_not() -> None:
    """A new dependency is placed on one of the lists, so the base side's versions stay checked."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    extras = project["optional-dependencies"]
    lines = [*project["dependencies"], *(line for name in extras for line in extras[name])]
    named = {re.split(r"[^\w.-]", line, maxsplit=1)[0].lower() for line in lines}
    assert named - {"andrey-core"} <= set(ri.NUMERIC) | set(ri.NOT_NUMERIC)


# ---- the corpus ----


def test_a_changed_or_missing_dataset_fails(capsys) -> None:
    known = next(iter(identity_base.EXPECTED_DATA))
    head = {"PC asia_gauss 0": "x", f"GIES {known}": "y"}
    assert ri.corpus_differences(head, dict(head), control=False) == []
    assert ri.corpus_differences(head, {**head, "PC asia_gauss 0": "z"}, control=False)
    assert ri.corpus_differences(head, {f"GIES {known}": "y"}, control=False)
    assert ri.corpus_differences({f"GIES {known}": "y"}, head, control=False)
    moved = {**head, f"GIES {known}": "z"}
    assert ri.corpus_differences(head, moved, control=False) == []
    assert f"expected: GIES {known}" in capsys.readouterr().out
    assert ri.corpus_differences(head, moved, control=True)


# ---- the previous release's side ----


def _program(module: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, "-c", ri.PROGRAM.format(module=module), "--help"]
    return subprocess.run(command, cwd=ROOT, capture_output=True, text=True)


def test_the_stand_ins_refuse_a_release_that_has_their_names() -> None:
    """The head has every name they supply: a stand-in never replaces a release's own code."""
    for target in identity_base.STAND_INS:
        assert identity_base.has(target), f"the head lost {target}: rename its stand-in"
    run = _program("identity_base")
    assert run.returncode
    assert "a stand-in is stale" in run.stderr


def test_the_head_program_is_the_harness() -> None:
    run = _program("identity")
    assert run.returncode == 0, run.stderr
    assert "--shuffle" in run.stdout


def test_a_renamed_method_is_found_under_both_names_in_every_subclass() -> None:
    class Noise:
        def draw(self):
            return "own"

    class Kept(Noise):
        pass

    class Former(Noise):
        def draw(self):
            return "former"

    identity_base._renamed(Noise, {"draw": "sample"})

    class Present(Noise):
        def sample(self):
            return "present"

    for cls, answer in ((Noise, "own"), (Kept, "own"), (Former, "former"), (Present, "present")):
        assert cls().draw() == cls().sample() == answer
