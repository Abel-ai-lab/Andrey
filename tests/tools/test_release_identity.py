"""The identity check of a release: its shares hold every fit, and each of its checks can fail."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qa import identity, identity_base
from qa import release_identity as ri

ROOT = Path(__file__).resolve().parents[2]
HEAD, BASE = "a" * 40, "b" * 40
TREES = ri.Trees(ROOT / "base", BASE, HEAD)
CONTROL = ri.Trees(ROOT / "base", HEAD, HEAD, control=True)
PC = ri.Share("PC")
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


def test_the_expected_differences_name_datasets_of_the_check() -> None:
    held = {" ".join(map(str, key[:3])) for key in identity.row_keys(identity.FITS, identity.COUNT)}
    assert identity_base.EXPECTED.keys() <= held
    assert identity_base.HEAD_ONLY.keys() <= set(identity.FITS)
    assert all(rule.kinds <= identity.KINDS.keys() for rule in identity_base.EXPECTED.values())


# ---- one fit's two manifests ----


def _manifest(side: str, share: ri.Share = PC, *, trees: ri.Trees = TREES) -> dict:
    """The complete manifest of a share, without fitting: every row has one hash."""
    split = identity.parse_part(share.part) if share.part else None
    keys = identity.row_keys([share.method], identity.COUNT, ri.SHUFFLE, ri.WORKERS, split)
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
        for side in ri.SIDES:
            path = directory / side / f"{share.name}.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(_manifest(side, share, trees=trees)))


def _problems(head: dict, base: dict, trees: ri.Trees = TREES, share: ri.Share = PC) -> list[str]:
    return ri.judge(share, {"head": head, "base": base}, trees)[0]


def test_equal_sides_pass() -> None:
    assert _problems(_manifest("head"), _manifest("base")) == []
    both = _manifest("head"), _manifest("base", trees=CONTROL)
    assert _problems(*both, CONTROL) == []


@pytest.mark.parametrize("name", ["cpu", "machine", "python", "numpy", "scipy"])
@pytest.mark.parametrize("value", ["another", None])
def test_sides_from_two_machines_or_environments_fail(name: str, value: str | None) -> None:
    head, base = _manifest("head"), _manifest("base")
    base["header"][name] = value
    assert f"same {name}" in "".join(_problems(head, base))
    head["header"][name] = value  # a value neither side could read fails too
    assert bool(_problems(head, base)) is (value is None)


@pytest.mark.parametrize("blas", [[], [{**BLAS, "architecture": "Zen"}]], ids=["none", "kernel"])
def test_sides_on_two_blas_kernels_fail(blas: list) -> None:
    head, base = _manifest("head"), _manifest("base")
    base["header"]["blas"] = blas
    assert "same BLAS kernel" in "".join(_problems(head, base))


def test_a_side_that_imported_another_tree_fails() -> None:
    """Both sides on the head's package would agree in every row."""
    header = _manifest("head")["header"]
    assert "the base side imported Andrey at aaa" in ri.side_problems("base", header, TREES)[0]
    assert ri.side_problems("base", header, CONTROL) == []
    stale = {**header, "commit": BASE}
    assert "harness is not the head's" in ri.side_problems("head", stale, TREES)[0]
    changed = {**header, "uncommitted_changes": True}
    assert "harness is not the head's" in ri.side_problems("head", changed, TREES)[0]


def _change(kind: str, head: dict, row: dict) -> None:
    """Change ``row`` of ``head``, or its dataset, by one ``kind`` of :data:`qa.identity.KINDS`."""
    if kind == "graph":
        row |= {"graph_hash": "other", "hash": "other"}
    elif kind == "bits":
        row |= {"hash": "other", "parts": {"values": "other", "metadata.alpha": "1"}}
    elif kind == "metadata":
        row |= {"hash": "other", "parts": {"values": "v", "metadata.alpha": "2"}}
    elif kind == "only":
        head["rows"].remove(row)
    elif kind in ("rose", "fell"):
        row["ci_queries"] += 1 if kind == "rose" else -1
    elif kind == "data":
        head["datasets"][f"{row['dataset']} {row['seed']}"] = "other"


@pytest.mark.parametrize("kind", ["graph", "bits", "metadata", "only", "rose", "fell", "data"])
@pytest.mark.parametrize("method", ["PC", "FCI-JCI", "FCI-JCI-ambiguous", "GIES"])
def test_a_difference_fails_on_every_dataset_that_does_not_expect_it(kind, method, capsys) -> None:
    share = ri.Share(method)
    first_fits = [r for r in _manifest("head", share)["rows"] if r["permutation"] == 0]
    for place in range(len(first_fits)):
        head, base = _manifest("head", share), _manifest("base", share)
        row = [r for r in head["rows"] if r["permutation"] == 0][place]
        rule = identity_base.EXPECTED.get(f"{method} {row['dataset']} {row['seed']}")
        _change(kind, head, row)
        assert identity.differences(base, head)[kind]
        expected = rule is not None and kind in rule.kinds
        found = _problems(head, base, share=share)
        assert bool(found) is not expected, found
        assert ("expected: " in capsys.readouterr().out) is expected
        base["header"]["andrey_commit"] = HEAD
        assert _problems(head, base, CONTROL, share), "a control run expects no difference"


# ---- the last job ----


def test_the_manifests_of_every_job_pass_together(tmp_path, capsys) -> None:
    _write(tmp_path)
    assert ri.check(tmp_path, TREES) == []
    out = capsys.readouterr().out
    n_rows = len(identity.row_keys(identity.FITS, identity.COUNT, ri.SHUFFLE, ri.WORKERS))
    assert f"{len(identity.FITS)} fits, {n_rows} rows on the head and {n_rows} on the base" in out
    for key, rule in identity_base.EXPECTED.items():
        assert f"no fit shows it: {key}: {', '.join(sorted(rule.kinds))}\n" in out


def test_only_the_expected_differences_no_fit_shows_are_listed(tmp_path, capsys) -> None:
    _write(tmp_path)
    key, rule = next(iter(identity_base.EXPECTED.items()))
    method, dataset, position = key.split(" ")
    path = tmp_path / "head" / f"{method}.json"
    head = json.loads(path.read_text())
    row = next(r for r in head["rows"] if (r["dataset"], str(r["seed"])) == (dataset, position))
    seen, *unseen = sorted(rule.kinds)
    _change(seen, head, row)
    path.write_text(json.dumps(head))
    assert ri.check(tmp_path, TREES) == []
    assert f"no fit shows it: {key}: {', '.join(unseen)}\n" in capsys.readouterr().out


@pytest.mark.parametrize("side", ri.SIDES)
@pytest.mark.parametrize("name", ["PC", "SkewDMV-3-4"])
def test_a_missing_or_renamed_manifest_fails(side: str, name: str, tmp_path) -> None:
    _write(tmp_path)
    path = tmp_path / side / f"{name}.json"
    path.rename(path.with_name("Other.json"))
    missing = f"{name}: the {side} side has no manifest"
    assert ri.check(tmp_path, TREES) == [
        missing,
        f"{side}/Other.json belongs to no fit of this check",
    ]
    path.with_name("Other.json").unlink()
    assert ri.check(tmp_path, TREES) == [missing]


def test_a_fit_the_base_lacks_has_no_base_manifest(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(identity_base.HEAD_ONLY, "PC", "a new method")
    _write(tmp_path)
    assert ri.check(tmp_path, TREES) == ["base/PC.json belongs to no fit of this check"]
    (tmp_path / "base" / "PC.json").unlink()
    assert ri.check(tmp_path, TREES) == []


def test_a_missing_or_repeated_row_and_a_changed_one_fail(tmp_path) -> None:
    _write(tmp_path)
    path = tmp_path / "head" / "PC.json"
    manifest = json.loads(path.read_text())

    def problems(change) -> list[str]:
        changed = copy.deepcopy(manifest)
        change(changed["rows"])
        path.write_text(json.dumps(changed))
        return ri.check(tmp_path, TREES)

    assert "PC: the head side has 1 rows missing" in problems(lambda rows: rows.pop())[0]
    assert "PC: the head side has 1 rows too many" in problems(lambda rows: rows.append(rows[0]))[0]
    assert "PC: graph differs" in problems(lambda rows: rows[0].update(graph_hash="x"))[0]


def test_the_head_alone_is_judged_by_its_rows() -> None:
    alone = ri.Trees(None, None, HEAD)
    manifest = _manifest("head")
    assert ri.judge(PC, {"head": manifest}, alone)[0] == []
    manifest["rows"].pop()
    assert ri.judge(PC, {"head": manifest}, alone)[0]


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


def test_only_the_named_release_is_a_base(tmp_path, monkeypatch, capsys) -> None:
    head = _tree(tmp_path / "head", "0.0.0", "2.4")
    monkeypatch.setattr(ri, "ROOT", head)
    base = _tree(tmp_path / "base", identity_base.BASE, "2.4")
    assert not ri.read_trees(base).control
    assert "uv.lock" not in capsys.readouterr().out
    with pytest.raises(ValueError, match="rewrite its stand-ins and expected differences"):
        ri.read_trees(_tree(tmp_path / "old", "0.0.1", "2.4"))
    ri.read_trees(_tree(tmp_path / "locked", identity_base.BASE, "2.3"))
    assert "uv.lock pins numpy ['2.3'] on the base and ['2.4'] on the head" in (
        capsys.readouterr().out
    )
    (base / "pyproject.toml").write_text(f'[project]\nversion = "{identity_base.BASE}" # edited\n')
    with pytest.raises(ValueError, match="uncommitted changes"):
        ri.read_trees(base)


def test_only_a_control_run_compares_a_commit_with_itself(tmp_path, monkeypatch) -> None:
    head = _tree(tmp_path / "head", identity_base.BASE, "2.4")
    monkeypatch.setattr(ri, "ROOT", head)
    assert ri.read_trees(head, control=True).control
    with pytest.raises(ValueError, match="takes one commit for both"):
        ri.read_trees(head)
    with pytest.raises(ValueError, match="takes one commit for both"):
        ri.read_trees(_tree(tmp_path / "base", identity_base.BASE, "2.3"), control=True)


def test_a_tree_without_a_commit_fails(tmp_path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    with pytest.raises(subprocess.CalledProcessError):
        ri.clean_commit(tmp_path)


# ---- the corpus ----


def test_a_changed_or_missing_dataset_fails(capsys) -> None:
    known = next(key for key, rule in identity_base.EXPECTED.items() if "data" in rule.kinds)
    head = {"PC asia_gauss 0": "x", known: "y"}
    assert ri.corpus_differences(head, dict(head), control=False) == []
    assert ri.corpus_differences(head, {**head, "PC asia_gauss 0": "z"}, control=False)
    assert ri.corpus_differences(head, {known: "y"}, control=False)
    assert ri.corpus_differences({known: "y"}, head, control=False)
    moved = {**head, known: "z"}
    assert ri.corpus_differences(head, moved, control=False) == []
    assert f"expected: {known}" in capsys.readouterr().out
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
