"""The identity check of a release: every fit of :mod:`qa.identity` on the head and on the previous
release, compared bit for bit.

The same commit gives other bits on another CPU, so one machine fits both sides: a job takes a share
of the fits (``--shard K/N``), runs each on the head and then on the previous release, whose source
tree is ``--base-tree`` (:mod:`qa.identity_base`), and compares the two manifests. It fails when a
side imported another commit than its tree's, when the two manifests do not name the same CPU, BLAS
kernel, Python, NumPy, and SciPy, and on any difference that :data:`qa.identity_base.EXPECTED` does
not list. The last job reads the manifests of every share (``--check``) and also fails unless each
side holds every row of every fit exactly once. ``--corpus`` compares the generated datasets alone.

With the head's own commit as the base, the run is a control: no difference is expected. Without
``--base-tree`` it fits and checks the head alone, for manifests from macOS and Windows.

    python -m qa.release_identity --base-tree base --shard 1/5 -o manifests
    python -m qa.release_identity --base-tree base --check manifests
    python -m qa.release_identity --base-tree base --corpus
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from qa import identity, identity_base

ROOT = Path(__file__).resolve().parents[1]
#: The refits of every fit: column orders, and worker processes.
SHUFFLE, WORKERS = 5, 4
SIDES = ("head", "base")
#: The program of each side. A worker process imports the module that ``python -m`` runs again, with
#: the whole harness for ``qa.identity``; it imports nothing of a program given on the command line.
PROGRAM = "import sys; from qa import {module}; sys.exit({module}.main())"
#: The fits that run in parts, one generated dataset each, since one job could reach GitHub's limit
#: of 6 hours.
PARTS = {"SkewDMV": 4}
#: Seconds of each fit of 100 s or more with its refits, one side, on four cores of an AMD EPYC
#: 7713. They only balance the shares; every other fit counts as :data:`OTHER_SECONDS`, the mean of
#: the others.
SECONDS = {
    "SkewDMV-3-4": 3603,
    "SkewDMV-1-4": 2304,
    "SkewD": 2203,
    "NOTEARS": 893,
    "CPCMGraph": 587,
    "BottomUpParceLiNGAM": 536,
    "SkewDMV-2-4": 507,
    "CALM": 411,
    "CAM-UV": 388,
    "VARMA-LiNGAM": 379,
    "NoGAM": 365,
    "RESIT": 354,
    "SkewDMV-4-4": 331,
    "CAM": 253,
    "DirectLiNGAM": 192,
    "RCD": 162,
    "ANM": 159,
    "DYNOTEARS": 158,
    "RPCMCI": 126,
    "DAGMA": 103,
}
OTHER_SECONDS = 41

#: The packages the fits compute with: both releases' ``uv.lock`` must pin the same versions, since
#: the base side runs in the head's environment.
NUMERIC = ("numpy", "scipy", "scikit-learn", "statsmodels", "threadpoolctl", "torch")
#: The other dependencies of the package, which read input, convert graphs, or run the command line.
NOT_NUMERIC = ("matplotlib", "networkx", "pandas", "pydantic", "pygraphviz", "pyyaml", "typer")


@dataclass(frozen=True)
class Share:
    """A fit, or the part ``K/N`` of its generated datasets, that one job runs."""

    method: str
    part: str | None = None

    @property
    def name(self) -> str:
        """The name of its manifests."""
        return self.method if self.part is None else f"{self.method}-{self.part.replace('/', '-')}"

    @property
    def seconds(self) -> int:
        return SECONDS.get(self.name, OTHER_SECONDS)


def shares() -> list[Share]:
    """Return every fit of :data:`qa.identity.FITS`, the ones of :data:`PARTS` in parts."""
    return [
        Share(method, part)
        for method in identity.FITS
        for part in (
            [f"{k}/{PARTS[method]}" for k in range(1, PARTS[method] + 1)]
            if method in PARTS
            else [None]
        )
    ]


def shard(index: int, count: int) -> list[Share]:
    """Return share ``index`` of ``count`` of the fits: the longest first, each to the job with the
    least time so far."""
    jobs: list[list[Share]] = [[] for _ in range(count)]
    for share in sorted(shares(), key=lambda s: (-s.seconds, s.name)):
        min(jobs, key=lambda job: sum(s.seconds for s in job)).append(share)
    return jobs[index - 1]


@dataclass(frozen=True)
class Trees:
    """The two source trees and their commits; ``base`` holds the previous release, or is ``None``
    when the head is fitted alone."""

    base: Path | None
    base_commit: str | None
    head_commit: str

    @property
    def control(self) -> bool:
        """Whether both sides are one commit, on which nothing may differ."""
        return self.base_commit == self.head_commit

    def sides(self, method: str) -> tuple[str, ...]:
        """The sides ``method`` is fitted on."""
        head_only = method in identity_base.HEAD_ONLY and not self.control
        return SIDES[:1] if self.base is None or head_only else SIDES

    def source(self, side: str) -> Path:
        tree = ROOT if side == "head" else self.base
        assert tree is not None, "no base tree"
        return tree

    def commit(self, side: str) -> str | None:
        return self.head_commit if side == "head" else self.base_commit


def clean_commit(tree: Path) -> str:
    """Return the commit of ``tree``, whose tracked files must match it."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(tree), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if changed := git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(f"{tree} has uncommitted changes:\n{changed}")
    return git("rev-parse", "HEAD")


def pins(lock: str) -> dict[str, list[str]]:
    """Return the versions of the :data:`NUMERIC` packages in the text of a ``uv.lock``."""
    packages = tomllib.loads(lock)["package"]
    return {n: sorted(p["version"] for p in packages if p["name"] == n) for n in NUMERIC}


def read_trees(base: Path | None) -> Trees:
    """Return the trees after checking that ``base``, if any, is one this release can be compared
    with.

    Raises
    ------
    ValueError
        If ``base`` is neither the head's commit nor the release :data:`qa.identity_base.BASE`, if a
        tracked file of a tree is changed, or if the two trees lock different versions of a
        :data:`NUMERIC` package.
    """
    if base is None:
        return Trees(None, None, clean_commit(ROOT))
    trees = Trees(base.resolve(), clean_commit(base), clean_commit(ROOT))
    project = (base / "pyproject.toml").read_text(encoding="utf-8")
    version = tomllib.loads(project)["project"]["version"]
    if not trees.control and version != identity_base.BASE:
        raise ValueError(
            f"the base tree is Andrey {version}, but qa/identity_base.py is for "
            f"{identity_base.BASE}: rewrite its stand-ins and expected differences first"
        )
    locks = [(tree / "uv.lock").read_text(encoding="utf-8") for tree in (base, ROOT)]
    base_pins, head_pins = map(pins, locks)
    if base_pins != head_pins or not all(head_pins.values()):
        raise ValueError(f"uv.lock pins other numeric packages: {base_pins} -> {head_pins}")
    return trees


# ==================================================================================================
# The verdict on two manifests
# ==================================================================================================


def machine(header: dict) -> dict[str, object]:
    """Return what must be the same on both sides for their bits to be comparable."""
    kernels = {
        f"{pool.get('internal_api')} {pool.get('version')} {pool.get('architecture')}"
        for pool in header["blas"]
        if pool.get("user_api") == "blas"
    }
    names = ("cpu", "machine", "python", "numpy", "scipy")
    return {**{name: header.get(name) for name in names}, "BLAS kernel": sorted(kernels)}


def side_problems(side: str, header: dict, trees: Trees) -> list[str]:
    """Return why the manifest with ``header`` is not ``side``'s: the package it imported and the
    harness that wrote it."""
    found = []
    if header["andrey_commit"] != trees.commit(side):
        found.append(
            f"the {side} side imported Andrey at {header['andrey_commit']} "
            f"({header['andrey_path']}), not at {trees.commit(side)}"
        )
    if header["commit"] != trees.head_commit or header["uncommitted_changes"]:
        found.append(f"the {side} side's harness is not the head's: {header['commit']}")
    return found


def machine_problems(head: dict, base: dict) -> list[str]:
    """Return what the headers of the two sides do not both name alike."""
    a, b = machine(head), machine(base)
    return [
        f"the sides do not name the same {name}: head {a[name]!r}, base {b[name]!r}"
        for name in a
        if a[name] != b[name] or not a[name]
    ]


def row_problems(side: str, method: str, rows: list[dict], part: str | None = None) -> list[str]:
    """Return the rows of ``method`` that ``rows`` lack, hold twice, or should not hold: with
    ``part``, against that part's, else against the unsplit fit's (:func:`qa.identity.row_keys`)."""
    split = identity.parse_part(part) if part else None
    expected = Counter(identity.row_keys([method], identity.COUNT, SHUFFLE, WORKERS, split))
    held = Counter(tuple(r[k] for k in identity.KEY) for r in rows)
    return [
        f"{side} {method}: {len(keys)} rows {what}, the first {keys[0]}"
        for what, keys in (
            ("missing", list((expected - held).elements())),
            ("too many", list((held - expected).elements())),
        )
        if keys
    ]


def verdict(method: str, head: dict, base: dict, *, control: bool) -> tuple[list[str], list[str]]:
    """Return the differences between the two sides of a fit that fail the check, and the ones that
    :data:`qa.identity_base.EXPECTED` and :data:`~qa.identity_base.EXPECTED_DATA` list, each as a
    line of the report."""
    failing, expected = [], []
    rule = None if control else identity_base.EXPECTED.get(method)
    known_data = {} if control else identity_base.EXPECTED_DATA
    for kind, found in identity.differences(base, head).items():
        for label, detail in found:
            line = f"{identity.KINDS[kind]}: {label} {detail}".rstrip()
            reason = known_data.get(label) if kind == "data" else None
            if rule is not None and kind in rule.kinds:
                reason = rule.reason
            if reason is None:
                failing.append(line)
            else:
                expected.append(f"{line} ({reason})")
    return failing, expected


# ==================================================================================================
# The jobs
# ==================================================================================================


def fit(side: str, share: Share, trees: Trees, out: Path) -> int:
    """Fit one side of ``share`` under the head's harness; return the exit status of the fit."""
    path = out / side / f"{share.name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    module = "identity_base" if side == "base" and not trees.control else "identity"
    command = [
        *(sys.executable, "-c", PROGRAM.format(module=module)),
        *(share.method, "--shuffle", str(SHUFFLE), "--workers", str(WORKERS), "-o", str(path)),
        *(("--part", share.part) if share.part else ()),
    ]
    env = {**os.environ, "PYTHONPATH": str(trees.source(side) / "src")}
    return subprocess.run(command, cwd=ROOT, env=env).returncode


def run_shard(fits: list[Share], trees: Trees, out: Path) -> list[str]:
    """Fit both sides of every share, one after the other, and return each problem found."""
    problems = []
    for share in fits:
        manifests = {}
        found = []
        for side in trees.sides(share.method):
            print(f"\n=== {share.name}, {side}", flush=True)
            start = time.perf_counter()
            status = fit(side, share, trees, out)
            print(f"=== {share.name}, {side}: {time.perf_counter() - start:.0f} s", flush=True)
            path = out / side / f"{share.name}.json"
            if not path.exists():
                found.append(f"the {side} side wrote no manifest (exit status {status})")
                continue
            if status and side == "head":  # the base's own refits are not under test
                found.append("a refit of the head differs from its first fit")
            manifests[side] = manifest = json.loads(path.read_text())
            found += side_problems(side, manifest["header"], trees)
            found += row_problems(side, share.method, manifest["rows"], share.part)
        if len(manifests) == 2:
            found += compare(share.method, manifests["head"], manifests["base"], trees)
        print(f"--- {share.name}: {'; '.join(found) or 'passed'}", flush=True)
        problems += [f"{share.name}: {line}" for line in found]
    return problems


def compare(method: str, head: dict, base: dict, trees: Trees) -> list[str]:
    """Return why the two sides of a fit fail, and print the differences the release expects."""
    failing, expected = verdict(method, head, base, control=trees.control)
    for line in expected:
        print(f"expected: {line}")
    return [*machine_problems(head["header"], base["header"]), *failing]


def check(directory: Path, trees: Trees) -> list[str]:
    """Return each problem of the manifests of every job together, and print their totals."""
    manifests = {
        side: {p.stem: json.loads(p.read_text()) for p in sorted((directory / side).glob("*.json"))}
        for side in SIDES
    }
    problems = []
    n_rows: Counter[str] = Counter()
    for method in identity.FITS:
        for side in trees.sides(method):
            rows = [r for m in manifests[side].values() for r in m["rows"] if r["method"] == method]
            problems += row_problems(side, method, rows)
            n_rows[side] += len(rows)
    for side, of_side in manifests.items():
        for name, manifest in of_side.items():
            problems += [f"{name}: {p}" for p in side_problems(side, manifest["header"], trees)]
    pairs = sorted(manifests["head"].keys() & manifests["base"].keys())
    methods = {share.name: share.method for share in shares()}
    for name in pairs:
        head, base = manifests["head"][name], manifests["base"][name]
        problems += [f"{name}: {line}" for line in compare(methods[name], head, base, trees)]
    cpus = Counter(manifest["header"]["cpu"] for manifest in manifests["head"].values())
    print(
        f"{len(identity.FITS)} fits, {n_rows['head']} rows on the head and {n_rows['base']} on the "
        f"base, {len(pairs)} pairs of manifests compared"
    )
    print("CPU models: " + "; ".join(f"{cpu} ({n} manifests)" for cpu, n in cpus.items()))
    return problems


def corpus(trees: Trees) -> list[str]:
    """Return each dataset of the corpus that differs between the head, the previous release's
    package under the head's harness, and that release's own harness and package."""

    def hashes(side: str, cwd: Path, *flags: str) -> dict[str, str]:
        command = [sys.executable, str(ROOT / "qa" / "corpus_hash.py"), *flags]
        env = {**os.environ, "PYTHONPATH": str(trees.source(side) / "src")}
        run = subprocess.run(command, cwd=cwd, env=env, check=True, stdout=subprocess.PIPE)
        return json.loads(run.stdout)

    head = hashes("head", ROOT)
    stand_ins = () if trees.control else ("--base",)
    problems = []
    for name, other in (
        ("the head's harness on the base's package", hashes("base", ROOT, *stand_ins)),
        ("the base's own harness and package", hashes("base", trees.source("base"))),
    ):
        found = corpus_differences(head, other, control=trees.control)
        print(f"{name}: {len(other)} datasets, {len(head)} on the head")
        problems += [f"{name}: {line}" for line in found]
    return problems


def corpus_differences(head: dict[str, str], base: dict[str, str], *, control: bool) -> list[str]:
    """Return the datasets, ``"<method> <id> <position>"``, whose hash differs or that one side
    lacks, less those of :data:`qa.identity_base.EXPECTED_DATA` and of a fit the base lacks."""
    known = {} if control else identity_base.EXPECTED_DATA
    head_only = {} if control else identity_base.HEAD_ONLY
    found = []
    for key in sorted(head.keys() | base.keys()):
        method, dataset = key.split(" ", 1)
        if head.get(key) == base.get(key) or (method in head_only and key not in base):
            continue
        if key in head and key in base and dataset in known:
            print(f"expected: {key} differs ({known[dataset]})")
            continue
        found.append(f"{key}: {base.get(key, 'missing')} -> {head.get(key, 'missing')}")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--base-tree", type=Path, help="the previous release's tree")
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--shard", type=identity.parse_part, metavar="K/N", help="fit share K of N")
    what.add_argument("--check", type=Path, metavar="DIR", help="judge the manifests of every job")
    what.add_argument("--corpus", action="store_true", help="compare the generated datasets")
    ap.add_argument("-o", "--out", type=Path, help="with --shard, the manifests' directory")
    args = ap.parse_args(argv)
    if (args.shard is None) != (args.out is None):
        ap.error("--shard and -o go together")
    if args.corpus and args.base_tree is None:
        ap.error("--corpus needs --base-tree")
    try:
        trees = read_trees(args.base_tree)
    except ValueError as error:
        print(f"FAILED: {error}")
        return 1
    kind = "a control run on one commit" if trees.control else f"base {trees.base_commit}"
    print(f"head {trees.head_commit}, {kind if trees.base else 'no base'}")
    if args.shard:
        problems = run_shard(shard(*args.shard), trees, args.out)
    elif args.check:
        problems = check(args.check, trees)
    else:
        problems = corpus(trees)
    for line in problems:
        print(f"FAILED: {line}")
    print("failed" if problems else "passed")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
