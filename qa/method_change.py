"""Show what a change to an existing method does to its results: equal, fewer errors, or more.

The command fits one method on two commits, on the datasets and options of :func:`settings`, which
are the same for every change to that method:

    uv run python -m qa.method_change BOSS --old origin/release/<x.y.z> -o record.json
    uv run python -m qa.method_change --check record.json --base origin/release/<x.y.z>

``src/`` of both commits is exported from git, each side fits in processes of its own that import
its package, and one process scores both, so a change to a metric cannot favor its own side. A fit
is one worker and one BLAS thread on the numpy backend, as in the quality gate.

**Settings.** The datasets are the quality gate's generated regimes for the method, at the gate's
sizes, from :data:`SEEDS`, which the gate does not use. Each size is fitted without background
knowledge and with each kind of :data:`KNOWLEDGE` the method takes, made from the true graph. The
larger size of a linear-Gaussian regime also has denser graphs, and the smaller one the method's
other ways in, where it has them: categorical columns, missing values, and ``n_starts``.

**Errors.** Without knowledge, a fit's error is the gate's SHD. With knowledge it is the
endpoint-aware SHD to the true DAG, or to the true MAG with hidden variables, because knowledge
directs edges that the CPDAG or PAG of the truth leaves open, and directing one rightly is no error.

**Rule.** When the hash of every output is equal (:func:`qa.identity.digest`), the verdict is
``equal`` and nothing is compared. When every graph is equal and other values differ, it is
``graphs equal`` and the record names the values. Otherwise D is the new error minus the old one on
each dataset, and an exact paired sign-flip test (:func:`sign_flip`) judges each setting at
:data:`LEVEL` divided by the number of settings, half of it per direction. The verdict is ``worse``
when some setting has more errors, or a dataset the old build fits and the new one does not;
``fewer errors`` when some setting has fewer and none is worse; and ``no fewer errors`` otherwise.
``equal`` and ``fewer errors`` pass. A fit that raises, or runs longer than :data:`FIT_SECONDS`, is
recorded by the name of its error and is never scored.

**Record.** The file holds both commits, the seeds, a digest of each setting's data and of its
outputs on each side, every error, the machine, and the verdict. ``--check`` fits nothing. It
computes the verdict again from the errors, compares the settings and seeds with this module's, and
requires the change between the record's two commits to be the change between ``--base`` and
``--head`` (:func:`code_change`). It cannot tell a record that was made up from one that was run:
running the command again on the same commits can.
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import difflib
import functools
import io
import json
import multiprocessing
import os
import pickle
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Generator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import andrey
from andrey import GraphStructure, Knowledge, data, metrics
from andrey.core import ARROW, NULL, TAIL
from andrey.core.backend import usable_cpus
from andrey.data import missingness
from andrey.data.latent import marginal
from andrey.spec import REGISTRY, MethodSpec, get_spec
from qa import datasets as qd
from qa import identity, release_identity
from qa import quality_gate as qg

ROOT = Path(__file__).resolve().parents[1]
#: The seeds of every setting's datasets.
SEEDS = range(1000, 1400)
#: The chance that a change with no effect on the errors is called better, or worse, in any setting.
LEVEL = 0.05
#: The longest a fit may run, where the platform has an alarm signal.
FIT_SECONDS = 1800

#: The kinds of background knowledge, each made from the true graph, with the part it sets.
KNOWLEDGE = {
    "required": "required",
    "forbidden": "forbidden",
    "allowed": "allowed",
    "allowed-wide": "allowed",
    "tiers": "tiers",
}
#: The share of the true edges that ``required`` lists, and of the other ordered pairs that
#: ``forbidden`` lists.
REQUIRED_SHARE, FORBIDDEN_SHARE = 0.3, 0.1
N_TIERS = 3
#: The mean degree of the denser graphs; the regimes' own is 2.
DENSE = 4.0
MISSING_RATE = 0.1
N_STARTS = 4
#: The arguments that make a method return the graph the gate scores.
ARGUMENTS: dict[str, dict[str, Any]] = {"MMPC": {"structure": "cpdag"}}

PASSING = ("equal", "fewer errors")


# ==================================================================================================
# The settings
# ==================================================================================================


@dataclass(frozen=True)
class Setting:
    """One regime and size, and the way the method is used on it."""

    regime: str
    d: int
    n: int
    use: str = "plain"

    @property
    def name(self) -> str:
        return f"{self.regime}_d{self.d} {self.use}"


def spec_of(method: str) -> MethodSpec:
    """Return the registry entry of a method named as in the gate."""
    call = identity.FITS[method].call
    while isinstance(call, functools.partial):
        call = call.func
    name = getattr(call, "__name__", "")
    if name not in REGISTRY:
        raise ValueError(f"no settings for {method}: its harness call takes no options")
    return get_spec(name)


def settings(method: str) -> tuple[Setting, ...]:
    """Return the settings of ``method``, the same for every change to it.

    Raises
    ------
    ValueError
        If no dataset of the method's gate check comes from a regime of :data:`qa.datasets.REGIMES`,
        or the harness fits the method through a call that takes no other arguments.
    """
    cells = []
    for name, config in (qd.IDS[i] for i in qg.SUPPORTED[method].datasets):
        if name in qd.REGIMES:
            size = qd.DATASETS[name].info.configs[config]
            cells.append((name, size["d"], size["n"]))
    if not cells:
        raise ValueError(f"no settings for {method}: its gate data is not of a plain regime")
    spec = spec_of(method)
    uses = ["plain", *(use for use, part in KNOWLEDGE.items() if part in spec.knowledge)]
    out = [Setting(*cell, use) for cell in cells for use in uses]
    if cells[0][0] == "linear_gauss_er":
        out.append(Setting(*cells[-1], "dense"))
        others = {
            "categorical": "categorical" in spec.data_kinds,
            "missing": "missing" in spec.data_kinds,
            "n_starts": any(p.name == "n_starts" for p in spec.params),
        }
        out += [Setting(*cells[0], use) for use, offered in others.items() if offered]
    return tuple(out)


def knowledge(use: str, truth: GraphStructure, seed: int) -> Knowledge:
    """Return true background knowledge of the kind ``use`` about ``truth``, a DAG or a MAG.

    ``required`` lists :data:`REQUIRED_SHARE` of the directed edges, ``forbidden``
    :data:`FORBIDDEN_SHARE` of the ordered pairs without one, ``allowed`` exactly the adjacent
    pairs, ``allowed-wide`` those and as many others, and ``tiers`` :data:`N_TIERS` groups of a
    causal order.
    """
    rng = np.random.default_rng([seed, list(KNOWLEDGE).index(use)])
    marks = truth.to_numpy()
    directed = (marks == TAIL) & (marks.T == ARROW)

    def some(pairs: np.ndarray, count: int) -> list[tuple[int, int]]:
        kept = rng.permutation(len(pairs))[:count]
        return [(int(a), int(b)) for a, b in pairs[np.sort(kept)]]

    if use == "tiers":
        order: list[int] = []
        while len(order) < len(marks):  # the nodes whose causes are all placed, by column
            left = np.setdiff1d(np.arange(len(marks)), order)
            order += left[~directed[np.ix_(left, left)].any(axis=0)].tolist()
        return Knowledge(tiers=[part.tolist() for part in np.array_split(order, N_TIERS)])
    if use == "required":
        edges = np.argwhere(directed)
        return Knowledge(required=some(edges, max(1, round(REQUIRED_SHARE * len(edges)))))
    if use == "forbidden":
        pairs = np.argwhere(~directed & ~np.eye(len(marks), dtype=bool))
        return Knowledge(forbidden=some(pairs, round(FORBIDDEN_SHARE * len(pairs))))
    adjacent = np.argwhere(np.triu(marks != NULL, 1))
    others = np.argwhere(np.triu(marks == NULL, 1))
    wide = some(others, len(adjacent)) if use == "allowed-wide" else []
    return Knowledge(allowed=[*some(adjacent, len(adjacent)), *wide])


def finest(truth: GraphStructure, target: qg.Target) -> GraphStructure:
    """Return the graph itself, not its equivalence class: the DAG, or the MAG with hidden nodes."""
    if target == "pag":
        return marginal(truth, "mag", max_nodes=truth.n_nodes)
    return truth if target == "cpdag" else qg.target_truth(truth, target)


def problem(method: str, setting: Setting, seed: int) -> tuple[qd.Dataset, dict[str, Any]]:
    """Return the dataset of ``setting`` at ``seed`` and the arguments of the method's call."""
    arguments = dict(ARGUMENTS.get(method, {}))
    if setting.use == "categorical":
        sample = data.sample_discrete(d=setting.d, n=setting.n, seed=seed)
        arguments["categorical"] = list(range(setting.d))
    else:
        sizes = qd.regime_kwargs(setting.regime, setting.d, setting.n, seed)
        if setting.use == "dense":
            sizes["density"] = DENSE
        sample = data.sample_scm(**sizes)
    x = np.asarray(sample.data)
    if setting.use == "missing":
        x = np.where(
            missingness.generate(x, missingness.mcar(MISSING_RATE), seed=seed).mask, np.nan, x
        )
        offered = {p.name: p.choices or () for p in spec_of(method).params}["missing"]
        arguments["missing"] = offered[0]
    if setting.use == "n_starts":
        arguments["n_starts"] = N_STARTS
    if setting.use in KNOWLEDGE:
        truth = finest(sample.graph, qg.SUPPORTED[method].target)
        arguments["knowledge"] = knowledge(setting.use, truth, seed)
    return qd.Dataset(x, sample.graph, seed=seed), arguments


def error(marks: np.ndarray, kind: Any, truth: GraphStructure, method: str, use: str) -> int:
    """Return the errors of a fitted graph, by the measure of its setting."""
    target = qg.SUPPORTED[method].target
    estimate = GraphStructure.from_numpy(marks, kind=kind)
    if use in KNOWLEDGE:
        return int(metrics.shd(estimate, finest(truth, target), endpoint_aware=True))
    return int(qg.shd(estimate, qg.target_truth(truth, target), target))


# ==================================================================================================
# The fits of one side
# ==================================================================================================


@contextlib.contextmanager
def _limit(seconds: int) -> Generator[None]:
    """Raise ``TimeoutError`` after ``seconds``, where the platform has an alarm signal."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def stop(signum: int, frame: Any) -> None:
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def fit(method: str, setting: Setting, seed: int) -> dict[str, Any]:
    """Fit one dataset; return its digest, and the output's graph, hash, and parts, or the name of
    the error the fit raised."""
    dataset, arguments = problem(method, setting, seed)
    out: dict[str, Any] = {"data": identity.dataset_digest(dataset)}
    try:
        with (
            andrey.config(backend="numpy", n_jobs=1),
            threadpool_limits(limits=1),
            _limit(FIT_SECONDS),
        ):
            result = identity.FITS[method].call(dataset.data, **arguments)
    except Exception as failure:  # the record names it, and the rule counts it
        name = type(failure).__name__
        return {**out, "failed": name, "hash": name, "graph_hash": name, "parts": {}}
    graph = result.structure
    return {
        **out,
        "marks": graph.to_numpy(),
        "kind": graph.kind,
        "hash": identity.digest(result),
        "graph_hash": identity.graph_digest(result),
        "parts": identity.parts(result),
    }


def fit_all(method: str, jobs: int) -> dict[tuple[str, int], dict[str, Any]]:
    """Fit every dataset of every setting on ``jobs`` processes, keyed by setting and seed."""
    tasks = [(setting, seed) for setting in settings(method) for seed in SEEDS]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        futures = [pool.submit(fit, method, setting, seed) for setting, seed in tasks]
        return {(s.name, seed): f.result() for (s, seed), f in zip(tasks, futures)}


def fit_side(method: str, jobs: int, out: Path) -> None:
    """Write the fits of the imported package, with its directory and the machine, to ``out``."""
    start = time.perf_counter()
    rows = fit_all(method, jobs)
    header = {
        "package": str(Path(andrey.__file__).resolve().parent),
        "seconds": round(time.perf_counter() - start),
        "machine": release_identity.machine(identity.header({}, 0, 0, 1)),
        "peak_memory_mb": _peak_memory_mb(),
    }
    out.write_bytes(pickle.dumps((header, rows)))


def _peak_memory_mb() -> int | None:
    """Return the largest memory of one fitting process, or ``None`` where it is not reported."""
    try:
        import resource
    except ImportError:
        return None
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(peak / (1024**2 if sys.platform == "darwin" else 1024))


# ==================================================================================================
# The comparison
# ==================================================================================================


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def commit(name: str) -> str:
    return git("rev-parse", "--verify", f"{name}^{{commit}}").decode().strip()


def run_side(method: str, name: str, jobs: int, folder: Path) -> tuple[dict, dict]:
    """Export ``src/`` of the commit ``name`` to ``folder`` and fit it there."""
    with tarfile.open(fileobj=io.BytesIO(git("archive", "--format=tar", name, "src"))) as archive:
        archive.extractall(folder, filter="data")
    out = folder / "fits.pickle"
    command = [sys.executable, "-m", "qa.method_change", method]
    command += ["--fit-side", str(out), "--jobs", str(jobs)]
    env = {**os.environ, "PYTHONPATH": str(folder / "src")}
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    header, rows = pickle.loads(out.read_bytes())
    if header["package"] != str((folder / "src" / "andrey").resolve()):
        raise RuntimeError(f"the fits of {name} imported {header['package']}")
    return header, rows


def compare(method: str, old: str, new: str, jobs: int) -> dict[str, Any]:
    """Fit both commits and return the record."""
    harness = release_identity.clean_commit(ROOT)
    old, new = commit(old), commit(new)
    headers, rows = {}, {}
    with tempfile.TemporaryDirectory() as temporary:
        for side, name in (("old", old), ("new", new)):
            print(f"fitting {method} at {name} ({side})", flush=True)
            folder = Path(temporary) / side
            folder.mkdir()
            headers[side], rows[side] = run_side(method, name, jobs, folder)
    if headers["old"]["machine"] != headers["new"]["machine"]:
        raise RuntimeError("the two sides ran on different machines or packages")
    record = {
        "method": method,
        "old": old,
        "new": new,
        "harness": harness,
        "seeds": [SEEDS.start, SEEDS.stop],
        "machine": {
            **headers["old"]["machine"],
            "jobs": jobs,
            "seconds": [headers[side]["seconds"] for side in ("old", "new")],
            "peak_memory_mb": [headers[side]["peak_memory_mb"] for side in ("old", "new")],
        },
        "settings": {
            setting.name: judge_fits(method, setting, rows["old"], rows["new"])
            for setting in settings(method)
        },
    }
    return {**record, "verdict": verdict(record)[0]}


def judge_fits(method: str, setting: Setting, old: dict, new: dict) -> dict[str, Any]:
    """Return a setting's part of the record: its digests, what changed, and every error.

    Raises
    ------
    RuntimeError
        If the two builds, or this process, generate different data for a seed.
    """
    pairs = [(old[setting.name, seed], new[setting.name, seed]) for seed in SEEDS]
    scored: tuple[list, list] = [], []
    for seed, pair in zip(SEEDS, pairs):
        dataset, _ = problem(method, setting, seed)
        digest = identity.dataset_digest(dataset)
        if {row["data"] for row in pair} != {digest}:
            raise RuntimeError(f"the data of {setting.name} at seed {seed} differ between builds")
        for errors, row in zip(scored, pair):
            errors.append(
                row["failed"]
                if "failed" in row
                else error(row["marks"], row["kind"], dataset.truth, method, setting.use)
            )
    changed = {
        part
        for a, b in pairs
        for part in a["parts"].keys() | b["parts"].keys()
        if a["parts"].get(part) != b["parts"].get(part)
    }
    return {
        "data": identity.digest([row["data"] for row, _ in pairs]),
        "outputs": [identity.digest([pair[side]["hash"] for pair in pairs]) for side in (0, 1)],
        "outputs_changed": sum(a["hash"] != b["hash"] for a, b in pairs),
        "graphs_changed": sum(a["graph_hash"] != b["graph_hash"] for a, b in pairs),
        "parts_changed": sorted(changed),
        "old_errors": scored[0],
        "new_errors": scored[1],
    }


# ==================================================================================================
# The rule
# ==================================================================================================


def sign_flip(differences: list[int]) -> tuple[float, float]:
    """Return the exact one-sided p-values of paired integer differences, for fewer and for more.

    When a change has no effect on the errors, each difference is as likely to be positive as
    negative, so the sum of the positive ones is distributed as a sum over random signs. The
    p-values are the chances of a sum this small, and this large. Equal pairs carry no information,
    and with none that differ both are 1.
    """
    sizes = [abs(d) for d in differences if d]
    chances = np.ones(1)
    for size in sizes:
        chances = (np.pad(chances, (0, size)) + np.pad(chances, (size, 0))) / 2
    positive = sum(d for d in differences if d > 0)
    return float(chances[: positive + 1].sum()), float(chances[positive:].sum())


def judge(old: list, new: list, level: float) -> tuple[str, str]:
    """Return ``worse``, ``fewer``, or ``same`` for one setting, and its line of the report."""
    pairs = [(a, b) for a, b in zip(old, new) if isinstance(a, int) and isinstance(b, int)]
    lost = sum(isinstance(a, int) and not isinstance(b, int) for a, b in zip(old, new))
    fewer, more = sign_flip([b - a for a, b in pairs])
    result = "worse" if lost or more <= level else "fewer" if fewer <= level else "same"
    means = [sum(side) / max(1, len(pairs)) for side in zip(*pairs)] or [0.0, 0.0]
    better, higher = sum(b < a for a, b in pairs), sum(b > a for a, b in pairs)
    line = f"{result:6s} mean errors {means[0]:7.2f} -> {means[1]:7.2f}  "
    line += f"fewer on {better:3d}, more on {higher:3d} of {len(pairs)}  p {min(fewer, more):.2g}"
    return result, line + (f"  {lost} fits lost" if lost else "")


def verdict(record: dict[str, Any]) -> tuple[str, list[str]]:
    """Return the verdict of a record, from its errors and hashes alone, and the report's lines."""
    cells = record["settings"]
    n = sum(len(cell["old_errors"]) for cell in cells.values())
    if all(cell["outputs"][0] == cell["outputs"][1] for cell in cells.values()):
        return "equal", [f"every output of {n} fits in {len(cells)} settings is equal"]
    if not any(cell["graphs_changed"] for cell in cells.values()):
        parts = sorted({part for cell in cells.values() for part in cell["parts_changed"]})
        return "graphs equal", [f"every graph of {n} fits is equal; differing: {', '.join(parts)}"]
    level = LEVEL / 2 / len(cells)
    results, lines = set(), []
    for name, cell in cells.items():
        result, line = judge(cell["old_errors"], cell["new_errors"], level)
        results.add(result)
        lines.append(f"{name:36s} {cell['graphs_changed']:3d} graphs changed  {line}")
    if "worse" in results:
        return "worse", lines
    return "fewer errors" if "fewer" in results else "no fewer errors", lines


# ==================================================================================================
# The check of a record
# ==================================================================================================


def _code(name: str, path: str) -> list[str]:
    """Return the lines of ``path`` at the commit ``name``, a module without its comments and
    docstrings; none when the commit lacks the file."""
    if not git("ls-tree", name, "--", path):
        return []
    text = git("show", f"{name}:{path}").decode()
    if not path.endswith(".py"):
        return text.splitlines()
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:] or [ast.Pass()]
    return ast.unparse(tree).splitlines()


def code_change(old: str, new: str) -> list[str]:
    """Return what differs between the package's code at two commits: each changed module's diff,
    without comments, docstrings, and line numbers.

    Editing a docstring leaves it as it was, and so does merging the release branch into a pull
    request, unless the merge edits lines next to the change.
    """
    names = git("diff", "--name-only", "--no-renames", old, new, "--", "src/andrey").decode()
    out = []
    for path in names.splitlines():
        diff = list(difflib.unified_diff(_code(old, path), _code(new, path), lineterm=""))[2:]
        out += [path, *(line for line in diff if not line.startswith("@@"))] if diff else []
    return out


def check(record: dict[str, Any], base: str, head: str) -> list[str]:
    """Return each reason the record does not support the change from ``base`` to ``head``."""
    problems = []
    if (found := verdict(record)[0]) != record["verdict"]:
        problems.append(f"the errors give the verdict {found!r}, not {record['verdict']!r}")
    wanted = [setting.name for setting in settings(record["method"])]
    if list(record["settings"]) != wanted or record["seeds"] != [SEEDS.start, SEEDS.stop]:
        problems.append("the settings or seeds are not the ones of this version of the command")
    for name, cell in record["settings"].items():
        if {len(cell["old_errors"]), len(cell["new_errors"])} != {len(SEEDS)}:
            problems.append(f"{name} does not have one error per seed and build")
    fork = git("merge-base", base, head).decode().strip()
    if code_change(record["old"], record["new"]) != code_change(fork, head):
        problems.append("the code changed after the run: run the command again")
    if found not in PASSING:
        problems.append(f"the verdict is {found!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("method", nargs="?", help="the method, named as in the quality gate")
    ap.add_argument("--old", help="the commit to compare with")
    ap.add_argument("--new", default="HEAD", help="the commit with the change (default: HEAD)")
    ap.add_argument("--jobs", type=int, default=usable_cpus(), help="fits at a time (default: all)")
    ap.add_argument("-o", "--out", type=Path, help="write the record to this file")
    ap.add_argument("--check", type=Path, metavar="RECORD", help="check a record; fits nothing")
    ap.add_argument("--base", help="with --check, the branch the change goes into")
    ap.add_argument("--head", default="HEAD", help="with --check, the change (default: HEAD)")
    ap.add_argument("--fit-side", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.check:
        if not args.base:
            ap.error("--check needs --base")
        record = json.loads(args.check.read_text())
        problems = check(record, args.base, args.head)
        print("\n".join([*verdict(record)[1], *(f"FAILED: {line}" for line in problems)]))
        print("failed" if problems else "passed")
        return 1 if problems else 0
    if args.method not in qg.SUPPORTED:
        ap.error(f"name one method of {list(qg.SUPPORTED)}")
    if args.fit_side:
        fit_side(args.method, args.jobs, args.fit_side)
        return 0
    if not args.old or not args.out:
        ap.error("a comparison needs --old and -o")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = compare(args.method, args.old, args.new, args.jobs)
    args.out.write_text(qg._dumps(record) + "\n")
    print("\n".join(verdict(record)[1]))
    print(f"{args.method}: {record['verdict']}; the record is {args.out}")
    return 0 if record["verdict"] in PASSING else 1


if __name__ == "__main__":
    sys.exit(main())
