"""Show what a change to an existing method does to its results: equal, fewer errors, or more.

The command fits one method on two commits, on the datasets and options of :func:`settings`, which
are the same for every change to that method:

    uv run python -m qa.method_change BOSS --old origin/release/<x.y.z> -o record.json
    uv run python -m qa.method_change --check record.json --base origin/release/<x.y.z>

``src/`` of both commits is exported from git, and each side fits in processes of its own that
import its package. One process that imports the old build's package then scores both sides, so a
change to a metric or an orientation rule cannot favor the build that makes it. A fit is one worker
and one BLAS thread on the numpy backend, as in the quality gate.

**Settings.** The datasets are the generated ones of the method's gate check, at the gate's sizes,
from :data:`SEEDS`, which the gate does not use. Each is fitted without background knowledge and,
where the method's own call takes it, with each kind of :data:`KNOWLEDGE`, made from the true graph.
The larger size of the linear-Gaussian regime also has denser graphs, and the smaller one the
method's other ways in, where it has them: categorical columns, missing values, and ``n_starts``.
The other checks, such as those of time series and of data in environments, run the gate's own call.

**Errors.** Without knowledge, a fit's error is the gate's (:func:`qa.quality_gate.errors`). With
knowledge it is the endpoint-aware SHD to what the data and the knowledge determine: the MPDAG of
the true graph under the knowledge for a method scored as a CPDAG, so an edge rightly left
undirected is no error, the true DAG for one that identifies it, and the true MAG with hidden
variables.

**Rule.** When the hash of every output is equal (:func:`qa.identity.digest`), the verdict is
``equal`` and nothing is compared. When every graph is equal and other values differ, it is
``graphs equal`` and the record names the values. Otherwise D is the new error minus the old one on
each dataset, and an exact paired sign-flip test (:func:`sign_flip`) judges each setting at
:data:`LEVEL` divided by the number of settings, half of it per direction. The verdict is ``worse``
when some setting has more errors, or a dataset the old build fits and the new one does not;
``fewer errors`` when some setting has fewer and none is worse; and ``no fewer errors`` otherwise.
``equal`` and ``fewer errors`` pass. A fit that raises is recorded by the name of its error and is
never scored.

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
import difflib
import functools
import io
import json
import multiprocessing
import os
import pickle
import subprocess
import sys
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import andrey
from andrey import GraphStructure, Knowledge, data, metrics
from andrey.core import ARROW, NULL, TAIL
from andrey.core.backend import usable_cpus
from andrey.core.knowledge import mpdag, resolve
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
#: The gate's datasets that are not generated from a seed's own graph: a published network, and
#: measured data.
FIXED = ("asia", "sachs")
#: The gate checks without settings, and why.
REFUSED = {"J-PCMCI+": "its generator skips seeds, so a seed does not give one dataset"}
#: The targets whose methods' own call takes the options and knowledge of :func:`settings`.
GRAPH_TARGETS = ("cpdag", "dag", "pag", "projection")

#: The kinds of background knowledge, each made from the true graph, with the part it sets. A kind's
#: position seeds its draws, so a new one goes last.
KNOWLEDGE = {
    "required": "required",
    "forbidden": "forbidden",
    "allowed": "allowed",
    "allowed-wide": "allowed",
    "tiers": "tiers",
    "tiers-half": "tiers",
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
    """A dataset of the gate, by its id, and the way the method is used on it."""

    dataset: str
    use: str = "plain"

    @property
    def name(self) -> str:
        return f"{self.dataset} {self.use}"


def spec_of(method: str) -> MethodSpec | None:
    """Return the registry entry of a method that is fitted through its own public call, and
    ``None`` for a check that runs the gate's call."""
    call = identity.FITS[method].call if method in identity.FITS else None
    while isinstance(call, functools.partial):
        call = call.func
    name = getattr(call, "__name__", "")
    own = name in REGISTRY and qg.CHECKS[method].target in GRAPH_TARGETS
    return get_spec(name) if own else None


def settings(method: str) -> tuple[Setting, ...]:
    """Return the settings of ``method``, the same for every change to it; raise ``ValueError`` for
    a method of :data:`REFUSED`."""
    if method in REFUSED:
        raise ValueError(f"no settings for {method}: {REFUSED[method]}")
    cells = [i for i in qg.CHECKS[method].datasets if qd.IDS[i][0] not in FIXED]
    spec = spec_of(method)
    if spec is None:
        return tuple(Setting(cell) for cell in cells)
    uses = ["plain", *(use for use, part in KNOWLEDGE.items() if part in spec.knowledge)]
    out = [Setting(cell, use) for cell in cells for use in uses]
    if qd.IDS[cells[0]][0] == "linear_gauss_er":
        out.append(Setting(cells[-1], "dense"))
        others = {
            "categorical": "categorical" in spec.data_kinds,
            "missing": "missing" in spec.data_kinds,
            "n_starts": any(p.name == "n_starts" for p in spec.params),
        }
        out += [Setting(cells[0], use) for use, offered in others.items() if offered]
    return tuple(out)


def knowledge(use: str, truth: GraphStructure, seed: int) -> Knowledge:
    """Return true background knowledge of the kind ``use`` about ``truth``, a DAG or a MAG.

    ``required`` lists :data:`REQUIRED_SHARE` of the directed edges, ``forbidden``
    :data:`FORBIDDEN_SHARE` of the ordered pairs without one, ``allowed`` exactly the adjacent
    pairs, ``allowed-wide`` those and as many others, ``tiers`` :data:`N_TIERS` groups of a causal
    order, and ``tiers-half`` those groups of a random half of the variables.
    """
    rng = np.random.default_rng([seed, list(KNOWLEDGE).index(use)])
    marks = truth.to_numpy()
    directed = (marks == TAIL) & (marks.T == ARROW)

    def some(pairs: np.ndarray, count: int) -> list[tuple[int, int]]:
        kept = rng.permutation(len(pairs))[:count]
        return [(int(a), int(b)) for a, b in pairs[np.sort(kept)]]

    if KNOWLEDGE[use] == "tiers":
        order: list[int] = []
        while len(order) < len(marks):  # the nodes whose causes are all placed, by column
            left = np.setdiff1d(np.arange(len(marks)), order)
            order += left[~directed[np.ix_(left, left)].any(axis=0)].tolist()
        if use == "tiers-half":
            kept = rng.permutation(len(order))[: len(order) // 2]
            order = [node for node in order if node in kept]
        return Knowledge(tiers=[tier.tolist() for tier in np.array_split(order, N_TIERS)])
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
    regime, config = qd.IDS[setting.dataset]
    size = qd.DATASETS[regime].info.configs[config]
    if setting.use == "categorical":
        sample = data.sample_discrete(d=size["d"], n=size["n"], seed=seed)
        dataset = qd.Dataset(np.asarray(sample.data), sample.graph, seed=seed)
        arguments["categorical"] = list(range(size["d"]))
    elif setting.use == "dense":
        kwargs = qd.regime_kwargs(regime, size["d"], size["n"], seed)
        sample = data.sample_scm(**{**kwargs, "density": DENSE})
        dataset = qd.Dataset(sample.data, sample.graph, seed=seed)
    else:
        (dataset,) = qd.DATASETS[regime].build(**size, seeds=range(seed, seed + 1))
        if dataset.seed != seed:
            raise RuntimeError(f"{setting.dataset} has no dataset at seed {seed}")
    if setting.use == "missing":
        x = np.asarray(dataset.data)
        mask = missingness.generate(x, missingness.mcar(MISSING_RATE), seed=seed).mask
        dataset = replace(dataset, data=np.where(mask, np.nan, x))
        (option,) = (p for p in spec_of(method).params if p.name == "missing")
        arguments["missing"] = option.choices[0]
    if setting.use == "n_starts":
        arguments["n_starts"] = N_STARTS
    if setting.use in KNOWLEDGE:
        truth = finest(dataset.truth, qg.CHECKS[method].target)
        arguments["knowledge"] = knowledge(setting.use, truth, seed)
    return dataset, arguments


def determined(truth: GraphStructure, target: qg.Target, given: Knowledge) -> GraphStructure:
    """Return what the data and the knowledge ``given`` determine of ``truth``."""
    if target != "cpdag":
        return finest(truth, target)
    constraints = resolve(given, truth.n_nodes, None, method="the comparison")
    marks = mpdag(metrics.to_cpdag(truth).to_numpy(), constraints)
    return GraphStructure.from_numpy(marks, kind="cpdag")


def error(estimate: Any, dataset: qd.Dataset, target: qg.Target, given: Knowledge | None) -> int:
    """Return the errors of an estimate, fitted with the knowledge ``given`` or without any."""
    if given is None:
        return int(qg.errors(estimate, dataset, target))
    truth = determined(dataset.truth, target, given)
    return int(metrics.shd(estimate, truth, endpoint_aware=True))


# ==================================================================================================
# The fits of one side
# ==================================================================================================


def fit(method: str, setting: Setting, seed: int) -> dict[str, Any]:
    """Fit one dataset; return its digest, and the estimate, its hash, and its parts, or the name
    of the error the fit raised."""
    dataset, arguments = problem(method, setting, seed)
    out: dict[str, Any] = {"data": identity.dataset_digest(dataset)}
    call = identity.FITS[method].call if spec_of(method) else qg.CHECKS[method].fit
    try:
        with andrey.config(backend="numpy", n_jobs=1), threadpool_limits(limits=1):
            result = call(dataset.data, **arguments)
    except Exception as failure:  # the record names it, and the rule counts it
        name = type(failure).__name__
        return {**out, "failed": name, "hash": name, "graph_hash": name, "parts": {}}
    whole = identity.digest(result)
    # A gate call through a benchmark adapter returns what the gate scores, not a method's output.
    is_output = hasattr(result, "structure")
    return {
        **out,
        "estimate": getattr(result, "structure", result),
        "hash": whole,
        "graph_hash": identity.graph_digest(result) if is_output else whole,
        "parts": identity.parts(result) if is_output else {"estimate": whole},
    }


def fit_all(method: str, jobs: int) -> dict[tuple[str, int], dict[str, Any]]:
    """Fit every dataset of every setting on ``jobs`` processes, keyed by setting and seed."""
    tasks = [(setting, seed) for setting in settings(method) for seed in SEEDS]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(jobs, mp_context=context) as pool:
        futures = [pool.submit(fit, method, setting, seed) for setting, seed in tasks]
        return {(s.name, seed): f.result() for (s, seed), f in zip(tasks, futures)}


def fit_side(method: str, jobs: int, folder: Path) -> None:
    """Write the machine, the seconds, and the fits of the imported package to ``folder``."""
    start = time.perf_counter()
    rows = fit_all(method, jobs)
    seconds = round(time.perf_counter() - start)
    machine = release_identity.machine(identity.header({}, 0, 0, 1))
    (folder / "fits.pickle").write_bytes(pickle.dumps((machine, seconds, rows)))


# ==================================================================================================
# The comparison
# ==================================================================================================


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def commit(name: str) -> str:
    return git("rev-parse", "--verify", f"{name}^{{commit}}").decode().strip()


def run_step(step: str, method: str, package: Path, folder: Path, jobs: int) -> None:
    """Run ``step``, ``fit`` or ``score``, in a process that imports the package under
    ``package``."""
    command = [sys.executable, "-m", "qa.method_change", method, "--jobs", str(jobs)]
    env = {**os.environ, "PYTHONPATH": str(package)}
    subprocess.run([*command, f"--{step}", str(folder)], cwd=ROOT, env=env, check=True)


def compare(method: str, old: str, new: str, jobs: int) -> dict[str, Any]:
    """Fit both commits, score them with the old one's package, and return the record."""
    harness = release_identity.clean_commit(ROOT)
    old, new = commit(old), commit(new)
    with tempfile.TemporaryDirectory() as temporary:
        folder = Path(temporary)
        for side, name in (("old", old), ("new", new)):
            print(f"fitting {method} at {name} ({side})", flush=True)
            exported = io.BytesIO(git("archive", "--format=tar", name, "src"))
            with tarfile.open(fileobj=exported) as archive:
                archive.extractall(folder / side, filter="data")
            run_step("fit", method, folder / side / "src", folder / side, jobs)
        run_step("score", method, folder / "old" / "src", folder, jobs)
        scored = json.loads((folder / "scored.json").read_text())
    record = {
        "method": method,
        "old": old,
        "new": new,
        "harness": harness,
        "seeds": [SEEDS.start, SEEDS.stop],
        **scored,
    }
    return {**record, "verdict": verdict(record)[0]}


def score_sides(method: str, jobs: int, folder: Path) -> None:
    """Write the machine and each setting's part of the record to ``folder``, from the fits of both
    sides there."""
    machines, seconds, rows = zip(
        *(pickle.loads((folder / side / "fits.pickle").read_bytes()) for side in ("old", "new"))
    )
    if machines[0] != machines[1]:
        raise RuntimeError("the two sides ran on different machines or packages")
    scored = {
        "machine": {**machines[0], "jobs": jobs, "seconds": seconds},
        "settings": {s.name: judge_fits(method, s, *rows) for s in settings(method)},
    }
    (folder / "scored.json").write_text(json.dumps(scored))


def judge_fits(method: str, setting: Setting, old: dict, new: dict) -> dict[str, Any]:
    """Return a setting's part of the record: its digests, what changed, and every error.

    Raises
    ------
    RuntimeError
        If the two builds, or this process, generate different data for a seed.
    """
    pairs = [(old[setting.name, seed], new[setting.name, seed]) for seed in SEEDS]
    target = qg.CHECKS[method].target
    scored: tuple[list, list] = [], []
    for seed, pair in zip(SEEDS, pairs):
        dataset, arguments = problem(method, setting, seed)
        digest = identity.dataset_digest(dataset)
        if {row["data"] for row in pair} != {digest}:
            raise RuntimeError(f"the data of {setting.name} at seed {seed} differ between builds")
        for errors, row in zip(scored, pair):
            errors.append(
                row["failed"]
                if "failed" in row
                else error(row["estimate"], dataset, target, arguments.get("knowledge"))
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
    try:
        if code_change(record["old"], record["new"]) != code_change(fork, head):
            problems.append("the record compares other code: merge the base, run the command again")
    except subprocess.CalledProcessError:
        problems.append("a commit of the record is gone from the history: run the command again")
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
    ap.add_argument("--fit", type=Path, help=argparse.SUPPRESS)
    ap.add_argument("--score", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.check:
        if not args.base:
            ap.error("--check needs --base")
        record = json.loads(args.check.read_text())
        problems = check(record, args.base, args.head)
        print("\n".join([*verdict(record)[1], *(f"FAILED: {line}" for line in problems)]))
        print("failed" if problems else "passed")
        return 1 if problems else 0
    if args.method not in qg.CHECKS:
        ap.error(f"name one check of the gate: {list(qg.CHECKS)}")
    if args.method in REFUSED:
        ap.error(f"{args.method} is not covered: {REFUSED[args.method]}")
    if folder := args.fit or args.score:
        # An editable install of another tree must not stand in for the exported package.
        if not Path(andrey.__file__).is_relative_to(os.environ["PYTHONPATH"]):
            raise RuntimeError(f"imported {andrey.__file__}")
        (fit_side if args.fit else score_sides)(args.method, args.jobs, folder)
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
