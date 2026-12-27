"""Show what a change to an existing method does to its results: equal, fewer errors, or more.

    uv run python -m qa.method_change BOSS --old origin/release/<x.y.z> -o record.json
    uv run python -m qa.method_change --check origin/release/<x.y.z>

The first command fits one method on the commit where the checked-out branch leaves ``--old`` and on
the checked-out one, on the same datasets, and records the errors. The second checks each record in
``qa/method_changes/`` that the checked-out commit adds to the branch or changes, and fits nothing.
``qa/README.md`` (Changes to a method) has the settings, the errors, the rule, and what a record
cannot show.

Each step of :func:`compare` runs in processes that import the package of one commit. The old one
chooses the settings and arguments and scores both sides, so a change to a metric or an orientation
rule cannot favor the build that makes it.
"""

from __future__ import annotations

import argparse
import builtins
import functools
import inspect
import json
import multiprocessing
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

import andrey
from andrey import GraphStructure, Knowledge, TemporalStructure, data, metrics
from andrey.core import ARROW, NULL, TAIL
from andrey.core.backend import usable_cpus
from andrey.core.knowledge import Constraints, resolve
from andrey.core.orient import meek
from andrey.data import missingness
from andrey.data.latent import causal_digraph, marginal, observed_ancestors, pag_projection
from andrey.spec import REGISTRY, MethodSpec, get_spec
from qa import datasets as qd
from qa import identity, release_identity
from qa import quality_gate as qg

ROOT = Path(__file__).resolve().parents[1]
#: The seeds of every setting's datasets.
SEEDS = range(1000, 1400)
#: Divided by the number of settings and by the two directions, the level of each test.
LEVEL = 0.05
#: The most errors a record may state: every endpoint mark of the settings' largest graph.
MAX_ERRORS = 60 * 59
#: The gate's datasets whose graph no seed generates: a published network, and measured data.
FIXED = ("asia", "sachs")
#: The targets whose methods' own call takes the options and knowledge of :func:`settings`.
GRAPH_TARGETS = ("cpdag", "dag", "pag", "projection")
#: The targets whose estimate is no graph but coefficients, arrays of links, or lists of variables.
OTHER_TARGETS = ("cross_links", "lagged_edges", "regimes", "targets")
#: The errors that are not a method's answer to a dataset, which stop the run.
NOT_THE_METHODS = (ImportError, MemoryError, TypeError, AttributeError, NameError)

#: The kinds of background knowledge, each made from the true graph and named for the part it sets.
#: A kind's position seeds its draws, so a new one goes last.
KNOWLEDGE = ("required", "forbidden", "allowed", "allowed-wide", "tiers", "tiers-half")
#: The share of the true edges in ``required``, and of the other ordered pairs in ``forbidden``.
REQUIRED_SHARE, FORBIDDEN_SHARE = 0.3, 0.1
N_TIERS = 3
#: The mean degree of the denser graphs; the regimes' own is 2.
DENSE = 4.0
MISSING_RATE = 0.1
N_STARTS = 4
#: The arguments that make a method return the graph the gate scores.
ARGUMENTS: dict[str, dict[str, Any]] = {"MMPC": {"structure": "cpdag"}}

PASSING = ("equal", "fewer errors")
SETTING_FIELDS = {"changed", "old_errors", "new_errors"}
RECORD_FIELDS = {"method", "old", "new", "seeds", "machine", "settings", "verdict"}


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
    """Return the settings of ``method``, the same for every change to it."""
    cells = [i for i in qg.CHECKS[method].datasets if qd.IDS[i][0] not in FIXED]
    spec = spec_of(method)
    if spec is None:
        return tuple(Setting(cell) for cell in cells)
    uses = ["plain", *(use for use in KNOWLEDGE if use.split("-")[0] in spec.knowledge)]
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


def sample(setting: Setting, seed: int) -> qd.Dataset:
    """Return the dataset of ``setting`` at ``seed``; raise ``ValueError`` when its generator has
    none, such as for a graph with too few nodes to hide."""
    regime, config = qd.IDS[setting.dataset]
    size = qd.DATASETS[regime].info.configs[config]
    if setting.use == "categorical":
        drawn = data.sample_discrete(d=size["d"], n=size["n"], seed=seed)
        return qd.Dataset(np.asarray(drawn.data), drawn.graph, seed=seed)
    if setting.use == "dense":
        kwargs = qd.regime_kwargs(regime, size["d"], size["n"], seed)
        drawn = data.sample_scm(**{**kwargs, "density": DENSE})
        return qd.Dataset(drawn.data, drawn.graph, seed=seed)
    (dataset,) = qd.DATASETS[regime].build(**size, seeds=range(seed, seed + 1))
    if dataset.seed != seed:
        raise ValueError(f"{setting.dataset} skips seed {seed}")
    if setting.use == "missing":
        x = np.asarray(dataset.data)
        mask = missingness.generate(x, missingness.mcar(MISSING_RATE), seed=seed).mask
        dataset = replace(dataset, data=np.where(mask, np.nan, x))
    return dataset


def arguments(method: str, setting: Setting, dataset: qd.Dataset) -> dict[str, Any]:
    """Return the arguments of the method's call on ``dataset``, as built-in types."""
    out = dict(ARGUMENTS.get(method, {}))
    if setting.use == "categorical":
        out["categorical"] = list(range(dataset.data.shape[1]))
    if setting.use == "missing":
        (option,) = (p for p in spec_of(method).params if p.name == "missing")
        out["missing"] = option.choices[0]
    if setting.use == "n_starts":
        out["n_starts"] = N_STARTS
    if setting.use in KNOWLEDGE:
        truth, target = dataset.truth, qg.CHECKS[method].target
        if target != "cpdag":  # a graph over the observed variables
            truth = marginal(truth, "mag") if target == "pag" else qg.target_truth(truth, target)
        part = setting.use.split("-")[0]
        out["knowledge"] = {part: knowledge(setting.use, truth, dataset.seed)}
    return out


def knowledge(use: str, truth: GraphStructure, seed: int) -> list:
    """Return true background knowledge of the kind ``use`` about ``truth``, a DAG or a MAG.

    ``allowed`` lists the adjacent pairs, ``allowed-wide`` as many others too, ``tiers`` the groups
    of a causal order, and ``tiers-half`` those groups of a random half of the variables.
    """
    rng = np.random.default_rng([seed, KNOWLEDGE.index(use)])
    marks = truth.to_numpy()
    directed = (marks == TAIL) & (marks.T == ARROW)

    def some(mask: np.ndarray, count: int) -> list[list[int]]:
        pairs = np.argwhere(mask)
        return pairs[np.sort(rng.permutation(len(pairs))[:count])].tolist()

    if use in ("tiers", "tiers-half"):
        order: list[int] = []
        while len(order) < len(marks):  # the nodes whose causes are all placed, by column
            left = np.setdiff1d(np.arange(len(marks)), order)
            order += left[~directed[np.ix_(left, left)].any(axis=0)].tolist()
        if use == "tiers-half":
            kept = rng.permutation(len(order))[: len(order) // 2]
            order = [node for node in order if node in kept]
        return [tier.tolist() for tier in np.array_split(order, N_TIERS)]
    if use == "required":
        return some(directed, max(1, round(REQUIRED_SHARE * directed.sum())))
    if use == "forbidden":  # of ``a <-> b`` one order at most, since both deny the adjacency
        bidirected = np.triu((marks == ARROW) & (marks.T == ARROW))
        others = ~directed & ~bidirected & ~np.eye(len(marks), dtype=bool)
        return some(others, round(FORBIDDEN_SHARE * others.sum()))
    adjacent, apart = np.triu(marks != NULL, 1), np.triu(marks == NULL, 1)
    wide = some(apart, adjacent.sum()) if use == "allowed-wide" else []
    return [*np.argwhere(adjacent).tolist(), *wide]


def known_class(dag: GraphStructure, constraints: Constraints) -> GraphStructure:
    """Return the equivalence class of ``dag`` with the edges the knowledge decides, directed as
    ``dag`` has them, and those that follow: its MPDAG, when ``dag`` meets the knowledge."""
    own, marks = dag.to_numpy(), metrics.to_cpdag(dag).to_numpy().copy()
    decided = constraints.decided() | constraints.decided().T
    marks[decided] = own[decided]
    return GraphStructure.from_numpy(meek(marks, rule4=True), kind="cpdag")


def error(estimate: Any, dataset: qd.Dataset, target: qg.Target, given: Knowledge | None) -> int:
    """Return the errors of an estimate: without knowledge the gate's, and with the knowledge
    ``given`` the endpoint marks that differ from what the data and the knowledge determine."""
    truth, d = dataset.truth, dataset.data.shape[1]
    known = resolve(given, d, None, method="the comparison") if given else None
    if known is None:  # no knowledge, or a drawn list that is empty
        return int(qg.errors(estimate, qg.scored_truth(dataset, target), target))
    if target == "cpdag":
        truth = known_class(truth, known)
        estimate = known_class(estimate, known) if estimate.kind == "dag" else estimate
    elif target == "pag":
        dag = causal_digraph(truth)
        ancestors = observed_ancestors(dag, range(d))
        truth = pag_projection(dag, range(d), ancestors, constraints=known)
    else:
        truth = qg.target_truth(truth, target)
    return int(metrics.shd(estimate, truth, endpoint_aware=True))


# ==================================================================================================
# The comparison
# ==================================================================================================


def plan(method: str, setting: Setting, seed: int) -> tuple[Setting, int, str | None, dict]:
    """Return the setting and seed, the digest of their dataset, ``None`` when there is none, and
    the arguments of the call."""
    try:
        dataset = sample(setting, seed)
    except ValueError:
        return setting, seed, None, {}
    return setting, seed, identity.dataset_digest(dataset), arguments(method, setting, dataset)


def fit(
    method: str, setting: Setting, seed: int, digest: str | None, planned: dict[str, Any]
) -> tuple[Any, dict[str, str]]:
    """Return the estimate of a planned dataset as arrays, or the name of the error the fit raised,
    and the digests of the method's output and of its parts."""
    if digest is None:
        return None, {}
    dataset = sample(setting, seed)
    if identity.dataset_digest(dataset) != digest:
        raise RuntimeError(f"the builds generate different data: {setting.name}, seed {seed}")
    call = identity.FITS[method].call if spec_of(method) else qg.CHECKS[method].fit
    given = {k: Knowledge(**v) if k == "knowledge" else v for k, v in planned.items()}
    try:
        inspect.signature(call).bind(dataset.data, **given)
    except TypeError:  # this build does not take an argument that the old one takes
        return "TypeError", {}
    try:
        with andrey.config(backend="numpy", n_jobs=1), threadpool_limits(limits=1):
            result = call(dataset.data, **given)
    except NOT_THE_METHODS:
        raise
    except Exception as failure:  # the record names it, and the rule counts it
        return type(failure).__name__, {}
    if not hasattr(result, "structure"):  # the gate's call returned only what the gate scores
        return to_arrays(result), {}
    parts = {"output": identity.digest(result), **identity.parts(result)}
    return to_arrays(result.structure), parts


def score(
    method: str, setting: Setting, seed: int, digest: str | None, planned: dict, *fits: tuple
) -> tuple[str, list[int | str | None], list[str]]:
    """Return the setting's name, each side's errors or the name of the error its fit raised, and
    the parts of the output that differ."""
    if digest is None:
        return setting.name, [None, None], []
    dataset, target = sample(setting, seed), qg.CHECKS[method].target
    given = Knowledge(**planned["knowledge"]) if "knowledge" in planned else None
    found = [from_arrays(estimate) for estimate, _ in fits]
    errors = [e if isinstance(e, str) else error(e, dataset, target, given) for e in found]
    old, new = (
        {**dict.fromkeys(("output", "estimate"), identity.digest(estimate)), **parts}
        for estimate, parts in fits
    )
    return setting.name, errors, [p for p in old | new if old.get(p) != new.get(p)]


def to_arrays(estimate: Any) -> Any:
    """Return ``estimate`` without the package's classes, whose fields may differ between builds:
    a graph as its marks, kind, and node types, and the graphs of a time series as their links."""
    if isinstance(estimate, GraphStructure):
        node_types = estimate.node_types
        return {"M": estimate.to_numpy(), "kind": estimate.kind, "node_types": node_types}
    if isinstance(estimate, TemporalStructure):
        return {"links": qg.links_from_temporal(estimate)}
    return estimate


def from_arrays(estimate: Any) -> Any:
    """Return the estimate that :func:`to_arrays` was given, in the imported package's classes."""
    if not isinstance(estimate, dict):
        return estimate
    if "links" in estimate:
        return qg.temporal_from_links(estimate["links"])
    return GraphStructure.from_numpy(**estimate)


def step(name: str, method: str, folder: str, jobs: str) -> None:
    """Write :func:`plan` (``plan``), :func:`fit` (``old`` and ``new``), or :func:`score`
    (``score``) of every setting and seed to ``folder``, with the package this process imports."""
    # An editable install of another tree must not stand in for the exported package.
    if not Path(andrey.__file__).is_relative_to(os.environ["PYTHONPATH"]):
        raise RuntimeError(f"imported {andrey.__file__}")
    done = {file.stem: pickle.loads(file.read_bytes()) for file in Path(folder).glob("*.pickle")}
    if name == "plan":
        call, tasks = plan, [(method, s, seed) for s in settings(method) for seed in SEEDS]
    elif name == "score":
        rows = zip(done["plan"], done["old"], done["new"])
        call, tasks = score, [(method, *planned, old, new) for planned, old, new in rows]
    else:
        call, tasks = fit, [(method, *planned) for planned in done["plan"]]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(int(jobs), mp_context=context) as pool:
        rows = list(pool.map(call, *zip(*tasks)))
    Path(folder, f"{name}.pickle").write_bytes(pickle.dumps(rows))


def run_step(name: str, method: str, package: Path, folder: Path, jobs: int) -> None:
    """Run :func:`step` in a process that imports the package under ``package``."""
    code = "import sys; from qa.method_change import step; step(*sys.argv[1:])"
    command = [sys.executable, "-c", code, name, method, str(folder), str(jobs)]
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANDREY_")}
    env |= {"PYTHONPATH": str(package), "PYTHONHASHSEED": "0", "ANDREY_SEED": "0"}
    subprocess.run(command, cwd=ROOT, env=env, check=True)


def git(*args: str) -> bytes:
    """Return git's output in this repository; exit with git's message when it fails."""
    run = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True)
    if run.returncode:
        raise SystemExit(f"git {args[0]} failed: {run.stderr.decode().strip()}")
    return run.stdout


def compare(method: str, old: str, jobs: int) -> dict[str, Any]:
    """Fit the checked-out commit and the one where it leaves ``old``, and return the record."""
    new = release_identity.clean_commit(ROOT)
    commits = {"old": git("merge-base", old, new).decode().strip(), "new": new}
    start, folder = time.perf_counter(), Path(tempfile.mkdtemp(prefix="method-change-"))
    try:
        for side, name in commits.items():
            git("archive", "-o", str(folder / f"{side}.tar"), name, "src")
            shutil.unpack_archive(folder / f"{side}.tar", folder / side, filter="data")
        # The new build fits first, so one that cannot run the method fails at once.
        for name, side in (("plan", "old"), ("new", "new"), ("old", "old"), ("score", "old")):
            print(f"{name}: {method} with the package of {commits[side]}", flush=True)
            run_step(name, method, folder / side / "src", folder, jobs)
        rows = pickle.loads((folder / "score.pickle").read_bytes())
    except BaseException:
        if (folder / "old.pickle").exists():
            print(f"the fits are kept in {folder}", file=sys.stderr)
        else:
            shutil.rmtree(folder)
        raise
    shutil.rmtree(folder)
    cells: dict[str, Any] = {}
    for name, (old_error, new_error), parts in rows:  # each setting's seeds in order
        cell = cells.setdefault(name, {"changed": {}, "old_errors": [], "new_errors": []})
        cell["old_errors"].append(old_error)
        cell["new_errors"].append(new_error)
        for part in parts:
            cell["changed"][part] = cell["changed"].get(part, 0) + 1
    machine = release_identity.machine(identity.header({}, 0, 0, 1))
    machine |= {"jobs": jobs, "seconds": round(time.perf_counter() - start)}
    seeds = [SEEDS.start, SEEDS.stop]
    record = {"method": method, **commits, "seeds": seeds, "machine": machine, "settings": cells}
    return {**record, "verdict": verdict(record)[0]}


def sign_flip(differences: list[int]) -> tuple[float, float]:
    """Return the exact one-sided p-values of paired integer differences, for fewer and for more.

    The test assumes that, when a change has no effect on the errors, each difference is as likely
    to be a gain as a loss of the same size, so the sum of the positive ones is distributed as a sum
    over random signs. The p-values are the chances of a sum this small, and this large; both are 1
    when every pair is equal. A change that often gains one error and rarely loses many breaks the
    assumption and can pass, so the reader must look at the report's loss columns.
    """
    chances = np.ones(1)
    for size in (abs(d) for d in differences if d):
        chances = (np.pad(chances, (0, size)) + np.pad(chances, (size, 0))) / 2
    positive = sum(d for d in differences if d > 0)
    return float(chances[: positive + 1].sum()), float(chances[positive:].sum())


def judge(old: list, new: list, level: float) -> tuple[str, str]:
    """Return ``incomplete``, ``worse``, ``fewer``, or ``same`` for the errors of one setting, and
    its line of the report."""
    pairs = [(a, b) for a, b in zip(old, new) if isinstance(a, int) and isinstance(b, int)]
    differences = [b - a for a, b in pairs]
    fewer, more = sign_flip(differences)
    lost = any(isinstance(a, int) and isinstance(b, str) for a, b in zip(old, new))
    result = "worse" if lost or more <= level else "fewer" if fewer <= level else "same"
    result = result if pairs else "incomplete"
    means = [sum(side) / len(pairs) for side in zip(*pairs)] or [np.nan, np.nan]
    better, higher = sum(d < 0 for d in differences), sum(d > 0 for d in differences)
    failed = [sum(isinstance(e, str) for e in side) for side in (old, new)]
    names = sorted({e for e in old + new if isinstance(e, str)})
    line = f"{result:10s}  mean errors {means[0]:7.2f} -> {means[1]:7.2f}  fewer on {better:3d}, "
    line += f"more on {higher:3d} of {len(pairs):3d}, by {max([0, *differences]):3d} at most  "
    line += f"p {min(fewer, more):<7.2g}  failed {failed[0]} -> {failed[1]} {' '.join(names)}"
    return result, line + (f"  no dataset for {old.count(None)} seeds" if None in old else "")


def verdict(record: dict[str, Any]) -> tuple[str, list[str]]:
    """Return the verdict of a record, from its errors and changes alone, and the report's lines."""
    cells, results, lines = record["settings"], set(), []
    level = LEVEL / 2 / len(cells)
    noun = "outputs" if qg.CHECKS[record["method"]].target in OTHER_TARGETS else "graphs"
    totals = np.zeros((len(SEEDS), 2), dtype=int)
    for name, cell in cells.items():
        pairs = list(zip(cell["old_errors"], cell["new_errors"]))
        result, line = judge(*map(list, zip(*pairs)), level)
        results.add(result)
        lines.append(f"{name:36s} {cell['changed'].get('estimate', 0):3d} {noun} changed  {line}")
        totals += [p if all(isinstance(e, int) for e in p) else (0, 0) for p in pairs]
    overall, line = judge(*totals.T.tolist(), level)
    lines.append(f"{'the sum over the settings':56s}  {line.partition('  failed')[0]}")
    changed = {part for cell in cells.values() for part in cell["changed"]}
    if "incomplete" in results:
        return "incomplete", lines
    if not changed:
        return "equal", lines
    if "estimate" not in changed:
        return "graphs equal", [*lines, f"parts that differ: {sorted(changed - {'output'})}"]
    if "worse" in (*results, overall):
        return "worse", lines
    return "fewer errors" if "fewer" in results else "no fewer errors", lines


# ==================================================================================================
# The check of a record
# ==================================================================================================


def validate(record: Any) -> None:
    """Raise ``ValueError`` when the command cannot have written ``record``."""

    def need(holds: Any, what: str) -> None:
        if not holds:
            raise ValueError(what)

    def is_result(e: Any) -> bool:
        if isinstance(e, str):  # a failed fit; the errors in NOT_THE_METHODS stop the command
            kind = getattr(builtins, e, object)
            stops = isinstance(kind, type) and issubclass(kind, NOT_THE_METHODS)
            return e.isidentifier() and (e == "TypeError" or not stops)
        return e is None or (type(e) is int and 0 <= e <= MAX_ERRORS)

    need(isinstance(record, dict) and record.keys() == RECORD_FIELDS, "other fields")
    method, cells = record["method"], record["settings"]
    need(isinstance(method, str) and method in qg.CHECKS, "no check of the gate")
    for name in (record["old"], record["new"]):
        need(isinstance(name, str) and re.fullmatch("[0-9a-f]{40}", name), "no full commit name")
    need(record["seeds"] == [SEEDS.start, SEEDS.stop], "other seeds")
    need(isinstance(record["machine"], dict), "no machine")
    names = {setting.name for setting in settings(method)}
    need(isinstance(cells, dict) and cells.keys() == names, "other settings than the command's")
    for name, cell in cells.items():
        need(isinstance(cell, dict) and cell.keys() == SETTING_FIELDS, f"other fields in {name}")
        old, new, changed = cell["old_errors"], cell["new_errors"], cell["changed"]
        for side in (old, new):
            complete = isinstance(side, list) and len(side) == len(SEEDS)
            need(complete and all(map(is_result, side)), f"no valid result for some seed in {name}")
        same = sum(a == b and not isinstance(a, int) for a, b in zip(old, new))  # no dataset, or
        could, differ = len(SEEDS) - same, sum(a != b for a, b in zip(old, new))  # the same error
        need(
            [e is None for e in old] == [e is None for e in new]
            and isinstance(changed, dict)
            and all(type(count) is int and 0 < count <= could for count in changed.values())
            and max([0, *changed.values()]) == changed.get("output", 0)
            and differ <= changed.get("estimate", 0),
            f"errors and changes that contradict one another in {name}",
        )


def in_history(name: str, branch: str) -> bool:
    command = ["git", "-C", str(ROOT), "merge-base", "--is-ancestor", name, branch]
    return subprocess.run(command, capture_output=True).returncode == 0


def check(text: bytes, base: str, head: str) -> tuple[list[str], list[str]]:
    """Return the report of the record in ``text``, and each reason it does not support the change
    from ``base`` to ``head``."""
    try:
        validate(record := json.loads(text))
    except ValueError as why:
        return [], [f"this is not a record of the command: {why}"]
    (found, lines), problems = verdict(record), []
    if found != record["verdict"]:
        problems.append(f"the errors give the verdict {found!r}, not {record['verdict']!r}")
    if found not in PASSING:
        problems.append(f"the verdict is {found!r}")
    if not in_history(record["new"], head):
        problems.append("the new commit is not in the history of the change")
    else:
        if record["old"] != git("merge-base", record["new"], base).decode().strip():
            problems.append("the old commit is not the one where the change left the base")
        since = (head, "--not", record["new"], base, "--", "src/andrey")
        later = git("log", "--no-merges", "--full-history", "--format=%h", *since).decode().split()
        if later:
            problems.append(f"later commits change src/andrey: {', '.join(later)}")
    return [f"{record['method']}, {record['old']} -> {record['new']}", *lines], problems


def check_all(base: str, head: str) -> int:
    """Check each record that ``head`` adds or changes since it left ``base``, and return 1 when one
    does not pass."""
    span = ("--diff-filter=d", f"{base}...{head}", "--", ":(glob)qa/method_changes/**/*.json")
    names = [os.fsdecode(n) for n in git("diff", "-z", "--name-only", *span).split(b"\0") if n]
    print(f"{len(names)} records added or changed")
    failed = False
    for name in names:
        lines, problems = check(git("show", f"{head}:{name}"), base, head)
        print("", repr(name), *lines, *(f"FAILED: {why}" for why in problems), sep="\n")
        failed |= bool(problems)
    return int(failed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("method", nargs="?", help="the method, named as in the quality gate")
    ap.add_argument("--old", help="the commit to compare the checked-out one with")
    ap.add_argument("--jobs", type=int, default=usable_cpus(), help="fits at a time (default: all)")
    ap.add_argument("-o", "--out", type=Path, help="write the record to this file")
    ap.add_argument("--check", metavar="BASE", help="check the records added to BASE; fits nothing")
    ap.add_argument("--head", default="HEAD", help="with --check, the change (default: HEAD)")
    args = ap.parse_args(argv)
    if args.check:
        return check_all(args.check, args.head)
    if args.method not in qg.CHECKS:
        ap.error(f"name one check of the gate: {list(qg.CHECKS)}")
    if not args.old or not args.out:
        ap.error("a comparison needs --old and -o")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = compare(args.method, args.old, args.jobs)
    args.out.write_text(qg._dumps(record) + "\n")
    print("\n".join(verdict(record)[1]))
    print(f"{args.method}: {record['verdict']}; the record is {args.out}")
    return 0 if record["verdict"] in PASSING else 1


if __name__ == "__main__":
    sys.exit(main())
