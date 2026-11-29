#!/usr/bin/env python
"""Benchmark LGES on CPU: its variants beside GES, BOSS, and PC, and against its authors' code.

The data are the simulation of Ejaz and Bareinboim (2025, Section 5.1 and Appendix D.1), drawn with
the authors' generator, unmodified (``andrey_bench/adapters/ejaz_lges.py``): Erdos-Renyi DAGs from
sempler's ``dag_avg_deg`` at an average degree of 1, 2, or 3 (the released code's reading of the
paper's ER1 to ER3), the columns in a random order, linear-Gaussian data, weights in
``[-2, -0.5] U [0.5, 2]``, and noise variances from ``U(0.1, 0.5)``. :data:`CELLS` holds the 19
settings the paper ran, ``(variables, degree, rows)``: 10,000 rows at 10, 20, 50, 100, and 150
variables and each degree, then 1,000 rows at degree 2 and 10, 25, 50, and 100 variables. Seeds
300 to 319 draw the datasets of a setting; ``--first-seed 320`` draws fresh ones.

The arms, on one dataset back to back in one process, in an order reversed on odd seeds, each fit
in a child process under a wall cap (a fit past it is a ``timeout``, an exception an ``error``,
and neither is scored as a graph). Andrey's, after one unrecorded warm-up of each facade:

- ``lges_<schedule>_<insertion>``: ``andrey.lges`` with the schedule ``lges`` (the paper's
  Algorithm 1) or ``lges0_released`` (the released code's phase order) and the insertion ``safe``
  or ``conservative``, at the paper's score, the standard BIC;
- ``pos_<schedule>_<insertion>``: the same four under ``tie_break="position"``, which breaks the
  ties of the search by the position of a column as the authors' code does, so each returns its
  reference arm's graph;
- ``ges_bic`` (``ges`` at ``ebic_gamma=0.0``, the paper's GES score), ``ges`` and ``boss`` at their
  defaults (the extended BIC), and ``pc`` at its defaults (Fisher's z at 0.05).

The reference arms run the authors' code in its own environment (``benchmarks/start_lges.sh``,
``ANDREY_BENCH_LGES_PYTHON``): ``ref0_<insertion>``, the released code as the paper's experiment
script calls it, and ``ref1_<insertion>``, the paper's Algorithm 1 over the authors' step functions.
A reference fit has the cap too, and 3,600 s at 150 variables. By default a reference arm runs
where the paper's runs did and the time allows: ``ref0`` on the first 10 seeds at 100 and 150
variables, ``ref1`` on all seeds up to 100 variables and on the first 10 at 150. At 150
variables, degree 3, and 10,000 rows, the reference arms stop for the rest of the setting when
three of their fits reach the cap before any finishes.

Every graph is scored with the authors' metrics (``cpdag_shd`` and ``compute_f1`` on the CPDAGs,
and the empty graph's SHD). One JSON line per fit goes to ``<out>/records.jsonl``, the graphs to
``<out>/data/p<p>_d<d>_n<n>_s<seed>/est_<arm>.npy`` beside the data, and ``--summarize`` prints the
tables from them without fitting: the mean SHD of each arm per setting, the position arms beside
their reference arms (datasets with the same graph), and ConservativeInsert beside SafeInsert.

    ANDREY_BENCH_LGES=<checkout of start_lges.sh> ANDREY_BENCH_LGES_PYTHON=<its interpreter> \\
        uv run python benchmarks/lges_cpu.py --out outputs/lges

The time is the wall time of one fit on one core, with one BLAS thread.
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from andrey_bench import rundir
from andrey_bench.adapters import ejaz_lges

#: The paper's settings ``(variables, degree, rows)``.
CELLS: tuple[tuple[int, int, int], ...] = (
    *((p, d, 10_000) for d in (1, 2, 3) for p in (10, 20, 50, 100, 150)),
    *((p, 2, 1_000) for p in (10, 25, 50, 100)),
)

#: Seeds of the datasets of a setting, and how many of them.
FIRST_SEED, SEEDS = 300, 20

#: The Andrey arms: name, tie-break rule, facade, and keyword arguments. ``ebic_gamma=0.0`` is the
#: paper's standard BIC.
ANDREY_ARMS: list[tuple[str, str, str, dict]] = [
    (
        f"{prefix}_{schedule}_{insertion}",
        tie,
        "lges",
        {"schedule": schedule, "insertion": insertion, "ebic_gamma": 0.0},
    )
    for prefix, tie in (("lges", "rank"), ("pos", "position"))
    for schedule in ("lges", "lges0_released")
    for insertion in ("safe", "conservative")
] + [
    ("ges_bic", "rank", "ges", {"ebic_gamma": 0.0}),
    ("ges", "rank", "ges", {}),
    ("boss", "rank", "boss", {}),
    ("pc", "rank", "pc", {}),
]

#: The reference arms, and for each position arm the reference arm it must equal.
REFERENCE_ARMS = tuple(ejaz_lges.ARMS)
MATCH = {
    "pos_lges_safe": "ref1_safe",
    "pos_lges_conservative": "ref1_conservative",
    "pos_lges0_released_safe": "ref0_safe",
    "pos_lges0_released_conservative": "ref0_conservative",
}

#: Seeds a reference schedule runs at a size (the first ones of a run), and the cap past 150 variables.
REFERENCE_SEEDS = {100: {"ref0": 10}, 150: {"ref0": 10, "ref1": 10}}
LARGE_REFERENCE_CAP_S = 3600.0
STOP_CELLS = {(150, 3, 10_000)}
STOP_AFTER = 3

#: Smallest run that touches every arm: one setting, one seed.
SMOKE = {"cells": ["10:1:10000"], "seeds": 1, "cap_wall_s": 600.0}

RECORDS = "records.jsonl"
LGES_ENV, LGES_PYTHON_ENV = ejaz_lges.CODE_ENV, "ANDREY_BENCH_LGES_PYTHON"


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def to_authors(marks: np.ndarray) -> tuple[np.ndarray, int]:
    """The CPDAG in the authors' 0/1 format, and the number of bidirected conflict edges.

    ``A[i, j] = 1`` with ``A[j, i] = 0`` is ``i -> j`` and both 1 is ``i -- j``; a bidirected
    conflict edge counts as ``i -- j``.
    """
    from andrey.core import ARROW, TAIL

    adjacent = (marks != 0) | (marks.T != 0)
    bidirected = (marks == ARROW) & (marks.T == ARROW)
    directed = ((marks == TAIL) & ((marks.T == ARROW) | (marks.T == TAIL))) | bidirected
    return (directed & adjacent).astype(np.int8), int(bidirected.sum() // 2)


def stop_state(records: list[dict]) -> tuple[collections.Counter, set[tuple]]:
    """The reference timeouts per setting and the settings where a reference fit finished."""
    reference = [r for r in records if r["arm"] in REFERENCE_ARMS]
    timeouts = collections.Counter(
        (r["p"], r["d"], r["n"]) for r in reference if r["status"] == "timeout"
    )
    return timeouts, {(r["p"], r["d"], r["n"]) for r in reference if r["status"] == "ok"}


def _child(conn, X, tie: str, facade: str, kwargs: dict) -> None:
    import warnings

    from threadpoolctl import threadpool_limits

    import andrey

    warnings.simplefilter("ignore")
    try:
        with threadpool_limits(1), andrey.config(tie_break=tie, n_jobs=1):
            start = time.perf_counter()
            output = getattr(andrey, facade)(X, **kwargs)
            seconds = time.perf_counter() - start
        conn.send(("ok", seconds, *to_authors(output.structure.to_numpy())))
    except Exception as error:  # recorded, never scored as a graph
        conn.send(("error", None, None, repr(error)))
    conn.close()


def run_andrey(cap: float, X, tie: str, facade: str, kwargs: dict) -> tuple:
    """Fit in a forked child, which the wall cap kills: ``(status, seconds, graph, bidirected)``."""
    ctx = mp.get_context("fork")
    receive, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, X, tie, facade, kwargs))
    proc.start()
    send.close()
    if receive.poll(cap):
        try:
            result = receive.recv()
        except EOFError:
            result = ("error", None, None, f"child exited with code {proc.exitcode}")
    else:
        proc.kill()
        result = ("timeout", None, None, f"over {cap:g} s")
    proc.join()
    return result


def worker(*args: str, cap: float | None = None) -> None:
    """Run a command of ``ejaz_lges.py`` in the authors' environment, on one thread."""
    env = {
        **os.environ,
        **{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    command = [os.environ[LGES_PYTHON_ENV], ejaz_lges.__file__, *args]
    subprocess.run(command, check=True, timeout=cap, env=env, capture_output=True, text=True)


def _read(out: Path) -> list[dict]:
    path = out / RECORDS
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def dataset_dir(out: Path, p: int, d: int, n: int, seed: int) -> Path:
    return out / "data" / f"p{p}_d{d:g}_n{n}_s{seed}"


def parse_cell(text: str) -> tuple[int, int, int]:
    """The setting ``"p:d:n"`` names."""
    p, d, n = (int(v) for v in text.split(":"))
    return p, d, n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="LGES, Andrey against its authors' code, CPU")
    ap.add_argument("--out", required=True, help="output directory, created if absent")
    ap.add_argument(
        "--cells", nargs="+", default=None, help="settings as p:d:n (default: the paper's 19)"
    )
    ap.add_argument("--seeds", type=int, default=SEEDS, help=f"datasets per setting ({SEEDS})")
    ap.add_argument(
        "--first-seed", type=int, default=FIRST_SEED, help=f"the first seed ({FIRST_SEED})"
    )
    ap.add_argument("--arms", default="andrey,reference", help="andrey, reference, or both")
    ap.add_argument("--cap-wall-s", type=float, default=1800.0, help="wall cap per fit, seconds")
    ap.add_argument(
        "--part", type=int, default=0, help="run every --parts-th dataset from this one"
    )
    ap.add_argument("--parts", type=int, default=1, help="parts the datasets are split into")
    ap.add_argument("--machine-id", default=socket.gethostname(), help="machine id on every record")
    ap.add_argument("--smoke", action="store_true", help="one setting, one seed, and a 600 s cap")
    ap.add_argument("--resume", action="store_true", help="skip the fits already in --out")
    ap.add_argument("--summarize", action="store_true", help="fit nothing: print the tables")
    args = ap.parse_args(argv)
    if args.smoke:
        vars(args).update(SMOKE)
    out = Path(args.out)
    if args.summarize:
        return summarize(out)
    cells = [parse_cell(c) for c in args.cells] if args.cells else list(CELLS)
    groups = set(args.arms.split(","))
    if groups - {"andrey", "reference"}:
        ap.error("--arms takes andrey, reference, or both")
    for var in (LGES_ENV, LGES_PYTHON_ENV):
        if var not in os.environ:
            ap.error(f"${var} is unset: run benchmarks/start_lges.sh and export what it prints")
    if (out / RECORDS).exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run; pass --resume to continue it")
    out.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "driver": Path(__file__).name,
        "cells": [list(c) for c in cells],
        "arms": sorted(groups),
        "andrey_arms": [[a[0], a[1], a[2], a[3]] for a in ANDREY_ARMS],
        "reference_arms": list(REFERENCE_ARMS),
        "seeds": args.seeds,
        "first_seed": args.first_seed,
        "cap_wall_s": args.cap_wall_s,
        "large_reference_cap_s": LARGE_REFERENCE_CAP_S,
        "machine_id": args.machine_id,
        "lges_commit": ejaz_lges.verify_checkout(os.environ[LGES_ENV]),
    }
    meta_path = out / "run_meta.json"
    if args.resume and meta_path.exists() and json.loads(meta_path.read_text()) != run_meta:
        raise SystemExit(f"--resume: {meta_path} differs from these flags; pass the first run's")
    meta_path.write_text(json.dumps(run_meta, indent=2))
    prov = rundir.provenance_once(
        out,
        timestamp=datetime.now(timezone.utc).isoformat(),
        extra_venvs={"lges": Path(os.environ[LGES_PYTHON_ENV]).absolute().parent.parent},
    )
    _log(f"=== LGES, Andrey and the authors' code -> {out} ===")
    for name, value in run_meta.items():
        if name != "andrey_arms":
            _log(f"{name:20s}: {value}")
    _log(f"{'git_sha':20s}: {prov['git_sha']}")

    import warnings

    import andrey

    warnings.simplefilter("ignore")
    warm = np.random.default_rng(0).standard_normal((300, 6))
    warm[:, 2] += warm[:, 0] + warm[:, 1]
    for facade in ("lges", "ges", "boss", "pc"):  # one unrecorded warm-up of each facade
        getattr(andrey, facade)(warm)

    records = _read(out)
    done = {(r["p"], r["d"], r["n"], r["seed"], r["arm"]) for r in records}
    host, cpu = args.machine_id, _cpu_model()
    units = [(c, args.first_seed + i) for c in cells for i in range(args.seeds)]
    started = time.perf_counter()
    timeouts, finished = stop_state(records)
    with (out / RECORDS).open("a") as sink:
        for (p, d, n), seed in units[args.part :: args.parts]:
            folder = dataset_dir(out, p, d, n, seed)
            worker("generate", str(folder), str(p), str(d), str(n), str(seed))
            X = np.load(folder / "data.npy")
            first = seed - args.first_seed
            jobs: list[tuple[str, tuple]] = []
            if "andrey" in groups:
                jobs += [(a[0], a) for a in ANDREY_ARMS]
            if "reference" in groups:
                for arm in REFERENCE_ARMS:
                    limit = REFERENCE_SEEDS.get(p, {}).get(arm[:4])
                    if limit is None or first < limit:
                        jobs.append((arm, ()))
            reverse = seed % 2 == 1
            for arm, spec in jobs[::-1] if reverse else jobs:
                if (p, d, n, seed, arm) in done:
                    continue
                key = (p, d, n)
                if (
                    arm in REFERENCE_ARMS
                    and key in STOP_CELLS - finished
                    and timeouts.get(key, 0) >= STOP_AFTER
                ):
                    continue
                if arm in REFERENCE_ARMS:
                    cap = LARGE_REFERENCE_CAP_S if p >= 150 else args.cap_wall_s
                    result = folder / f"{arm}.json"
                    try:
                        worker("fit", str(folder), arm, str(result), cap=cap)
                        record = json.loads(result.read_text())
                    except subprocess.TimeoutExpired:
                        record = {"status": "timeout", "message": f"over {cap:g} s"}
                        timeouts[key] = timeouts.get(key, 0) + 1
                    except subprocess.CalledProcessError as error:
                        record = {"status": "error", "message": error.stderr[-300:]}
                    if record["status"] == "ok":
                        finished.add(key)  # a reference fit finished: the rule no longer applies
                else:
                    status, seconds, graph, extra = run_andrey(
                        args.cap_wall_s, X, spec[1], spec[2], spec[3]
                    )
                    record = {"status": status, "seconds": seconds}
                    if status == "ok":
                        np.save(folder / f"est_{arm}.npy", graph)
                        record["bidirected"] = extra
                    else:
                        record["message"] = extra
                record |= {
                    "p": p,
                    "d": d,
                    "n": n,
                    "seed": seed,
                    "arm": arm,
                    "machine_id": host,
                    "cpu": cpu,
                }
                sink.write(json.dumps(record) + "\n")
                sink.flush()
            worker("score", str(folder), str(folder / "score.json"))
            _log(
                f"p={p} d={d} n={n} seed {seed}: {len(jobs)} fits | elapsed {time.perf_counter() - started:.0f}s"
            )
    return summarize(out)


def _scores(out: Path, p: int, d: int, n: int, seed: int) -> dict:
    """The authors' metrics of a dataset's graphs, scored again when a graph is newer."""
    folder = dataset_dir(out, p, d, n, seed)
    path = folder / "score.json"
    stale = not path.exists() or any(
        f.stat().st_mtime > path.stat().st_mtime for f in folder.glob("est_*.npy")
    )
    if stale:
        worker("score", str(folder), str(path))
    return json.loads(path.read_text())


def _same(out: Path, p: int, d: int, n: int, seed: int, one: str, other: str) -> bool | None:
    folder = dataset_dir(out, p, d, n, seed)
    a, b = folder / f"est_{one}.npy", folder / f"est_{other}.npy"
    return bool(np.array_equal(np.load(a), np.load(b))) if a.exists() and b.exists() else None


def _boot(x) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean (10,000 resamples, a fixed generator)."""
    x = np.asarray(x, float)
    if not np.any(x):
        return 0.0, 0.0
    idx = np.random.default_rng(0).integers(0, len(x), size=(10_000, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def summarize(out: Path) -> int:
    """Print the tables from the records and graphs under ``out``."""
    records = _read(out)
    if not records:
        raise SystemExit(f"{out} holds no records")
    cells = sorted({(r["p"], r["d"], r["n"]) for r in records}, key=lambda c: (-c[2], c[1], c[0]))
    by = {(r["p"], r["d"], r["n"], r["seed"], r["arm"]): r for r in records}
    seeds = {
        c: sorted({r["seed"] for r in records if (r["p"], r["d"], r["n"]) == c}) for c in cells
    }
    shd = {}
    for (p, d, n), ss in seeds.items():
        for seed in ss:
            scored = _scores(out, p, d, n, seed)
            shd[(p, d, n, seed, "empty")] = scored["empty"]
            for arm, values in scored.items():
                if arm != "empty":
                    shd[(p, d, n, seed, arm)] = values["shd"]
    shown = ["lges_lges_conservative", "lges_lges_safe", "ges_bic", "ges", "boss", "pc"]
    _log(
        "\nMean SHD over the datasets of a setting (fits that finished); the empty graph's SHD is "
        "the number of true edges.\n"
    )
    _log(
        "| Variables | Degree | Rows | Datasets | Empty graph | LGES, conservative | LGES, safe | "
        "GES, standard BIC | GES | BOSS | PC |\n|" + "---|" * 11
    )
    for c in cells:
        row = [f"{np.mean([shd[(*c, s, 'empty')] for s in seeds[c]]):.1f}"]
        for arm in shown:
            values = [shd[(*c, s, arm)] for s in seeds[c] if (*c, s, arm) in shd]
            row.append(f"{np.mean(values):.1f}" if values else "-")
        _log(f"| {c[0]} | {c[1]} | {c[2]:,} | {len(seeds[c])} | " + " | ".join(row) + " |")
    _log(
        "\nThe authors' code beside Andrey: datasets where the reference arm finished, the graphs "
        "the position-tie arm and the reference arm share, and the median seconds of the reference "
        "and of Andrey's default arm (rank tie) at the same schedule and insertion.\n"
    )
    _log(
        "| Variables | Degree | Rows | Reference arm | Finished | Timeouts | Same graph as its position "
        "arm | Mean SHD, reference | Median s, reference | Median s, Andrey (rank tie) |\n|"
        + "---|"
        * 10
    )
    names = {v: k for k, v in MATCH.items()}
    for c in cells:
        for arm in REFERENCE_ARMS:
            mine = [by[(*c, s, arm)] for s in seeds[c] if (*c, s, arm) in by]
            ok = [r for r in mine if r["status"] == "ok"]
            if not mine:
                continue
            twin = [_same(out, *c, r["seed"], names[arm], arm) for r in ok]
            both = [t for t in twin if t is not None]
            ours = [
                by[(*c, r["seed"], names[arm].replace("pos_", "lges_"))]["seconds"]
                for r in ok
                if by.get((*c, r["seed"], names[arm].replace("pos_", "lges_")), {}).get("seconds")
            ]
            _log(
                f"| {c[0]} | {c[1]} | {c[2]:,} | {arm} | {len(ok)} of {len(mine)} | "
                f"{sum(r['status'] == 'timeout' for r in mine)} | {sum(both)} of {len(both)} | "
                f"{np.mean([shd[(*c, r['seed'], arm)] for r in ok]) if ok else float('nan'):.1f} | "
                f"{statistics.median(r['seconds'] for r in ok) if ok else float('nan'):.3g} | "
                f"{statistics.median(ours) if ours else float('nan'):.3g} |"
            )
    _log(
        "\nConservativeInsert beside SafeInsert at the paper's schedule: the mean difference of the "
        "SHD over the datasets of a setting, with its 95% bootstrap interval.\n"
    )
    _log("| Variables | Degree | Rows | Datasets | Difference [95% interval] |\n|" + "---|" * 5)
    for c in cells:
        diff = [
            shd[(*c, s, "lges_lges_conservative")] - shd[(*c, s, "lges_lges_safe")]
            for s in seeds[c]
            if (*c, s, "lges_lges_conservative") in shd and (*c, s, "lges_lges_safe") in shd
        ]
        if diff:
            lo, hi = _boot(diff)
            _log(
                f"| {c[0]} | {c[1]} | {c[2]:,} | {len(diff)} | {np.mean(diff):+.2f} [{lo:+.2f}, {hi:+.2f}] |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
