#!/usr/bin/env python
"""Benchmark the GCM, wGCM, and PCM tests: level and power draws against the authors' R code.

Each cell draws one design of the papers (:func:`generate_conditional` and :func:`generate_pcm`),
``--draws`` times, and answers the query "x independent of y given z" with every arm of the cell on
the same rows; ``set.seed(draw)`` seeds the R code and ``seed=draw`` Andrey's test. Draw ``r`` of a
cell is ``numpy.random.default_rng([crc32(tag), r])``, with the tag the cell's (:data:`CELLS`), so a
cell reruns its draws and ``--first-draw`` takes fresh ones. A p-value below 0.05 rejects, so on a
null design the share rejected is the level and on an alternative the power.

- **GCM** (Shah and Peters, 2020, Section 5.2): the nulls (a) ``a = 2``, (b) ``a = 4``, (c)
  bivariate Z, and (e) multiplicative noise, and the alternatives of Figure 5, the same designs
  with ``0.2 X`` added to Y, at 200 and 400 rows (``g-*``); ``l-*`` are the level cells of two
  designs on fresh draws, and ``kl-*`` KCI's level on the nulls. Arms: ``gcm.test`` of
  GeneralisedCovarianceMeasure 0.2.0 with xgboost (``R_r_gcm``), Andrey's ``"gcm"`` (``a_gcm``), and
  Andrey's ``"kci"`` (``a_kci``).
- **wGCM** (Scheidegger, Hoerrmann, and Buehlmann, 2022, Section 3.1): the designs (1D),
  (10D.Add), and (10D.NonAdd) at 400 rows with ``(b1, b2) = (1/2, 1/2)``, with ``h_{c1,c2}(X)``
  added to Y for the power of Figures 4 to 6 (``w-*``), and the (10D.NonAdd) null. Arms:
  weightedGCM 0.1.2 ``wgcm.est`` and ``wgcm.fix`` with 7 weights (``R_r_est012``, ``R_r_fix012``),
  Andrey's ``"wgcm"`` with ``variant="est"`` (the default) and ``"fix"`` (``a_est``, ``a_fix``),
  and the GCM (``a_gcm``).
- **PCM** (Lundborg, Kim, Shah, and Samworth, 2024, Section 6): the additive designs of Section 6.1
  (null ``n61`` and alternatives ``a61_1`` to ``a61_3``, 250 to 1,000 rows) and the forest designs
  of Section 6.2 (``n62`` and ``a62_1`` to ``a62_3``, 10,000 rows). Arms: Andrey's ``"pcm"`` with
  each regression (``additive``, ``forest``, ``boosting``, ``linear``), its p-value from 6 sample
  splits (``<arm>:6``) and from the first (``<arm>:1``), and KCI. The PCM paper's code is the
  reference of ``regression_ci_agreement.py``.

One JSON line per draw goes to ``<out>/records.jsonl``, with each R call's seconds
(``R_<arm>_secs``) and the versions of R, the package, and xgboost the call loaded
(``R_versions``); a run stops when the package loaded is not the one named above.
``--summarize`` prints, per cell and arm, the share rejected and the median seconds, and for each
Andrey arm beside its R arm the paired difference of the shares, with its 95% bootstrap interval.
A PCM cell's ``<arm>:1`` is read from the same fit as ``<arm>:6``, so it has no time of its own.

    ANDREY_BENCH_RSCRIPT=Rscript ANDREY_BENCH_R_LIBS_GCM=<GCM library> \\
        ANDREY_BENCH_R_LIBS_WGCM=<wGCM library> \\
        uv run python benchmarks/regression_ci_draws.py --out outputs/ci-draws --cells g-a2-alt-200

``benchmarks/start_regression_ci_r.sh`` builds the two libraries and prints the exports. A draw has
no wall cap; an arm that raises records its error instead of a p-value.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import socket
import subprocess
import sys
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import NamedTuple

import numpy as np

from andrey_bench import rundir

ALPHA = 0.05
R_SCRIPT = Path(__file__).with_name("regression_ci_draws.R")
RECORDS = "records.jsonl"
R_PINS = {"gcm": ("GeneralisedCovarianceMeasure", "0.2.0"), "wgcm": ("weightedGCM", "0.1.2")}


class Cell(NamedTuple):
    """One design at one size: its generator, the draws and seed tag of its record, and its arms."""

    kind: str  # gcm | wgcm | pcm | kci
    spec: str
    n: int
    draws: int
    tag: str
    arms: tuple[str, ...]


def _cells() -> dict[str, Cell]:
    cells: dict[str, Cell] = {}
    for n in (200, 400):  # the GCM paper's Figure 5 alternatives
        for kind in ("a2", "a4", "biv", "mul"):
            name = f"g-{kind}-alt-{n}"
            cells[name] = Cell(
                "gcm", f"gcm {kind} 1", n, 200, "t2-" + name, ("r_gcm", "gcm", "kci")
            )
    for design in ("1D", "10DAdd", "10DNon"):  # the wGCM paper's Figures 4 to 6
        for c1, c2 in ((1, 0), (0, 1), (0.5, 0.5), (1, 1)):
            name = f"w-{design}-c{c1:g}_{c2:g}-400"
            spec = f"w {design} 0.5 0.5 {c1} {c2}"
            cells[name] = Cell(
                "wgcm", spec, 400, 100, "t2-" + name, ("r_wgcm", "est", "fix", "gcm")
            )
    cells["w-10DNon-null-400"] = Cell(
        "wgcm",
        "w 10DNon 0.5 0.5",
        400,
        200,
        "t2-w-10DNon-null-400",
        ("r_wgcm", "est", "fix", "gcm"),
    )
    cells["l-a4-null-200"] = Cell("gcm", "gcm a4 0", 200, 500, "t2-l-a4-null-200", ("r_gcm", "gcm"))
    cells["l-1Dg-200"] = Cell("gcm", "grid", 200, 1000, "t2-l-1Dg-200", ("r_gcm", "gcm"))
    for n in (200, 400):  # KCI's level on the GCM nulls
        for kind in ("a2", "a4", "biv", "mul"):
            cells[f"kl-{kind}-{n}"] = Cell(
                "kci", f"gcm {kind} 0", n, 500, f"t2-kci-{kind}-{n}", ("kci",)
            )
    for n, draws in ((250, 100), (500, 100), (1000, 20)):  # PCM, Section 6.1
        for design in ("n61", "a61_1", "a61_2", "a61_3"):
            cells[f"{design}-{n}"] = Cell(
                "pcm",
                design,
                n,
                draws,
                f"o-{design}-{n}",
                ("additive", "forest", "boosting", "linear", "kci"),
            )
    for design in ("n62", "a62_1", "a62_2", "a62_3"):  # PCM, Section 6.2
        cells[f"{design}-10000"] = Cell(
            "pcm", design, 10_000, 20, f"o-{design}-10000", ("forest", "linear")
        )
    return cells


CELLS = _cells()

#: The 16 points of the wGCM paper's Figure 3 grid, ``(b1, b2)``, drawn in turn by ``l-1Dg-200``.
GRID = [(b1, b2) for b1 in (0.0, 1 / 3, 2 / 3, 1.0) for b2 in (0.0, 1 / 3, 2 / 3, 1.0)]

#: An Andrey arm beside the R arm it is paired with.
PAIRS = {"a_gcm": "R_r_gcm", "a_est": "R_r_est012", "a_fix": "R_r_fix012"}


def _fa(t: np.ndarray, a: float) -> np.ndarray:
    return np.exp(-(t**2) / 2) * np.sin(a * t)


def _h(t: np.ndarray, b1: float, b2: float) -> np.ndarray:
    """The function family of the wGCM paper, symmetry ``b1`` and wiggliness ``b2``."""
    h1 = (b1 * np.cos(3 * b2 * t) + (1 - b1) * np.sin(3 * b2 * t)) * np.exp(-(t**2) / 2)
    h2 = 0.3 * (b1 * np.abs(t) + (1 - b1) * t)
    return (1 - b2) * h2 - b2 * h1


def generate_conditional(spec: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Columns ``x, y, z1, ...`` of one draw of a GCM or wGCM design.

    ``"gcm <kind> <alt>"`` is the GCM paper's design (a) ``a2``, (b) ``a4``, (c) ``biv``, or (e)
    ``mul``, with ``0.2 X`` added to Y when ``alt`` is 1; ``"w <design> <b1> <b2> [<c1> <c2>]"`` is
    the wGCM paper's design ``1D``, ``10DAdd``, or ``10DNon``, with ``h_{c1,c2}(X)`` added to Y.
    """
    p = spec.split()
    if p[0] == "gcm":
        kind, alt = p[1], p[2] == "1"
        if kind in ("a2", "a4"):
            z = rng.normal(size=(n, 1))
            x = _fa(z[:, 0], int(kind[1])) + 0.3 * rng.normal(size=n)
            y = _fa(z[:, 0], int(kind[1])) + 0.3 * rng.normal(size=n)
        elif kind == "biv":
            z = rng.normal(size=(n, 2))
            x = _fa(z[:, 0], 1) - _fa(z[:, 1], 1) + 0.3 * rng.normal(size=n)
            y = _fa(z[:, 0], 1) + _fa(z[:, 1], 1) + 0.3 * rng.normal(size=n)
        else:
            z = rng.normal(size=(n, 1))
            y = _fa(z[:, 0], 2) * rng.normal(size=n)
            x = _fa(z[:, 0], 2) * rng.normal(size=n)
        return np.column_stack([x, y + 0.2 * x if alt else y, z])
    design, b1, b2 = p[1], float(p[2]), float(p[3])
    if design == "1D":
        z = rng.normal(size=(n, 1))
        fx = fy = _h(z[:, 0], b1, b2)
    else:
        z = rng.normal(size=(n, 10))
        u, v = _h(z[:, 0], b1, b2), _h(z[:, 1], b1, b2)
        fx, fy = (u - v, u + v) if design == "10DAdd" else (np.sign(u + v), np.sign(u - v))
    x = fx + 0.3 * rng.normal(size=n)
    y = fy + 0.3 * rng.normal(size=n)
    if len(p) == 6:
        y = y + _h(x, float(p[4]), float(p[5]))
    return np.column_stack([x, y, z])


def generate_pcm(design: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Columns ``x, y, z1..z7`` of one draw of the PCM paper's Section 6.1 or 6.2 design."""
    z = rng.normal(size=(n, 7))
    if design[1:3] == "61":
        f = np.sin(2 * np.pi * z[:, 0])
        if design == "n61":
            x, y = f + 0.1 * rng.normal(size=n), f + rng.normal(size=n)
        elif design == "a61_1":
            x = f + rng.normal(size=n)
            y = f + 0.2 * x**2 + rng.normal(size=n)
        elif design == "a61_2":
            x = f - f * (rng.exponential(size=n) - 1.0)
            y = f + 0.4 * x**2 + rng.normal(size=n)
        else:
            x = f + rng.normal(size=n)
            y = f + 0.4 * x**2 * z[:, 1] + rng.normal(size=n)
    else:
        f = np.sin(np.pi * z[:, 0]) * (1 + z[:, 2])
        if design == "a62_2":
            x = f - f * (rng.gamma(1.0, 1.0, size=n) - 1.0)
        else:
            x = f + rng.normal(size=n)
        eps = np.sqrt(0.5 + (x > 0)) * rng.normal(size=n)
        mean = {
            "n62": 0.0,
            "a62_1": 0.04 * x**2,
            "a62_2": 0.04 * x**2,
            "a62_3": 0.04 * x**2 * z[:, 1],
        }[design]
        y = f + mean + eps
    return np.column_stack([x, y, z])


def draw(cell: Cell, rep: int) -> np.ndarray:
    """Draw ``rep`` of a cell."""
    rng = np.random.default_rng([zlib.crc32(cell.tag.encode()), rep])
    if cell.kind == "pcm":
        return generate_pcm(cell.spec, cell.n, rng)
    if cell.spec == "grid":
        b1, b2 = GRID[rep % 16]
        return generate_conditional(f"w 1D {b1} {b2}", cell.n, rng)
    return generate_conditional(cell.spec, cell.n, rng)


def run_r(mode: str, data: dict[int, np.ndarray], work: Path) -> dict[int, dict]:
    """The authors' code on the draws: ``{draw: {R_<column>: value}}``."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "cases.csv").write_text("case,seed\n" + "".join(f"c{r},{r}\n" for r in data))
    for r, d in data.items():
        header = ",".join(["x", "y", *(f"z{j}" for j in range(1, d.shape[1] - 1))])
        np.savetxt(work / f"c{r}.csv", d, delimiter=",", header=header, comments="", fmt="%.17g")
    libs = os.environ.get("ANDREY_BENCH_R_LIBS_" + ("GCM" if mode == "gcm" else "WGCM"), "")
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    if libs:
        env |= {"R_LIBS": libs, "R_LIBS_USER": libs}
    command = [
        os.environ.get("ANDREY_BENCH_RSCRIPT", "Rscript"),
        "--vanilla",
        str(R_SCRIPT),
        str(work),
        mode,
    ]
    subprocess.run(command, check=True, env=env, capture_output=True, text=True)
    with open(work / f"r_{mode}_versions.csv") as source:
        loaded = {row["package"]: row["version"] for row in csv.DictReader(source)}
    package, version = R_PINS[mode]
    if loaded.get(package) != version:
        raise SystemExit(
            f"the R code loaded {package} {loaded.get(package)}, not {version}: point "
            f"ANDREY_BENCH_R_LIBS_{mode.upper()} at the library benchmarks/start_regression_ci_r.sh "
            "builds"
        )
    versions = "; ".join(f"{name} {value}" for name, value in loaded.items())
    out = {}
    with open(work / f"r_{mode}.csv") as source:
        for row in csv.DictReader(source):
            case = int(row.pop("case")[1:])
            out[case] = {
                f"R_{k}": (float(v) if v not in ("NA", "") else None) for k, v in row.items()
            } | {"R_versions": versions}
    return out


def _paper_direction(test) -> list[float]:
    """The six split statistics of a PCM test, Y the response and X the predictor."""
    rows, cols = test._layout(range(test._data.shape[1]))
    block, features = test._data[rows], [c for c in cols if c not in (0, 1)]
    return [test._split_statistic(block, s, 1, 0, features) for s in test._splits]


def _pcm_p(statistics: list[float]) -> float:
    """The p-value of the mean of the split statistics, the normal tail as ``PCM`` forms it."""
    from scipy.special import ndtr

    mean = float(np.mean(statistics))
    return float(ndtr(-(0.0 if math.isnan(mean) else mean)))


def andrey_arms(cell: Cell, data: np.ndarray, rep: int, arms: tuple[str, ...]) -> dict:
    """Answer the draw's query with each of ``arms``: the p-values and the seconds of each."""
    from andrey.core import ci_regression as cr
    from andrey.core.ci_kernel import KCI

    cond = list(range(2, data.shape[1]))
    record: dict = {}
    for arm in arms:
        if arm.startswith("r_"):
            continue
        start = time.perf_counter()
        try:
            if arm == "kci":
                record["a_kci" if cell.kind != "pcm" else "kci"] = float(KCI(data)(0, 1, cond))
            elif arm in ("gcm", "est", "fix"):
                test = (
                    cr.GCM(data, seed=rep) if arm == "gcm" else cr.WGCM(data, variant=arm, seed=rep)
                )
                record[f"a_{arm}"] = float(test(0, 1, cond))
            else:  # a PCM regression
                splits = _paper_direction(cr.PCM(data, regression=arm, n_splits=6, seed=rep))
                record[f"{arm}:T"] = splits
                record[f"{arm}:6"], record[f"{arm}:1"] = _pcm_p(splits), _pcm_p(splits[:1])
        except Exception as error:  # a failed query is coverage, never an answer
            record[f"{arm}:status"] = "error: " + repr(error)[:100]
        if cell.kind == "pcm":
            record[f"{arm}:secs"] = round(time.perf_counter() - start, 3)
        else:
            key = {"kci": "a_kci", "gcm": "a_gcm", "est": "a_est", "fix": "a_fix"}[arm]
            record[f"{key}_secs"] = round(time.perf_counter() - start, 3)
    return record


def _read(out: Path) -> list[dict]:
    path = out / RECORDS
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="GCM, wGCM, and PCM draws, Andrey against the R code")
    p.add_argument("--out", required=True, help="output directory, created if absent")
    p.add_argument(
        "--cells", nargs="+", default=None, help="cells (default: the power cells g-*, w-*)"
    )
    p.add_argument("--draws", type=int, default=None, help="draws per cell (default: the cell's)")
    p.add_argument("--first-draw", type=int, default=0, help="the first draw (default: 0)")
    p.add_argument(
        "--chunk", type=int, default=50, help="draws per call of the R code (default: 50)"
    )
    p.add_argument("--arms", default="andrey,reference", help="andrey, reference, or both")
    p.add_argument("--part", type=int, default=0, help="run every --parts-th chunk from this one")
    p.add_argument("--parts", type=int, default=1, help="parts the chunks are split into")
    p.add_argument("--machine-id", default=socket.gethostname(), help="machine id on every record")
    p.add_argument("--smoke", action="store_true", help="the cell g-a2-alt-200, 2 draws")
    p.add_argument("--resume", action="store_true", help="skip the draws already in --out")
    p.add_argument("--summarize", action="store_true", help="fit nothing: print the tables")
    args = p.parse_args(argv)
    if args.smoke:
        args.cells, args.draws = ["g-a2-alt-200"], 2
    out = Path(args.out)
    if args.summarize:
        return summarize(out)
    names = args.cells or [c for c in CELLS if c[:2] in ("g-", "w-")]
    if set(names) - set(CELLS):
        p.error(f"unknown cells {sorted(set(names) - set(CELLS))}")
    groups = set(args.arms.split(","))
    if groups - {"andrey", "reference"}:
        p.error("--arms takes andrey, reference, or both")
    if (out / RECORDS).exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run; pass --resume to continue it")
    out.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "driver": Path(__file__).name,
        "cells": {n: CELLS[n]._asdict() for n in names},
        "draws": args.draws,
        "first_draw": args.first_draw,
        "chunk": args.chunk,
        "arms": sorted(groups),
        "machine_id": args.machine_id,
    }
    run_meta = json.loads(json.dumps(run_meta))
    meta_path = out / "run_meta.json"
    if args.resume and meta_path.exists() and json.loads(meta_path.read_text()) != run_meta:
        raise SystemExit(f"--resume: {meta_path} differs from these flags; pass the first run's")
    meta_path.write_text(json.dumps(run_meta, indent=2))
    prov = rundir.provenance_once(out, timestamp=datetime.now(timezone.utc).isoformat())
    print(f"=== GCM, wGCM, and PCM draws -> {out} ===\ngit_sha: {prov['git_sha']}", flush=True)

    import andrey

    done = {(r["cell"], r["rep"]) for r in _read(out)}
    cpu = next(
        (
            ln.split(":", 1)[1].strip()
            for ln in open("/proc/cpuinfo")
            if ln.startswith("model name")
        ),
        "",
    )
    chunks = []
    for name in names:
        total = args.draws or CELLS[name].draws
        for start in range(args.first_draw, args.first_draw + total, args.chunk):
            chunks.append((name, range(start, min(start + args.chunk, args.first_draw + total))))
    with (out / RECORDS).open("a") as sink:
        for name, reps in chunks[args.part :: args.parts]:
            cell = CELLS[name]
            reps = [r for r in reps if (name, r) not in done]
            if not reps:
                continue
            data = {r: draw(cell, r) for r in reps}
            reference: dict[int, dict] = {}
            for arm in cell.arms:
                if arm.startswith("r_") and "reference" in groups:
                    reference = run_r(arm[2:], data, out / "work" / f"{name}-{reps[0]}")
            for r in reps:
                record = {
                    "cell": name,
                    "rep": r,
                    "n": cell.n,
                    "andrey": andrey.__file__,
                    "machine_id": args.machine_id,
                    "cpu": cpu,
                }
                record |= reference.get(r, {})
                if "andrey" in groups:
                    record |= andrey_arms(cell, data[r], r, cell.arms)
                sink.write(json.dumps(record) + "\n")
                sink.flush()
            print(f"{name}: draws {reps[0]}-{reps[-1]} done", flush=True)
    return summarize(out)


def _boot(d: np.ndarray) -> tuple[float, float]:
    if not np.any(d):
        return 0.0, 0.0
    idx = np.random.default_rng(0).integers(0, len(d), size=(10_000, len(d)))
    return tuple(np.percentile(d[idx].mean(axis=1), [2.5, 97.5]))


def summarize(out: Path) -> int:
    """Print the share rejected and the median seconds per cell and arm, and the paired differences."""
    records = _read(out)
    if not records:
        raise SystemExit(f"{out} holds no records")
    print("\n| Cell | Arm | Draws | Rejected | Median s |\n|---|---|---:|---:|---:|")
    for cell in dict.fromkeys(r["cell"] for r in records):
        rows = [r for r in records if r["cell"] == cell]
        fields = [
            k
            for k in dict.fromkeys(k for r in rows for k in r)
            if (k.startswith(("R_r_", "a_", "kci")) or k[-2:] in (":6", ":1"))
            and not k.endswith("_secs")
        ]
        for field in fields:
            have = [r for r in rows if isinstance(r.get(field), float)]
            if not have:
                continue
            secs_key = field.split(":")[0] + (":secs" if ":" in field else "_secs")
            secs = [] if field.endswith(":1") else [r[secs_key] for r in have if secs_key in r]
            print(
                f"| {cell} | {field} | {len(have)} | {np.mean([r[field] < ALPHA for r in have]):.3f} | "
                f"{f'{np.median(secs):.3g}' if secs else '-'} |"
            )
    print(
        "\n| Cell | Andrey arm | R arm | Draws | Difference of the shares rejected [95% interval] |\n|---|---|---|---:|---|"
    )
    for cell in dict.fromkeys(r["cell"] for r in records):
        rows = [r for r in records if r["cell"] == cell]
        for mine, theirs in PAIRS.items():
            both = [
                r
                for r in rows
                if isinstance(r.get(mine), float) and isinstance(r.get(theirs), float)
            ]
            if both:
                d = np.array([float(r[mine] < ALPHA) - float(r[theirs] < ALPHA) for r in both])
                lo, hi = _boot(d)
                print(
                    f"| {cell} | {mine} | {theirs} | {len(both)} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main())
