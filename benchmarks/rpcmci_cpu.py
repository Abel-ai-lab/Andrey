#!/usr/bin/env python
"""Benchmark Regime-PCMCI on CPU: beside PCMCI on the whole series, and against Tigramite's RPCMCI.

The data are the six toy models of Saggioro et al. (2020) from ``rpcmci_agreement.py`` (Table 1's
five two-variable models with two regimes, Table 4's three regimes), :data:`SERIES` series each of
:data:`STEPS` steps, series seed ``first_seed + i``. Every fit uses the paper's settings (Table 2):
partial correlation with the Student-t p-value, ``tau_max=3``, ``pc_alpha=0.2``,
``alpha_level=0.01``, no FDR correction, the true number of regimes, ``max_transitions=40``,
``max_iter=20``, and ``switch_threshold=0.5``. The arms, each on every series unless noted:

- ``rpcmci``: Andrey's fit with ``n_starts=50`` and the series seed as its seed;
- ``pcmci`` and ``pcmci_true_regimes``: PCMCI on the whole series, one graph for every regime, and
  PCMCI on the steps of each true regime, the upper bound of any regime assignment;
- ``paired``: on the first ``--paired-series`` series, start ``a`` of ``--starts`` by Andrey
  (``n_starts=1, seed=a``) and by Tigramite (``max_anneal=1, seed=a``), which draw the same first
  regime weights, so the two fits compare start by start (the reference runs in the environment of
  ``benchmarks/start_tigramite.sh``, ``ANDREY_BENCH_TIGRAMITE_PYTHON``);
- ``best5``, with ``paired`` and ``--starts 5``: on the same series, one Tigramite call with five
  starts, which returns the fit of one start without its objective; the summary says on how many
  series it returned the start Andrey's rule (the lowest objective) picks among the single starts.

Each fit runs in a child process under a wall cap (``--cap-wall-s``); a fit past it is a
``timeout``, a start whose regime keeps too few steps for a test is ``failed``, and neither is
scored as a graph. One JSON line per fit goes to ``<out>/records.jsonl`` and its regime weights and
graphs to ``<out>/fits/``; ``--summarize`` prints the tables from them without fitting:

- per model, the regime accuracy beside the constant assignment to the largest regime and the SHD
  of the lagged links summed over the regimes beside the empty graph's (``rpcmci``), with the
  true positive and false positive rates and the 95% bootstrap interval of the mean over series;
- the SHD and seconds of ``rpcmci`` beside ``pcmci`` and ``pcmci_true_regimes``, with the interval
  of the paired difference;
- per model, the starts that ran in both packages and how many returned the same regime of each
  step and the same graphs (weights within 1e-9), differed, or ran in one only.

    ANDREY_BENCH_TIGRAMITE_PYTHON=<interpreter of benchmarks/start_tigramite.sh> \\
        uv run python benchmarks/rpcmci_cpu.py --out outputs/rpcmci

The time is the wall time of one fit on one core, with one BLAS thread.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import itertools
import json
import multiprocessing as mp
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from rpcmci_agreement import MODELS, against_truth, regime_path, simulate, truth

from andrey_bench import rundir
from andrey_bench.adapters import tigramite_rpcmci

#: Series per model, steps per series, and the seed of the first series.
SERIES, STEPS, FIRST_SEED = 20, 3000, 4000

#: Tigramite's environment, and the arms a run can ask for.
TIGRAMITE_ENV = "ANDREY_BENCH_TIGRAMITE_PYTHON"
ARMS = ("rpcmci", "pcmci", "pcmci_true_regimes", "paired", "best5")

#: The paper's settings (Table 2), as Andrey's arguments, and the tolerance of "the same weights".
TAU_MAX = tigramite_rpcmci.TAU_MAX
SETTINGS = {
    "tau_max": TAU_MAX,
    "pc_alpha": 0.2,
    "alpha_level": 0.01,
    "fdr_method": "none",
    "indep_test": "student_t",
}
N_STARTS, SAME_WEIGHTS = 50, 1e-9
#: The variables that keep the reference's BLAS to one thread.
BLAS_THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

#: Starts of the one Tigramite call of ``best5``, seeds 0 to 4: the single starts Andrey's run covers.
BEST_STARTS = 5

#: Smallest run that touches every arm: one model, one series, one start.
SMOKE = {"models": ["0"], "series": 1, "paired_series": 1, "starts": 1, "cap_wall_s": 1800.0}

RECORDS = "records.jsonl"


def _log(msg: str = "") -> None:
    print(msg, flush=True)


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def _andrey_fit(arm: str, x, n_regimes: int, regimes, seed: int, start: int | None) -> dict:
    """One Andrey fit: ``graphs`` (per regime), ``weights``, and ``meta`` for the record."""
    from andrey.temporal.pcmci import pcmci
    from andrey.temporal.rpcmci import rpcmci

    if arm == "pcmci":
        return {"graphs": [pcmci(x, **SETTINGS).graph.astype(bool).tolist()], "meta": {}}
    if arm == "pcmci_true_regimes":
        rows = [(regimes == k)[2 * TAU_MAX :] for k in range(n_regimes)]
        graphs = [pcmci(x, rows=r, **SETTINGS).graph.astype(bool).tolist() for r in rows]
        return {"graphs": graphs, "meta": {}}
    starts, fit_seed = (1, start) if arm == "rpcmci_start" else (N_STARTS, seed)
    r = rpcmci(
        x,
        n_regimes=n_regimes,
        max_transitions=tigramite_rpcmci.MAX_TRANSITIONS,
        switch_threshold=0.5,
        n_starts=starts,
        max_iter=20,
        seed=fit_seed,
        **SETTINGS,
    )
    meta = {
        "objective": float(r.objective),
        "picked_start": int(r.start),
        "n_iterations": int(r.n_iterations),
        "converged": bool(r.converged),
        "failed_starts": int(r.n_failed),
        "changes": [float(c) for c in r.changes],
    }
    return {
        "graphs": [g.graph.astype(bool).tolist() for g in r.results],
        "weights": r.weights,
        "meta": meta,
    }


def _child(conn, *args) -> None:
    import warnings

    from andrey.temporal.rpcmci import RegimeFitError

    warnings.simplefilter("ignore")
    from threadpoolctl import threadpool_limits

    import andrey

    try:
        with threadpool_limits(1), andrey.config(n_jobs=1):
            start = time.perf_counter()
            out = _andrey_fit(*args)
            seconds = time.perf_counter() - start
        conn.send(("ok", seconds, out))
    except RegimeFitError as error:
        conn.send(("failed", None, str(error)))
    except Exception as error:  # recorded, never scored as a graph
        conn.send(("error", None, repr(error)))
    conn.close()


def run_andrey(cap: float, *args) -> tuple[str, float | None, object]:
    """Fit in a forked child, which the wall cap kills."""
    ctx = mp.get_context("fork")
    receive, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(send, *args))
    proc.start()
    send.close()
    if receive.poll(cap):
        try:
            result = receive.recv()
        except EOFError:
            result = ("error", None, f"child exited with code {proc.exitcode}")
    else:
        proc.kill()
        result = ("timeout", None, f"over {cap:g} s")
    proc.join()
    return result


def run_tigramite(series: Path, work: Path, seed: int, anneal: int, cap: float):
    """One call of the reference worker in Tigramite's environment, under the same cap."""
    result = work / f"{series.stem}_a{seed}_x{anneal}.json"
    command = [os.environ[TIGRAMITE_ENV], tigramite_rpcmci.__file__, str(series), str(result)]
    command += [str(seed), str(anneal)]
    env = {**os.environ, **{v: "1" for v in BLAS_THREADS}}
    try:
        subprocess.run(command, check=True, timeout=cap, env=env, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return "timeout", None, f"over {cap:g} s"
    except subprocess.CalledProcessError as error:
        return "error", None, error.stderr[-300:]
    payload = json.loads(result.read_text())
    status = payload.pop("status")
    return status, payload.get("seconds"), payload


def _read(out: Path) -> list[dict]:
    path = out / RECORDS
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _fit_name(arm: str, m: int, seed: int, start: int | None) -> str:
    return f"{arm}_m{m}_s{seed}" + ("" if start is None else f"_a{start}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Regime-PCMCI, Andrey against Tigramite, CPU")
    p.add_argument("--out", required=True, help="output directory, created if absent")
    p.add_argument(
        "--models", nargs="+", default=None, help="model names or indices (default: all)"
    )
    p.add_argument("--series", type=int, default=SERIES, help=f"series per model ({SERIES})")
    p.add_argument("--first-seed", type=int, default=FIRST_SEED, help=f"first seed ({FIRST_SEED})")
    p.add_argument("--steps", type=int, default=STEPS, help=f"steps per series ({STEPS})")
    p.add_argument("--arms", default="rpcmci,pcmci,pcmci_true_regimes,paired", help=",".join(ARMS))
    p.add_argument("--paired-series", type=int, default=3, help="series of the start-paired arms")
    p.add_argument("--starts", type=int, default=5, help="starts per paired series (default: 5)")
    p.add_argument("--cap-wall-s", type=float, default=3600.0, help="wall cap per fit, seconds")
    p.add_argument("--part", type=int, default=0, help="run every --parts-th series from this one")
    p.add_argument("--parts", type=int, default=1, help="parts the series are split into")
    p.add_argument("--machine-id", default=socket.gethostname(), help="machine id on every record")
    p.add_argument("--smoke", action="store_true", help="one model, series, and start; 1,800 s cap")
    p.add_argument("--resume", action="store_true", help="skip the fits already in --out")
    p.add_argument("--summarize", action="store_true", help="fit nothing: print the tables")
    args = p.parse_args(argv)
    if args.smoke:
        vars(args).update(SMOKE)
    out = Path(args.out)
    if args.summarize:
        return summarize(out)
    names = list(MODELS)
    chosen = args.models or names
    models = [names.index(c) if c in names else int(c) for c in chosen]
    arms = args.arms.split(",")
    if set(arms) - set(ARMS):
        p.error(f"unknown arms {sorted(set(arms) - set(ARMS))}; the arms are {list(ARMS)}")
    if {"paired", "best5"} & set(arms) and TIGRAMITE_ENV not in os.environ:
        p.error(f"${TIGRAMITE_ENV} is unset: run benchmarks/start_tigramite.sh and export it")
    if "best5" in arms and "paired" not in arms:
        p.error("best5 is compared with the starts of paired: add paired to --arms")
    if "best5" in arms and args.starts != BEST_STARTS:
        p.error(
            f"best5 compares Tigramite's {BEST_STARTS} starts with Andrey's: --starts must be {BEST_STARTS}"
        )
    if (out / RECORDS).exists() and not args.resume:
        raise SystemExit(f"{out} already holds a run; pass --resume to continue it")
    for sub in ("series", "fits", "reference"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    run_meta = {
        "driver": Path(__file__).name,
        "models": [names[m] for m in models],
        "arms": arms,
        "series": args.series,
        "first_seed": args.first_seed,
        "steps": args.steps,
        "paired_series": args.paired_series,
        "starts": args.starts,
        "n_starts": N_STARTS,
        "settings": {**SETTINGS, "max_transitions": tigramite_rpcmci.MAX_TRANSITIONS},
        "cap_wall_s": args.cap_wall_s,
        "machine_id": args.machine_id,
    }
    meta_path = out / "run_meta.json"
    if args.resume and meta_path.exists() and json.loads(meta_path.read_text()) != run_meta:
        raise SystemExit(f"--resume: {meta_path} differs from these flags; pass the first run's")
    meta_path.write_text(json.dumps(run_meta, indent=2))
    reference_python = os.environ.get(TIGRAMITE_ENV)
    prov = rundir.provenance_once(
        out,
        timestamp=datetime.now(timezone.utc).isoformat(),
        extra_venvs=(
            {"tigramite": Path(reference_python).absolute().parent.parent}
            if reference_python and {"paired", "best5"} & set(arms)
            else None
        ),
    )
    _log(f"=== Regime-PCMCI, Andrey and Tigramite -> {out} ===")
    for name, value in run_meta.items():
        _log(f"{name:14s}: {value}")
    _log(f"{'git_sha':14s}: {prov['git_sha']}")

    import warnings

    from andrey.temporal.pcmci import pcmci
    from andrey.temporal.rpcmci import rpcmci

    warnings.simplefilter("ignore")
    warm = np.random.default_rng(0).standard_normal((300, 2))
    with contextlib.suppress(Exception):  # one unrecorded warm-up of the solver and the test
        rpcmci(warm, n_regimes=2, max_transitions=3, n_starts=1, max_iter=2, tau_max=1, seed=0)
        pcmci(warm, tau_max=1)

    done = {(r["arm"], r["model"], r["seed"], r["start"]) for r in _read(out)}
    host, cpu = args.machine_id, _cpu_model()
    cells = [(m, args.first_seed + i) for m in models for i in range(args.series)]
    started = time.perf_counter()
    with (out / RECORDS).open("a") as sink:
        for m, seed in cells[args.part :: args.parts]:
            model = names[m]
            x, regimes = simulate(model, args.steps, seed)
            k = len(MODELS[model])
            series = out / "series" / f"m{m}_s{seed}.npz"
            np.savez(
                series,
                x=x,
                regimes=regimes,
                n_regimes=k,
                T=args.steps,
                switches=int((np.diff(regimes) != 0).sum()),
            )
            paired = seed - args.first_seed < args.paired_series
            jobs: list[tuple[str, int | None]] = [
                (arm, None) for arm in ("rpcmci", "pcmci", "pcmci_true_regimes") if arm in arms
            ]
            if paired and "paired" in arms:
                for a in range(args.starts):
                    jobs += [("rpcmci_start", a), ("tigramite_start", a)]
            if paired and "best5" in arms:
                jobs += [("tigramite_best5", 0)]
            for arm, a in jobs:
                if (arm, m, seed, a) in done:
                    continue
                if arm.startswith("tigramite"):
                    anneal = BEST_STARTS if arm == "tigramite_best5" else 1
                    status, secs, payload = run_tigramite(
                        series, out / "reference", a or 0, anneal, args.cap_wall_s
                    )
                else:
                    status, secs, payload = run_andrey(args.cap_wall_s, arm, x, k, regimes, seed, a)
                record = {
                    "arm": arm,
                    "model": m,
                    "seed": seed,
                    "start": a,
                    "status": status,
                    "seconds": secs,
                    "machine_id": host,
                    "cpu": cpu,
                }
                if status == "ok" and arm.startswith("tigramite"):
                    record["changes"] = payload["changes"]
                    record["tigramite"] = payload["tigramite"]
                    if arm == "tigramite_best5":
                        record["changes_all"] = payload["changes_all"]
                    payload = {"graphs": payload["graphs"], "weights": payload["weights"]}
                elif status == "ok":
                    record.update(payload["meta"])
                else:
                    record["message"] = payload
                if status == "ok":
                    weights = payload.get("weights")
                    np.savez(
                        out / "fits" / (_fit_name(arm, m, seed, a) + ".npz"),
                        graphs=np.array(payload["graphs"]),
                        weights=np.zeros(0) if weights is None else np.asarray(weights),
                    )
                sink.write(json.dumps(record, default=str) + "\n")
                sink.flush()
                _log(
                    f"[{model} seed {seed}] {arm} {a if a is not None else ''}: {status} "
                    f"{'' if secs is None else f'{secs:.1f} s'} | elapsed "
                    f"{time.perf_counter() - started:.0f}s"
                )
    return summarize(out)


def _boot(x) -> tuple[float, float]:
    """The 95% percentile bootstrap interval of the mean (10,000 resamples, a fixed generator)."""
    x = np.asarray(x, float)
    if not np.any(x):
        return 0.0, 0.0
    idx = np.random.default_rng(0).integers(0, len(x), size=(10_000, len(x)))
    return tuple(np.percentile(x[idx].mean(axis=1), [2.5, 97.5]))


def _links(graphs, model: str, perm) -> tuple[int, int, int, int]:
    """True and false positives and negatives over the lagged links of every regime."""
    tp = fn = fp = tn = 0
    for g, k in zip(graphs, perm):
        t, g = truth(model, k, TAU_MAX), np.asarray(g, bool)
        tp, fn = tp + int((g & t).sum()), fn + int((~g & t).sum())
        fp, tn = fp + int((g & ~t).sum()), tn + int((~g & ~t).sum())
    return tp, fn, fp, tn


def _scored(out: Path, r: dict, names: list[str]) -> dict | None:
    """The accuracy, SHD, and link counts of one Andrey fit against the series' truth."""
    m, seed, model = r["model"], r["seed"], names[r["model"]]
    series = np.load(out / "series" / f"m{m}_s{seed}.npz")
    z = np.load(out / "fits" / (_fit_name(r["arm"], m, seed, r["start"]) + ".npz"))
    regimes, graphs, weights = series["regimes"], z["graphs"], z["weights"]
    k = len(MODELS[model])
    row = {"empty": sum(int(truth(model, j, TAU_MAX).sum()) for j in range(k))}
    if r["arm"] == "rpcmci":
        path = regime_path(weights)
        perms = list(itertools.permutations(range(k)))
        acc = [(np.array(q)[path] == regimes)[TAU_MAX:].mean() for q in perms]
        perm = perms[int(np.argmax(acc))]
        row["acc"] = float(max(acc))
        row["const"] = max((regimes[TAU_MAX:] == j).mean() for j in range(k))
        row["shd"] = against_truth({"weights": weights, "graphs": graphs}, model, regimes, TAU_MAX)[
            1
        ]
    else:
        perm = tuple(range(k))
        stack = [graphs[0]] * k if r["arm"] == "pcmci" else graphs
        row["shd"] = sum(
            int((np.asarray(g) != truth(model, j, TAU_MAX)).sum()) for g, j in zip(stack, perm)
        )
        graphs = stack
    row["links"] = _links(graphs, model, perm)
    return row


def _same_fit(out: Path, one: tuple, other: tuple) -> tuple[bool, float]:
    """Whether two fits (arm, model, seed, start) give the same regime of each step from step
    ``tau_max`` and the same graphs, and the largest difference of their weights there."""
    a, b = (
        np.load(out / "fits" / (_fit_name(arm, m, s, a_) + ".npz"))
        for arm, m, s, a_ in (one, other)
    )
    wa, wb = a["weights"][:, TAU_MAX:], b["weights"][:, TAU_MAX:]
    graphs = a["graphs"].shape == b["graphs"].shape and (a["graphs"] == b["graphs"]).all()
    return bool(graphs and (regime_path(wa) == regime_path(wb)).all()), float(np.abs(wa - wb).max())


def summarize(out: Path) -> int:
    """Print the three tables from the records and fits under ``out``."""
    records = _read(out)
    if not records:
        raise SystemExit(f"{out} holds no records")
    names = list(MODELS)
    by: dict[tuple, dict] = {}
    for r in records:
        if r["arm"] in ("rpcmci", "pcmci", "pcmci_true_regimes") and r["status"] == "ok":
            by[(r["arm"], r["model"], r["seed"])] = {**r, **_scored(out, r, names)}
    _log(
        "\n| model | fits | accuracy | constant | SHD | empty | SHD - empty [95% interval] | TPR | "
        "FPR | failed starts | seconds |\n|" + "---|" * 11
    )
    for m, model in enumerate(names):
        fits = [v for (arm, mm, _), v in by.items() if arm == "rpcmci" and mm == m]
        if not fits:
            continue
        diff = np.array([f["shd"] - f["empty"] for f in fits])
        lo, hi = _boot(diff)
        tp, fn, fp, tn = (sum(f["links"][i] for f in fits) for i in range(4))
        _log(
            f"| {model} | {len(fits)} | {np.mean([f['acc'] for f in fits]):.3f} | "
            f"{np.mean([f['const'] for f in fits]):.3f} | {np.mean([f['shd'] for f in fits]):.2f} | "
            f"{np.mean([f['empty'] for f in fits]):.2f} | {diff.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] | "
            f"{tp / (tp + fn):.3f} | {fp / (fp + tn):.3f} | "
            f"{np.mean([f['failed_starts'] for f in fits]):.1f} | "
            f"{np.median([f['seconds'] for f in fits]):.0f} |"
        )
    _log(
        "\n| model | series | SHD Regime-PCMCI | SHD PCMCI, whole series | difference [95% interval] "
        "| SHD PCMCI, true regimes | seconds Regime-PCMCI | seconds PCMCI |\n|" + "---|" * 8
    )
    for m, model in enumerate(names):
        seeds = [s for (arm, mm, s) in by if arm == "rpcmci" and mm == m and ("pcmci", m, s) in by]
        if not seeds:
            continue
        e = np.array([by[("rpcmci", m, s)]["shd"] for s in seeds])
        w = np.array([by[("pcmci", m, s)]["shd"] for s in seeds])
        t = [
            by[("pcmci_true_regimes", m, s)]["shd"]
            for s in seeds
            if ("pcmci_true_regimes", m, s) in by
        ]
        lo, hi = _boot(e - w)
        _log(
            f"| {model} | {len(seeds)} | {e.mean():.2f} | {w.mean():.2f} | {(e - w).mean():+.2f} "
            f"[{lo:+.2f}, {hi:+.2f}] | {np.mean(t) if t else float('nan'):.2f} | "
            f"{np.median([by[('rpcmci', m, s)]['seconds'] for s in seeds]):.0f} | "
            f"{np.median([by[('pcmci', m, s)]['seconds'] for s in seeds]):.3f} |"
        )
    paired = {
        (r["arm"], r["model"], r["seed"], r["start"]): r
        for r in records
        if r["arm"] in ("rpcmci_start", "tigramite_start")
    }
    tally: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for m, seed, a in sorted({k[1:] for k in paired}):
        ours, theirs = (
            paired.get(("rpcmci_start", m, seed, a)),
            paired.get(("tigramite_start", m, seed, a)),
        )
        tally_m = tally[names[m]]
        ok = [r is not None and r["status"] == "ok" for r in (ours, theirs)]
        if all(ok):
            same, weights = _same_fit(
                out, ("rpcmci_start", m, seed, a), ("tigramite_start", m, seed, a)
            )
            tally_m["both"] += 1
            tally_m["same"] += same
            tally_m["identical"] += same and weights <= SAME_WEIGHTS
            tally_m["differ"] += not same
        elif any(ok):
            tally_m["one only"] += 1
        else:
            tally_m["neither"] += 1
    if tally:
        _log(
            "\n| model | starts that ran in both | same regimes and graphs | of them, weights within "
            "1e-9 | differ | ran in one only | failed in both |\n|" + "---|" * 7
        )
    for model, c in tally.items():
        _log(
            f"| {model} | {c['both']} | {c['same']} | {c['identical']} | {c['differ']} | "
            f"{c['one only']} | {c['neither']} |"
        )
    best = collections.defaultdict(collections.Counter)
    for r in records:
        if r["arm"] != "tigramite_best5" or r["status"] != "ok":
            continue
        m, seed = r["model"], r["seed"]
        starts = {
            a: v
            for (arm, mm, s, a), v in paired.items()
            if (arm, mm, s) == ("rpcmci_start", m, seed) and v["status"] == "ok"
        }
        if not starts:
            continue
        pick = min(starts, key=lambda a: starts[a]["objective"])
        same = {
            a: _same_fit(out, ("tigramite_best5", m, seed, 0), ("rpcmci_start", m, seed, a))[0]
            for a in starts
        }
        best[names[m]][
            "same start"
            if same[pick]
            else "same fit, another start"
            if any(same.values())
            else "different fit"
        ] += 1
    if best:
        _log(
            "\n| model | Tigramite's five starts: the start with the lowest objective | the fit of "
            "another start | neither |\n|" + "---|" * 4
        )
    for model, c in best.items():
        _log(
            f"| {model} | {c['same start']} | {c['same fit, another start']} | {c['different fit']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
