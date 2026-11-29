"""Tigramite's RPCMCI, the authors' code of Regime-PCMCI, on one series, in its own environment.

Tigramite is GPL-licensed, so ``benchmarks/start_tigramite.sh`` builds an environment for it and
the benchmark runs this file there as a script (``ANDREY_BENCH_TIGRAMITE_PYTHON``); it imports
NumPy and Tigramite and nothing else. A call fits one series that ``benchmarks/rpcmci_cpu.py``
wrote as an ``.npz`` file (``x``, ``n_regimes``) and writes one JSON object:

    python tigramite_rpcmci.py <series.npz> <out.json> <seed> <max_anneal>

``max_anneal`` is Tigramite's number of annealings (starts). With 1, start ``seed`` is a single
start whose first regime weights Andrey's ``n_starts=1, seed=seed`` draws too, so the two fits
compare start by start. With more, Tigramite runs the starts ``seed`` to ``seed + max_anneal - 1``
and returns the one it keeps, without its objective.

The settings are the paper's (Table 2): partial correlation, ``pc_alpha=0.2``,
``alpha_level=0.01``, ``tau_max=3``, ``max_transitions=40``, ``switch_thres=0.5``, and 20
iterations. The object holds ``weights`` (regimes by steps), ``graphs`` (per regime, a
``tau_max`` by cause by effect Boolean array of the links ``-->``), ``changes`` (the weights each
iteration of the returned start changed), ``changes_all`` (the same for every annealing, ``null``
for one that failed), and ``seconds`` around ``run_rpcmci`` alone. A call that returns ``None`` is
``status="failed"`` and an exception ``status="error"``; neither is a graph.
"""

from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np

TAU_MAX = 3
MAX_TRANSITIONS = 40
SETTINGS = {
    "switch_thres": 0.5,
    "num_iterations": 20,
    "tau_min": 1,
    "tau_max": TAU_MAX,
    "pc_alpha": 0.2,
    "alpha_level": 0.01,
    "n_jobs": 1,
}


def fit(x: np.ndarray, n_regimes: int, seed: int, max_anneal: int) -> dict:
    """Run RPCMCI on ``x`` and return the object the module docstring describes."""
    from tigramite import data_processing
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.rpcmci import RPCMCI

    start = time.perf_counter()
    try:
        model = RPCMCI(
            data_processing.DataFrame(x), cond_ind_test=ParCorr(), seed=seed, verbosity=-1
        )
        result = model.run_rpcmci(
            num_regimes=n_regimes,
            max_transitions=MAX_TRANSITIONS,
            max_anneal=max_anneal,
            **SETTINGS,
        )
    except Exception as error:  # recorded, never scored as a graph
        return {"status": "error", "message": repr(error)}
    seconds = time.perf_counter() - start
    if result is None:
        return {"status": "failed", "seconds": seconds}
    graphs = [
        (result["causal_results"][k]["graph"] == "-->").transpose(2, 0, 1)[1:].tolist()
        for k in range(n_regimes)
    ]
    changes_all = result["diff_g_f"][0]
    return {
        "status": "ok",
        "seconds": seconds,
        "weights": result["regimes"].tolist(),
        "graphs": graphs,
        "changes": [float(c) for c in result["diff_g_f"][1]],
        "changes_all": [None if c is None else [float(v) for v in c] for c in changes_all],
    }


def main(argv: list[str]) -> int:
    """Fit the series of ``argv[0]`` and write the result to ``argv[1]``."""
    series, out, seed, max_anneal = argv[0], argv[1], int(argv[2]), int(argv[3])
    warnings.filterwarnings("ignore")
    data = np.load(series)
    result = fit(data["x"], int(data["n_regimes"]), seed, max_anneal)
    from importlib.metadata import version

    result["tigramite"] = version("tigramite")
    with open(out, "w") as sink:
        json.dump(result, sink)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
