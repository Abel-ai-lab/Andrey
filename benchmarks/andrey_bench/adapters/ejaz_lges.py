"""The authors' LGES code (Ejaz and Bareinboim, 2025), run unmodified in its own environment.

The code is ``CausalAILab/lges`` at the commit ``benchmarks/start_lges.sh`` checks out (MIT; its
``ges`` package is a fork of juangamella/ges). It is a measurement reference only: the benchmark
imports ``ges`` and ``src.experiments.utils`` from the directory ``$ANDREY_BENCH_LGES`` names and
copies none of it. The environment imports NumPy 1 and the code, so ``benchmarks/lges_cpu.py``
runs this file as a script in ``$ANDREY_BENCH_LGES_PYTHON`` and reads what it writes:

    python ejaz_lges.py generate <dataset dir> <p> <d> <n> <seed>
    python ejaz_lges.py fit <dataset dir> <arm> <result.json>
    python ejaz_lges.py score <dataset dir> <result.json>

- ``generate`` draws the paper's simulation with the authors' generator: ``np.random.seed(seed)``,
  the DAG from sempler's ``dag_avg_deg(p, d, 1, 1, random_state=seed)``, and the data from their
  ``get_random_data(dag, n, "linear-gaussian", random_state=seed)``, with weights in
  ``[-2, -0.5] U [0.5, 2]``, noise means from N(0, 1), and noise variances from U(0.1, 0.5). It
  writes ``dag.npy`` and ``data.npy``, unless ``data.npy`` is there.
- ``fit`` runs one reference arm on ``data.npy``, writes the CPDAG to ``est_<arm>.npy`` (the code's
  0/1 format: ``A[i, j] = 1`` and ``A[j, i] = 0`` is ``i -> j``, both 1 is ``i -- j``), and writes
  ``status`` and ``seconds`` (around the fit alone) to the result file. The arms are
  ``ref0_safe`` and ``ref0_conservative``, the released code as the paper's experiment script
  (``obs_no_prior.py``) calls it, ``ges.fit(GaussObsL0Pen(X), score_based=True, prune=...)``, which
  is LGES-0 in the released phase order; and ``ref1_safe`` and ``ref1_conservative``, the paper's
  Algorithm 1, which the released code has no entry point for: the authors' ``backward_step``,
  ``turning_step``, and ``forward_step``, unmodified, called in Algorithm 1's order, each move
  applied as ``ges.fit`` applies it (a change above 1e-6, then ``pdag_to_cpdag``). ``prune`` is
  ``False`` for SafeInsert and ``True`` for ConservativeInsert.
- ``score`` scores every ``est_*.npy`` of the dataset with the authors' metrics: the structural
  Hamming distance between CPDAGs of ``cpdag_shd`` with its extra, missing, and reversed parts, and
  ``compute_f1`` (whose ``recall`` and ``precision`` are the usual ones swapped; the F1 is the same),
  against the CPDAG of ``dag.npy``, and the empty graph's SHD as ``empty``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

#: Names the directory of the authors' repository.
CODE_ENV = "ANDREY_BENCH_LGES"

#: The commit of the authors' repository the reference runs, the one ``start_lges.sh`` checks out.
COMMIT = "0fd41f7f2b31fde0607f17c27fe19389457436ad"

#: The reference arms: the entry point and ``prune`` of each.
ARMS = {
    "ref0_safe": ("released", False),
    "ref0_conservative": ("released", True),
    "ref1_safe": ("algorithm_1", False),
    "ref1_conservative": ("algorithm_1", True),
}

#: The change ``ges.fit`` requires to apply a move.
THRESHOLD = 1e-6


def verify_checkout(root: str | Path, commit: str = COMMIT) -> str:
    """Return ``commit`` if ``root`` is at it and its ``ges`` and ``src`` files are unedited."""
    git = ["git", "-C", str(root)]
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    edited = subprocess.run([*git, "diff", "--quiet", commit, "--", "ges", "src"]).returncode
    if head != commit or edited:
        raise SystemExit(
            f"{root} is not the unedited checkout of {commit} that start_lges.sh builds"
        )
    return commit


def _code():
    """The authors' modules, imported from ``$ANDREY_BENCH_LGES``."""
    root = os.environ.get(CODE_ENV, "").strip()
    if not root or not (Path(root) / "ges").is_dir():
        raise SystemExit(f"${CODE_ENV} must name a checkout of the authors' repository")
    sys.path.insert(0, root)
    import ges.ges as ges  # ty: ignore[unresolved-import]  # the downloaded code, on sys.path
    import ges.ges.utils as utils  # ty: ignore[unresolved-import]
    from sempler.generators import dag_avg_deg  # ty: ignore[unresolved-import]
    from src.experiments import utils as experiments  # ty: ignore[unresolved-import]

    return ges, utils, dag_avg_deg, experiments


def generate(folder: Path, p: int, d: float, n: int, seed: int) -> None:
    """Draw the dataset with the authors' generator and write ``dag.npy`` and ``data.npy``."""
    _, _, dag_avg_deg, experiments = _code()
    if (folder / "data.npy").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    np.random.seed(seed)
    dag = dag_avg_deg(p, d, 1, 1, random_state=seed)
    data = experiments.get_random_data(dag, n, "linear-gaussian", random_state=seed)[0]
    np.save(folder / "dag.npy", dag)
    np.save(folder / "data.npy", data)


def _step(ges, utils, step, A, score, metrics, prune):
    """One call of an authors' step function: the new CPDAG, or ``None`` below the threshold."""
    change, new = step(
        A,
        score,
        metrics,
        0,
        G=utils.pdag_to_dag(A),
        score_based=True,
        prune=prune,
        forbidden=None,
        required=None,
    )
    return utils.pdag_to_cpdag(new) if change > THRESHOLD else None


def algorithm_1(X: np.ndarray, prune: bool) -> np.ndarray:
    """The paper's Algorithm 1 with the authors' step functions, in the paper's order."""
    ges, utils, _, _ = _code()
    score = ges.scores.GaussObsL0Pen(X)
    metrics = {k: 0 for k in ("inserts_eval", "deletes_eval", "turns_eval")}
    A = np.zeros((X.shape[1], X.shape[1]))
    while True:
        while (B := _step(ges, utils, ges.backward_step, A, score, metrics, prune)) is not None:
            A = B
        turned = False
        while (B := _step(ges, utils, ges.turning_step, A, score, metrics, prune)) is not None:
            A, turned = B, True
        B = _step(ges, utils, ges.forward_step, A, score, metrics, prune)
        if B is not None:
            A = B
        elif not turned:  # line 16: no Delete, Turn, or Insert increases the score
            return A


def released(X: np.ndarray, prune: bool) -> np.ndarray:
    """The released ``ges.fit``, as the paper's experiment script calls it."""
    ges, _, _, _ = _code()
    estimate, _ = ges.fit(ges.scores.GaussObsL0Pen(X), score_based=True, prune=prune)
    return estimate


def fit(folder: Path, arm: str, result: Path) -> None:
    """Run ``arm`` on the dataset in ``folder`` and write its CPDAG and the result file."""
    kind, prune = ARMS[arm]
    X = np.load(folder / "data.npy")
    _code()  # the imports are not part of the fit's time
    start = time.perf_counter()
    try:
        estimate = (released if kind == "released" else algorithm_1)(X, prune)
    except Exception as error:  # recorded, never scored as a graph
        result.write_text(json.dumps({"status": "error", "message": repr(error)}))
        return
    seconds = time.perf_counter() - start
    np.save(folder / f"est_{arm}.npy", np.asarray(estimate).astype(np.int8))
    result.write_text(json.dumps({"status": "ok", "seconds": seconds}))


def score(folder: Path, result: Path) -> None:
    """Score every ``est_*.npy`` of ``folder`` with the authors' metrics."""
    _, utils, _, experiments = _code()
    truth = utils.dag_to_cpdag((np.load(folder / "dag.npy") != 0).astype(int))
    scores = {"empty": experiments.cpdag_shd(truth, np.zeros_like(truth))[0]}
    for path in sorted(folder.glob("est_*.npy")):
        estimate = np.load(path).astype(int)
        shd, extra, missing, reversed_ = experiments.cpdag_shd(truth, estimate)
        recall, precision, f1 = experiments.compute_f1(truth, estimate)
        scores[path.stem[4:]] = {
            "shd": shd,
            "extra": extra,
            "missing": missing,
            "reversed": reversed_,
            "f1": f1,
            "precision": precision,
            "recall": recall,
        }
    result.write_text(json.dumps(scores, default=float))


def main(argv: list[str]) -> int:
    """Run the command ``argv[0]`` with its arguments."""
    warnings.filterwarnings("ignore")
    command, args = argv[0], argv[1:]
    if command == "generate":
        generate(Path(args[0]), int(args[1]), float(args[2]), int(args[3]), int(args[4]))
    elif command == "fit":
        fit(Path(args[0]), args[1], Path(args[2]))
    elif command == "score":
        score(Path(args[0]), Path(args[1]))
    else:
        raise SystemExit(f"unknown command {command!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
