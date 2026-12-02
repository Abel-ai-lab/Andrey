"""Small inputs and utilities that several test files share."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

import numpy as np
import pytest

import andrey
from andrey import data
from andrey.cli import main
from andrey.core import ARROW, CIRCLE, NULL, TAIL, GraphStructure, TemporalStructure
from andrey.metrics import to_cpdag


def gaussian_sem(seed: int, n: int, d: int, p: float) -> np.ndarray:
    """A random strictly-lower-triangular linear-Gaussian SEM (edge density ``p``)."""
    rng = np.random.default_rng(seed)
    b = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            if rng.random() < p:
                b[j, i] = rng.uniform(0.4, 1.2) * rng.choice([-1.0, 1.0])
    e = rng.standard_normal((n, d))
    x = np.zeros((n, d))
    for j in range(d):
        x[:, j] = e[:, j] + x @ b[j]
    return x


def dense_case(
    seed: int, d: int = 12, n: int = 300, p: float = 0.6
) -> tuple[np.ndarray, list[tuple[int, int]], list[np.ndarray]]:
    """A dense random adjacency over a sample with a few linear dependencies."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    X[:, 1] += 0.8 * X[:, 0]
    X[:, 2] += 0.7 * X[:, 1]
    X[:, 3] += 0.6 * X[:, 0] + 0.5 * X[:, 2]
    upper = np.triu(rng.random((d, d)) < p, 1)
    adj = upper | upper.T
    neighbors = [np.flatnonzero(adj[i]) for i in range(d)]
    pairs = [(x, y) for x in range(d) for y in range(x + 1, d) if adj[x, y]]
    return X, pairs, neighbors


def additive_noise_case(n: int, seed: int) -> tuple[np.ndarray, GraphStructure]:
    """Additive nonlinear noise on a 4-node Erdos-Renyi DAG, and its true CPDAG."""
    ds = data.sample_scm(
        graph="erdos_renyi",
        functional="additive_noise",
        d=4,
        n=n,
        seed=seed,
        density=2.0,
        scale="standardize",
    )
    return ds.data, to_cpdag(ds.graph)


def sine_pair(seed: int, n: int = 400) -> np.ndarray:
    """``x -> y`` with ``y = sin(2 x)`` plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    return np.column_stack([x, np.sin(2 * x) + 0.3 * rng.standard_normal(n)])


def sine_slope_pair(seed: int, n: int = 400) -> np.ndarray:
    """``x -> y`` with ``y = sin(2 x) + x`` plus uniform noise."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-2, 2, n)
    return np.column_stack([x, np.sin(2 * x) + x + rng.uniform(-0.5, 0.5, n)])


def sine_chain(seed: int = 0, n: int = 400) -> np.ndarray:
    """``x0 -> x1 -> x2`` with ``x1 = sin(2 x0)`` and ``x2 = x1**2``, each plus Gaussian noise."""
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    x1 = np.sin(2 * x0) + 0.5 * rng.standard_normal(n)
    return np.column_stack([x0, x1, x1**2 + 0.5 * rng.standard_normal(n)])


def marks(
    d: int, lines: Iterable[tuple[int, int]] = (), arrows: Iterable[tuple[int, int]] = ()
) -> np.ndarray:
    """Marks with ``i -- j`` for each of ``lines`` and ``i -> j`` for each of ``arrows``."""
    out = np.full((d, d), NULL, dtype=np.int8)
    for i, j in lines:
        out[i, j] = out[j, i] = TAIL
    for i, j in arrows:
        out[i, j], out[j, i] = TAIL, ARROW
    return out


def circles(n: int, edges: list[tuple[int, int]]) -> np.ndarray:
    """Endpoint marks with ``u o-o v`` for each of ``edges``."""
    out = np.zeros((n, n), dtype=np.int8)
    for u, v in edges:
        out[u, v] = out[v, u] = CIRCLE
    return out


def graphs(structure: GraphStructure | TemporalStructure) -> list[np.ndarray]:
    """The endpoint marks of every graph a structure holds: itself, or each lag and each cell."""
    if isinstance(structure, TemporalStructure):
        cells = [structure.at(t, k) for t in structure.times for k in structure.lags]
        return [structure.lag(k).to_numpy() for k in structure.lags] + [c.to_numpy() for c in cells]
    return [structure.to_numpy()]


def lagged(out: andrey.StructureOutput) -> set[tuple[int, int, int]]:
    """Every ``(cause, effect, lag)`` link at a positive lag: an arrowhead at the effect."""
    structure = out.structure
    assert isinstance(structure, TemporalStructure)
    return {
        (int(i), int(j), lag)
        for lag in structure.lags
        if lag > 0
        for j, i in np.argwhere(structure.lag(lag).to_numpy() == ARROW)
    }


def same_step(out: andrey.StructureOutput) -> set[tuple[int, int, str]]:
    """Every lag-0 link as ``(i, j, "->")`` for ``i -> j``, or ``(i < j, "--")``."""
    structure = out.structure
    assert isinstance(structure, TemporalStructure)
    m = structure.lag(0).to_numpy()
    links = set()
    for i, j in zip(*np.nonzero(np.triu(m != NULL))):
        i, j = int(i), int(j)
        if m[i, j] == TAIL and m[j, i] == TAIL:
            links.add((i, j, "--"))
        else:
            links.add((i, j, "->") if m[j, i] == ARROW else (j, i, "->"))
    return links


def residuals(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The least-squares residuals of ``y`` on ``X`` with an intercept, the fit, and the design."""
    design = np.column_stack([np.ones(len(y)), X])
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    return y - design @ coef, coef, design


def same_bits(a: object, b: object) -> bool:
    """Equal shape, dtype, and bytes, so NaN and the sign of zero count."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def once(fn: Callable[[], object], repeats: int) -> float:
    """One timed run of ``fn``, standing in for the calibrator's median of several."""
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def run_cli(argv: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    """Run the ``andrey`` command on ``argv``: its exit code, its output, and its error output."""
    code = main(argv)
    out, err = capsys.readouterr()
    return code, out, err
