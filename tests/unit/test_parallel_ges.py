"""Test GES parity across serial, chunked, and pooled execution.

The tests also cover worker startup, work-based dispatch, and failure propagation.
"""

from __future__ import annotations

import gc
import math
import tracemalloc
from array import array

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from andrey.core import _bitset
from andrey.core.knowledge import Constraints, compatible_dag
from andrey.core.orient import dag2cpdag
from andrey.core.score import BICScore
from andrey.core.score_delta import DeltaBICScore
from andrey.core.structure import endpoint_marks
from andrey.search import _parallel as par
from andrey.search import _parallel_ges as pg
from andrey.search import operators as ops
from andrey.search.ges import ges
from tests.recovery.helpers.cases import gaussian_sem as _gaussian_sem
from tests.recovery.helpers.references import max_parents_in_class
from tests.unit.ges_chunks import backward_inprocess, forward_inprocess, ges_inprocess

# Random linear-Gaussian datasets spanning sparse/dense and small/large graphs (the test_pc_ges
# sweep): the general-input regime a single fixed baseline cannot reach.
_SWEEP = [
    (seed, d, n, p)
    for seed in range(6)
    for (d, n, p) in [(5, 400, 0.4), (8, 600, 0.4), (10, 600, 0.4)]
]


@pytest.mark.parametrize("seed,d,n,p", _SWEEP)
@pytest.mark.parametrize("n_chunks", [2, 3, 8])
@pytest.mark.parametrize("ebic_gamma", [0.0, 1.0])
def test_decomposition_bit_identical_to_serial(seed, d, n, p, n_chunks, ebic_gamma):
    """The N-chunk in-process reduce reproduces serial GES's CPDAG and score exactly."""
    x = _gaussian_sem(seed, n, d, p)
    serial_struct, serial_score = ges(x, ebic_gamma=ebic_gamma)
    decomp_marks, decomp_score = ges_inprocess(x, n_chunks, ebic_gamma=ebic_gamma)
    assert np.array_equal(serial_struct.to_numpy(), decomp_marks), (
        f"CPDAG differs at seed={seed}, d={d}, n_chunks={n_chunks}"
    )
    assert serial_score == decomp_score  # bit-identical accumulated BIC


@pytest.mark.parametrize("seed,d,n,p", _SWEEP)
def test_chunk_count_invariance(seed, d, n, p):
    """Every chunk count (2, 3, one-per-target, more-than-targets) gives the identical result."""
    x = _gaussian_sem(seed, n, d, p)
    reference = ges_inprocess(x, 2)[0]
    for n_chunks in (3, d, d + 5):
        assert np.array_equal(ges_inprocess(x, n_chunks)[0], reference), (
            f"chunk count {n_chunks} changed the result at seed={seed}, d={d}"
        )


# --- determinism: the Schur delta search is deterministic despite non-bit-pure deltas -------------


@pytest.mark.parametrize("seed,d,n,p", [(0, 30, 500, 0.3), (2, 40, 400, 0.1), (5, 10, 600, 0.4)])
def test_serial_run_to_run_byte_identical(seed, d, n, p):
    """Serial GES is byte-identical run to run: same CPDAG bytes and same objective bits."""
    x = _gaussian_sem(seed, n, d, p)
    s1, sc1 = ges(x)
    s2, sc2 = ges(x)
    assert np.array_equal(s1.to_numpy(), s2.to_numpy())
    assert sc1 == sc2  # objective recomputed from an identical CPDAG -> identical bits


def _move_sequence(x: np.ndarray, n_chunks: int):
    """The ordered sequence of applied Insert/Delete moves under an N-chunk decomposition.

    Records ``("I", x, y, T)`` / ``("D", x, y, H)`` in application order by wrapping the operators,
    so a divergence in *which* move each pass selects (not just the final CPDAG) is observable.
    """
    X = np.asarray(x, dtype=np.float64)
    n = X.shape[1]
    engine = DeltaBICScore(BICScore(X, penalty_discount=1.0))
    seq: list[tuple] = []
    orig_ins, orig_del = pg.ops.apply_insert, pg.ops.apply_delete

    def rec_ins(adj, xx, yy, T):
        seq.append(("I", xx, yy, tuple(T)))
        orig_ins(adj, xx, yy, T)

    def rec_del(adj, xx, yy, H):
        seq.append(("D", xx, yy, tuple(H)))
        orig_del(adj, xx, yy, H)

    pg.ops.apply_insert, pg.ops.apply_delete = rec_ins, rec_del
    try:
        adj = np.zeros((n, n), dtype=np.int8)
        with threadpool_limits(limits=1):
            adj = forward_inprocess(adj, engine, n, n / 2, n_chunks, range(n))
            backward_inprocess(adj, engine, n, n_chunks, range(n))
    finally:
        pg.ops.apply_insert, pg.ops.apply_delete = orig_ins, orig_del
    return seq


@pytest.mark.parametrize("seed,d,n,p", [(1, 20, 400, 0.4)])
def test_chunk_count_invariance_on_move_sequence(seed, d, n, p):
    """Chunk count changes neither the final CPDAG nor the ordered sequence of selected moves."""
    x = _gaussian_sem(seed, n, d, p)
    reference = _move_sequence(x, 2)
    for n_chunks in (3, 7, d):
        assert _move_sequence(x, n_chunks) == reference, (
            f"chunk count {n_chunks} changed the move sequence at seed={seed}, d={d}"
        )


@pytest.mark.parametrize("seed,d,n,p", _SWEEP)
@pytest.mark.parametrize("ebic_gamma", [0.0, 1.0])
def test_objective_is_self_consistent(seed, d, n, p, ebic_gamma):
    """GES returns the score recomputed from its emitted CPDAG."""
    from andrey.core.orient import pdag2dag

    x = _gaussian_sem(seed, n, d, p)
    struct, total = ges(x, ebic_gamma=ebic_gamma)
    score = BICScore(np.asarray(x, dtype=np.float64), penalty_discount=1.0, ebic_gamma=ebic_gamma)
    dag = pdag2dag(struct.to_numpy())
    independent = float(sum(score.score(v, ops.parents(dag, v).tolist()) for v in range(d)))
    assert independent == total  # byte-identical: the objective is a pure function of the CPDAG


def test_ties_are_exercised_by_the_sweep():
    """The input sweep produces tied candidate deltas within ``1e-12``.

    These ties exercise the move-order rule in serial and chunked GES comparisons.
    """
    x = _gaussian_sem(0, 600, 10, 0.4)
    n = x.shape[1]
    score = BICScore(x, penalty_discount=1.0)
    from andrey.search.ges import reachability

    adj = np.zeros((n, n), dtype=np.int8)
    state = pg.neighborhood_state(adj)
    reachable = reachability(adj)
    deltas: list[float] = []
    for y in range(n):
        for xx in range(n):
            if xx == y:
                continue
            nbrs_y = state[2][y]
            na = nbrs_y & state[0][xx]
            for T in pg.ops.subsets(sorted(nbrs_y - state[0][xx])):
                if pg.ops.is_clique(adj, na | set(T)) and not reachable(y, xx, na | set(T)):
                    base = na | set(T) | set(state[1][y])
                    with_x, without_x = tuple(sorted(base | {xx})), tuple(sorted(base))
                    deltas.append(round(score.score(y, with_x) - score.score(y, without_x), 12))
    assert len(deltas) - len(set(deltas)) > 0  # at least one delta tie (to 1e-12) exists to break


# --- pool-backed parity (the IPC layer preserves the in-process exactness) ------------------------

import os  # noqa: E402
from contextlib import contextmanager  # noqa: E402

from andrey.core import backend  # noqa: E402


@contextmanager
def _force_pool():
    """Force the crossover gate open (``ANDREY_GES_PARALLEL_MIN_WORK=0``) so every pass fans out."""
    prev = os.environ.get("ANDREY_GES_PARALLEL_MIN_WORK")
    os.environ["ANDREY_GES_PARALLEL_MIN_WORK"] = "0"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("ANDREY_GES_PARALLEL_MIN_WORK", None)
        else:
            os.environ["ANDREY_GES_PARALLEL_MIN_WORK"] = prev


def _parallel(x: np.ndarray, workers: int, max_parents: float | None = None):
    """Run ``ges`` on the pool-backed path (gate forced open) via the ``n_jobs`` axis."""
    with _force_pool(), backend.config(n_jobs=workers):
        return ges(x, max_parents=max_parents)


# Exhaustive exactness across the sweep is the in-process tests' job (cheap); the pool tests only
# prove the IPC layer (adj pickling, scoring from the shared cov, as_completed reduce) preserves it,
# so a handful of pool-creating cases suffice -- each forkserver worker re-imports Andrey.
@pytest.mark.parametrize("seed,workers", [(0, 2), (1, 4), (2, 3)])
def test_pool_parallel_bit_identical_to_serial(seed, workers):
    """The pool-backed path (workers > 1) reproduces serial GES's CPDAG and score exactly."""
    x = _gaussian_sem(seed, 600, 10, 0.4)
    serial_struct, serial_score = ges(x)
    par_struct, par_score = _parallel(x, workers)
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy()), (
        f"CPDAG differs at seed={seed}, workers={workers}"
    )
    assert serial_score == par_score


def test_pool_parallel_matches_serial_under_a_cap():
    """Workers test the cap on their own candidates and return serial's CPDAG where it binds."""
    x = _gaussian_sem(0, 400, 30, 0.2)
    serial_struct, serial_score = ges(x, max_parents=2)
    par_struct, par_score = _parallel(x, 4, 2)
    assert max_parents_in_class(ges(x)[0].to_numpy()).max() > 2, "the cap does not bind"
    assert not ops.exceeds_parent_cap(par_struct.to_numpy(), 2)
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy())
    assert serial_score == par_score


def test_pool_parity_at_larger_d():
    """A larger graph where the target axis genuinely splits across workers stays bit-identical."""
    x = _gaussian_sem(0, 400, 40, 0.1)
    serial_struct, serial_score = ges(x)
    par_struct, par_score = _parallel(x, 4)
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy())
    assert serial_score == par_score


def test_run_token_guards_pool_reuse():
    """A worker rejects a task with a covariance token different from its initialized token."""
    x = _gaussian_sem(0, 600, 8, 0.4)
    score = BICScore(x, penalty_discount=1.0)
    n = x.shape[1]
    wset = pg._create_pool(
        score.cov,
        score.n,
        n,
        score.penalty_discount,
        score.ebic_gamma,
        "token-A",
        workers=2,
        ranks=list(range(n)),
    )
    try:
        adj = np.zeros((n, n), dtype=np.int8)
        # Reach one worker directly with a mismatched token (each worker is its own 1-process pool).
        fut = wset._pools[0].submit(pg._forward_task, [0], adj, n / 2, "token-B")  # wrong token
        with pytest.raises(RuntimeError, match="reused across runs"):
            fut.result()
    finally:
        wset.close()


# --- safety (start-method policy, BLAS pinning, fail-loud) ----------------------------------------

import sys  # noqa: E402
import types  # noqa: E402


def test_fork_context_policy(monkeypatch):
    """``fork`` only when no CUDA context exists; a live CUDA context rules ``fork`` out."""
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert par.fork_safe() is True  # torch not imported
    uninit = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", uninit)
    assert par.fork_safe() is True  # torch present, CUDA cold
    initialized = types.SimpleNamespace(cuda=types.SimpleNamespace(is_initialized=lambda: True))
    monkeypatch.setitem(sys.modules, "torch", initialized)
    assert par.fork_safe() is False  # a live CUDA context -> never fork


def test_spawn_context_parity(monkeypatch):
    """Forcing the ``spawn`` start method (entry points + initargs must pickle) stays exact."""
    x = _gaussian_sem(1, 600, 10, 0.4)
    serial_struct, serial_score = ges(x)
    monkeypatch.setattr(
        par, "pick_context", lambda: __import__("multiprocessing").get_context("spawn")
    )
    par_struct, par_score = _parallel(x, 2)
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy())
    assert serial_score == par_score


def test_local_score_bic_thread_pinned_is_stable():
    """Under a 1-thread BLAS pin the score is identical whatever the ambient thread cap was."""

    from andrey.core.score import local_score_bic

    rng = np.random.default_rng(0)
    cov = np.cov(rng.standard_normal((500, 300)), rowvar=False)
    parents = list(range(1, 130))
    with threadpool_limits(limits=1):
        pinned = local_score_bic(cov, 500, 0, parents, penalty_discount=1.0)
    for ambient in (1, 2, 4, 8):
        with threadpool_limits(limits=ambient), threadpool_limits(limits=1):
            assert local_score_bic(cov, 500, 0, parents, penalty_discount=1.0) == pinned


def test_ges_result_independent_of_ambient_blas_threads():
    """``ges`` pins BLAS internally, so its result does not depend on the caller's thread cap."""

    x = _gaussian_sem(0, 600, 10, 0.4)
    with threadpool_limits(limits=1):
        r1 = ges(x)
    with threadpool_limits(limits=4):
        r4 = ges(x)
    assert np.array_equal(r1[0].to_numpy(), r4[0].to_numpy())
    assert r1[1] == r4[1]


def test_parity_on_degenerate_covariance():
    """Serial and pooled GES agree on near-duplicate columns the column check accepts.

    GES never scores a parent set that holds both columns of a near-duplicate pair here, so every
    delta stays on the fast path; the test covers the near-collinear scores, not the fallback to
    full scores.
    """
    rng = np.random.default_rng(3)
    base = rng.standard_normal((400, 6))
    # Near-duplicate columns, kept just far enough apart for the column check to accept them.
    x = np.hstack([base, base[:, :2] + 1e-5 * rng.standard_normal((400, 2))])
    serial_struct, serial_score = ges(x)
    par_struct, par_score = _parallel(x, 3)
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy())
    assert serial_score == par_score


def test_collect_reraises_worker_exception():
    """Collecting a failed worker task raises its original exception."""
    from concurrent.futures import Future

    fut: Future = Future()
    fut.set_exception(ValueError("worker boom"))
    with pytest.raises(ValueError, match="worker boom"):
        par.collect([fut])


def test_collect_wraps_broken_pool():
    """A killed worker surfaces loudly, naming the serial workaround."""
    from concurrent.futures import Future
    from concurrent.futures.process import BrokenProcessPool

    fut: Future = Future()
    fut.set_exception(BrokenProcessPool("worker died"))
    with pytest.raises(RuntimeError, match="ANDREY_N_JOBS=1"):
        par.collect([fut])


def test_submit_to_a_broken_pool_names_the_guard():
    """A ``submit`` to a pool whose worker died raises the guard message."""
    import os
    from concurrent.futures.process import BrokenProcessPool

    pool = par.ProcessPool(1, par.pick_context(), par.pin_blas, ())
    try:
        with pytest.raises(BrokenProcessPool):
            pool.submit(os._exit, 1).result()  # the worker exits, which breaks the pool
        with pytest.raises(RuntimeError, match="workers failed to start") as failed:
            pool.submit(abs, 1)
        assert isinstance(failed.value.__cause__, BrokenProcessPool)
        assert 'if __name__ == "__main__":' in str(failed.value)
    finally:
        pool.shutdown(wait=True)


# --- the measured density-aware crossover gate ----------------------------------------------------


def test_no_pool_below_work_gate(monkeypatch):
    """GES stays in-process below the work threshold and matches serial output."""
    monkeypatch.setenv("ANDREY_GES_PARALLEL_MIN_WORK", str(10**18))  # unreachable gate

    def _boom(*args, **kwargs):
        raise AssertionError("pool created below the work gate")

    monkeypatch.setattr(pg, "_create_pool", _boom)
    x = _gaussian_sem(0, 600, 10, 0.4)
    serial_struct, serial_score = ges(x)
    with backend.config(n_jobs=4):
        par_struct, par_score = ges(x)  # gate never crossed -> in-process path, no pool
    assert np.array_equal(serial_struct.to_numpy(), par_struct.to_numpy())
    assert serial_score == par_score


def test_parity_mixed_gate(monkeypatch):
    """A GES run that crosses the work threshold matches serial output."""
    # Below the work of the first and the busiest forward passes, above that of most others.
    monkeypatch.setenv("ANDREY_GES_PARALLEL_MIN_WORK", "200")
    created: list[int] = []
    real = pg._create_pool
    monkeypatch.setattr(pg, "_create_pool", lambda *a, **k: (created.append(1), real(*a, **k))[1])
    x = _gaussian_sem(0, 600, 30, 0.3)
    serial_struct, serial_score = ges(x)  # workers=1: the serial oracle
    with backend.config(n_jobs=4):
        mixed_struct, mixed_score = ges(x)
    assert created, "no pass crossed the gate -- not a mixed run"
    assert np.array_equal(serial_struct.to_numpy(), mixed_struct.to_numpy())
    assert serial_score == mixed_score


def test_forward_work_estimate_is_density_aware():
    """The forward work estimate is higher for a dense graph of the same size."""
    n = 20
    sparse = np.zeros((n, n), dtype=np.int8)
    dense = np.zeros((n, n), dtype=np.int8)
    from andrey.core.structure import TAIL

    for i in range(8):  # an undirected clique among the first 8 nodes
        for j in range(i + 1, 8):
            dense[i, j] = dense[j, i] = TAIL
    w_sparse = sum(pg.forward_work_per_target(sparse, None))
    w_dense = sum(pg.forward_work_per_target(dense, None))
    assert w_dense > 10 * w_sparse  # 2^7 per clique candidate dwarfs the sparse all-singleton scan


def test_work_estimate_never_overflows_at_high_degree():
    """The degree cap keeps the estimate an ``int`` even on a large near-complete graph."""
    n = 60
    adj = np.ones((n, n), dtype=np.int8)  # every off-diagonal TAIL -> undirected near-clique
    np.fill_diagonal(adj, 0)
    assert isinstance(sum(pg.forward_work_per_target(adj, None)), int)
    assert isinstance(sum(pg.backward_work_per_target(n, pg.neighborhood_state(adj))), int)


# --- load-balanced degree-aware chunking + cross-pass cache ---------------------------------------


def test_balanced_chunks_exact_cover():
    """Balanced chunks contain every target exactly once and have no empty chunk."""
    from itertools import chain

    rng = np.random.default_rng(0)
    for _ in range(60):
        n = int(rng.integers(1, 60))
        work = rng.integers(0, 1000, size=n).tolist()
        for k in (1, 2, 3, 7, n, n + 3):
            chunks = par.balanced_chunks(work, k)
            assert sorted(chain.from_iterable(chunks)) == list(range(n))
            assert all(chunks)  # no empty chunk


def test_balanced_chunks_reduce_skew():
    """On a work-skewed profile the balanced chunker lowers the heaviest chunk vs even ranges."""
    work = [100] * 10 + [1] * 30  # ten heavy targets clustered at one end
    n = len(work)

    def heaviest(chunks):
        return max(sum(work[y] for y in c) for c in chunks)

    assert heaviest(par.balanced_chunks(work, 4)) < heaviest(par.even_chunks(n, 4))


def test_forward_scan_rescores_group_with_mixed_bounds():
    """A group whose passing sources mix a zero bound with a positive one is scored again.

    Target 0 has an empty base with sources 1, 2, and 3. A semi-directed path reaches 3, so 1 and 2
    pass. Source 1's bound is 0 (its delta does not depend on the batch) and source 2's is positive,
    so the group's screening deltas are not exact and the passing sources are scored on their own.
    """
    x = _gaussian_sem(0, 200, 4, 0.5)
    engine = DeltaBICScore(BICScore(x, penalty_discount=1.0))
    scan = pg._ForwardScan([0], engine, 4, None, range(4))
    screening = array("d", [1.0, 2.0, 3.0])  # not deltas, so a returned screening value shows
    scan.groups[0] = {(): (0, 0b1110, 0b1110, screening, array("d", [0.0, 0.5, 0.5]))}
    scan.exact[0] = {}
    scan.reach[(0, 0)] = 0b1001  # y = 0 reaches source 3
    passing, deltas, batch = scan._exact(0, ())
    assert passing == batch == 0b0110
    expected = engine.delta_many_with_base(0, (), [("add", 1), ("add", 2)])
    assert [deltas[pg._position(batch, 1)], deltas[pg._position(batch, 2)]] == expected


def test_forward_scan_refreshes_a_reach_map_before_the_first_graph():
    """The successor masks start as the empty graph's, one per node, so a reach set kept before
    the first pass meets masks of the same length."""
    x = _gaussian_sem(0, 200, 4, 0.5)
    scan = pg._ForwardScan([0], DeltaBICScore(BICScore(x, penalty_discount=1.0)), 4, None, range(4))
    assert scan.succ == [0] * 4
    scan.reach[(0, 0)] = 0b1001
    scan._refresh(np.zeros((4, 4), dtype=np.int8))
    assert scan.reach == {(0, 0): 0b1001}


def _whole_graph_touched(before: np.ndarray | None, after: np.ndarray) -> np.ndarray:
    """The nodes with a changed mark and their undirected neighbors in ``after``, from whole-graph
    comparisons; every node without ``before``."""
    if before is None:
        return np.ones(after.shape[0], dtype=bool)
    diff = before != after
    changed = diff.any(axis=0) | diff.any(axis=1)
    lines = (after == ops.TAIL) & (after.T == ops.TAIL)
    return changed | lines[changed].any(axis=0)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"max_parents": 2},
        {"forbidden": True},
        {"one_edge": True, "all_pairs": True},
        {"sources": (0, 5)},
    ],
    ids=["plain", "max_parents", "forbidden", "one_edge", "sources"],
)
def test_forward_scan_masks_equal_a_whole_graph_read_on_every_refresh(monkeypatch, options):
    """On every refresh of whole fits past 64 nodes, the marked targets and the kept successor,
    adjacency, and undirected-neighbor masks equal those read from the whole graph."""
    d = 70
    x = _gaussian_sem(3, 600, d, 0.06)
    if options.pop("forbidden", False):
        rng = np.random.default_rng(3)
        forbidden = rng.random((d, d)) < 0.2
        np.fill_diagonal(forbidden, False)
        options["constraints"] = Constraints(
            forbidden, np.zeros((d, d), dtype=bool), np.full(d, -1)
        )
    real_touched, real_refresh = pg._touched, pg._ForwardScan._refresh
    marked = []

    def touched(before, after):
        out = real_touched(before, after)
        assert np.array_equal(out, _whole_graph_touched(before, after))
        if before is not None:
            marked.append(int(out.sum()))
        return out

    def refresh(self, adj):
        real_refresh(self, adj)
        tails = adj == ops.TAIL
        assert self.succ == _bitset.row_masks(tails)
        assert self.adjacent == _bitset.row_masks(adj != ops.NULL)
        assert self.lines == _bitset.row_masks(tails & tails.T)

    monkeypatch.setattr(pg, "_touched", touched)
    monkeypatch.setattr(pg._ForwardScan, "_refresh", refresh)
    with threadpool_limits(limits=1):
        adj, _ = ges(x, workers=1, **options)
    assert (adj.to_numpy() != ops.NULL).sum() > 2 * d  # the fit made many moves
    assert len(marked) > d and max(marked) < d  # each refresh after the first marks some targets


@pytest.mark.parametrize("cover", [False, True])
def test_forward_scan_refreshed_moves_apart_enumerates_as_a_fresh_scan(monkeypatch, cover):
    """A scan refreshed on graphs of a fit one to four moves apart, and then on the fit's result,
    keeps the masks a whole-graph read gives and the groups a scan new on each graph enumerates."""
    d = 70
    x = _gaussian_sem(5, 600, d, 0.06)
    graphs = []
    real_refresh = pg._ForwardScan._refresh

    def record(self, adj):
        graphs.append(adj.copy())
        real_refresh(self, adj)

    monkeypatch.setattr(pg._ForwardScan, "_refresh", record)
    with threadpool_limits(limits=1):
        result, _ = ges(x, workers=1)
    monkeypatch.setattr(pg._ForwardScan, "_refresh", real_refresh)
    rng = np.random.default_rng(5)
    at = np.cumsum(rng.integers(1, 5, size=len(graphs)))
    sequence = [graphs[i] for i in at[at < len(graphs)]] + [result.to_numpy().astype(np.int8)]
    assert len(sequence) > 10
    engine = DeltaBICScore(BICScore(x, penalty_discount=1.0))
    kept = pg._ForwardScan(range(d), engine, d, None, range(d), cover=cover)
    for adj in sequence:
        kept._refresh(adj)
        fresh = pg._ForwardScan(range(d), engine, d, None, range(d), cover=cover)
        fresh._refresh(adj)
        assert (kept.succ, kept.adjacent, kept.lines) == (fresh.succ, fresh.adjacent, fresh.lines)
        for y in range(d):
            assert {b: g[:2] for b, g in kept.groups[y].items()} == {
                b: g[:2] for b, g in fresh.groups[y].items()
            }


@pytest.mark.parametrize("option", ["plain", "cover", "max_parents", "forbidden"])
def test_forward_scan_after_worker_passes_selects_as_a_fresh_scan(monkeypatch, option):
    """A scan that leaves runs of a fit's passes to the workers (:meth:`skip`) keeps the masks and
    groups of a new scan on each graph it scans, and selects the same move."""
    d = 70
    x = _gaussian_sem(7, 600, d, 0.06)
    options: dict = {}
    forbidden = None
    if option == "max_parents":
        options["max_parents"] = 2
    if option == "forbidden":
        forbidden = np.random.default_rng(3).random((d, d)) < 0.2
        np.fill_diagonal(forbidden, False)
        options["constraints"] = Constraints(
            forbidden, np.zeros((d, d), dtype=bool), np.full(d, -1)
        )
    graphs = []
    real_refresh = pg._ForwardScan._refresh

    def record(self, adj):
        graphs.append(adj.copy())
        real_refresh(self, adj)

    monkeypatch.setattr(pg._ForwardScan, "_refresh", record)
    with threadpool_limits(limits=1):
        ges(x, workers=1, **options)
    monkeypatch.setattr(pg._ForwardScan, "_refresh", real_refresh)
    engine = DeltaBICScore(BICScore(x, penalty_discount=1.0))

    def scan() -> pg._ForwardScan:
        return pg._ForwardScan(
            range(d),
            engine,
            d,
            options.get("max_parents"),
            range(d),
            forbidden,
            cover=option == "cover",
        )

    rng = np.random.default_rng(7)
    kept = scan()
    scanned = skipped = 0
    for adj in graphs:
        kept.pending(adj)
        if rng.random() < 0.6:
            kept.skip(adj)
            skipped += 1
            continue
        best = kept.best(adj)
        fresh = scan()
        assert best == fresh.best(adj)
        assert (kept.succ, kept.adjacent, kept.lines) == (fresh.succ, fresh.adjacent, fresh.lines)
        for y in range(d):
            assert {b: g[:2] for b, g in kept.groups[y].items()} == {
                b: g[:2] for b, g in fresh.groups[y].items()
            }
        scanned += 1
    assert scanned > 10 and skipped > 10


def _check_groups(scan: pg._ForwardScan, engine: DeltaBICScore) -> int:
    """Check that each group holds one batch's deltas and bounds and screens by them, and return
    the number of groups whose batch holds sources beyond the group's."""
    wider = 0
    for y, groups in scan.groups.items():
        screened: dict[tuple[int, ...], set[int]] = {}
        for low, x, _t_index, _T, base in scan.screened[y]:
            screened.setdefault(base, set()).add(x)
            _clique, _sources, batch, deltas, bounds = groups[base]
            i = pg._position(batch, x)
            assert low == (-math.inf if bounds[i] == math.inf else deltas[i] - bounds[i])
        for base, (_clique, sources, batch, deltas, bounds) in groups.items():
            assert batch & sources == sources
            wider += batch != sources
            fresh: list[float] = []
            moves = [("add", u) for u in _bitset.nodes(batch)]
            scored = engine.delta_many_with_base(y, base, moves, bounds=fresh)
            assert deltas.tobytes() == array("d", scored).tobytes()
            assert bounds.tobytes() == array("d", fresh).tobytes()
            at = {x: pg._position(batch, x) for x in _bitset.nodes(sources)}
            low = {
                x: -math.inf if bounds[i] == math.inf else deltas[i] - bounds[i]
                for x, i in at.items()
            }
            assert screened.get(base, set()) == {x for x, v in low.items() if v < -pg.EPS_IMPROVE}
    return wider


def test_forward_scan_keeps_under_32_bytes_per_pair_after_the_first_pass():
    """The first pass on the empty graph keeps under 32 bytes per ordered pair of variables.

    Each group keeps its scored sources as a bitmask and their deltas and bounds as two arrays of
    floats, 16 bytes per pair. The rest is the screened candidates and the kept graph. Each group
    holds the deltas and bounds of one batch over its sources.
    """
    d = 300
    x = _gaussian_sem(0, 300, d, 2.0 / (d - 1))
    engine = DeltaBICScore(BICScore(x, penalty_discount=1.0))
    scan = pg._ForwardScan(range(d), engine, d, None, range(d))
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        scan.best(np.zeros((d, d), dtype=np.int8))
        gc.collect()
        kept = tracemalloc.get_traced_memory()[0] - before
    finally:
        tracemalloc.stop()
    assert kept < 32 * d * (d - 1)
    assert _check_groups(scan, engine) == 0


def test_forward_scan_reads_a_kept_batch_at_each_source_position():
    """A target enumerated again keeps a base's batch while it covers the base's sources, and
    screens each source by the delta and bound at its position in that batch."""
    d = 40
    x = _gaussian_sem(0, 500, d, 0.1)
    engine = DeltaBICScore(BICScore(x, penalty_discount=1.0))
    scan = pg._ForwardScan(range(d), engine, d, None, range(d))
    adj = np.zeros((d, d), dtype=np.int8)
    wider = 0
    for _ in range(12):
        best = scan.best(adj)
        wider += _check_groups(scan, engine)
        if best is None:
            break
        _key, source, y, T = best
        adj = ops.insert_cpdag(adj, source, y, T)
    assert wider > 0


def test_pool_created_once_spans_passes(monkeypatch):
    """A GES run with multiple passes creates only one worker pool."""
    calls: list[int] = []
    real = pg._create_pool

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pg, "_create_pool", counting)
    x = _gaussian_sem(0, 400, 40, 0.1)  # many passes: a per-pass pool would show many calls
    with _force_pool(), backend.config(n_jobs=4):
        ges(x)
    assert sum(calls) == 1  # created lazily once, reused -> not re-spawned per pass


# --- transitive parity (GFCI delegates to ges()) --------------------------------------------------


def test_gfci_transitive_parity():
    """Worker count does not change the GFCI output structure."""
    import andrey

    x = _gaussian_sem(0, 600, 10, 0.4)
    serial = andrey.gfci(x)
    with _force_pool(), backend.config(n_jobs=4):
        parallel = andrey.gfci(x)
    assert np.array_equal(serial.structure.to_numpy(), parallel.structure.to_numpy())
    assert serial.structure.kind == parallel.structure.kind


# --- worker boot (preloaded forkserver template, eager concurrent spawn) --------------------------

import importlib.util  # noqa: E402
import multiprocessing as mp  # noqa: E402


def test_forkserver_template_preloads_worker_modules():
    """The forkserver preloads importable worker modules and preserves ``__main__``.

    Invalid preload names are silently skipped, so each name is checked for importability.
    """
    if "forkserver" not in mp.get_all_start_methods():
        pytest.skip("forkserver unavailable on this platform")
    ctx = par.pick_context()
    assert ctx is mp.get_context("forkserver")
    for name in par._FORKSERVER_PRELOAD:
        assert importlib.util.find_spec(name) is not None, f"preload names a missing module: {name}"
    from multiprocessing import forkserver

    registered = set(forkserver._forkserver._preload_modules)
    assert set(par._FORKSERVER_PRELOAD) <= registered
    assert "__main__" in registered, "registering a preload dropped the stdlib default"


# d=100: the covariance (80 KB) exceeds the 64 KiB pipe buffer, so each boot write blocks until its
# worker reads it.
@pytest.mark.parametrize("d", [6, 100])
def test_workers_are_live_at_construction(d):
    """Each pool has a live worker before dispatch, including with a large boot payload."""
    x = _gaussian_sem(0, 200, d, 0.3 if d < 10 else 0.02)
    score = BICScore(x, penalty_discount=1.0)
    wset = pg._create_pool(
        score.cov,
        score.n,
        d,
        score.penalty_discount,
        score.ebic_gamma,
        "tok",
        workers=3,
        ranks=list(range(d)),
    )
    try:
        assert len(wset._pools) == 3
        for pool in wset._pools:
            procs = list(pool._processes.values())
            assert len(procs) == 1 and procs[0].is_alive()
    finally:
        wset.close()


def test_broken_worker_surfaces_at_construction():
    """A worker that cannot boot fails the constructor, not the first mid-pass dispatch."""
    with pytest.raises(RuntimeError, match="ANDREY_N_JOBS=1"):
        par.StableWorkerSet(4, 2, pg._init_worker, ("not a cov",))  # wrong arity: the boot dies


# --- a script without the ``__main__`` guard ------------------------------------------------------

import pathlib  # noqa: E402
import subprocess  # noqa: E402

_SCRIPT = """\
import numpy as np
import andrey

rng = np.random.default_rng(0)
X = rng.standard_normal((200, {d}))
{call}
"""

# No independence: every pass reaches the pool.
_PC = "andrey.pc(X @ rng.standard_normal((X.shape[1], X.shape[1])))"


# Where a worker's start data hold the 120-variable matrix and exceed the pipe buffer, as on macOS,
# the parent's write finds no reader (``BrokenPipeError``). Where they stay small (d=8; the shared
# matrix on Linux; Windows, where the arguments travel in a file), the parent waits for a pid or
# result that never arrives (``EOFError`` under forkserver, ``BrokenProcessPool`` under spawn).
# GIES and GFCI call ``ges()``, so GES stands for them. PC's skeleton pool stands for the other
# methods, which also start their workers through ``ProcessPool``.
@pytest.mark.parametrize(
    "call,d,guarded",
    [
        ("andrey.ges(X)", 8, False),
        ("andrey.ges(X)", 120, False),
        ("andrey.ges(X)", 8, True),
        (_PC, 8, False),
        (_PC, 120, False),
        (_PC, 8, True),
    ],
    ids=["ges-8-False", "ges-120-False", "ges-8-True", "pc-8-False", "pc-120-False", "pc-8-True"],
)
def test_script_without_main_guard(tmp_path, call, d, guarded):
    """An unguarded script gets the guard-first message; the same script guarded runs."""
    if guarded:
        call = f'if __name__ == "__main__":\n    {call}'
    script = tmp_path / "fit.py"  # a real file: forkserver and spawn re-import ``__main__`` by path
    script.write_text(_SCRIPT.format(d=d, call=call))
    src_dir = str(pathlib.Path(pg.__file__).resolve().parents[2])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src_dir, os.environ.get("PYTHONPATH")])),
        "ANDREY_N_JOBS": "2",
        "ANDREY_GES_PARALLEL_MIN_WORK": "0",
        "ANDREY_SKELETON_PARALLEL_MIN_WORK": "0",
    }
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
    )
    if guarded:
        assert proc.returncode == 0, proc.stderr
        return
    assert proc.returncode != 0
    last = proc.stderr.strip().splitlines()[-1]
    assert last.startswith("RuntimeError: parallel-search workers failed to start"), last
    assert last.index('if __name__ == "__main__":') < last.index("out of memory"), last
    assert "ANDREY_N_JOBS=1" in last, last


# --- the forkserver's socket on a file system that rejects chmod ----------------------------------
# The forkserver chmods its Unix socket in ``TMPDIR``; a parallel file system can reject that call
# (``EOPNOTSUPP``). The tests stand in for it with a rejecting ``chmod``, or with a stub for the
# probe and the start.

import errno  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import warnings  # noqa: E402

from andrey.core.warning_policy import PerformanceWarning  # noqa: E402

needs_forkserver = pytest.mark.skipif(
    "forkserver" not in mp.get_all_start_methods(), reason="forkserver unavailable on this platform"
)


def _reject_chmod(path, *args, **kwargs):
    raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP), str(path))


@pytest.fixture
def forkserver_decision():
    """Start and end a test with no recorded decision on where the forkserver's socket goes."""
    par._forkserver_starts.cache_clear()
    yield
    par._forkserver_starts.cache_clear()


@needs_forkserver
def test_socket_probe_reports_whether_the_directory_holds_it(monkeypatch):
    """The probe accepts a usable directory and rejects a missing one, a socket path past the
    platform's limit, or a rejected chmod."""
    # pytest's tmp_path can itself overrun the limit (104 bytes on macOS), so the base is short.
    with tempfile.TemporaryDirectory(dir="/tmp") as base:
        assert par._holds_forkserver_socket(base)
        assert not par._holds_forkserver_socket(os.path.join(base, "missing"))
        deep = os.path.join(base, "d" * 120)
        os.mkdir(deep)
        assert not par._holds_forkserver_socket(deep)
        os.rmdir(deep)
        with monkeypatch.context() as patch:
            patch.setattr(os, "chmod", _reject_chmod)
            assert not par._holds_forkserver_socket(base)
        assert os.listdir(base) == [], "the probe left files behind"


@needs_forkserver
def test_forkserver_socket_moves_off_a_tmpdir_that_rejects_it(
    forkserver_decision, monkeypatch, tmp_path
):
    """The server starts with its socket in a node-local directory and the temporary one returns."""
    from multiprocessing import forkserver

    bad, local = str(tmp_path), par._NODE_LOCAL_DIRS[0]
    monkeypatch.setattr(tempfile, "tempdir", bad)
    monkeypatch.setattr(par, "_holds_forkserver_socket", lambda base: base != bad)
    started = []
    monkeypatch.setattr(forkserver, "ensure_running", lambda: started.append(tempfile.gettempdir()))
    with pytest.warns(PerformanceWarning, match=re.escape(repr(local))) as caught:
        ctx = par.pick_context()
    assert repr(bad) in str(caught[0].message)
    assert ctx.get_start_method() == "forkserver"
    assert started == [local]
    assert tempfile.gettempdir() == bad, "the directory change outlived the start"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert par.pick_context() is ctx  # decided once per process: no second start or warning
    assert started == [local]


@needs_forkserver
@pytest.mark.parametrize("start_fails", [False, True], ids=["no directory holds it", "start fails"])
@pytest.mark.parametrize("safe,method", [(True, "fork"), (False, "spawn")])
def test_forkserver_is_replaced_when_its_socket_cannot_be_placed(
    forkserver_decision, monkeypatch, tmp_path, start_fails, safe, method
):
    """Without a socket directory the pool starts with ``fork`` or ``spawn``, and says so."""
    from multiprocessing import forkserver

    bad = str(tmp_path)
    monkeypatch.setattr(tempfile, "tempdir", bad)
    monkeypatch.setattr(par, "_holds_forkserver_socket", lambda base: start_fails and base != bad)

    def start():
        if not start_fails:
            raise AssertionError("no directory holds the socket, so the server must not start")
        raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP))

    monkeypatch.setattr(forkserver, "ensure_running", start)
    monkeypatch.setattr(par, "fork_safe", lambda: safe)
    with pytest.warns(PerformanceWarning, match=re.escape(repr(method))) as caught:
        ctx = par.pick_context()
    assert repr(bad) in str(caught[0].message)
    assert ctx.get_start_method() == method
    assert tempfile.gettempdir() == bad


_REJECTED_TMPDIR_SCRIPT = """\
import errno
import os
import warnings

import numpy as np

import andrey


def rejecting(real_chmod, tmpdir):
    def chmod(path, *args, **kwargs):
        if str(path).startswith(tmpdir):
            raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP), str(path))
        return real_chmod(path, *args, **kwargs)

    return chmod


if __name__ == "__main__":
    os.chmod = rejecting(os.chmod, os.environ["TMPDIR"])
    X = np.random.default_rng(0).standard_normal((300, 10))
    X[:, 1:] += 0.6 * X[:, :-1]
    serial = andrey.ges(X)
    with andrey.config(n_jobs=2), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pooled = andrey.ges(X)
    print(np.array_equal(serial.structure.to_numpy(), pooled.structure.to_numpy()))
    print(*(str(w.message) for w in caught), sep="\\n")
"""


@needs_forkserver
def test_pool_starts_with_tmpdir_on_a_file_system_that_rejects_chmod(tmp_path):
    """A fit on two workers completes with the serial answer when ``TMPDIR`` rejects the socket."""
    rejected = tmp_path / "rejected"
    rejected.mkdir()
    script = tmp_path / "fit.py"
    script.write_text(_REJECTED_TMPDIR_SCRIPT)
    src_dir = str(pathlib.Path(pg.__file__).resolve().parents[2])
    env = {
        **os.environ,
        "TMPDIR": str(rejected),
        "PYTHONPATH": os.pathsep.join(filter(None, [src_dir, os.environ.get("PYTHONPATH")])),
        "ANDREY_GES_PARALLEL_MIN_WORK": "0",
    }
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    identical, *messages = proc.stdout.splitlines()
    assert identical == "True"
    assert any(str(rejected) in m and "forkserver" in m for m in messages), proc.stdout


@pytest.mark.parametrize("seed", range(30))
def test_kept_reach_sets_match_a_fresh_traversal(seed):
    """Every reach set kept across a change of successors equals the traversal on the new ones.

    The graphs reach past 64 nodes. An entry none of whose nodes changed successors is always kept.
    """

    rng = np.random.default_rng(seed)
    d = int(rng.integers(2, 150))
    tails = rng.random((d, d)) < 2.0 / d
    np.fill_diagonal(tails, False)
    before = _bitset.row_masks(tails)
    reach = {}
    for _ in range(20):
        start = int(rng.integers(0, d))
        clique = _bitset.bitmask(v for v in range(d) if v != start and rng.random() < 0.1)
        reach[(start, clique)] = _bitset.semidirected_reach_set(before, start, clique)
    flips = rng.integers(0, d, size=(int(rng.integers(1, 6)), 2))
    for u, v in flips.tolist():
        if u != v:
            tails[u, v] = not tails[u, v]
    after = _bitset.row_masks(tails)
    changed = _bitset.bitmask(u for u in range(d) if before[u] != after[u])
    kept = pg._kept_reach(dict(reach), before, after)
    for (start, clique), seen in kept.items():
        assert seen == _bitset.semidirected_reach_set(after, start, clique), (seed, start)
    for key, seen in reach.items():
        if not seen & changed:
            assert key in kept, (seed, key)


def _backward_from(edges, x, **kwargs):
    """The class the deletions reach from the DAG of ``edges``, and the class they start from."""
    p = x.shape[1]
    dag = np.zeros((p, p), dtype=bool)
    for cause, effect in edges:
        dag[cause, effect] = True
    start = dag2cpdag(endpoint_marks(dag))
    found = pg.run_ges(
        start.copy(),
        BICScore(x),
        p,
        None,
        workers=1,
        ranks=list(range(p)),
        forward=False,
        **kwargs,
    )
    return found, start


def _orthogonal_noise(p: int) -> np.ndarray:
    noise = np.random.default_rng(1).normal(size=(500, p))
    return np.linalg.qr(noise - noise.mean(axis=0))[0] * np.sqrt(500)


def test_the_backward_phase_ends_at_a_graph_with_too_many_deletions_to_score():
    # Deleting 0 -> 2 leaves 1 to 5 an undirected clique, which has more deletions to score than the
    # first graph, whose edges out of 1 and 2 are directed. The deletion of 6 - 7 gains less, so it
    # comes second.
    clique = [(a, b) for a in range(1, 6) for b in range(a + 1, 6)]
    x = _orthogonal_noise(8)
    x[:, 7] += 0.05 * x[:, 6]
    for cause, effect in clique:
        x[:, effect] += 0.9 * x[:, cause]
    edges = [*clique, (0, 2), (6, 7)]
    found, start = _backward_from(edges, x)
    assert not found[0, 2] and not found[2, 0] and not found[6, 7]
    first = sum(pg.backward_work_per_target(8, pg.neighborhood_state(start)))
    found, _ = _backward_from(edges, x, max_work=first)
    assert not found[0, 2] and not found[2, 0] and found[6, 7]
    found, _ = _backward_from(edges, x, max_work=first - 1)
    np.testing.assert_array_equal(found, start)


def test_each_deletion_leaves_a_class_with_a_dag_the_order_allows():
    # 0 -> 1 <- 2 with 0 -> 2. Deleting 0 - 2 makes 1 a collider, which no DAG has with 1 before 2.
    x = _orthogonal_noise(4)
    x[:, 1] += x[:, 0] + x[:, 2]
    before = np.zeros((4, 4), dtype=bool)
    before[1, 3] = before[3, 2] = before[1, 2] = True
    none = np.zeros_like(before)
    known = Constraints(none, none, np.full(4, -1))
    edges = [(0, 1), (0, 2), (1, 2)]
    free, start = _backward_from(edges, x, constraints=known)
    assert compatible_dag(free, known, before) is None
    kept, _ = _backward_from(edges, x, constraints=known, precedence=before)
    np.testing.assert_array_equal(kept, start)
