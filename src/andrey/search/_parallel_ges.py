"""Parallel GES candidate scans using :mod:`andrey.search._parallel`.

Each greedy pass scans Insert or Delete candidates and applies the best improving move. For each
target, candidates sharing ``base = sorted(NA u T u Pa)`` are scored in one batched Schur
``delta_many_with_base`` call. Fixed target ownership preserves arithmetic and reuses worker
caches across passes.

The move key is :func:`move_key`: ``stable_key(delta, n)``, which quantizes ``delta / n``, then the
:func:`~andrey.core.ties.tie_ranks` of ``x``, of ``y``, and of the subset ``T`` or ``H``. Moves
with equal quantized deltas are chosen by ranks that follow the columns, so reordering the columns
reorders the CPDAG the same way. Each key is unique, so the CPDAG is byte-identical across
partitions and worker assignments.

The forward phase keeps each target's Insert candidates between passes and enumerates them again
only for the targets a move touches (:class:`_ForwardScan`); it selects the move a full scan of
every target selects.

A parent cap (``cap``) holds on the CPDAG after every move of either phase: no DAG of its class
gives a node more than ``cap`` parents (:func:`~andrey.search.operators.exceeds_parent_cap`). A
scan never selects a move whose rebuilt CPDAG breaks it (:func:`_breaks_cap`), so the move it
returns is the best of those that keep it; an Insert whose scored family alone exceeds it is left
out before scoring (:func:`_over_cap`).

Columns no other column may cause (``sources``, such as an environment index) are never the target
of an Insert, and after each move the whole graph is rebuilt with their edges directed out of them
(:func:`out_of`), so the search moves over partially directed graphs in which no source has a
parent.

``ges()`` uses :func:`run_ges`; ``workers=1`` scans all targets in-process. The objective is
recomputed from the final CPDAG by :func:`andrey.search.ges.recompute_objective`.
"""

from __future__ import annotations

import heapq
import math
from array import array
from collections.abc import Callable, Iterable, Sequence
from typing import Protocol

import numpy as np

from andrey.core import _bitset, _checkpoint, env
from andrey.core.knowledge import Constraints, admits, compatible_dag
from andrey.core.orient import cpdag_of_pdag, orient_out_of
from andrey.core.score import BICScore, LocalScore, ebic_step
from andrey.core.score_delta import DeltaBICScore, FullScoreDelta
from andrey.core.ties import EPS_IMPROVE, KEY_DP, stable_key
from andrey.search import _parallel as par
from andrey.search import calibrate
from andrey.search import operators as ops

# A chunk best, or ``None`` when the chunk has no improving operator. ``key`` is the total-order
# reduce key from :func:`move_key`; ``T`` / ``H`` carry the move to apply.
ForwardResult = tuple[tuple, int, int, tuple[int, ...]] | None  # (key, x, y, T)
BackwardResult = tuple[tuple, int, int, tuple[int, ...]] | None  # (key, x, y, H)
# Moves a scan skips, by the move part of their :func:`move_key`, ``key[1:]``: under background
# knowledge, the moves whose class admits no DAG that satisfies it on the current graph.
Excluded = set[tuple[int, int, tuple[int, ...]]] | None


def move_key(
    delta: float, n: int, x: int, y: int, subset: Iterable[int], ranks: Sequence[int]
) -> tuple:
    """The reduce key of the move of edge ``x``-``y`` with ``subset`` (``T`` or ``H``); lower wins.

    ``(stable_key(delta, n), ranks[x], ranks[y], sorted ranks of subset)``, with ``ranks`` from
    :func:`~andrey.core.ties.tie_ranks`. A candidate's ``(x, y, subset)`` is unique in a pass, so
    the key is too.
    """
    return (stable_key(delta, n), ranks[x], ranks[y], tuple(sorted(ranks[v] for v in subset)))


def reduce_best(
    results: Sequence[ForwardResult | BackwardResult],
) -> ForwardResult | BackwardResult:
    """Select the best chunk by its :func:`move_key` in ``r[0]``.

    Uses :func:`andrey.search._parallel.reduce_best`. Each ``(x, y, subset)`` belongs to one target
    partition; unique keys make strict-``<`` reduction independent of completion order.
    """
    return par.reduce_best(results, key=lambda r: r[0])


class DeltaEngine(Protocol):
    """A move scorer: raw local-score deltas for single add/remove moves off a shared base.

    Satisfied by the PURE Schur :class:`~andrey.core.score_delta.DeltaBICScore` (BIC) and by
    :class:`~andrey.core.score_delta.FullScoreDelta`, which differences two full scores, for BDeu
    and the mixed-data scores.
    """

    @property
    def score_obj(self) -> LocalScore:
        """The local score whose deltas this engine computes."""
        ...

    def delta_many_with_base(
        self,
        i: int,
        base_parents: Sequence[int],
        deltas: Sequence[tuple[str, int]],
        *,
        bounds: list[float] | None = None,
    ) -> list[float]:
        """Return ``[score(i, base +/- u_k) - score(i, base)]`` for the requested moves.

        ``bounds``, when given, receives per move the most its delta can differ when another batch
        over the same base scores it (:func:`andrey.core.score_delta.delta_many_with_base`).
        """
        ...


# Per-graph-state neighborhood precompute shared by every chunk of a pass.
NeighborState = tuple[list[set[int]], list[list[int]], list[set[int]]]


def neighborhood_state(adj: np.ndarray) -> NeighborState:
    """The per-node adjacency sets, directed parents, and undirected neighbors for a graph state.

    Computed once per graph state and shared read-only across chunks. Each chunk reads all node
    sets and lists but iterates only its targets ``[y0, y1)``. Node ``v``'s entries hold the nodes
    of ``ops.adjacent`` (a set), ``ops.parents`` (an ascending list), and
    ``ops.undirected_neighbors`` (a set) of ``v``.
    """
    adj_sets = [set(row) for row in _bitset.row_lists(adj != ops.NULL)]
    par_of = _bitset.row_lists(adj == ops.ARROW)
    nbr = [set(row) for row in _bitset.row_lists((adj == ops.TAIL) & (adj.T == ops.TAIL))]
    return adj_sets, par_of, nbr


def _over_cap(cap: float | None, parents: int) -> bool:
    """Whether ``parents`` parents exceed ``cap``; never when ``cap`` is ``None``.

    An Insert scored off ``base`` gives its target a DAG of the new class in which the target's
    parents are ``base`` and the source, so the class's most parents for the target is at least
    ``len(base) + 1``. An Insert whose ``len(base) + 1`` exceeds the cap is never allowed, whatever
    the rebuild does.
    """
    return cap is not None and parents > cap


def _breaks_cap(
    adj: np.ndarray, rebuilt: Callable[..., np.ndarray], move: tuple, cap: float | None
):
    """Whether some DAG of the class of the CPDAG after ``rebuilt(adj.copy(), *move)`` gives a node
    more than ``cap`` parents.

    ``rebuilt`` is :func:`~andrey.search.operators.insert_cpdag` or ``delete_cpdag``, or one of
    them as :func:`out_of` makes it, ``move`` its ``(x, y, subset)``. The rebuild can direct or
    undirect edges far from the move, so the graph after it is the one checked.
    """
    return cap is not None and ops.exceeds_parent_cap(rebuilt(adj.copy(), *move), cap)


def out_of(
    apply: Callable[[np.ndarray, int, int, Iterable[int]], None], sources: Sequence[int]
) -> Callable[[np.ndarray, int, int, Iterable[int]], np.ndarray]:
    """``apply``, :func:`~andrey.search.operators.apply_insert` or ``apply_delete``, as a move that
    rebuilds the whole graph and keeps ``sources`` without a parent.

    The returned move applies ``apply`` to the graph in place and returns the CPDAG of a consistent
    extension of the result (:func:`~andrey.core.orient.cpdag_of_pdag`) with every edge at
    ``sources`` directed out of them and Meek's rules applied
    (:func:`~andrey.core.orient.orient_out_of`). On a graph that directs every edge at ``sources``
    out of them, a move whose target is not a source neither adds an edge into one nor reorients
    one of its edges, since no source is an undirected neighbor, so the extension gives no source
    a parent.
    """

    def move(adj: np.ndarray, x: int, y: int, subset: Iterable[int]) -> np.ndarray:
        apply(adj, x, y, subset)
        return orient_out_of(cpdag_of_pdag(adj), sources)

    return move


def backward_chunk_best(
    targets: Sequence[int],
    adj: np.ndarray,
    delta_engine: DeltaEngine,
    n: int,
    state: NeighborState,
    ranks: Sequence[int],
    kept: dict[tuple[int, tuple[int, ...], int], float] | None = None,
    constraints: Constraints | None = None,
    excluded: Excluded = None,
    cap: float | None = None,
    delete: Callable[..., np.ndarray] = ops.delete_cpdag,
) -> BackwardResult:
    """The best-improving Delete whose target is in ``targets``, by :func:`move_key`.

    Enumerates the chunk's valid Delete candidates score-free (residual-clique check; Delete carries
    no reachability test) and scores each with one scalar ``("remove", x)`` off ``base = sorted(
    residual u Pa u {x})`` -- the PURE Schur remove delta. Improving iff the raw delta is below
    ``-EPS_IMPROVE``; the argmin is over the quantized key. ``kept``, when given, holds each
    ``(y, base, x)``'s delta across passes: a scalar remove depends on nothing else.

    With ``constraints``, a required pair is never deleted, and ``H`` holds no ``h`` whose
    orientation ``y -> h`` or ``x -> h`` is forbidden: such an ``h`` stays in the residual, which
    must still be a clique. A move in ``excluded`` is never selected, nor, under ``cap``, one whose
    CPDAG, rebuilt by ``delete``, breaks it (:func:`_breaks_cap`).
    """
    adj_sets, par_of, nbr = state
    best: BackwardResult = None
    best_key: tuple | None = None
    for y in targets:
        nbrs_y = nbr[y]
        paj = par_of[y]
        pa_set = set(int(p) for p in paj)
        for x in sorted(adj_sets[y]):
            directed = adj[y, x] == ops.ARROW  # x -> y
            undirected = adj[y, x] == ops.TAIL and adj[x, y] == ops.TAIL  # x -- y
            if not (directed or undirected):
                continue
            h0 = sorted(nbrs_y & adj_sets[x])
            h0_set = set(h0)
            candidates = ops.clique_residuals(adj, h0)
            if constraints is not None:
                if constraints.required[x, y] or constraints.required[y, x]:
                    continue
                f = constraints.forbidden
                pinned = {h for h in h0 if f[y, h] or f[x, h]}
                if pinned:
                    candidates = ((i, H) for i, H in candidates if pinned.isdisjoint(H))
            for _h_index, H in candidates:
                residual = h0_set - set(H)
                base = tuple(sorted(residual | pa_set | {int(x)}))
                delta = None if kept is None else kept.get((y, base, x))
                if delta is None:
                    delta = delta_engine.delta_many_with_base(y, base, [("remove", int(x))])[0]
                    if kept is not None:
                        kept[(y, base, x)] = delta
                if delta < -EPS_IMPROVE:
                    key = move_key(delta, n, x, y, H, ranks)
                    if best_key is None or key < best_key:
                        if excluded and key[1:] in excluded:
                            continue
                        if _breaks_cap(adj, delete, (x, y, H), cap):
                            continue
                        best_key = key
                        best = (key, x, y, H)
    return best


# ---- the incremental forward scan ---------------------------------------------------------------
#
# A target's Insert candidates (each source, subset ``T``, and the base it is scored off) depend on
# the target's own marks, the adjacencies among its undirected neighbors, and which of those
# neighbors each source is adjacent to. A move can change them only when it changes a mark of the
# target or of one of the target's undirected neighbors in the new graph, so the candidates of every
# other target are kept. The reachability condition reads the whole graph, so it is checked when a
# candidate is considered for selection.
#
# The selected move is the one a full scan of every target selects, whose deltas come from one batch
# per base of the candidates that pass the reachability check. A kept candidate carries a screening
# delta from one batch of every candidate sharing its base. The two batches round differently, by
# a few units in the last place on well-conditioned data and by any amount when the rank-one
# update cancels, so the delta engine bounds the difference per candidate. A candidate is kept
# under the lowest delta that bound allows, or minus infinity when another batch can take the
# other side of a guard. The scan visits candidates in that order and recomputes each visited
# base group with one batch of the candidates that pass the reachability check, until no lower
# bound can beat the best exact key.
#
# A batch's deltas depend only on the target, the base, and the batch's sources, and its bounds
# hold against any other batch over the same base. So a target enumerated again keeps a base's
# last batch while that batch covers the base's sources, and a delta whose bound is 0 is exact in
# every batch. The nodes a target reaches around a clique depend only on those nodes' successors,
# so a reach set is kept while no successor change among its nodes can cut a path inside it or
# open one out of it (:func:`_kept_reach`).

# A candidate kept for selection: ``(lowest exact delta, x, t_index, T, base)``.
_Screened = tuple[float, int, int, tuple[int, ...], tuple[int, ...]]

# A base's group at one target: ``(clique, sources, batch, deltas, bounds)``. ``clique``,
# ``sources``, and ``batch`` are bitmasks of NA u T, of the group's sources, and of the sources
# scored in one call that covers the group's. ``deltas`` and ``bounds`` hold the screening delta
# and bound of each source of ``batch`` in ascending source order, at its :func:`_position`.
_Group = tuple[int, int, int, "array[float]", "array[float]"]
# A base's exact deltas at one target: ``(passing, deltas, batch)``. ``deltas`` holds the delta of
# each source of ``batch``, a bitmask of sources scored in one call, in ascending source order; it
# serves while the sources of the bitmask ``passing`` pass.
_Exact = tuple[int, "array[float]", int]


def _position(batch: int, x: int) -> int:
    """The index of source ``x`` among the ascending sources of the bitmask ``batch``."""
    return (batch & ((1 << x) - 1)).bit_count()


def _drop(values: array[float], at: list[int]) -> array[float]:
    """``values`` without the entries at the ascending positions ``at``."""
    out = array("d")
    start = 0
    for i in at:
        out += values[start:i]
        start = i + 1
    out += values[start:]
    return out


def _touched(before: np.ndarray | None, after: np.ndarray) -> np.ndarray:
    """A mask of the targets whose Insert candidates can differ between ``before`` and ``after``.

    Those are the nodes with a changed mark and their undirected neighbors in ``after``; every node
    when there is no ``before``.
    """
    d = after.shape[0]
    if before is None:
        return np.ones(d, dtype=bool)
    rows, cols = np.divmod(np.flatnonzero(before.ravel() != after.ravel()), d)
    changed = np.zeros(d, dtype=bool)
    changed[rows] = True
    changed[cols] = True
    at = np.flatnonzero(changed)
    lines = (after[at] == ops.TAIL) & (after[:, at].T == ops.TAIL)
    return changed | lines.any(axis=0)


def _kept_reach(
    reach: dict[tuple[int, int], int], before: list[int], after: list[int]
) -> dict[tuple[int, int], int]:
    """The entries of ``reach`` whose reach set is the same under the successor masks ``after``.

    ``reach`` maps ``(start, clique)`` to :func:`~andrey.core._bitset.semidirected_reach_set` of
    ``before`` around that clique. A reach set ``R`` stays when each of its nodes whose successors
    changed loses no successor in ``R`` and gains none outside ``R`` and the clique: every path
    inside ``R`` remains, and no path leaves it. Every other entry is dropped.
    """
    if not reach:
        return reach
    changed = 0
    for u, (old, new) in enumerate(zip(before, after, strict=True)):
        if old != new:
            changed |= 1 << u
    if not changed:
        return reach
    kept = {}
    for key, seen in reach.items():
        hit = seen & changed
        if hit:
            outside = ~(seen | key[1])
            if any(before[u] & ~after[u] & seen or after[u] & outside for u in _bitset.nodes(hit)):
                continue
        kept[key] = seen
    return kept


class _ForwardScan:
    """The forward pass over fixed targets, keeping each target's candidates between passes.

    :meth:`best` returns the best-improving Insert into the targets on the graph, by
    :func:`move_key`; a move in ``excluded`` is never selected. With ``forbidden`` (``[i, j]``: no
    edge ``i -> j``), neither a source nor a member of ``T`` is forbidden into the target. Under
    ``cap``, an Insert whose family exceeds it is left out before scoring and one whose CPDAG,
    rebuilt by ``insert``, breaks it is never selected. With ``screen`` (a bitmask per target of
    the sources it admits, from :func:`one_edge_screen`), no other source is a candidate for the
    target. With ``cover``, the candidates of a target are the sources :func:`cover_sources` gives
    on the graph being scanned, and a target whose sources changed is enumerated again.
    """

    def __init__(
        self,
        targets: Sequence[int],
        delta_engine: DeltaEngine,
        n: int,
        max_parents: float | None,
        ranks: Sequence[int],
        forbidden: np.ndarray | None = None,
        cap: float | None = None,
        insert: Callable[..., np.ndarray] = ops.insert_cpdag,
        screen: Sequence[int] | None = None,
        cover: bool = False,
    ) -> None:
        self.targets = list(targets)
        self.delta_engine = delta_engine
        self.n = n
        self.max_parents = max_parents
        self.cap = cap
        self.insert = insert
        self.ranks = ranks
        self.everyone = (1 << n) - 1
        self.forbidden = forbidden
        self.screen = screen
        self.cover = cover
        # Per target, the sources admitted on the graph the kept candidates were enumerated on.
        self.sources: Sequence[int] | None = None
        # Per target, the nodes forbidden into it, as bitmasks; None without knowledge.
        self.into = None if forbidden is None else _bitset.row_masks(forbidden.T)
        self.adj: np.ndarray | None = None  # the last pass's graph, in this process or on workers
        # A mask of the targets touched by worker passes since this scan last ran, to enumerate
        # again on its next pass (:meth:`skip`); None when there are none.
        self.stale: np.ndarray | None = None
        # The result of :meth:`pending` on the current pass's graph, until that pass takes it.
        self.waiting: tuple[Sequence[int] | None, np.ndarray] | None = None
        # Per target: each base's group; the candidates that can improve, sorted by lowest exact
        # delta; and each base's last exact deltas.
        self.groups: dict[int, dict[tuple[int, ...], _Group]] = {}
        self.screened: dict[int, list[_Screened]] = {}
        self.exact: dict[int, dict[tuple[int, ...], _Exact]] = {}
        # Each (target, clique mask)'s semi-directed reach set on the kept graph, and the graph's
        # semi-directed successors, adjacent nodes and undirected neighbors as masks, those of the
        # empty graph before the first pass.
        self.reach: dict[tuple[int, int], int] = {}
        self.succ: list[int] = [0] * n
        self.adjacent: list[int] = [0] * n
        self.lines: list[int] = [0] * n

    def best(self, adj: np.ndarray, excluded: Excluded = None) -> ForwardResult:
        """The best-improving Insert into the targets not in ``excluded``, by :func:`move_key`."""
        self._refresh(adj)
        heap = [(moves[0][0], y, 0) for y, moves in self.screened.items() if moves]
        heapq.heapify(heap)
        scored: dict[tuple[int, tuple[int, ...]], _Exact] = {}
        best: ForwardResult = None
        limit = -EPS_IMPROVE  # no candidate whose exact delta exceeds this can be selected
        while heap and heap[0][0] <= limit:
            _low, y, i = heapq.heappop(heap)
            moves = self.screened[y]
            if i + 1 < len(moves):
                heapq.heappush(heap, (moves[i + 1][0], y, i + 1))
            _low, x, _t_index, T, base = moves[i]
            exact = scored.get((y, base))  # this pass's exact deltas and passing sources
            if exact is None:
                exact = scored[(y, base)] = self._exact(y, base)
            passing, deltas, batch = exact
            if not (passing >> x) & 1:
                continue  # a y ~> x path misses the clique
            delta = deltas[_position(batch, x)]
            if not delta < -EPS_IMPROVE:
                continue  # the Insert does not improve
            key = move_key(delta, self.n, x, y, T, self.ranks)
            if best is None or key < best[0]:
                if excluded and key[1:] in excluded:
                    continue
                if _breaks_cap(adj, self.insert, (x, y, T), self.cap):
                    continue
                best = (key, x, y, T)
                # A delta that can still win rounds to this key or below, so it lies within half a
                # quantization step of it; the limit allows two steps as slack against rounding.
                # At a key of minus infinity, only a delta of minus infinity can tie.
                limit = min(-EPS_IMPROVE, self.n * (key[0] + 2 * 10.0**-KEY_DP))
        return best

    def pending(self, adj: np.ndarray) -> tuple[Sequence[int] | None, np.ndarray]:
        """The sources admitted on ``adj`` and a mask of the targets the move from the last pass's
        graph touched.

        Those are the targets :func:`_touched` marks and, under ``cover``, those whose sources
        differ from the last pass's graph. The next :meth:`best` or :meth:`skip` on the same
        ``adj`` reuses them.
        """
        self.waiting = self._pending(adj)
        return self.waiting

    def _pending(self, adj: np.ndarray) -> tuple[Sequence[int] | None, np.ndarray]:
        redo = _touched(self.adj, adj)
        if not self.cover:
            return self.screen, redo
        sources = cover_sources(adj)
        if self.sources is not None:
            moved = [new != old for new, old in zip(sources, self.sources, strict=True)]
            redo = redo | np.array(moved, dtype=bool)
        return sources, redo

    def skip(self, adj: np.ndarray) -> None:
        """Record a worker pass on ``adj``.

        ``adj`` becomes the last pass's graph, and the targets the move to it touched join
        ``stale``. The masks and reach sets stay those of the graph this scan last ran on, which
        :func:`_kept_reach` compares with the next graph.
        """
        self.sources, touched = self._take(adj)
        self.stale = touched if self.stale is None else self.stale | touched
        self.adj = adj.copy()

    def _take(self, adj: np.ndarray) -> tuple[Sequence[int] | None, np.ndarray]:
        """The result of :meth:`pending` on ``adj``, reusing a call's result on it."""
        found, self.waiting = self.waiting, None
        return self._pending(adj) if found is None else found

    def _refresh(self, adj: np.ndarray) -> None:
        """Enumerate again the targets whose candidates differ from the kept graph's.

        Those are the nodes :meth:`pending` marks and the ``stale`` ones. Together they include
        every node with a changed mark since this scan last ran, so only their masks are read again
        from ``adj``; before the first graph :meth:`pending` marks every node.
        """
        self.sources, touched = self._take(adj)
        if self.stale is not None:
            touched, self.stale = touched | self.stale, None
        at = np.flatnonzero(touched)
        rows = adj[at]
        tails = rows == ops.TAIL
        succ = self.succ.copy()
        for v, s, a, line in zip(
            at.tolist(),
            _bitset.row_masks(tails),
            _bitset.row_masks(rows != ops.NULL),
            _bitset.row_masks(tails & (adj[:, at].T == ops.TAIL)),
            strict=True,
        ):
            succ[v], self.adjacent[v], self.lines[v] = s, a, line
        self.reach = _kept_reach(self.reach, self.succ, succ)
        flags = touched.tolist()
        for y in self.targets:
            if flags[y]:
                self._enumerate(y, adj, self.adjacent, self.lines)
        self.adj = adj.copy()
        self.succ = succ

    def _enumerate(self, y: int, adj: np.ndarray, adjacent: list[int], lines: list[int]) -> None:
        """Group ``y``'s clique-valid candidates by base and score each group in one batch.

        ``adjacent`` and ``lines`` hold each node's adjacent nodes and undirected neighbors as
        bitmasks. The candidates are the Inserts ``x -> y`` whose ``NA u T`` is a clique
        (:func:`~andrey.search.operators.clique_extensions`). Sources adjacent to the same
        undirected neighbors of ``y`` share ``NA``, ``t0``, and every subset ``T``, so the subsets
        are enumerated once per such group. A candidate is kept when the lowest exact delta its
        screening delta and bound allow can improve.
        """
        previous = self.groups.get(y, {})
        groups: dict[tuple[int, ...], _Group] = {}
        screened: list[_Screened] = []
        self.groups[y], self.screened[y] = groups, screened
        exact = self.exact.get(y, {})
        self.exact[y] = {}
        parents = np.flatnonzero(adj[y] == ops.ARROW).tolist()
        if self.max_parents is not None and len(parents) > self.max_parents:
            return  # y already carries the maximum admissible parent count.
        if _over_cap(self.cap, len(parents) + 1):
            return  # every family of y holds its parents and one source more.
        pa_set = set(parents)
        nbrs = lines[y]
        nonadjacent = self.everyone & ~adjacent[y] & ~(1 << y)
        if self.sources is not None:
            nonadjacent &= self.sources[y]
            if not nonadjacent:
                return  # the screen admits no non-adjacent source for y.
        free = nbrs  # the undirected neighbors T may hold
        if self.into is not None:
            nonadjacent &= ~self.into[y]
            free &= ~self.into[y]
            if not nonadjacent:
                return  # every source is forbidden into y or already adjacent to it.
        by_na: dict[int, tuple[list[int], int]] = {0: (_bitset.nodes(nonadjacent), nonadjacent)}
        if nbrs:
            lists: dict[int, list[int]] = {}
            for x in by_na[0][0]:
                lists.setdefault(adjacent[x] & nbrs, []).append(x)
            by_na = {na: (xs, _bitset.bitmask(xs)) for na, xs in lists.items()}
        members: dict[tuple[int, ...], tuple[list[tuple[int, int, tuple[int, ...]]], int]] = {}
        for na_mask, (xs, xs_mask) in by_na.items():
            na = _bitset.nodes(na_mask)
            if _over_cap(self.cap, len(pa_set.union(na)) + 1):
                continue  # every base of these sources holds the parents and NA.
            for t_index, T in ops.clique_extensions(adj, na, _bitset.nodes(free & ~na_mask)):
                base = tuple(sorted(pa_set.union(na, T)))
                if _over_cap(self.cap, len(base) + 1):
                    continue
                cands, mask = members.get(base, ([], 0))
                cands.extend((x, t_index, T) for x in xs)
                members[base] = (cands, mask | xs_mask)
        for base, (cands, mask) in members.items():
            cands.sort()  # ascending sources
            sources = [x for x, _, _ in cands]
            kept = previous.get(base)
            scored: Iterable[tuple[float, float]]  # each candidate's screening delta and bound
            if kept is not None and kept[2] & mask == mask:
                batch, deltas, bounds = kept[2:]
                if batch == mask:
                    scored = zip(deltas, bounds)
                else:  # leave out the batch's sources that the group no longer has
                    at = [_position(batch, x) for x in _bitset.nodes(batch & ~mask)]
                    scored = zip(_drop(deltas, at), _drop(bounds, at))
            else:
                bound_list: list[float] = []
                delta_list = self.delta_engine.delta_many_with_base(
                    y, base, [("add", x) for x in sources], bounds=bound_list
                )
                batch, deltas, bounds = mask, array("d", delta_list), array("d", bound_list)
                scored = zip(delta_list, bound_list)
            groups[base] = (_bitset.bitmask(set(base) - pa_set), mask, batch, deltas, bounds)
            if base in exact:
                self.exact[y][base] = exact[base]
            for (x, t_index, T), (delta, bound) in zip(cands, scored, strict=True):
                low = -math.inf if bound == math.inf else delta - bound
                if low < -EPS_IMPROVE:
                    screened.append((low, x, t_index, T, base))
        screened.sort(key=lambda move: move[:3])

    def _exact(self, y: int, base: tuple[int, ...]) -> _Exact:
        """The exact deltas of ``base``'s group at ``y`` and a mask of its passing sources.

        A source passes when no semi-directed ``y ~> x`` path avoids the group's clique. The
        passing sources are scored in one batch. The group's batch serves when it holds exactly the
        passing sources, or when every passing source's bound is 0; otherwise the last exact batch
        serves while the same sources pass.
        """
        clique, sources, batch, deltas, bounds = self.groups[y][base]
        reach = self.reach.get((y, clique))
        if reach is None:
            reach = self.reach[(y, clique)] = _bitset.semidirected_reach_set(self.succ, y, clique)
        passing = sources & ~reach
        if passing.bit_count() == batch.bit_count():
            return passing, deltas, batch
        last = self.exact[y].get(base)
        if last is not None and last[0] == passing:
            return last
        valid = _bitset.nodes(passing)
        if not any(bounds) or all(bounds[_position(batch, x)] == 0.0 for x in valid):
            self.exact[y][base] = (passing, deltas, batch)
            return passing, deltas, batch
        moves = [("add", x) for x in valid]
        exact = array("d", self.delta_engine.delta_many_with_base(y, base, moves))
        self.exact[y][base] = (passing, exact, passing)
        return passing, exact, passing


# ---- GES worker glue (module-level so forkserver/spawn can pickle it by name) --------------------
#
# Each worker is seeded with the read-only ``cov`` once (via the initializer, from one shared copy
# where :class:`~andrey.search._parallel.PoolMatrix` makes one) and owns a fixed target partition;
# a pass then sends only the current ``adj`` snapshot (int8, d*d bytes). Workers score through a
# private PURE Schur delta engine over the shared cov, so every process feeds identical bytes into
# ``local_score_bic`` -- bit-identical to serial under one BLAS thread. The task functions take
# their targets positionally, so ``StableWorkerSet.dispatch`` drives them directly. A worker always
# receives the same targets, so it keeps their forward candidates in one :class:`_ForwardScan`
# across the passes it runs. Background knowledge and the moves to skip travel with each pass.

# Per-worker state installed once by ``_init_worker`` and reused across every task and pass, so the
# delta engine's pure inv-cov cache persists across passes -- the cross-pass reuse lever.
_WORKER_DELTA: DeltaBICScore | None = None
_WORKER_N: int = 0
_WORKER_TOKEN: object = None
_WORKER_RANKS: list[int] = []  # each column's tie rank, from the parent
_WORKER_SCAN: _ForwardScan | None = None  # this worker's forward scan, built on its first task


def _init_worker(
    cov: np.ndarray,
    n_samples: int,
    n_vars: int,
    penalty_discount: float,
    ebic_gamma: float,
    run_token: object,
    ranks: list[int],
) -> None:
    """Seed a worker with the shared covariance and pin its numeric environment.

    Runs once per worker process. Caps BLAS to one thread (a 128-worker pool would otherwise
    oversubscribe, and multi-thread BLAS reduction order is not bit-stable) and builds the PURE
    Schur delta engine over the parent's exact ``cov`` bytes, a read-only map of the shared copy
    where there is one. Its inv-cov cache is a pure function of the parent set, so it persists
    across tasks and passes for free. ``n_samples`` is the observation count the BIC penalty uses,
    ``penalty_discount`` and ``ebic_gamma`` its weights; ``n_vars`` is the graph's node count;
    ``ranks`` holds each column's tie rank.
    """
    global _WORKER_DELTA, _WORKER_N, _WORKER_TOKEN, _WORKER_RANKS
    par.pin_blas()
    _WORKER_DELTA = DeltaBICScore(
        BICScore.from_cov(cov, n_samples, penalty_discount=penalty_discount, ebic_gamma=ebic_gamma)
    )
    _WORKER_N = n_vars
    _WORKER_TOKEN = run_token
    _WORKER_RANKS = ranks


def _forward_task(
    targets: Sequence[int],
    adj: np.ndarray,
    max_parents: float | None,
    run_token: object,
    constraints: Constraints | None = None,
    excluded: Excluded = None,
    cap: float | None = None,
    screen: Sequence[int] | None = None,
    cover: bool = False,
) -> ForwardResult:
    """Worker side of one forward chunk: refresh the kept candidates, scan, return the best."""
    global _WORKER_SCAN
    if run_token != _WORKER_TOKEN:
        raise RuntimeError("GES worker pool reused across runs (cov/token mismatch)")
    assert _WORKER_DELTA is not None  # _init_worker runs before any task
    n = _WORKER_N
    if (
        _WORKER_SCAN is None
        or _WORKER_SCAN.targets != list(targets)
        or _WORKER_SCAN.cover != cover
        or _WORKER_SCAN.screen != screen
    ):
        forbidden = None if constraints is None else constraints.forbidden
        _WORKER_SCAN = _ForwardScan(
            targets,
            _WORKER_DELTA,
            n,
            max_parents,
            _WORKER_RANKS,
            forbidden,
            cap,
            screen=screen,
            cover=cover,
        )
    return _WORKER_SCAN.best(adj, excluded)


def _backward_task(
    targets: Sequence[int],
    adj: np.ndarray,
    run_token: object,
    constraints: Constraints | None = None,
    excluded: Excluded = None,
    cap: float | None = None,
) -> BackwardResult:
    """Worker side of one backward chunk."""
    global _WORKER_SCAN
    _WORKER_SCAN = None  # the forward phase has ended
    if run_token != _WORKER_TOKEN:
        raise RuntimeError("GES worker pool reused across runs (cov/token mismatch)")
    assert _WORKER_DELTA is not None  # _init_worker runs before any task
    n = _WORKER_N
    state = neighborhood_state(adj)
    return backward_chunk_best(
        targets,
        adj,
        _WORKER_DELTA,
        n,
        state,
        _WORKER_RANKS,
        constraints=constraints,
        excluded=excluded,
        cap=cap,
    )


# ---- the density-aware crossover gate -----------------------------------------------------------
#
# A pass is worth fanning out only when its scan outweighs the worker round-trip (dispatch + pickle
# + collect). Since the inner cost is exponential in undirected degree (``2^|t0|``), the gate tracks
# *estimated candidate evaluations*, not a bare ``n`` -- so it is density-aware. A forward pass
# counts the targets the in-process scan would enumerate again: every target on a phase's first
# pass, then those the last move touched and those worker passes touched since the scan last ran.
# Only a fit that can use workers estimates work, and only for the targets the last move touched. A
# backward pass counts every target. It is checked per pass, and the worker set is created lazily on
# the first pass that crosses the cutoff. The default is ``MIN_POOL_GES_WORK`` below or
# ``d * (d - 1)`` for ``d`` variables, whichever is larger (:func:`_min_work`).
# ``ANDREY_GES_PARALLEL_MIN_WORK`` overrides it (0 sends every pass to the workers). On the default,
# a fit with workers warns once when a pass nears it.

# The smallest default of the gate, in estimated candidate evaluations (:func:`_min_work`). It is a
# starting point, not tuned for any machine; `andrey calibrate` measures a value for this one when
# the pool is faster at a size it probes.
MIN_POOL_GES_WORK = 10_000

# The largest estimated work of a pass in the last fit that could use the workers (BIC, more than
# one worker); `andrey calibrate` reads it to state a measured crossover in the gate's units.
largest_pass_work = 0

_DEGREE_CAP = (
    20  # cap 2^deg so the estimate never overflows; above it a pass is parallel regardless
)


def _min_work(n: int) -> int:
    """The crossover gate in estimated candidate evaluations for a graph over ``n`` variables.

    An explicit setting is used as given. The default is ``MIN_POOL_GES_WORK`` or ``n * (n - 1)``,
    whichever is larger: a worker pass sends the whole graph to each worker, so a pass with at most
    one candidate per ordered pair runs faster in this process.
    """
    return par.min_work(env.GES_PARALLEL_MIN_WORK, max(MIN_POOL_GES_WORK, n * (n - 1)))


def forward_work_per_target(
    adj: np.ndarray,
    max_parents: float | None,
    cap: float | None = None,
    screen: Sequence[int] | None = None,
    targets: Sequence[int] | None = None,
) -> list[int]:
    """Estimated candidate evaluations for each forward target ``y`` (0 for a parent-capped target).

    ``n_nonadj(y) * 2^min(deg(y), CAP)``: ``n_nonadj(y)`` non-adjacent sources enumerate at most
    ``2^deg(y)`` subsets (``t0(x, y)`` sits in ``y``'s undirected neighbors). Under a ``screen``,
    the sources are the admitted ones. The estimates are of the nodes in ``targets``, in its order,
    or of every node; only their rows and columns of ``adj`` are read.
    """
    n = adj.shape[0]
    at = np.arange(n) if targets is None else np.asarray(targets, dtype=np.intp)
    rows = adj[at]
    adjacent = rows != ops.NULL
    parents = (rows == ops.ARROW).sum(axis=1).tolist()
    degree = ((rows == ops.TAIL) & (adj[:, at].T == ops.TAIL)).sum(axis=1).tolist()
    if screen is None:
        nonadjacent = (n - 1 - adjacent.sum(axis=1)).tolist()
    else:
        masks = zip(at.tolist(), _bitset.row_masks(adjacent), strict=True)
        nonadjacent = [(screen[y] & ~adjacent_y).bit_count() for y, adjacent_y in masks]
    work = []
    for n_nonadj, n_parents, deg in zip(nonadjacent, parents, degree, strict=True):
        capped = (max_parents is not None and n_parents > max_parents) or _over_cap(
            cap, n_parents + 1
        )
        work.append(0 if n_nonadj <= 0 or capped else n_nonadj * (1 << min(deg, _DEGREE_CAP)))
    return work


def backward_work_per_target(n: int, state: NeighborState) -> list[int]:
    """Estimated candidate evals per backward target ``y``: ``n_adj(y) * 2^min(deg(y), CAP)``."""
    adj_sets, _par_of, nbr = state
    return [len(adj_sets[y]) * (1 << min(len(nbr[y]), _DEGREE_CAP)) for y in range(n)]


def _create_pool(
    cov: np.ndarray,
    n_samples: int,
    n_vars: int,
    penalty_discount: float,
    ebic_gamma: float,
    run_token: object,
    workers: int,
    ranks: list[int],
) -> par.StableWorkerSet:
    """Build the persistent stable-assignment worker set -- the seam tests spy on (created once).

    Every worker has mapped the shared ``cov`` when the set is built, so the caller's descriptor of
    it is closed then.
    """
    context = par.pick_context()
    with par.PoolMatrix(cov, context) as shared:
        return par.StableWorkerSet(
            n_vars,
            workers,
            _init_worker,
            (shared.payload, n_samples, n_vars, penalty_discount, ebic_gamma, run_token, ranks),
            context=context,
        )


class _LazyWorkerSet:
    """The stable-assignment worker set, created on first use and reused across every pass.

    Never constructed if no pass crosses the work gate -- the property the no-pool-below-gate spy
    asserts by patching :func:`_create_pool`. Reused across passes so each worker's fixed-target
    inv-cov cache persists (the cross-pass locality lever). Holds the ``token`` (the identity of the
    score's covariance, sample count, and penalty weights, which a task carries so a worker can
    reject a mismatched run).
    """

    def __init__(self, score: BICScore, n_vars: int, workers: int, ranks: list[int]) -> None:
        self._score = score
        self._n_vars = n_vars
        self._workers = workers
        self._ranks = ranks
        self._wset: par.StableWorkerSet | None = None
        self.token: object = None

    def get(self) -> par.StableWorkerSet:
        if self._wset is None:
            score = self._score
            self.token = hash(
                (par.digest(score.cov), score.n, score.penalty_discount, score.ebic_gamma)
            )
            self._wset = _create_pool(
                score.cov,
                score.n,
                self._n_vars,
                score.penalty_discount,
                score.ebic_gamma,
                self.token,
                self._workers,
                self._ranks,
            )
        return self._wset

    def close(self) -> None:
        if self._wset is not None:
            self._wset.close()
            self._wset = None


def one_edge_screen(engine: DeltaEngine, n: int) -> list[int]:
    """Each target's admitted sources under one-edge faithfulness, as bitmasks.

    A pair is admitted when the DAG of that one edge scores better than the empty graph under the
    plain score, by the margin a forward move needs (``EPS_IMPROVE``). The plain score has the
    likelihood and the ``penalty_discount`` penalty and leaves out the extended-BIC term: FGES
    skips a pair whose single-edge bump over the empty graph is not positive (Ramsey et al. 2017),
    and the reference implementation's bump is the plain BIC difference. The extended-BIC term of
    a first parent, ``2 * ebic_gamma * log(n - 1)``, is a prior over parent sets for the search
    and is not part of that bump. Equivalent one-edge DAGs score alike, so the relation is
    symmetric for the BIC; a score that differs between the two directions admits the pair when
    either improves.
    """
    gamma = getattr(engine.score_obj, "ebic_gamma", 0.0)
    ebic_first = ebic_step(0, n, gamma) if gamma and n > 1 else 0.0
    gain = np.zeros((n, n), dtype=bool)
    for y in range(n):
        sources = [x for x in range(n) if x != y]
        deltas = engine.delta_many_with_base(y, (), [("add", x) for x in sources])
        gain[sources, y] = np.asarray(deltas) - ebic_first < -EPS_IMPROVE
    return _bitset.row_masks(gain | gain.T)


def cover_sources(adj: np.ndarray) -> list[int]:
    """Each target's candidate sources for covering the unshielded noncolliders of ``adj``.

    Returns one bitmask per target. A source ``m`` of target ``y`` is non-adjacent to ``y`` and
    adjacent to a neighbor ``n`` of ``y`` such that ``m -> n <- y`` does not hold: the pair ends a
    path ``m *-* n *-* y`` that is not a collider (the marriage step of fGES, Ramsey et al. 2017).
    """
    adjacent = _bitset.row_masks(adj != ops.NULL)
    parents = _bitset.row_masks(adj == ops.ARROW)
    sources = []
    for y, near in enumerate(adjacent):
        reach = 0
        for n in _bitset.nodes(near):
            reach |= adjacent[n] & ~parents[n] if (parents[n] >> y) & 1 else adjacent[n]
        sources.append(reach & ~near & ~(1 << y))
    return sources


def _admitted(
    after: np.ndarray,
    before: np.ndarray,
    constraints: Constraints,
    excluded: set[tuple[int, int, tuple[int, ...]]],
    key: tuple,
    rebuilt: bool = False,
    precedence: np.ndarray | None = None,
) -> np.ndarray:
    """``after``, the CPDAG a move with ``key`` reaches from ``before``, when its class holds a DAG
    that satisfies ``constraints`` and that some order with ``precedence`` allows
    (:func:`~andrey.core.knowledge.compatible_dag`); otherwise ``before``.

    With ``rebuilt``, ``after`` is a graph :func:`out_of` returned, and its class is that of its
    CPDAG. An accepted move clears ``excluded``; a rejected one joins it, so the next scan of
    ``before`` selects the next best move.
    """
    cpdag = cpdag_of_pdag(after) if rebuilt else after
    if (
        admits(cpdag, constraints)
        if precedence is None
        else compatible_dag(cpdag, constraints, precedence) is not None
    ):
        excluded.clear()
        return after
    excluded.add(key[1:])
    return before


def run_ges(
    adj: np.ndarray,
    score: LocalScore,
    n: int,
    max_parents: float | None,
    *,
    workers: int,
    ranks: list[int],
    constraints: Constraints | None = None,
    cap: float | None = None,
    sources: tuple[int, ...] = (),
    one_edge: bool = False,
    all_pairs: bool = False,
    forward: bool = True,
    precedence: np.ndarray | None = None,
    max_work: int | None = None,
) -> np.ndarray:
    """Both GES phases; each pass uses the worker pool only above the gate of :func:`_min_work`.

    The serial and parallel searches are the same code path: below the gate a pass runs in-process
    over the whole target range (``workers=1`` never crosses it, so serial always takes it); above
    it the pass fans out to one lazily-created worker set that spans all remaining passes -- each
    worker owns a FIXED contiguous target partition, so its inv-cov cache persists across passes.
    Either way the reduce keys on :func:`move_key`, so the selected CPDAG is partition-invariant;
    ``ranks`` holds each column's :func:`~andrey.core.ties.tie_ranks`. Returns only the CPDAG;
    ``ges()`` recomputes the objective from it. Pooled workers only ever run Schur on BIC, so any
    score other than :class:`~andrey.core.score.BICScore` (BDeu and the mixed-data scores) is held
    in-process and never fans out.

    ``constraints`` filters the candidates (:class:`_ForwardScan`, :func:`backward_chunk_best`) and
    rejects a selected move whose class holds no DAG that satisfies them; the pass then runs
    again on the same graph without that move. Serial and pooled passes see the same rejections.

    ``max_parents`` is the forward phase's gate on a node's directed parents and ``cap`` the cap on
    the most parents any DAG of the class gives a node, which ``adj`` must already satisfy: no pass
    selects a move whose CPDAG breaks it, so each applied move keeps it.

    ``sources`` are columns no other column causes, which ``adj`` leaves without an edge. No Insert
    targets one, and every move is applied by :func:`out_of`, so each graph after a move directs
    the edges at ``sources`` out of them; ``constraints`` then admit a move when its class holds a
    DAG that satisfies them and gives no source a parent. The passes run in-process, whatever
    ``workers``.

    ``one_edge`` limits the first forward phase to the pairs :func:`one_edge_screen` admits, which
    the backward phase does not read: it can still remove an edge that a required edge or an
    earlier move put on a screened pair. A second forward and backward pass then takes, per target,
    the sources of :func:`cover_sources` on the graph at hand. With ``all_pairs``, a third forward
    and backward pass scans every pair on the graph the first two reached, which drops the one-edge
    assumption: an edge between variables that show no link on their own can still be added.

    Without ``forward``, only the backward phase runs, from the graph ``adj``. With ``precedence``
    (``[a, b]``: ``a`` precedes ``b``), which needs ``constraints``, each deletion must also leave a
    class with a DAG that both allow, as the class of ``adj`` must have. The backward phase ends at
    a graph whose deletions to score, by :func:`backward_work_per_target`, exceed ``max_work``.
    """
    global largest_pass_work
    if precedence is not None and constraints is None:
        raise ValueError("precedence needs constraints")
    workers = 1 if sources else max(1, min(workers, n))
    w_min = _min_work(n)
    poolable = isinstance(score, BICScore) and workers > 1  # pooled workers run Schur on BIC only
    engine: DeltaEngine
    lazy: _LazyWorkerSet | None
    if isinstance(score, BICScore):
        engine = DeltaBICScore(score)
        lazy = _LazyWorkerSet(score, n, workers, ranks)
    else:
        engine = FullScoreDelta(score)
        lazy = None
    largest = 0
    # Warn once a pass comes near the default cutoff (only a pass that can fan out).
    warn = poolable and calibrate.cutoff_is_default("ges")
    insert, delete = ops.insert_cpdag, ops.delete_cpdag
    if sources:
        insert, delete = out_of(ops.apply_insert, sources), out_of(ops.apply_delete, sources)
        if constraints is not None:  # admit a class only for a DAG with no edge into a source
            into_sources = constraints.forbidden.copy()
            into_sources[:, list(sources)] = True
            np.fill_diagonal(into_sources, False)
            constraints = Constraints(into_sources, constraints.required, constraints.tier)
    forbidden = None if constraints is None else constraints.forbidden
    targets = [y for y in range(n) if y not in sources]
    # Each phase is a forward then a backward pass. One-edge faithfulness follows its screen with
    # the cover phase, which has no screen and takes the sources of ``cover_sources`` on the graph;
    # ``all_pairs`` then adds a phase over every pair, the search of ges from the graph reached.
    phases = [(one_edge_screen(engine, n), False), (None, True)] if one_edge else [(None, False)]
    if one_edge and all_pairs:
        phases.append((None, False))
    kept: dict[tuple[int, tuple[int, ...], int], float] = {}  # the in-process backward deltas
    excluded: set[tuple[int, int, tuple[int, ...]]] = (
        set()
    )  # the moves rejected on the current graph
    try:
        for screen, cover in phases:
            scan = _ForwardScan(
                targets,
                engine,
                n,
                max_parents,
                ranks,
                forbidden,
                cap,
                insert,
                screen=screen,
                cover=cover,
            )
            excluded.clear()
            # Estimated work per target; a move changes only those of the targets it touches.
            target_work = np.zeros(n, dtype=np.int64)
            while forward:  # forward phase
                work = 0
                pending = None
                if poolable:
                    # The targets the in-process scan would enumerate again: those the last move
                    # touched and the ``stale`` targets.
                    pending = scan.pending(adj)
                    sources_at, touched = pending
                    redo = np.flatnonzero(touched)
                    target_work[redo] = forward_work_per_target(
                        adj, max_parents, cap, sources_at, redo.tolist()
                    )
                    if scan.stale is not None:
                        touched = touched | scan.stale
                    work = int(target_work[touched].sum())
                largest = max(largest, work)
                if warn and work >= calibrate.WARN_FRACTION * w_min:
                    calibrate.warn_default_cutoff("ges", w_min)
                    warn = False
                # A cutoff of 0 sends every pass to the workers, one that no move touched as well.
                if lazy is not None and pending is not None and (work > w_min or w_min <= 0):
                    # Each worker scans its own fixed target partition (stable assignment); reduce
                    # keys on the global order, so this is bit-identical to the whole-range scan.
                    wset = lazy.get()
                    best = reduce_best(
                        wset.dispatch(
                            _forward_task,
                            adj,
                            max_parents,
                            lazy.token,
                            constraints,
                            excluded,
                            cap,
                            screen,
                            cover,
                        )
                    )
                    scan.skip(adj)
                else:
                    best = scan.best(adj, excluded)
                if best is None:
                    break
                key, x, y, T = best
                if constraints is None:
                    adj = insert(adj, x, y, T)
                else:
                    moved = insert(adj.copy(), x, y, T)
                    adj = _admitted(moved, adj, constraints, excluded, key, bool(sources))
                    if adj is not moved:
                        continue  # a rejected move changes nothing, so it records nothing
                if (take := _checkpoint.TAKE.get()) is not None:
                    take("ges.forward", move=(x, y, T), key=key, cpdag=adj)
            excluded.clear()  # forward and backward moves share the key shape
            while True:  # backward phase
                state = neighborhood_state(adj)
                counted = poolable or max_work is not None
                work = sum(backward_work_per_target(n, state)) if counted else 0
                if max_work is not None and work > max_work:
                    break
                largest = max(largest, work)
                if warn and work >= calibrate.WARN_FRACTION * w_min:
                    calibrate.warn_default_cutoff("ges", w_min)
                    warn = False
                if lazy is not None and poolable and work > w_min:
                    wset = lazy.get()
                    best = reduce_best(
                        wset.dispatch(_backward_task, adj, lazy.token, constraints, excluded, cap)
                    )
                else:
                    best = backward_chunk_best(
                        range(n),
                        adj,
                        engine,
                        n,
                        state,
                        ranks,
                        kept,
                        constraints,
                        excluded,
                        cap,
                        delete,
                    )
                if best is None:
                    break
                key, x, y, H = best
                if constraints is None:
                    adj = delete(adj, x, y, H)
                else:
                    moved = delete(adj.copy(), x, y, H)
                    adj = _admitted(
                        moved, adj, constraints, excluded, key, bool(sources), precedence
                    )
                    if adj is not moved:
                        continue  # a rejected move changes nothing, so it records nothing
                if (take := _checkpoint.TAKE.get()) is not None:
                    take("ges.backward", move=(x, y, H), key=key, cpdag=adj)
    finally:
        if lazy is not None:
            lazy.close()
    if poolable:
        largest_pass_work = largest
    return adj
