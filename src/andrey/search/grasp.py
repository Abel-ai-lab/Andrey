"""GRaSP: greedy relaxation of the sparsest permutation over a BIC, BDeu, or mixed-data score.

A depth-bounded search of tucks (:func:`_dfs`) relaxes a variable order; each variable's parents
come from its persistent grow-shrink tree, BOSS's :class:`~andrey.search.boss.GrowShrinkTree`.
When background knowledge forbids an edge without ordering its ends, a first search without that
edge picks the starting order, and BOSS's sweeps follow the tucks; under tiers that leave
variables out, the sweeps follow the tucks too (:func:`_search_from`).
Scores are negated local scores, so the search maximizes. The search runs on the columns sorted by
tie rank (:func:`~andrey.search.boss.ranked_score`), so a variable's index is its tie rank. The
algorithm and its reference are described on :func:`andrey.grasp`.
"""

from __future__ import annotations

import random

import numpy as np

from andrey.core import GraphStructure
from andrey.core.knowledge import Constraints, admits, mpdag
from andrey.core.orient import dag2cpdag, pdag2dag
from andrey.core.structure import ARROW, endpoint_marks, has_cycle
from andrey.search.boss import (
    SCORE_EPS,
    GrowShrinkTree,
    permutation_search,
    precedence_sort,
)
from andrey.search.boss import _search_from as sweep_from


def _settled(tree: GrowShrinkTree, prefix: set[int], parents: list[int]) -> float:
    """Trace ``tree`` from ``prefix`` into ``parents``; return the traced set's full negated score.

    The leaf is scored in full (:meth:`~andrey.search.boss._Leaf.settle`), so the DFS compares full
    local scores.
    """
    leaf = tree.trace(prefix, parents)
    leaf.settle()
    return leaf.score


class _Order:
    """A variable permutation with each variable's parent set, local score, and total edge count.

    ``order`` is the permutation; ``parents``/``local_scores`` map a variable to its grow-shrink
    parent set and that set's higher-is-better local score; ``edges`` tracks the running edge total
    the DFS reports. Positions (variable -> index) are cached and rebuilt lazily after a mutation.
    The seeded shuffle starts the order; with ``before`` (``before[a, b]``: ``a`` precedes ``b``) it
    is then rearranged as little as possible to keep ``before``.
    """

    __slots__ = ("order", "parents", "local_scores", "edges", "_positions", "_positions_dirty")

    def __init__(
        self,
        n_features: int,
        rng: random.Random,
        gsts: list[GrowShrinkTree],
        before: np.ndarray | None = None,
    ) -> None:
        self.order = list(range(n_features))
        self.parents: dict[int, list[int]] = {}
        self.local_scores: dict[int, float] = {}
        self.edges = 0
        self._positions: dict[int, int] = {}
        self._positions_dirty = False

        rng.shuffle(self.order)
        if before is not None:
            self.order = precedence_sort(self.order, before)
        self._rebuild_positions()
        for y in self.order:
            self.parents[y] = []
            self.local_scores[y] = gsts[y].root.grow_score

    def get(self, i: int) -> int:
        return self.order[i]

    def index(self, y: int) -> int:
        if self._positions_dirty:
            self._rebuild_positions()
        return self._positions[y]

    def insert(self, i: int, y: int) -> None:
        self.order.insert(i, y)
        self._positions_dirty = True

    def pop(self, i: int = -1) -> int:
        y = self.order.pop(i)
        self._positions_dirty = True
        return y

    def get_parents(self, y: int) -> list[int]:
        return self.parents[y]

    def get_local_score(self, y: int) -> float:
        return self.local_scores[y]

    def set_local_score(self, y: int, local_score: float) -> None:
        self.local_scores[y] = local_score

    def bump_edges(self, bump: int) -> None:
        self.edges += bump

    def len(self) -> int:
        return len(self.order)

    def reorder(self, order: list[int]) -> None:
        """Replace the permutation; the parent sets and scores stay those of the old one."""
        self.order = order
        self._positions_dirty = True

    def _rebuild_positions(self) -> None:
        self._positions = {y: i for i, y in enumerate(self.order)}
        self._positions_dirty = False


def _collect_ancestors(y: int, order: _Order, ancestors: list[int], ancestor_set: set[int]) -> None:
    """Depth-first collect ``y`` and its ancestors (current parent sets) into ``ancestors``."""
    ancestors.append(y)
    ancestor_set.add(y)
    for x in order.get_parents(y):
        if x not in ancestor_set:
            _collect_ancestors(x, order, ancestors, ancestor_set)


def _tuck(i: int, j: int, order: _Order) -> None:
    """Tuck the variable at position ``i`` back to position ``j`` (``j < i``).

    Every variable strictly between ``j`` and ``i`` that is an ancestor of ``order[i]`` is shifted
    to just before position ``j``, reversing the covered edge while keeping the order else intact.
    """
    ancestors: list[int] = []
    ancestor_set: set[int] = set()
    _collect_ancestors(order.get(i), order, ancestors, ancestor_set)
    shift = 0
    for k in range(j + 1, i + 1):
        if order.get(k) in ancestor_set:
            order.insert(j + shift, order.pop(k))
            shift += 1


def _update(i: int, j: int, order: _Order, gsts: list[GrowShrinkTree]) -> tuple[int, float]:
    """Re-score the span ``[j, i]`` after a tuck; return the edge-count and total-score deltas."""
    edge_bump = 0
    old_score = 0.0
    new_score = 0.0
    prefix = set(order.order[:j])
    for k in range(j, i + 1):
        z = order.get(k)
        z_parents = order.get_parents(z)
        edge_bump -= len(z_parents)
        old_score += order.get_local_score(z)
        z_parents.clear()
        local_score = _settled(gsts[z], prefix, z_parents)
        order.set_local_score(z, local_score)
        edge_bump += len(z_parents)
        new_score += local_score
        prefix.add(z)
    return edge_bump, new_score - old_score


def _is_covered(x: int, y_parent_set: set[int], order: _Order) -> bool:
    """True when ``x -> y`` is covered: ``Pa(x) + {x}`` equals ``Pa(y)`` (``y`` the tuck target)."""
    x_parent_set = set(order.get_parents(x))
    x_parent_set.add(x)
    return x_parent_set == y_parent_set


def _snapshot(order: _Order, start: int, stop: int) -> tuple:
    """Snapshot the order span ``[start, stop]`` -- variables, parent sets, scores, edge total."""
    vertices: list[int] = []
    parent_snapshots: list[list[int]] = []
    local_scores: list[float] = []
    for k in range(start, stop + 1):
        z = order.order[k]
        vertices.append(z)
        parent_snapshots.append(order.parents[z][:])
        local_scores.append(order.local_scores[z])
    return vertices, parent_snapshots, local_scores, order.edges


def _restore(order: _Order, start: int, snapshot: tuple) -> None:
    """Restore an order span from :func:`_snapshot`, marking cached positions stale."""
    vertices, parent_snapshots, local_scores, edges = snapshot
    for offset, z in enumerate(vertices):
        order.order[start + offset] = z
        order.parents[z] = parent_snapshots[offset]
        order.local_scores[z] = local_scores[offset]
    order.edges = edges
    order._positions_dirty = True


def _dag_key(order: _Order) -> frozenset[tuple[int, int]]:
    """The DAG the order induces, as its set of ``(parent, child)`` edges."""
    return frozenset((x, y) for y, parents in order.parents.items() for x in parents)


def _dfs(
    depth: int,
    chain: set[frozenset[tuple[int, int]]],
    order: _Order,
    gsts: list[GrowShrinkTree],
    rng: random.Random,
    before: np.ndarray | None = None,
) -> bool:
    """Search tucks for a score-improving chain; return ``True`` when one is applied.

    ``chain`` holds the DAGs of the chain of tucks that led to this order, its own DAG included.
    Visits variables and their parents in shuffled order: any edge at the first level, covered
    edges below. A tuck that raises the total negated score by more than ``SCORE_EPS`` is kept
    (returns ``True``); one that changes it by an amount in ``(-SCORE_EPS, SCORE_EPS]``, to a DAG
    not yet in the chain, is recursed through (bounded by ``depth``) before it is rolled back.
    A tuck that puts ``b`` before ``a`` where ``before[a, b]`` is rolled back unscored. Returns
    ``False`` when no chain improves the score.
    """
    indices = list(range(order.len()))
    rng.shuffle(indices)
    for i in indices:
        y = order.get(i)
        y_parents = order.get_parents(y)
        rng.shuffle(y_parents)
        y_parent_set = set(y_parents)
        # A copy: re-scoring a tuck refills y's stored parent list.
        for x in list(y_parents):
            if len(chain) > 1 and not _is_covered(x, y_parent_set, order):
                continue
            j = order.index(x)
            cache = _snapshot(order, j, i)
            _tuck(i, j, order)
            if before is not None:  # a tuck reorders the span [j, i] only
                span = order.order[j : i + 1]
                if np.tril(before[np.ix_(span, span)], -1).any():
                    _restore(order, j, cache)
                    continue
            edge_bump, score_bump = _update(i, j, order, gsts)
            if score_bump > SCORE_EPS:
                order.bump_edges(edge_bump)
                return True
            if depth > 0 and score_bump > -SCORE_EPS:
                key = _dag_key(order)
                if key not in chain:
                    chain.add(key)
                    if _dfs(depth - 1, chain, order, gsts, rng, before):
                        return True
                    chain.remove(key)
            _restore(order, j, cache)
    return False


def _grow_shrink(order: _Order, gsts: list[GrowShrinkTree]) -> None:
    """Set every variable's parents and local score from the variables before it in ``order``."""
    order.edges = 0
    prefix: set[int] = set()
    for y in order.order:
        y_parents = order.get_parents(y)
        y_parents.clear()
        order.set_local_score(y, _settled(gsts[y], prefix, y_parents))
        order.bump_edges(len(y_parents))
        prefix.add(y)


def _without_unordered(
    gsts: list[GrowShrinkTree], before: np.ndarray | None
) -> tuple[list[GrowShrinkTree], Constraints]:
    """Trees that forbid only the parents ``before`` rules out, and the knowledge of ``gsts``.

    ``before[a, b]`` (``a`` precedes ``b``) forbids the edge ``b -> a``. Each new tree leaves out
    only the parents ``before`` forbids, keeps its variable's required parents, and shares the
    score, the deltas, and the parent cap of ``gsts``. The knowledge holds the forbidden and
    required edges of ``gsts`` and every edge ``before`` forbids, over the trees' variables.
    """
    p = len(gsts)
    implied = np.zeros((p, p), dtype=bool) if before is None else before.T
    forbidden = implied.copy()
    required = np.zeros((p, p), dtype=bool)
    trees: list[GrowShrinkTree] = []
    for v, tree in enumerate(gsts):
        required[tree.required, v] = True
        left_out = np.ones(p, dtype=bool)
        left_out[list(tree.available)] = False
        left_out[tree.required] = False
        left_out[v] = False
        forbidden[:, v] |= left_out
        candidates = [u for u in range(p) if u != v and not implied[u, v] and not required[u, v]]
        trees.append(
            GrowShrinkTree(
                v,
                tree.score,
                tree.delta,
                p,
                candidates=candidates,
                required=tree.required,
                max_parents=tree.max_parents,
            )
        )
    return trees, Constraints(forbidden, required, np.full(p, -1, dtype=np.intp))


def _class_order(order: _Order, knowledge: Constraints, before: np.ndarray | None) -> list[int]:
    """``order`` rearranged to a DAG of its class that meets ``knowledge`` and keeps ``before``.

    The class of ``order``'s DAG is narrowed by ``knowledge`` (:func:`~andrey.core.knowledge.mpdag`)
    and extended to a DAG, and ``order`` is rearranged as little as possible to keep that DAG's
    edges and ``before``. ``order``'s own permutation is returned when no DAG of the class meets
    ``knowledge`` (:func:`~andrey.core.knowledge.admits`) or when the DAG's edges and ``before``
    form a cycle.
    """
    p = order.len()
    dag = np.zeros((p, p), dtype=bool)
    for y, parents in order.parents.items():
        dag[parents, y] = True
    cpdag = dag2cpdag(endpoint_marks(dag))
    if not admits(cpdag, knowledge):
        return order.order
    later = pdag2dag(mpdag(cpdag, knowledge)).T == ARROW
    if before is not None:
        later = later | before
    if has_cycle(later):
        return order.order
    return precedence_sort(order.order, later)


def _search_from(
    n_features: int,
    rng: random.Random,
    gsts: list[GrowShrinkTree],
    depth: int,
    before: np.ndarray | None,
    sweep: bool = False,
    first: tuple[list[GrowShrinkTree], Constraints] | None = None,
) -> _Order:
    """Grow-shrink every variable of an ``rng``-shuffled order, then tuck until none improves.

    With ``sweep``, BOSS's sweeps (:func:`~andrey.search.boss._search_from`) then move one variable
    at a time to its best position, and the tucks resume from the order they reach, until neither
    improves the score. A tuck needs an edge of the current DAG, and a tuck that breaks ``before``
    is not taken. Without knowledge that DAG has an edge for every dependence the order leaves; a
    forbidden parent is left out of it, and ``before`` can block every tuck out of a worse order,
    so the tucks can stop where moving one variable improves the score.

    With ``first``, the trees and knowledge of :func:`_without_unordered`, the tucks first run on
    those trees, whose DAGs leave out no forbidden parent that ``before`` does not imply; the order
    they reach is rearranged to a DAG of its class that meets the knowledge (:func:`_class_order`),
    and the search under ``gsts`` starts from it.
    """
    order = _Order(n_features, rng, gsts, before)
    if first is not None:
        trees, knowledge = first
        _grow_shrink(order, trees)
        while _dfs(depth - 1, {_dag_key(order)}, order, trees, rng, before):
            pass
        order.reorder(_class_order(order, knowledge, before))
    while True:
        _grow_shrink(order, gsts)
        while _dfs(depth - 1, {_dag_key(order)}, order, gsts, rng, before):
            pass
        if not sweep:
            return order
        moved = list(order.order)
        sweep_from(moved, rng, gsts, before)
        if moved == order.order:
            return order
        order.reorder(moved)


def grasp(
    data: np.ndarray,
    *,
    penalty_discount: float = 1.0,
    ebic_gamma: float = 1.0,
    equivalent_sample_size: float = 1.0,
    depth: int = 3,
    seed: int = 0,
    n_starts: int = 1,
    score_func: str = "bic",
    max_parents: int | None = None,
    categorical: np.ndarray | None = None,
    constraints: Constraints | None = None,
    sources: tuple[int, ...] = (),
    cov: np.ndarray | None = None,
) -> tuple[GraphStructure, float]:
    """Learn a CPDAG from ``data`` by GRaSP over a linear-Gaussian or mixed-data BIC score.

    Runs the greedy relaxation of the sparsest permutation: seeds a permutation, grow-shrinks each
    variable's parents from its predecessors, then relaxes the order through depth-bounded covered
    tucks until no tuck improves the total score. The settled parent sets form a DAG, returned as
    its CPDAG. The search is stochastic and seeded from ``seed`` for a reproducible run. It
    runs on the columns sorted by :func:`~andrey.search.boss.ranked_score`, so the starting order,
    the visiting order, and every tie follow the columns' data, and reordering the columns of
    ``data`` reorders the CPDAG's nodes.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_features)
        Data matrix; rows are observations, columns are variables.
    penalty_discount : float
        Weight on the BIC complexity term of the deviance the search minimizes; BDeu ignores it.
    ebic_gamma : float
        Weight on the extended-BIC term of the linear-Gaussian BIC,
        ``2 * ebic_gamma * log C(n_features - 1, n_parents)`` per node
        (:func:`~andrey.core.score.ebic_penalty`); ``0.0`` is the standard BIC. The other scores
        ignore it.
    equivalent_sample_size : float
        Prior weight of ``"bdeu"``, the equivalent sample size of its uniform Dirichlet prior
        (:class:`~andrey.core.score.BDeuScore`); positive. The other scores ignore it.
    depth : int
        Most tucks in one chain of moves, at least ``1``.
    seed : int
        Seed for the private RNG of each start, which fixes its initial permutation and DFS
        shuffles (:func:`~andrey.core.seeding.start_rng`).
    n_starts : int
        Number of searches, each from its own seeded initial permutation, at least ``1``. The
        returned DAG is the best-scoring one; a later start replaces an earlier one only when it
        scores better by more than ``SCORE_EPS``.
    score_func : str
        Local score, one of :data:`~andrey.core.score.SCORES`.
    max_parents : int or None
        Caps each node's parent set, required parents included: the grow step adds no parent to a
        set that holds ``max_parents`` members. ``None`` sets no cap. With a cap, ``constraints``
        may not require more than ``max_parents`` parents of a node (``ValueError``).
    categorical : ndarray of bool or None
        Marks the categorical columns for a mixed-data score; BDeu and the multinomial BIC read
        every column as categorical.
    constraints : Constraints or None
        Background knowledge: each variable's parents exclude the forbidden ones and include the
        required ones, and every order the search visits keeps
        :meth:`~andrey.core.knowledge.Constraints.precedence`: the seeded starting order is
        rearranged as little as possible to keep it, and a tuck that breaks it is not taken. When
        they forbid an edge ``a -> b`` without making ``b`` precede ``a``, a first search keeps only
        the forbidden edges the precedence implies, a DAG of its class that meets the knowledge
        starts the search, and BOSS's sweeps follow the tucks (:func:`_search_from`). When tiers
        order some variables and leave others out, the sweeps follow the tucks. The CPDAG is then
        narrowed by the knowledge (:func:`~andrey.core.knowledge.mpdag`).
    sources : tuple of int
        Columns no other column may cause, such as an environment index: they lead the starting
        order, a tuck that puts a column before them is not taken
        (:func:`~andrey.search.boss.sources_ahead`), and their edges are then directed out of them,
        as for :func:`~andrey.search.boss.boss`. Empty, the default, leaves every variable free.
    cov : ndarray of shape (n_features, n_features) or None
        A covariance the linear-Gaussian BIC reads in place of the data's, over the rows of
        ``data``, such as the expected covariance of data with missing values
        (:mod:`andrey.search.em`); ``data`` then sets only the rows and the tie-break ranks
        (:func:`~andrey.core.ties.tie_ranks`), and may hold ``NaN``. ``None`` reads the data's.

    Returns
    -------
    tuple[GraphStructure, float]
        The learned CPDAG, or with ``sources`` the partially directed graph that also directs their
        edges, and the total score of the settled DAG (the sum of its local scores; lower is
        better).
    """

    def run_start(
        start: int,
        rng: random.Random,
        gsts: list[GrowShrinkTree],
        before: np.ndarray | None,
        known: Constraints | None,
    ) -> dict[int, list[int]]:
        if constraints is None:
            return _search_from(len(gsts), rng, gsts, depth, before).parents
        # A forbidden edge whose ends the precedence orders is never missing from an order's DAG.
        unordered = bool((constraints.forbidden & ~constraints.precedence().T).any())
        # A source, such as the environment index, is in no tier.
        tiers = np.delete(constraints.tier, list(sources))
        part_tiers = bool((tiers < 0).any()) and len(np.unique(tiers[tiers >= 0])) > 1
        first = _without_unordered(gsts, before) if unordered else None
        return _search_from(
            len(gsts), rng, gsts, depth, before, unordered or part_tiers, first
        ).parents

    return permutation_search(
        data,
        run_start,
        score_func=score_func,
        penalty_discount=penalty_discount,
        ebic_gamma=ebic_gamma,
        equivalent_sample_size=equivalent_sample_size,
        categorical=categorical,
        constraints=constraints,
        max_parents=max_parents,
        n_starts=n_starts,
        seed=seed,
        sources=sources,
        cov=cov,
    )
