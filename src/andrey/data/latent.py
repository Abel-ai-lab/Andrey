"""Latent-confounder handling: designate hidden nodes, drop them, keep latent nodes marked in the ground-truth graph.

An SCM with latent variables generates data over the full node set, then hides a subset of nodes (dropping their columns
from the data) while keeping them in the ground-truth graph flagged via ``node_types`` LATENT.
Latents are chosen among nodes with at least two children -- common causes -- so hiding them
actually induces confounding, directly or transitively (a leaf or single-child latent would
induce no confounding upon marginalization). Observed nodes are re-indexed first so the data columns align 1:1 with
the observed nodes in the ground-truth graph. :func:`marginal` gives the graph over the observed variables of such a
ground-truth graph, and :func:`window_links` and :func:`window_pag` that of a time series with hidden series.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING

import numpy as np

from andrey.core.structure import (
    ARROW,
    CIRCLE,
    LATENT,
    NULL,
    OBSERVED,
    TAIL,
    GraphStructure,
    TemporalStructure,
    endpoint_marks,
)

from .graphs import csr_from_endpoints

if TYPE_CHECKING:
    from andrey.core.knowledge import Constraints

__all__ = ["DSepOracle", "marginal", "window_links", "window_pag"]

_LINK_START = {TAIL: "-", ARROW: "<", CIRCLE: "o"}
_LINK_END = {TAIL: "-", ARROW: ">", CIRCLE: "o"}


#: How ``latent_order`` chooses the hidden nodes.
LATENT_CHOICES = ("common_cause", "random")


def latent_order(
    edges: np.ndarray,
    d: int,
    n_latent: int,
    rng: np.random.Generator,
    *,
    choice: str = "common_cause",
) -> np.ndarray:
    """Choose ``n_latent`` hidden nodes; return the node order that puts them last.

    Parameters
    ----------
    edges : np.ndarray of shape (m, 2)
        Directed edges ``(parent, child)`` in the node labels.
    d : int
        Total node count.
    n_latent : int
        Number of nodes to hide.
    rng : np.random.Generator
        Stream for choosing which qualifying nodes become latent.
    choice : {"common_cause", "random"}, default="common_cause"
        Which nodes qualify: ``"common_cause"`` the nodes with at least two children,
        ``"random"`` every node.

    Returns
    -------
    np.ndarray of shape (d,)
        ``order[j]`` is the label of the node re-indexed as ``j``: the observed labels ascending,
        then the latent ones ascending.

    Raises
    ------
    ValueError
        If ``choice`` is not one of the two names, or fewer than ``n_latent`` nodes qualify: with
        ``"common_cause"``, nodes with >= 2 children (no genuine confounder to hide).
    """
    if choice not in LATENT_CHOICES:
        raise ValueError(f"latent_choice must be one of {LATENT_CHOICES}, got {choice!r}")
    if choice == "random":
        candidates = np.arange(d)
        if n_latent >= d:
            raise ValueError(f"latents is between 0 and d - 1 = {d - 1}, got {n_latent}")
    else:
        out_degree = (
            np.bincount(edges[:, 0], minlength=d) if edges.shape[0] else np.zeros(d, dtype=int)
        )
        candidates = np.flatnonzero(out_degree >= 2)  # >= 2 children (confounding)
        if candidates.size < n_latent:
            raise ValueError(
                f"only {candidates.size} node(s) have >= 2 children; "
                f"cannot hide {n_latent} latent confounder(s)"
            )
    chosen = rng.choice(candidates, size=n_latent, replace=False)
    is_latent = np.zeros(d, dtype=bool)
    is_latent[chosen] = True
    return np.concatenate([np.flatnonzero(~is_latent), np.flatnonzero(is_latent)])


def marginal(graph: GraphStructure, target: str = "mag", *, max_nodes: int = 500) -> GraphStructure:
    """Project a ground-truth DAG with latent confounders onto its observed nodes as a MAG or a PAG.

    Both share one skeleton -- observed ``a, b`` are adjacent iff they are not d-separated (in the
    full DAG) by their observed ancestors, the ancestor-set characterization. A moral-graph search
    from each observed node decides its pairs, and only the pairs that search joins through latent
    nodes need more than a lookup.

    - ``target="mag"`` returns the **maximal ancestral graph**: a single representative where a
      hidden common cause becomes a bidirected edge (``a -> b`` when ``a`` is an ancestor of
      ``b``, ``a <-> b`` when neither is). A MAG has one edge per pair, so it is represented without loss
      through the sparse endpoint-mark matrix (a general ADMG, which could carry ``->`` *and* ``<->`` on one
      pair, does not).
    - ``target="pag"`` returns the **partial ancestral graph** -- the Markov-equivalence-class
      representative FCI/GFCI recover, the identifiable ground truth for evaluating those methods. It is built from
      the same skeleton and the true separating sets: unshielded colliders, then Zhang's complete
      FCI orientation rules to a fixed point, with the R4 discriminating-path collider answered by a
      d-separation **oracle** (:class:`DSepOracle`) on the true DAG -- exact in the population limit,
      independent of any finite-sample search. No selection variables are present, so the PAG has no
      undirected (TAIL-TAIL) edges.

    Parameters
    ----------
    graph : GraphStructure
        A ``kind="dag"`` truth whose ``node_types`` flag LATENT confounders. With no latents,
        ``"mag"`` returns the DAG itself. ``"pag"`` differs from the CPDAG: a collider the
        CPDAG orients ``a -> c <- b`` is ``a o-> c <-o b`` in the PAG.
    target : {"mag", "pag"}, default="mag"
        Which marginal graph over observed variables to build.
    max_nodes : int, default=500
        Upper limit on the number of observed nodes (the pairwise projection is quadratic); raises above it
        with the count rather than running an intractable projection silently.

    Returns
    -------
    GraphStructure
        The MAG over the observed nodes, ``kind="mag"``, or their PAG, ``kind="pag"``; with no
        latents, ``"mag"`` returns the DAG itself.

    Raises
    ------
    ValueError
        If ``target`` is unknown, ``n_obs > max_nodes``, or observed nodes are not indexed first.
    """
    if target not in ("mag", "pag"):
        raise ValueError(f"target must be 'mag' or 'pag', got {target!r}")
    types = graph.node_types
    has_latents = types is not None and bool(np.any(types == LATENT))
    if target == "mag" and not has_latents:
        return graph  # the MAG of a causally-sufficient DAG is the DAG itself
    n_obs, dag, anc = _observed_dag(graph, max_nodes)
    if target == "mag":
        return mag_projection(dag, range(n_obs), anc)
    return pag_projection(dag, range(n_obs), anc)


def _observed_dag(graph: GraphStructure, max_nodes: int):
    """Return the observed count, the full causal DiGraph, and each observed node's ancestors."""
    types = graph.node_types
    observed = np.arange(graph.n_nodes) if types is None else np.flatnonzero(types == OBSERVED)
    n_obs = int(observed.size)
    if not np.array_equal(observed, np.arange(n_obs)):
        raise ValueError(
            "marginal requires observed nodes indexed first (0 .. n_obs-1); "
            "True graphs returned by SCM satisfy this"
        )
    if n_obs > max_nodes:
        raise ValueError(
            f"marginal over {n_obs} observed nodes exceeds max_nodes={max_nodes} "
            f"(the projection is quadratic); pass max_nodes= to override"
        )
    dag = causal_digraph(graph)
    return n_obs, dag, observed_ancestors(dag, range(n_obs))


def causal_digraph(graph: GraphStructure):
    """Return the ``networkx.DiGraph`` of a DAG, each edge from its tail to its arrowhead."""
    import networkx as nx

    typed = graph.to_edges()
    tail_is_i = typed["mark_i"] == TAIL
    parents = np.where(tail_is_i, typed["i"], typed["j"])
    children = np.where(tail_is_i, typed["j"], typed["i"])
    dag = nx.DiGraph()
    dag.add_nodes_from(range(graph.n_nodes))
    dag.add_edges_from(zip(parents.tolist(), children.tolist()))
    return dag


def observed_ancestors(dag, observed: Iterable[int]) -> dict[int, set[int]]:
    """Return each observed node's observed ancestors in ``dag``, the node itself excluded."""
    import networkx as nx

    obs = list(observed)
    obs_set = set(obs)
    return {x: nx.ancestors(dag, x) & obs_set for x in obs}


def mag_projection(
    dag,
    observed: Sequence[int],
    anc: Mapping[int, set[int]],
    selection: Collection[int] = (),
    anc_selection: Collection[int] = (),
) -> GraphStructure:
    """Build the MAG over ``observed``, node ``k`` being ``observed[k]``.

    Observed ``a, b`` are adjacent iff ``dag`` does not d-separate them given ``selection`` and
    their observed ancestors and those of ``selection`` (``anc_selection``), as
    :func:`_ancestral_adjacency` decides. The mark at ``a`` is a tail when ``a`` is an ancestor of
    ``b`` or of ``selection``, else an arrowhead.
    """
    up = set(anc_selection)
    support = _ancestral_adjacency(dag, observed, selection)
    rows, cols, marks = [], [], []
    for p, q in zip(*np.nonzero(np.triu(support)), strict=True):
        a, b = observed[p], observed[q]
        rows += [int(p), int(q)]
        cols += [int(q), int(p)]
        marks += [
            TAIL if a in anc[b] or a in up else ARROW,
            TAIL if b in anc[a] or b in up else ARROW,
        ]
    return csr_from_endpoints(rows, cols, marks, len(observed), kind="mag")


def _dag_index(dag) -> tuple[list, dict, list[list[int]], list[list[int]], list[int]]:
    """Return the nodes of ``dag``, their positions, parent and child lists, and ancestor masks.

    Bit ``u`` of ``masks[v]`` is set when node ``u`` is ``v`` or one of its ancestors. Raises
    ``networkx.NetworkXUnfeasible`` on a directed cycle.
    """
    import networkx as nx

    nodes = list(dag.nodes)
    index = {v: k for k, v in enumerate(nodes)}
    parents = [[index[u] for u in dag.predecessors(v)] for v in nodes]
    children = [[index[w] for w in dag.successors(v)] for v in nodes]
    masks = [0] * len(nodes)
    for v in nx.topological_sort(dag):
        k = index[v]
        mask = 1 << k
        for u in parents[k]:
            mask |= masks[u]
        masks[k] = mask
    return nodes, index, parents, children, masks


def _moral_path(
    parents: list[list[int]], children: list[list[int]], a: int, b: int, ancestral: int, inner: int
) -> bool:
    """Whether a path joins ``a`` and ``b`` in the moral graph of the ancestral set ``ancestral``.

    Every inner node of the path lies in ``inner``; both sets are bitmasks. A neighbor of ``x`` in
    that moral graph is a parent of ``x``, a child of ``x`` in the set, or another parent of such a
    child.
    """
    seen = {a}
    stack = [a]
    while stack:
        x = stack.pop()
        step = list(parents[x])
        for c in children[x]:
            if ancestral >> c & 1:
                step.append(c)
                step += parents[c]
        for y in step:
            if y == b:
                return True
            if y not in seen and inner >> y & 1:
                seen.add(y)
                stack.append(y)
    return False


def _ancestral_adjacency(dag, observed: Sequence[int], selection: Collection[int]) -> np.ndarray:
    """Return the MAG adjacency over ``observed`` as a symmetric boolean matrix.

    Observed ``a`` and ``b`` are adjacent iff ``dag`` does not d-separate them given ``selection``
    and the observed ancestors of ``a``, ``b`` and ``selection``. These nodes and ``a``, ``b`` form
    an ancestral set together with the hidden ancestors, so by the moralization criterion the pair
    is d-separated iff the moral graph of that set joins ``a`` and ``b`` by no path through hidden
    nodes alone. The moral graph of the whole DAG holds the moral graph of every ancestral set, so
    only the observed nodes it joins to ``a`` through hidden nodes are tested.

    References
    ----------
    Lauritzen, S. L., Dawid, A. P., Larsen, B. N., and Leimer, H.-G. (1990). Independence
    properties of directed Markov fields. Networks 20(5), 491-505.

    Richardson, T., and Spirtes, P. (2002). Ancestral graph Markov models. The Annals of
    Statistics 30(4), 962-1030.
    """
    _, index, parents, children, masks = _dag_index(dag)
    obs = [index[v] for v in observed]
    position = {k: p for p, k in enumerate(obs)}
    sel = [index[v] for v in selection]
    hidden = (1 << len(masks)) - 1
    for k in obs + sel:
        hidden &= ~(1 << k)
    up = 0
    for k in sel:
        up |= masks[k]
    support = np.zeros((len(obs), len(obs)), dtype=bool)
    for p, a in enumerate(obs):
        seen, stack, reached = {a}, [a], []
        while stack:  # the observed nodes the whole moral graph joins to a through hidden nodes
            x = stack.pop()
            for c in children[x]:
                for y in (c, *parents[c]):
                    if y not in seen:
                        seen.add(y)
                        (stack if hidden >> y & 1 else reached).append(y)
            for y in parents[x]:
                if y not in seen:
                    seen.add(y)
                    (stack if hidden >> y & 1 else reached).append(y)
        for b in reached:
            q = position.get(b)
            if q is not None and q > p:
                ancestral = masks[a] | masks[b] | up
                if _moral_path(parents, children, a, b, ancestral, hidden):
                    support[p, q] = support[q, p] = True
    return support


class DSepOracle:
    """A ``CITest`` answering ``X _||_ Y | Z`` by d-separation in a ground-truth DAG.

    Returns ``1.0`` when the query is d-separated (a "p-value" above any alpha -> independent) and
    ``0.0`` otherwise, so it can be substituted into the FCI orientation rules in place of a conditional independence test on data; alpha
    is therefore irrelevant. Queries are memoized (FCI re-asks pairs constantly). Query index
    ``k`` names the DAG node ``nodes[k]``, or ``k`` itself when ``nodes`` is ``None``, and every
    query also conditions on the DAG nodes ``given``. A search that visits the variables in another
    order than the data's builds its test again over the reordered columns, so registered by name
    (:func:`~andrey.core.ci.register_indep_test`), the oracle constructor sets ``nodes`` from the
    matrix it receives.

    Notes
    -----
    ``x`` and ``y`` are d-separated given ``Z`` iff the moral graph of the ancestral set of
    ``{x, y} | Z`` joins them by no path that avoids ``Z`` (Lauritzen et al. 1990).

    References
    ----------
    Lauritzen, S. L., Dawid, A. P., Larsen, B. N., and Leimer, H.-G. (1990). Independence
    properties of directed Markov fields. Networks 20(5), 491-505.
    """

    def __init__(
        self, dag, nodes: Sequence[int] | None = None, given: Collection[int] = ()
    ) -> None:
        _, self._index, self._parents, self._children, self._masks = _dag_index(dag)
        self._nodes = nodes
        self._given = frozenset(self._index[v] for v in given)
        self._cache: dict = {}

    def __call__(self, x: int, y: int, condition_set=()) -> float:
        """Return 1.0 if ``x`` and ``y`` are d-separated given ``condition_set``, else 0.0."""
        key = (int(x), int(y), frozenset(int(z) for z in condition_set))
        value = self._cache.get(key)
        if value is None:
            node = (lambda k: k) if self._nodes is None else self._nodes.__getitem__
            a, b = self._index[node(key[0])], self._index[node(key[1])]
            blocked, ancestral = 0, self._masks[a] | self._masks[b]
            for z in {self._index[node(z)] for z in key[2]} | self._given:
                blocked |= 1 << z
                ancestral |= self._masks[z]
            joined = _moral_path(
                self._parents, self._children, a, b, ancestral, ancestral & ~blocked
            )
            value = 0.0 if joined else 1.0
            self._cache[key] = value
        return value


class _AncestorSepsets(Mapping):
    """The separating set of each non-adjacent observed pair, built on lookup.

    The set of ``(a, c)`` holds the positions of the observed ancestors of ``a``, ``c`` and the
    selection variables, ``a`` and ``c`` excluded, in ascending order. Adjacent pairs have none.
    """

    def __init__(
        self,
        support: np.ndarray,
        observed: Sequence[int],
        anc: Mapping[int, set[int]],
        up: set[int],
    ) -> None:
        self._support = support
        self._observed = observed
        self._anc = anc
        self._up = up
        self._position = {v: k for k, v in enumerate(observed)}

    def __getitem__(self, key: tuple[int, int]) -> tuple[int, ...]:
        a, c = key
        if a == c or self._support[a, c]:
            raise KeyError(key)
        u, v = self._observed[a], self._observed[c]
        near = (self._anc[u] | self._anc[v] | self._up) - {u, v}
        return tuple(sorted(self._position[w] for w in near))

    def __iter__(self) -> Iterator[tuple[int, int]]:
        apart = ~self._support
        np.fill_diagonal(apart, False)
        return ((int(a), int(c)) for a, c in zip(*np.nonzero(apart), strict=True))

    def __len__(self) -> int:
        n = len(self._observed)
        return n * (n - 1) - int(np.count_nonzero(self._support))


def pag_projection(
    dag,
    observed: Sequence[int],
    anc: Mapping[int, set[int]],
    selection: Collection[int] = (),
    anc_selection: Collection[int] = (),
    constraints: Constraints | None = None,
) -> GraphStructure:
    """Build the true PAG over ``observed`` via MAG projection followed by FCI orientation: oracle skeleton, FCI rules.

    The skeleton and separating sets are :func:`mag_projection`'s; ``orient_colliders`` fixes the
    unshielded colliders and ``fci_orient`` runs Zhang's rules to a fixed point, its R4
    discriminating-path collider answered by the same d-separation oracle, which conditions on
    ``selection`` in every query. ``constraints``, over the positions of ``observed``, set their
    endpoints first, as ``fci`` sets them before its orientation rules (``knowledge_marks``).
    """
    from andrey.constraint.fci import circle_pag, fci_orient, knowledge_marks, orient_colliders

    support = _ancestral_adjacency(dag, observed, selection)
    sepsets = _AncestorSepsets(support, observed, anc, set(anc_selection))
    marks = circle_pag(support)
    knowledge_marks(marks, constraints)
    orient_colliders(marks, sepsets)
    fci_orient(marks, DSepOracle(dag, observed, selection), 0.5, sepsets)
    return GraphStructure.from_numpy(marks, kind="pag")


def window_links(
    graph: TemporalStructure, *, n_observed: int, tau_max: int, max_nodes: int = 2000
) -> list[list[list[str]]]:
    """Return the links LPCMCI identifies from a time series with hidden variables.

    LPCMCI [1]_ estimates a partial ancestral graph (PAG) over the observed variables at the time
    steps ``t - tau_max`` to ``t``. This builds the graph [1]_ sets as its aim (Sect. 2.3) from the
    true one, as exact tests would give it, in three steps. First, the hidden variables and every
    time step before ``t - tau_max`` are marginalized: two window nodes are adjacent when no set
    of window nodes d-separates them. Adjacencies then repeat: a link is kept only when every copy
    of it inside the window is adjacent. Second, time order puts an arrowhead at the later end of
    every lagged link. Third, the unshielded colliders and the FCI orientation rules orient the
    rest, and orientations repeat: at each step a mark is copied to every copy of its link.

    The true graph has no first time step. The steps before the window act on it only as common
    causes, so the function finds every pair of window nodes that shares a cause there, by a
    search over the variables that ends, and gives each pair a hidden common cause.

    Parameters
    ----------
    graph : TemporalStructure
        The true graph over all variables, the hidden ones last. Its lag 0 is a DAG and it holds
        ``lag_weights``, whose nonzero entries are its links, as ``graph`` of a
        :func:`~andrey.data.sample_scm` dataset with ``functional="var"`` does.
    n_observed : int
        The number of observed variables, the first ones of ``graph``. For a dataset ``ds`` it is
        ``ds.data.shape[1]``.
    tau_max : int
        The largest lag of the window, at least ``0``: the ``tau_max`` of the fit to compare with.
    max_nodes : int, default=2000
        The most nodes the graph is built with: every variable at each of the ``tau_max + 1``
        time steps, and one node for each pair that shares a cause before the window. The work
        grows with the square of that number, so a larger graph raises instead of running long.

    Returns
    -------
    list of list of list of str
        ``links[k][i][j]`` is the link between variable ``i`` at ``t - k`` and variable ``j`` at
        ``t``, as ``metadata["links"]`` of :func:`~andrey.lpcmci` holds it: ``""`` for no link,
        else the mark at ``i`` (``-`` tail, ``<`` arrowhead, ``o`` circle), ``-``, and the mark at
        ``j`` (``>``, ``-``, or ``o``). Lag ``0`` lists both orders of a link.

    Raises
    ------
    ValueError
        If ``graph`` has no ``lag_weights``, has moving-average weights, or has a lag 0 that is
        not a DAG, ``n_observed`` is not between ``1`` and the number of variables, ``tau_max``
        is negative, or the graph takes more than ``max_nodes`` nodes.
    RuntimeError
        If the kept links are not those of an ancestral graph, which the construction does not
        cover.

    Notes
    -----
    **When to use.** Use it to score :func:`~andrey.lpcmci` on simulated data with hidden
    variables: compare the result with ``metadata["links"]`` of a fit at the same ``tau_max``. The
    graph depends on ``tau_max``, because a hidden variable that acts through earlier time steps
    can add links inside the window. :func:`window_pag` gives the same graph as the structure
    :func:`~andrey.lpcmci` returns. For data without a time order, use :func:`marginal`.

    References
    ----------
    .. [1] Gerhardus, A., and Runge, J. (2020). High-recall causal discovery for autocorrelated
       time series with latent confounders. Advances in Neural Information Processing Systems 33
       (NeurIPS 2020), 12615-12625.
    """
    start, end = _window_marks(graph, n_observed, tau_max, max_nodes)
    return [
        [
            [
                _LINK_START[int(a)] + "-" + _LINK_END[int(b)] if a != NULL else ""
                for a, b in zip(start_row, end_row, strict=True)
            ]
            for start_row, end_row in zip(start_block, end_block, strict=True)
        ]
        for start_block, end_block in zip(start, end, strict=True)
    ]


def window_pag(
    graph: TemporalStructure, *, n_observed: int, tau_max: int, max_nodes: int = 2000
) -> TemporalStructure:
    """Return the temporal structure LPCMCI identifies from a time series with hidden variables.

    The graph is the one :func:`window_links` builds, the aim of LPCMCI [1]_, in the form of the
    structure :func:`~andrey.lpcmci` returns.

    Parameters
    ----------
    graph : TemporalStructure
        The true graph over all variables, the hidden ones last, as :func:`window_links` takes it.
    n_observed : int
        The number of observed variables, the first ones of ``graph``.
    tau_max : int
        The largest lag of the window, at least ``0``: the ``tau_max`` of the fit to compare with.
    max_nodes : int, default=2000
        The most nodes the graph is built with, as :func:`window_links` counts them.

    Returns
    -------
    TemporalStructure
        A ``temporal`` structure over the observed variables with lags ``0`` to ``tau_max``.
        ``lag(0)`` is a ``pag`` of the contemporaneous links. ``lag(k)``, ``k >= 1``, is a ``digraph``
        of the lagged links whose earlier end is a tail, the definite causes; a lagged link with a
        circle or an arrowhead at its earlier end is in :func:`window_links` only.

    Raises
    ------
    ValueError
        As :func:`window_links` raises.
    RuntimeError
        As :func:`window_links` raises.

    Notes
    -----
    **When to use.** Use it as the truth of :func:`~andrey.lpcmci` on simulated data with hidden
    variables, where a function takes a structure, such as
    :func:`andrey.metrics.temporal_scores`; :func:`window_links` keeps every mark.

    References
    ----------
    .. [1] Gerhardus, A., and Runge, J. (2020). High-recall causal discovery for autocorrelated
       time series with latent confounders. Advances in Neural Information Processing Systems 33
       (NeurIPS 2020), 12615-12625.
    """
    start, _ = _window_marks(graph, n_observed, tau_max, max_nodes)
    graphs = [GraphStructure.from_numpy(start[0], kind="pag")]
    for block in start[1:]:
        marks = endpoint_marks(block == TAIL)
        graphs.append(GraphStructure.from_numpy(marks, kind="digraph", allow_self_loops=True))
    return TemporalStructure.from_lag_graphs(graphs, lags=range(tau_max + 1))


def _window_marks(
    graph: TemporalStructure, n_observed: int, tau_max: int, max_nodes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the ``(tau_max + 1, n_observed, n_observed)`` marks at both ends of every link.

    ``start[k, i, j]`` is the mark at variable ``i`` at ``t - k`` and ``end[k, i, j]`` the mark at
    variable ``j`` at ``t`` of their link, ``NULL`` where there is none.
    """
    weights = graph.lag_weights
    if weights is None or graph.lag_weights_ma is not None:
        raise ValueError(
            "the window graph needs a truth with lag_weights and no moving-average weights"
        )
    if 0 in graph.lags and graph.lag(0).kind != "dag":
        raise ValueError(f"the truth's lag 0 must be a dag, got {graph.lag(0).kind!r}")
    if not 1 <= n_observed <= graph.n_nodes:
        raise ValueError(f"n_observed is between 1 and {graph.n_nodes}, got {n_observed}")
    if tau_max < 0:
        raise ValueError(f"tau_max is at least 0, got {tau_max}")
    links = [
        (int(i), int(j), int(graph.lags[k])) for k, i, j in zip(*np.nonzero(weights), strict=True)
    ]
    nodes = [(i, s) for s in range(tau_max + 1) for i in range(n_observed)]
    groups = _link_copies(n_observed, tau_max)
    mag, anc = _window_mag(_window_dag(links, graph.n_nodes, tau_max, max_nodes), nodes, groups)
    marks = _window_orient(nodes, mag, anc, groups)
    at_t = np.arange(n_observed)
    start = marks[:, at_t].reshape(tau_max + 1, n_observed, n_observed)
    end = marks[at_t].T.reshape(tau_max + 1, n_observed, n_observed)
    return start, end


def _window_dag(links, n_nodes: int, tau_max: int, max_nodes: int):
    """Return a DAG over the window that d-separates its nodes as the unbounded true graph does.

    Node ``(i, s)`` is variable ``i`` at ``t - s``, for every variable and ``s`` up to ``tau_max``.
    The steps before the window are marginalized exactly: a directed path cannot pass through
    them between two window nodes, so they act only as common causes, and each pair of window
    nodes with parents before the window that share an ancestor gets a hidden parent of its own.
    """
    import networkx as nx

    def check_size(n: int) -> None:
        if n > max_nodes:
            raise ValueError(
                f"the window graph takes more than max_nodes={max_nodes} nodes (the work is "
                "quadratic in them); pass max_nodes= to override"
            )

    check_size(n_nodes * (tau_max + 1))
    dag = nx.DiGraph()
    dag.add_nodes_from((i, s) for s in range(tau_max + 1) for i in range(n_nodes))
    parents: list[list[tuple[int, int]]] = [[] for _ in range(n_nodes)]
    for i, j, lag in links:
        parents[j].append((i, lag))
        dag.add_edges_from(((i, s + lag), (j, s)) for s in range(tau_max + 1 - lag))
    # The parents before the window of each window node, as (variable, steps before t).
    earlier = {
        (j, s): [(i, s + lag) for i, lag in parents[j] if s + lag > tau_max]
        for s in range(tau_max + 1)
        for j in range(n_nodes)
    }
    earlier = {node: found for node, found in earlier.items() if found}
    shared: dict[tuple[int, int, int], bool] = {}
    for a, b in combinations(earlier, 2):
        if any(
            _share_ancestor(parents, i, k, step_i - step_k, shared)
            for i, step_i in earlier[a]
            for k, step_k in earlier[b]
        ):
            dag.add_edges_from((("earlier", a, b), node) for node in (a, b))
            check_size(dag.number_of_nodes())
    return dag


def _share_ancestor(parents, i: int, k: int, gap: int, shared: dict) -> bool:
    """Whether ``i`` and ``k``, ``gap`` steps after it, share an ancestor or are one node.

    The search walks both back in time, always from the later one, so the gap between them stays
    within the largest lag and the states it can visit are finitely many.
    """
    key = (i, k, gap)
    if key not in shared:
        seen, queue = {key}, [key]
        while queue:
            a, b, ahead = queue.pop()
            if a == b and ahead == 0:
                break
            steps = []
            if ahead >= 0:  # b is the later one, or they are at one step
                steps += [(a, c, ahead - lag) for c, lag in parents[b]]
            if ahead <= 0:
                steps += [(c, b, ahead + lag) for c, lag in parents[a]]
            for state in steps:
                if state not in seen:
                    seen.add(state)
                    queue.append(state)
        else:
            a, b, ahead = -1, -2, 0
        shared[key] = a == b and ahead == 0
    return shared[key]


def _link_copies(n_observed: int, tau_max: int) -> list[list[tuple[int, int]]]:
    """Return each window link's copies as ``(earlier, later)`` positions.

    Node ``(i, s)``, variable ``i`` at ``s`` steps before ``t``, is at position
    ``s * n_observed + i``.
    """
    return [
        [((k + s) * n_observed + i, s * n_observed + j) for s in range(tau_max - k + 1)]
        for k in range(tau_max + 1)
        for i in range(n_observed)
        for j in range(n_observed)
        if k > 0 or i < j
    ]


def _window_mag(dag, nodes, groups):
    """Return the window MAG's marks, with repeating adjacencies, and the window ancestors.

    ``dag`` is the true graph over the window, from :func:`_window_dag`. Two window nodes are
    adjacent when their ancestors in the window do not d-separate them, and a link is kept only
    when all its copies in the window are adjacent. The mark at a node is a tail when it is an
    ancestor of the other end.
    """
    anc = observed_ancestors(dag, nodes)
    adjacent = _ancestral_adjacency(dag, nodes, ())
    for group in groups:
        if not all(adjacent[a, b] for a, b in group):
            for a, b in group:
                adjacent[a, b] = adjacent[b, a] = False
    mag = np.zeros(adjacent.shape, dtype=np.int8)
    for a, b in zip(*np.nonzero(adjacent), strict=True):
        mag[a, b] = TAIL if nodes[a] in anc[nodes[b]] else ARROW
    return mag, anc


def _window_orient(nodes, mag: np.ndarray, anc, groups) -> np.ndarray:
    """Return the PAG of the window MAG under time order and repeating orientations."""
    import networkx as nx

    from andrey.constraint.fci import circle_pag, fci_orient, orient_colliders

    # m-separation in the MAG is d-separation once a hidden parent stands for each two-headed link.
    dag = nx.DiGraph()
    dag.add_nodes_from(range(len(nodes)))
    for a, b in zip(*np.nonzero(mag), strict=True):
        if mag[a, b] == TAIL:
            dag.add_edge(int(a), int(b))
        elif a < b and mag[b, a] == ARROW:
            dag.add_edges_from(((("hidden", int(a), int(b)), int(c)) for c in (a, b)))
    oracle = DSepOracle(dag)
    # A node is in the separating set of a non-adjacent pair when it is an ancestor of either end.
    sepsets = {}
    for a, c in combinations(range(len(nodes)), 2):
        if mag[a, c] == NULL:
            near = anc[nodes[a]] | anc[nodes[c]]
            sep = tuple(x for x, v in enumerate(nodes) if v in near and x not in (a, c))
            if oracle(a, c, sep) < 0.5:
                raise RuntimeError(
                    f"no set separates the non-adjacent {nodes[a]} and {nodes[c]}: the links "
                    "kept at every shift are not those of an ancestral graph"
                )
            sepsets[(a, c)] = sepsets[(c, a)] = sep
    marks = circle_pag(mag != NULL)
    for a, b in zip(*np.nonzero(mag), strict=True):
        if nodes[a][1] < nodes[b][1]:  # a is later, so it cannot be an ancestor of b
            marks[a, b] = ARROW
    orient_colliders(marks, sepsets)
    while True:
        before = marks.copy()
        fci_orient(marks, oracle, 0.5, sepsets)
        _repeat_marks(marks, groups)
        if np.array_equal(before, marks):
            break
    if np.any(np.isin(marks, (TAIL, ARROW)) & (marks != mag)):
        raise RuntimeError("an oriented mark contradicts the window MAG")
    return marks


def _repeat_marks(marks: np.ndarray, groups) -> None:
    """Copy every tail and arrowhead to all copies of its link."""
    for group in groups:
        for ends in (group, [(b, a) for a, b in group]):
            seen = {int(marks[end]) for end in ends}
            definite = seen - {NULL, CIRCLE}
            if len(definite) > 1:
                raise RuntimeError(f"copies of one link carry marks {sorted(definite)}")
            if definite and CIRCLE in seen:
                for end in ends:
                    marks[end] = next(iter(definite))
