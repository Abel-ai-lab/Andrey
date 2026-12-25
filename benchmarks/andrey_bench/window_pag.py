"""The true time-series PAG of a window truth with unobserved series.

LPCMCI estimates a partial ancestral graph over the observed series at times ``t - tau_max .. t``.
Its target is ``P(G)^{tau_max}_{statAO}`` of Gerhardus and Runge (2020), Sect. 2.3, built from the
generating time-series DAG ``G`` by :func:`andrey.data.latent.window_links`.
:func:`true_window_pag` returns it as a :class:`~andrey_bench.window.WindowGraph` over the observed
series with a PAG at lag 0.

:class:`DesignOracle` answers LPCMCI's tests by d-separation in ``G`` unrolled over ``past`` steps
before the lagged design. When ``past`` reaches every common cause, these are exact tests, and by
Theorem 2 of the paper LPCMCI returns the true PAG, which checks :func:`true_window_pag` without the
function it calls.

References
----------
Gerhardus, A., and Runge, J. (2020). High-recall causal discovery for autocorrelated time series
with latent confounders. NeurIPS 33, 12615-12625. https://arxiv.org/abs/2007.01884

Koller, D., and Friedman, N. (2009). Probabilistic Graphical Models. MIT Press, Algorithm 3.1.
"""

from __future__ import annotations

import sys

import networkx as nx
import numpy as np

from andrey_bench.window import ARROW, TAIL, WindowGraph, marks_from_link_strings


def unrolled_dag(truth: WindowGraph, steps: int) -> nx.DiGraph:
    """The DAG ``G`` over ``(variable, lag)`` nodes, ``lag = 0 .. steps - 1`` steps before ``t``.

    ``truth`` covers every series, unobserved ones included, and its lag 0 is a DAG.
    """
    if truth.lag0 != "dag":
        raise ValueError("unrolled_dag needs a truth whose lag 0 is a DAG")
    n, marks = truth.n_nodes, truth.marks
    dag = nx.DiGraph()
    dag.add_nodes_from((i, s) for s in range(steps) for i in range(n))
    for k, i, j in zip(*np.nonzero(marks == TAIL), strict=True):
        if k == 0 and marks[0, j, i] != ARROW:
            raise ValueError(f"lag-0 truth link ({i}, {j}) is not directed")
        for s in range(steps - k):
            dag.add_edge((int(i), s + int(k)), (int(j), s))
    return dag


class _Separation:
    """d-separation in a DAG by the reachable-nodes search of Koller and Friedman (2009), Alg. 3.1.

    Answers many queries on one graph: parents, children, and each conditioned node's ancestors
    are kept between queries.
    """

    def __init__(self, dag: nx.DiGraph) -> None:
        self.dag = dag
        self.parents = {v: list(dag.predecessors(v)) for v in dag}
        self.children = {v: list(dag.successors(v)) for v in dag}
        self._ancestors: dict = {}

    def ancestors(self, v) -> set:
        """The ancestors of ``v``, ``v`` excluded."""
        if v not in self._ancestors:
            self._ancestors[v] = nx.ancestors(self.dag, v)
        return self._ancestors[v]

    def separated(self, x, y, given: set) -> bool:
        """Whether ``given`` d-separates ``x`` and ``y``."""
        opens = set(given)  # colliders in ``given`` or with a descendant in it pass the search
        for z in given:
            opens |= self.ancestors(z)
        seen: set = set()
        stack = [(x, True)]  # (node, reached from a child)
        while stack:
            v, up = stack.pop()
            if (v, up) in seen:
                continue
            seen.add((v, up))
            if v == y:
                return False
            if up and v not in given:
                stack.extend((p, True) for p in self.parents[v])
                stack.extend((c, False) for c in self.children[v])
            elif not up:
                if v not in given:
                    stack.extend((c, False) for c in self.children[v])
                if v in opens:  # an open collider
                    stack.extend((p, True) for p in self.parents[v])
        return True


def true_window_pag(truth: WindowGraph, tau_max: int) -> WindowGraph:
    """The true PAG over the observed series of ``truth``, lags ``0 .. tau_max``.

    ``truth`` is a window truth whose lag 0 is a DAG and whose last ``latents`` series are
    unobserved. Returns a window graph over the observed series with ``lag0="pag"``: lag 0 as
    endpoint marks and, at lag ``k >= 1``, the mark at the earlier end of each link, whose later end
    is an arrowhead. Raises ``RuntimeError`` as :func:`andrey.data.latent.window_links` does.
    """
    from andrey.core.structure import GraphStructure, TemporalStructure, endpoint_marks
    from andrey.data.latent import window_links

    if truth.lag0 != "dag":
        raise ValueError("true_window_pag needs a truth whose lag 0 is a DAG")
    support = truth.marks == TAIL
    graphs = [GraphStructure.from_numpy(endpoint_marks(support[0]), kind="dag")]
    for lagged in support[1:]:
        marks = endpoint_marks(lagged)
        graphs.append(GraphStructure.from_numpy(marks, kind="digraph", allow_self_loops=True))
    links = window_links(
        TemporalStructure.from_lag_graphs(graphs, lag_weights=support),
        n_observed=truth.n_nodes - truth.latents,
        tau_max=tau_max,
        max_nodes=sys.maxsize,  # 80 series at tau_max=3 take more nodes than the default allows
    )
    return WindowGraph(marks_from_link_strings(np.array(links).transpose(1, 2, 0)), lag0="pag")


class DesignOracle:
    """LPCMCI's test over the lagged design, answered by d-separation in the unrolled DAG.

    Column ``lag * n_obs + i`` is observed series ``i`` at ``t - lag``, as in
    :func:`andrey.temporal.pcmci.lagged_design`. A d-separated query returns statistic 0 and
    p-value 1; a d-connected one statistic 1 and p-value 0.
    """

    def __init__(self, truth: WindowGraph, tau_max: int, past: int) -> None:
        self.n_obs = truth.n_nodes - truth.latents
        self.dag = _Separation(unrolled_dag(truth, 2 * tau_max + 1 + past))
        self._cache: dict = {}

    def _node(self, column: int) -> tuple[int, int]:
        lag, i = divmod(int(column), self.n_obs)
        return (i, lag)

    def statistic_pvalues(
        self, x: np.ndarray, y: np.ndarray, conditions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Answer every row's query; see :class:`andrey.temporal.pcmci.LinkTest`."""
        separated = np.zeros(len(x), dtype=bool)
        for row, (a, b, cond) in enumerate(zip(x, y, conditions, strict=True)):
            key = (int(a), int(b), frozenset(int(c) for c in cond))
            if key not in self._cache:
                given = {self._node(c) for c in key[2]}
                self._cache[key] = self.dag.separated(self._node(key[0]), self._node(key[1]), given)
            separated[row] = self._cache[key]
        return (~separated).astype(float), separated.astype(float)


__all__ = ["DesignOracle", "true_window_pag", "unrolled_dag"]
