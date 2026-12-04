"""Plain forms of computations the package does in less work, which tests compare it with."""

from __future__ import annotations

import numpy as np

from andrey.core import ARROW, TAIL
from andrey.search.operators import _undirected_clique


def max_parents_in_class(adj: np.ndarray) -> np.ndarray:
    """The most parents each node has in any DAG of the class of the CPDAG ``adj``.

    A DAG of the class gives a node its parents in ``adj`` and a subset of its undirected neighbors;
    two of those neighbors that are not adjacent would add a v-structure, so the subset is a clique,
    and some DAG of the class directs the largest clique into the node. A node's most parents are
    so its directed parents plus the size of the largest clique among its undirected neighbors.

    The search calls :func:`exceeds_parent_cap`, which decides ``max_parents_in_class(adj).max() >
    cap`` in less work; this function is the reference that check is tested against.
    """
    out = (adj == ARROW).sum(axis=1)
    lines = (adj == TAIL) & (adj.T == TAIL)
    for node in np.flatnonzero(lines.any(axis=1)).tolist():
        out[node] += _undirected_clique(lines, node, adj.shape[0])
    return out


def compute_residual(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Least-squares residual of ``a`` regressed on ``b``: ``a - (cov(a, b) / var(b)) * b``.

    Covariance and variance share ``ddof=0``, so the residual is uncorrelated with ``b`` in the
    sample, as the order search assumes.
    """
    return a - (np.cov(a, b, ddof=0)[0, 1] / np.var(b)) * b
