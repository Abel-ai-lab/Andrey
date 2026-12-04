"""The separating sets of an oracle PAG, read as a mapping over the non-adjacent ordered pairs."""

from __future__ import annotations

from collections.abc import Mapping

import networkx as nx
import numpy as np
import pytest

from andrey.data.latent import _AncestorSepsets, observed_ancestors


def test_the_keys_are_the_non_adjacent_ordered_pairs():
    dag = nx.DiGraph([(0, 1), (1, 2), (3, 2)])
    nodes = [0, 1, 2, 3]
    support = np.zeros((4, 4), dtype=bool)
    for a, c in dag.edges:
        support[a, c] = support[c, a] = True
    sepsets = _AncestorSepsets(support, nodes, observed_ancestors(dag, nodes), set())
    assert isinstance(sepsets, Mapping)
    apart = {(0, 2), (2, 0), (0, 3), (3, 0), (1, 3), (3, 1)}
    assert set(sepsets) == apart
    assert len(sepsets) == len(apart)
    assert sepsets[0, 2] == (1, 3)
    assert dict(sepsets)[0, 3] == ()
    assert (0, 1) not in sepsets
    with pytest.raises(KeyError):
        sepsets[0, 1]
