"""Data from several contexts in ``andrey.data``: ``sample_contexts``.

The model checks compare the rows of each context with the moments that ``params`` implies: the
system variables and the hidden confounders are linear in independent standard-normal noise, so
the observational rows have covariance ``A A^T`` over the system variables, with ``A`` the inverse
of ``I - B^T`` for the weights ``B`` of ``params``.
"""

from __future__ import annotations

import numpy as np
import pytest

import andrey.data as data
from andrey.core import ARROW
from andrey.core.structure import LATENT, OBSERVED
from andrey.data.interventions import domain_pag
from andrey.data.sortability import standardize


def _contexts(**kwargs) -> data.CausalDataset:
    return data.sample_contexts(**{"seed": 0, **kwargs})


def _mixing(ds: data.CausalDataset, cut: int | None = None) -> np.ndarray:
    """``(I - B^T)^-1`` over the system variables and the confounders, ``cut``'s causes removed."""
    m = ds.graph.n_nodes
    b = np.zeros((m, m))
    b[ds.params.edges[:, 0], ds.params.edges[:, 1]] = ds.params.weights
    if cut is not None:
        b[:, cut] = 0.0
    return np.linalg.inv(np.eye(m) - b.T)


def test_contexts_are_the_same_for_the_same_seed_and_differ_for_another():
    first, again, other = _contexts(), _contexts(), _contexts(seed=1)
    assert first.data.tobytes() == again.data.tobytes()
    assert first.graph == again.graph and first.targets == again.targets
    assert not np.array_equal(first.data, other.data)


def test_contexts_have_the_diagonal_design_and_the_paper_defaults():
    ds = _contexts()
    assert ds.data.shape == (1500, 4) and ds.data.dtype == np.float64
    assert np.array_equal(ds.env, np.repeat([0, 1, 2], 500))
    assert ds.targets[0] == [] and sorted(ds.targets) == [0, 1, 2]
    assert len({ds.targets[1][0], ds.targets[2][0]}) == 2  # one context variable per target
    config = ds.provenance["config"]
    assert (config["n_system"], config["n_contexts"], config["n"]) == (4, 2, 500)
    assert (config["edge_prob"], config["confounder_prob"]) == (0.5, 0.5)


def test_each_confounder_is_hidden_and_causes_one_pair_of_columns():
    for seed in range(10):
        ds = _contexts(n_system=6, n=20, seed=seed)
        hidden = ds.graph.n_nodes - 6
        assert ds.graph.node_types.tolist() == [OBSERVED] * 6 + [LATENT] * hidden
        edges = ds.params.edges
        assert (edges[:, 1] < 6).all()  # nothing causes a confounder
        pairs = [tuple(sorted(edges[edges[:, 0] == h, 1].tolist())) for h in range(6, 6 + hidden)]
        assert all(len(pair) == 2 for pair in pairs) and len(set(pairs)) == hidden


@pytest.mark.parametrize(("prob", "edges", "hidden"), [(0.0, 0, 0), (1.0, 6, 6)])
def test_the_probabilities_give_every_edge_or_none(prob, edges, hidden):
    ds = _contexts(edge_prob=prob, confounder_prob=prob, n=20, shuffle=False)
    assert ds.graph.n_nodes == 4 + hidden
    observed = ds.params.edges[(ds.params.edges < 4).all(axis=1)]
    assert len(observed) == edges and (observed[:, 0] < observed[:, 1]).all()


def test_targets_repeat_only_with_more_context_variables_than_columns():
    distinct = _contexts(n_system=3, n_contexts=3, n=20)
    assert sorted(distinct.targets[k][0] for k in (1, 2, 3)) == [0, 1, 2]
    repeated = _contexts(n_system=2, n_contexts=5, n=20)
    assert len(repeated.targets) == 6 and all(len(repeated.targets[k]) == 1 for k in range(1, 6))


def test_the_weights_are_rescaled_as_in_the_paper():
    """Each column's incoming weights times ``sqrt(1 + sum of squares)`` before the rescaling lie in
    ``[0.5, 1.5]`` in size, which ``w / sqrt(1 - sum of the rescaled squares)`` recovers."""
    for seed in range(10):
        ds = _contexts(n_system=6, n=20, seed=seed)
        edges, weights = ds.params.edges, ds.params.weights
        for child in np.unique(edges[:, 1]):
            w = weights[edges[:, 1] == child]
            original = np.abs(w) / np.sqrt(1.0 - (w**2).sum())
            assert ((original >= 0.5 - 1e-12) & (original <= 1.5 + 1e-12)).all()


@pytest.mark.parametrize("intervention", ["mechanism", "perfect"])
def test_each_context_follows_the_model_of_its_params(intervention):
    """Context 0 has the covariance ``params`` implies; in context ``k`` the mean is the target's
    shift through the model, and with ``"perfect"`` the target is ``N(1, 1)`` without its causes."""
    n = 40_000
    ds = _contexts(n=n, intervention=intervention, scale="raw", seed=3)
    a = _mixing(ds)[:4]
    rows = ds.data[ds.env == 0]
    assert np.allclose(np.cov(rows, rowvar=False), a @ a.T, atol=0.06)
    assert np.allclose(rows.mean(axis=0), 0.0, atol=0.04)
    for k in (1, 2):
        target = ds.targets[k][0]
        rows = ds.data[ds.env == k]
        cut = target if intervention == "perfect" else None
        a = _mixing(ds, cut)[:4]
        assert np.allclose(np.cov(rows, rowvar=False), a @ a.T, atol=0.06)
        shift = rows[:, target].mean()
        assert np.allclose(rows.mean(axis=0), a[:, target] * shift, atol=0.04)
        if intervention == "perfect":
            assert abs(shift - 1.0) < 0.03 and abs(rows[:, target].std() - 1.0) < 0.03
        else:  # the noise mean 1 and the context variable's weight
            assert 0.5 / np.sqrt(1 + 6 * 1.5**2) - 0.03 < abs(shift - 1.0) < 1.5 + 0.03


def test_standardized_contexts_are_the_raw_contexts_z_scored_over_all_rows():
    raw, default = _contexts(scale="raw"), _contexts()
    assert np.array_equal(default.data, standardize(raw.data))
    assert np.allclose(default.data.mean(axis=0), 0.0) and np.allclose(
        default.data.std(axis=0), 1.0
    )
    assert default.report.scale == "standardize" and raw.report.scale == "raw"


def test_the_shuffle_moves_the_columns_and_relabels_the_truth():
    plain, shuffled = _contexts(scale="raw", shuffle=False), _contexts(scale="raw")
    order = np.array(shuffled.provenance["column_order"])
    assert sorted(order) == [0, 1, 2, 3] and plain.provenance["column_order"] == [0, 1, 2, 3]
    assert np.array_equal(shuffled.data, plain.data[:, order])
    relabel = np.r_[np.argsort(order), np.arange(4, plain.graph.n_nodes)]
    assert {tuple(e) for e in relabel[plain.params.edges]} == {
        tuple(e) for e in shuffled.params.edges
    }
    for k in (1, 2):
        assert shuffled.targets[k] == [int(relabel[plain.targets[k][0]])]
    assert np.array_equal(shuffled.env, plain.env)


def test_the_domain_pag_of_the_contexts_has_an_arrowhead_from_the_index_at_each_target():
    for seed in range(5):
        ds = _contexts(n=20, seed=seed)
        pag = domain_pag(ds, index=True).to_numpy()
        index = pag.shape[0] - 1
        for k in (1, 2):
            assert pag[ds.targets[k][0], index] == ARROW


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_system": 0},
        {"n_contexts": -1},
        {"n": 0},
        {"n": 2.0},
        {"edge_prob": 1.5},
        {"confounder_prob": -0.1},
        {"intervention": "hard"},
        {"scale": "rescale"},
    ],
)
def test_contexts_reject_arguments_out_of_range(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _contexts(**kwargs)
