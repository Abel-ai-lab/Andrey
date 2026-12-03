"""Groups that share one causal graph in ``andrey.data``: ``sample_groups``."""

from __future__ import annotations

import numpy as np
import pytest

import andrey
import andrey.data as data


def _groups(**kwargs):
    return data.sample_groups(**{"d": 6, "n": 300, "seed": 0, "n_groups": 3, **kwargs})


def _edges(graph) -> set[tuple[int, int]]:
    return {(parent, child) for parent, child, _ in graph.oriented_edges(index=True)}


def test_groups_are_the_same_for_the_same_seed_and_differ_for_another():
    first, again, other = _groups(), _groups(), _groups(seed=1)
    for one, two in zip(first.groups, again.groups, strict=True):
        assert one.tobytes() == two.tobytes()
    assert first.graph == again.graph
    assert np.array_equal(first.weights, again.weights)
    assert not np.array_equal(first.groups[0], other.groups[0])
    assert not np.array_equal(first.weights, other.weights)


def test_groups_have_the_shape_the_method_takes_and_share_the_graph():
    grouped = _groups(n=[50, 80, 120])
    assert [group.shape for group in grouped.groups] == [(50, 6), (80, 6), (120, 6)]
    assert all(g.dtype == np.float64 and g.flags.c_contiguous for g in grouped.groups)
    assert grouped.graph.kind == "dag" and grouped.graph.n_nodes == 6
    assert len(_edges(grouped.graph)) == round(6 * 3 / 2)  # mean degree d / 2 by default
    assert grouped.weights.shape == (3, 6, 6)
    for weights in grouped.weights:
        assert {(int(i), int(j)) for i, j in np.argwhere(weights)} == _edges(grouped.graph)
    assert not np.array_equal(grouped.weights[0], grouped.weights[1])
    outs = andrey.multi_group_direct_lingam(grouped.groups)
    assert len(outs) == 3


@pytest.mark.parametrize("scale", ["standardize", "raw"])
@pytest.mark.parametrize("noise", [None, data.noise.uniform(variance_range=(0.5, 2.0))])
@pytest.mark.parametrize("shuffle", [True, False])
def test_each_group_regresses_onto_its_true_parents_with_the_returned_weights(
    scale, noise, shuffle
):
    """Least squares of each variable on its parents in the graph gives the group's weights, and
    the residuals of two variables do not correlate, so no edge or parent is missing."""
    grouped = _groups(n=100_000, seed=2, scale=scale, noise=noise, shuffle=shuffle)
    for values, weights in zip(grouped.groups, grouped.weights, strict=True):
        centered = values - values.mean(axis=0)
        residuals = centered.copy()
        for j in range(6):
            parents = np.flatnonzero(weights[:, j])
            if parents.size:
                fitted = np.linalg.lstsq(centered[:, parents], centered[:, j], rcond=None)[0]
                np.testing.assert_allclose(fitted, weights[parents, j], atol=0.03)
                residuals[:, j] -= centered[:, parents] @ fitted
        correlation = np.corrcoef(residuals.T)
        assert np.abs(correlation - np.eye(6)).max() < 0.02


def test_group_weights_and_noise_follow_the_simulation_of_shimizu_2012():
    grouped = _groups(d=10, n=50_000, n_groups=4, scale="raw", shuffle=False)
    magnitudes = np.abs(grouped.weights[grouped.weights != 0])
    assert magnitudes.min() >= 0.5 and magnitudes.max() <= 1.5
    names = {family["name"] for group in grouped.provenance["config"]["noise"] for family in group}
    assert names <= {"student_t", "laplace", "uniform", "exponential"} and len(names) > 1
    for values, weights in zip(grouped.groups, grouped.weights, strict=True):
        centered = values - values.mean(axis=0)
        variance = (centered - centered @ weights).var(axis=0)  # of each variable's noise
        assert variance.min() > 0.9 and variance.max() < 3.3


def test_standardized_groups_are_the_raw_groups_z_scored():
    raw, scaled = _groups(scale="raw"), _groups()
    for values, z, raw_weights, weights in zip(
        raw.groups, scaled.groups, raw.weights, scaled.weights, strict=True
    ):
        np.testing.assert_allclose(z, (values - values.mean(axis=0)) / values.std(axis=0))
        sd = values.std(axis=0)
        np.testing.assert_allclose(weights, raw_weights * sd[:, None] / sd[None, :])
    assert np.abs(raw.groups[0].mean(axis=0)).max() > 0.5  # the constant means stay in raw values


def test_the_shuffle_reorders_the_columns_of_every_group_alike():
    plain, shuffled = _groups(scale="raw", shuffle=False), _groups(scale="raw")
    order = shuffled.provenance["column_order"]
    assert sorted(order) == list(range(6)) and order != list(range(6))
    assert plain.provenance["column_order"] == list(range(6))
    for values, moved in zip(plain.groups, shuffled.groups, strict=True):
        np.testing.assert_array_equal(moved, values[:, order])
    np.testing.assert_array_equal(shuffled.weights, plain.weights[:, order][:, :, order])
    for families, moved in zip(
        plain.provenance["config"]["noise"], shuffled.provenance["config"]["noise"], strict=True
    ):
        assert moved == [families[v] for v in order]


def test_group_provenance_records_each_noise_family_and_its_scale():
    grouped = _groups(n=50_000, scale="raw", shuffle=False)
    for values, weights, families in zip(
        grouped.groups, grouped.weights, grouped.provenance["config"]["noise"], strict=True
    ):
        centered = values - values.mean(axis=0)
        sd = (centered - centered @ weights).std(axis=0)  # of each variable's noise
        np.testing.assert_allclose(sd, [family["scale"] for family in families], rtol=0.05)
        assert all(
            family.get("df") in (3.0, 5.0) for family in families if family["name"] == "student_t"
        )
    plain = _groups(noise=data.noise.uniform()).provenance["config"]
    ranged = _groups(noise=data.noise.uniform(variance_range=(2.0, 3.0))).provenance["config"]
    assert plain["noise"] != ranged["noise"]
    assert "variance_range" not in plain and ranged["variance_range"] == [2.0, 3.0]
    assert plain["noise_family"] == "uniform"
    assert _groups().provenance["config"]["noise_family"] is None
    assert _groups(noise=data.noise.uniform(heteroscedastic=True)).provenance["config"][
        "heteroscedastic"
    ]


def test_groups_raise_when_the_values_overflow(monkeypatch):
    """Weights large enough to pass the largest float along a path of a few edges."""
    monkeypatch.setattr("andrey.data.groups._WEIGHT_RANGE", (1e100, 1e100))
    with pytest.raises(OverflowError, match="density"):
        _groups(d=8, density=7.0, scale="raw")
    with pytest.raises(OverflowError, match="density"):  # the variance overflows, not the values
        _groups(d=3, density=2.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d": 1},
        {"n": 1},
        {"n": [100, 100]},
        {"n_groups": 0},
        {"density": 9.0},
        {"noise": "uniform"},
        {"scale": "rescale"},
    ],
)
def test_groups_reject_arguments_out_of_range(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _groups(**kwargs)
