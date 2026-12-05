"""Measurement columns in ``andrey.data``: ``measurement.noisy_children`` and ``measurements=``."""

from __future__ import annotations

import numpy as np
import pytest

import andrey.data as data
from andrey.core.structure import LATENT, OBSERVED
from andrey.data import measurement, missingness
from andrey.data.interventions import hard

SCALES = ("standardize", "unitless", "rescale", "raw")


def _edges(graph) -> set[tuple[int, int]]:
    return {(parent, child) for parent, child, _ in graph.oriented_edges(index=True)}


def _sample(spec, *, n=4000, seed=0, **kwargs):
    return data.sample_scm(d=6, n=n, seed=seed, density=2, measurements=spec, **kwargs)


def _matched(ds, plain) -> dict[int, int]:
    """Each column of ``ds`` that is not a measurement, mapped to its column in ``plain``."""
    order, plain_order = ds.provenance["column_order"], plain.provenance["column_order"]
    kept = [j for j in range(ds.data.shape[1]) if j not in ds.measurements.parents]
    return {j: plain_order.index(order[j]) for j in kept}


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("shuffle", [True, False])
def test_the_other_columns_hold_the_values_of_the_sample_without_measurements(
    scale, dtype, shuffle
):
    """Matched through ``column_order``, every other column equals its column bit for bit."""
    kwargs = {"scale": scale, "dtype": dtype, "shuffle": shuffle}
    plain = data.sample_scm(d=6, n=500, seed=0, density=2, **kwargs)
    ds = _sample(measurement.noisy_children([1, 4]), n=500, **kwargs)
    assert ds.data.shape == (500, 8)
    assert ds.data.dtype == plain.data.dtype
    assert ds.data.flags.c_contiguous
    matched = _matched(ds, plain)
    assert sorted(matched.values()) == list(range(6))
    for column, source in matched.items():
        assert np.array_equal(ds.data[:, column], plain.data[:, source])
    order = ds.provenance["column_order"]
    assert sorted(order) == list(range(8))
    assert all(order[column] >= 6 for column in ds.measurements.parents)
    if not shuffle:
        assert np.array_equal(ds.data[:, :6], plain.data)
        assert ds.measurements.parents == {6: 1, 7: 4}
    assert np.array_equal(ds.params.weights, plain.params.weights)
    assert ds.report == plain.report


@pytest.mark.parametrize("shuffle", [True, False])
def test_the_truth_records_each_measurement_as_a_child_of_its_column(shuffle):
    plain = data.sample_scm(d=6, n=500, seed=0, density=2, shuffle=shuffle)
    ds = _sample(measurement.noisy_children([4, 1]), n=500, shuffle=shuffle)
    moved = {source: column for column, source in _matched(ds, plain).items()}
    parents = ds.measurements.parents
    assert list(parents) == sorted(parents)
    assert sorted(parents.values()) == sorted([moved[1], moved[4]])
    assert ds.measurements.noise == "gaussian"
    assert ds.measurements.noise_scale == 0.5
    assert ds.graph.n_nodes == 8
    ds.graph.validate()
    relabeled = {(moved[p], moved[c]) for p, c in _edges(plain.graph)}
    assert _edges(ds.graph) == relabeled | {(parent, column) for column, parent in parents.items()}
    assert {tuple(e) for e in ds.params.edges.tolist()} == relabeled
    assert ds.observed_graph == ds.graph
    for source, column in moved.items():
        assert ds.params.noise_scales[column] == plain.params.noise_scales[source]
    for column, parent in parents.items():
        assert ds.params.noise_scales[column] == pytest.approx(0.5 * ds.data[:, parent].std())
    assert ds.provenance["config"]["measurements"] == {
        "columns": [1, 4],
        "noise_scale": 0.5,
        "noise": "gaussian",
    }
    assert plain.measurements is None


def test_shuffled_measurement_columns_have_no_position_of_their_own():
    """Their positions change with the seed, are not all last, and each record names the parent."""
    positions = set()
    for seed in range(12):
        ds = _sample(measurement.noisy_children([0, 3], noise_scale=0.5), n=3000, seed=seed)
        columns = tuple(ds.measurements.parents)
        positions.add(columns)
        for column, parent in ds.measurements.parents.items():
            others = [c for c in range(8) if c != column]
            r = [abs(np.corrcoef(ds.data[:, column], ds.data[:, c])[0, 1]) for c in others]
            assert others[int(np.argmax(r))] == parent
        again = _sample(measurement.noisy_children([0, 3], noise_scale=0.5), n=3000, seed=seed)
        assert again.measurements == ds.measurements
        assert np.array_equal(again.data, ds.data)
    assert len(positions) > 6
    assert sum(columns == (6, 7) for columns in positions) <= 2
    first = [columns[0] for columns in positions]
    assert min(first) < 3
    unshuffled = _sample(measurement.noisy_children([0, 3]), n=100, seed=1, shuffle=False)
    assert unshuffled.measurements.parents == {6: 0, 7: 3}


@pytest.mark.parametrize("noise_scale", [0.5, 1.0])
def test_a_raw_measurement_is_its_column_plus_independent_noise(noise_scale):
    ds = _sample(measurement.noisy_children([0, 3], noise_scale=noise_scale), n=40_000, scale="raw")
    for column, parent in ds.measurements.parents.items():
        x = ds.data[:, parent]
        error = ds.data[:, column] - x
        assert error.std() == pytest.approx(noise_scale * x.std(), rel=0.02)
        assert abs(error.mean()) < 0.03 * x.std()
        others = [c for c in range(ds.data.shape[1]) if c != column]
        correlations = [np.corrcoef(error, ds.data[:, c])[0, 1] for c in others]
        assert np.max(np.abs(correlations)) < 0.02


@pytest.mark.parametrize("scale", SCALES)
def test_a_measurement_has_its_reliability_and_its_scale_in_every_mode(scale):
    """The squared correlation with the measured column is ``1 / (1 + noise_scale**2)``."""
    ds = _sample(measurement.noisy_children(noise_scale=1.0), n=40_000, scale=scale)
    parents = ds.measurements.parents
    assert len(parents) == 6 and sorted(parents.values()) == sorted(set(range(12)) - set(parents))
    for column, parent in parents.items():
        r = np.corrcoef(ds.data[:, column], ds.data[:, parent])[0, 1]
        assert r**2 == pytest.approx(0.5, rel=0.04)
    measured = ds.data[:, list(parents)]
    if scale == "standardize":
        np.testing.assert_allclose(measured.mean(axis=0), 0.0, atol=1e-12)
    if scale in ("standardize", "rescale"):
        np.testing.assert_allclose(measured.std(axis=0), 1.0)
    if scale == "unitless":
        np.testing.assert_allclose(measured.std(axis=0), 1.0, rtol=0.03)
    if scale == "raw":
        variables = ds.data[:, list(parents.values())]
        np.testing.assert_allclose(measured.var(axis=0), 2.0 * variables.var(axis=0), rtol=0.03)


def test_the_measurement_noise_takes_its_family():
    spec = measurement.noisy_children([2], noise=data.noise.uniform())
    ds = _sample(spec, n=5000, scale="raw")
    ((column, parent),) = ds.measurements.parents.items()
    x = ds.data[:, parent]
    error = ds.data[:, column] - x
    assert np.max(np.abs(error)) <= np.sqrt(3.0) * 0.5 * x.std() * (1 + 1e-12)
    assert error.std() == pytest.approx(0.5 * x.std(), rel=0.03)
    assert ds.measurements.noise == "uniform"
    spec = measurement.noisy_children([2], noise=data.noise.student_t(df=6))
    config = _sample(spec, n=100).provenance["config"]["measurements"]
    assert config["noise"] == "student_t"
    assert config["noise_params"] == {"df": 6.0}


def test_a_share_chooses_the_measured_columns_from_the_model_seed():
    spec = measurement.noisy_children(share=0.5)
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=10, avg_degree=2),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    a = scm.sample(n=300, seed=1, measurements=spec)
    assert a.data.shape == (300, 15)
    assert len(set(a.measurements.parents.values())) == 5
    assert np.array_equal(a.data, scm.sample(n=300, seed=1, measurements=spec).data)
    chosen = {
        tuple(
            scm.sample(n=20, seed=s, shuffle=False, measurements=spec).measurements.parents.values()
        )
        for s in range(8)
    }
    assert len(chosen) > 1
    assert all(list(columns) == sorted(columns) for columns in chosen)

    first = scm.sample(n=300, seed=1, model_seed=7, measurements=spec)
    second = scm.sample(n=300, seed=2, model_seed=7, measurements=spec)
    assert first.measurements == second.measurements
    assert first.graph == second.graph
    assert np.array_equal(first.params.edges, second.params.edges)
    assert first.provenance["column_order"] == second.provenance["column_order"]
    columns = list(first.measurements.parents)
    assert not np.array_equal(first.data[:, columns], second.data[:, columns])


def test_measurement_nodes_come_before_the_latent_nodes():
    spec = measurement.noisy_children([0, 5])
    plain = data.sample_scm(d=8, n=300, seed=0, density=3, latents=2, shuffle=False)
    ds = data.sample_scm(d=8, n=300, seed=0, density=3, latents=2, shuffle=False, measurements=spec)
    assert ds.data.shape == (300, 8)
    assert np.array_equal(ds.data[:, :6], plain.data)
    assert ds.graph.n_nodes == 10
    assert ds.graph.node_types.tolist() == [OBSERVED] * 8 + [LATENT] * 2
    moved = {(p + 2 * (p >= 6), c + 2 * (c >= 6)) for p, c in _edges(plain.graph)}
    assert _edges(ds.graph) == moved | {(0, 6), (5, 7)}
    assert {tuple(e) for e in ds.params.edges.tolist()} == moved
    assert ds.params.noise_scales.shape == (10,)

    for shuffle in (True, False):
        plain = data.sample_scm(d=8, n=300, seed=0, density=3, latents=2, shuffle=shuffle)
        ds = data.sample_scm(
            d=8, n=300, seed=0, density=3, latents=2, shuffle=shuffle, measurements=spec
        )
        assert ds.graph.node_types.tolist() == [OBSERVED] * 8 + [LATENT] * 2
        label = {source: column for column, source in _matched(ds, plain).items()}
        label.update({6: 8, 7: 9})  # the latent nodes keep their order, after every column
        measured = {(parent, column) for column, parent in ds.measurements.parents.items()}
        assert _edges(ds.graph) == {(label[p], label[c]) for p, c in _edges(plain.graph)} | measured
        observed = ds.observed_graph
        assert observed.n_nodes == 8
        assert _edges(observed) == {(p, c) for p, c in _edges(ds.graph) if p < 8 and c < 8}
        assert measured <= _edges(observed)
        assert data.latent.marginal(ds.graph, "mag").n_nodes == 8


def test_missing_values_are_generated_in_the_measurement_columns_too():
    spec = measurement.noisy_children([1, 2])
    complete = _sample(spec, n=1000)
    ds = _sample(spec, n=1000, missing=missingness.mcar(0.2))
    assert ds.missing.mask.shape == (1000, 8)
    columns = list(ds.measurements.parents)
    assert ds.missing.mask[:, columns].mean() == pytest.approx(0.2, abs=0.04)
    assert np.array_equal(ds.data[~ds.missing.mask], complete.data[~ds.missing.mask])
    assert ds.measurements == complete.measurements
    assert {"missing", "measurements"} <= set(ds.provenance["config"])


@pytest.mark.parametrize("shuffle", [True, False])
def test_measurements_follow_the_rows_of_every_environment(shuffle):
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=6, avg_degree=2),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    envs = [{}, {2: hard(3.0)}]
    plain = scm.sample(n=[400, 400], seed=0, envs=envs, shuffle=shuffle)
    ds = scm.sample(
        n=[400, 400],
        seed=0,
        envs=envs,
        shuffle=shuffle,
        measurements=measurement.noisy_children([2]),
    )
    moved = {source: column for column, source in _matched(ds, plain).items()}
    for source, column in moved.items():
        assert np.array_equal(ds.data[:, column], plain.data[:, source])
    assert plain.targets == {0: [], 1: [2]}
    assert ds.targets == {0: [], 1: [moved[2]]}
    ((column, parent),) = ds.measurements.parents.items()
    assert parent == moved[2]
    assert np.array_equal(ds.env, plain.env)
    rows = ds.env == 1
    assert np.all(ds.data[rows, parent] == 3.0)
    assert ds.data[rows, column].mean() > ds.data[~rows, column].mean() + 1.0


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (lambda: measurement.noisy_children([0], share=0.5), "columns or a share, not both"),
        (lambda: measurement.noisy_children([]), "distinct whole numbers >= 0"),
        (lambda: measurement.noisy_children([1, 1]), "distinct whole numbers >= 0"),
        (lambda: measurement.noisy_children([-1]), "distinct whole numbers >= 0"),
        (lambda: measurement.noisy_children([0.5]), "distinct whole numbers >= 0"),
        (lambda: measurement.noisy_children(share=0.0), r"share must be in \(0, 1\]"),
        (lambda: measurement.noisy_children(share=1.5), r"share must be in \(0, 1\]"),
        (lambda: measurement.noisy_children(noise_scale=0.0), "noise_scale must be finite"),
        (lambda: measurement.noisy_children(noise="gaussian"), "family of andrey.data.noise"),
        (
            lambda: measurement.noisy_children(noise=data.noise.gaussian(heteroscedastic=True)),
            "takes its scale from noise_scale",
        ),
    ],
)
def test_noisy_children_rejects_arguments_outside_their_range(build, match):
    with pytest.raises(ValueError, match=match):
        build()


def test_data_generation_rejects_measurements_it_cannot_generate():
    with pytest.raises(ValueError, match=r"name columns \[2, 6\], and the data have 6"):
        _sample(measurement.noisy_children([2, 6]), n=50)
    with pytest.raises(ValueError, match="temporal functionals take no measurements"):
        data.sample_scm(
            functional="var",
            d=6,
            n=50,
            seed=0,
            density=2,
            measurements=measurement.noisy_children(),
        )
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=6, avg_degree=2),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    with pytest.raises(ValueError, match=r"columns \[2\] are constant"):
        scm.do({2: hard(1.0)}).sample(n=50, seed=0, measurements=measurement.noisy_children([2]))


def _model(**kwargs):
    return data.sample_measurement_model(**{"n_latents": 3, "n": 400, "seed": 0, **kwargs})


def _implied_correlation(ds) -> np.ndarray:
    """The correlation of the columns that the returned edges, weights, and noise scales imply."""
    d = ds.graph.n_nodes
    weights = np.zeros((d, d))  # [cause, effect]
    weights[ds.params.edges[:, 0], ds.params.edges[:, 1]] = ds.params.weights
    mixing = np.linalg.inv(np.eye(d) - weights)  # [noise, variable]
    covariance = mixing.T @ np.diag(ds.params.noise_scales**2) @ mixing
    observed = covariance[: ds.data.shape[1], : ds.data.shape[1]]
    sd = np.sqrt(np.diag(observed))
    return observed / np.outer(sd, sd)


def test_measurement_model_is_the_same_for_the_same_seed_and_differs_for_another():
    first, again, other = _model(), _model(), _model(seed=1)
    assert first.data.tobytes() == again.data.tobytes()
    assert first.graph == again.graph
    assert np.array_equal(first.params.weights, again.params.weights)
    assert not np.array_equal(first.data, other.data)
    assert not np.array_equal(first.params.weights, other.params.weights)


@pytest.mark.parametrize("shuffle", [True, False])
def test_measurement_model_gives_each_latent_its_indicators_and_orders_the_latents(shuffle):
    ds = _model(n_latents=3, indicators=4, shuffle=shuffle)
    assert ds.data.shape == (400, 12)
    assert ds.data.dtype == np.float64 and ds.data.flags.c_contiguous
    assert ds.graph.kind == "dag" and ds.graph.n_nodes == 15
    assert list(ds.graph.node_types) == [OBSERVED] * 12 + [LATENT] * 3
    order = ds.provenance["column_order"]
    assert sorted(order) == list(range(12))
    assert (order == list(range(12))) is (not shuffle)
    # Before the column order, indicator c measures latent c // 4.
    want = {(12 + order[column] // 4, column) for column in range(12)}
    want |= {(12, 13), (12, 14), (13, 14)}
    assert _edges(ds.graph) == want
    assert {tuple(edge) for edge in ds.params.edges.tolist()} == want
    assert _edges(ds.observed_graph) == set()
    assert ds.measurements is None and ds.env is None


@pytest.mark.parametrize("scale", ["standardize", "raw"])
@pytest.mark.parametrize("noise", [None, data.noise.uniform(variance_range=(0.5, 2.0))])
def test_measurement_model_columns_correlate_as_the_returned_model_implies(scale, noise):
    """The edges, weights, and noise scales are those of the columns, whatever their order."""
    ds = _model(n=200_000, seed=3, scale=scale, noise=noise)
    assert np.abs(np.corrcoef(ds.data.T) - _implied_correlation(ds)).max() < 0.02
    weights = np.abs(ds.params.weights)
    assert weights.min() >= 0.5 and weights.max() <= 2.0
    if scale == "standardize":
        np.testing.assert_allclose(ds.data.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(ds.data.std(axis=0), 1.0, rtol=1e-12)


def test_measurement_model_scale_and_shuffle_keep_the_generated_values():
    raw = _model(scale="raw")
    plain = _model(scale="raw", shuffle=False)
    np.testing.assert_array_equal(raw.data, plain.data[:, raw.provenance["column_order"]])
    np.testing.assert_allclose(
        _model().data, (raw.data - raw.data.mean(axis=0)) / raw.data.std(axis=0)
    )


def test_measurement_model_default_noise_is_a_uniform_variable_to_the_fifth_power():
    """Scaled to variance 1: the fifth root of each sample, scaled back, is uniform on [-1, 1]."""
    ds = _model(n_latents=1, indicators=2, scale="raw")
    assert ds.params.noise == "uniform_fifth_power"
    np.testing.assert_array_equal(ds.params.noise_scales, 1.0)
    family = measurement._UniformFifthPower()
    assert family.name == ds.params.noise
    sampled = family.sample(200_000, np.ones(1), np.random.default_rng(0))[:, 0]
    assert abs(sampled.var() - 1.0) < 0.02
    roots = np.sort(np.sign(sampled) * np.abs(sampled / np.sqrt(11.0)) ** 0.2)
    np.testing.assert_allclose(roots, np.linspace(-1.0, 1.0, roots.size), atol=0.01)


def test_measurement_model_records_its_settings_and_raises_when_values_overflow():
    plain = _model(noise=data.noise.uniform()).provenance["config"]
    ranged = _model(noise=data.noise.uniform(variance_range=(2.0, 3.0))).provenance["config"]
    assert plain["n"] == 400 and "variance_range" not in plain
    assert ranged["variance_range"] == [2.0, 3.0]
    assert _model(noise=data.noise.uniform(heteroscedastic=True)).provenance["config"][
        "heteroscedastic"
    ]
    assert plain["n"] == ranged["n"] and _model().provenance["seed_scheme"] == 1
    for n_latents in (1200, 2500):  # the variance overflows, then the values
        with pytest.raises(OverflowError, match="fewer latents"):
            _model(n_latents=n_latents, indicators=2, n=2)


def test_measurement_model_takes_numpy_whole_numbers():
    plain = _model(n_latents=2, indicators=2, n=50)
    typed = _model(n_latents=np.uint64(2), indicators=np.uint64(2), n=np.int32(50))
    assert typed.data.tobytes() == plain.data.tobytes()
    assert typed.provenance == plain.provenance


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_latents": 0},
        {"n_latents": 2.0},
        {"indicators": 1},
        {"n": 1},
        {"noise": "uniform"},
        {"scale": "rescale"},
    ],
)
def test_measurement_model_rejects_arguments_out_of_range(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _model(**kwargs)
