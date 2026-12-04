"""Check VAR/VARMA data, temporal truth, reproducibility, and size limits."""

from __future__ import annotations

import numpy as np
import pytest

import andrey.data as data
from andrey.core.structure import TemporalStructure
from andrey.data.sortability import standardize
from andrey.data.temporal import MAX_TEMPORAL_D


def _var_scm(d=8, n_lags=1, noise="gaussian"):
    return data.SCM(
        graph=data.graphs.erdos_renyi(d, 2.0),
        functional=data.functional.var(n_lags=n_lags),
        noise=getattr(data.noise, noise)(),
    )


def test_var_valid_temporal_structure():
    ds = _var_scm(d=8, n_lags=1).sample(n=500, seed=0, scale="raw")
    assert ds.data.shape == (500, 8)
    assert np.all(np.isfinite(ds.data))
    assert isinstance(ds.graph, TemporalStructure)
    assert ds.graph.n_lags == 2  # lag 0 (instantaneous) + lag 1
    assert tuple(ds.graph.lags) == (0, 1)
    assert ds.graph.lag_weights.shape == (2, 8, 8)
    assert ds.graph.lag(0).kind == "dag"  # instantaneous is a DAG


def test_var_stationary():
    """VAR data have finite values and bounded spread."""
    ds = _var_scm(d=10, n_lags=2).sample(n=2000, seed=1, scale="raw")
    assert np.all(np.isfinite(ds.data))
    assert ds.data.std() < 1e3  # a stable VAR does not blow up


def test_varma_has_ma_stack():
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(6, 2.0),
        functional=data.functional.varma(n_lags=1, ma_lags=1),
        noise=data.noise.gaussian(),
    )
    ds = scm.sample(n=500, seed=0, scale="raw")
    assert np.all(np.isfinite(ds.data))
    assert ds.graph.lag_weights_ma is not None
    assert ds.graph.lag_weights_ma.shape == (1, 6, 6)


def test_temporal_reproducible():
    scm = _var_scm(d=8, n_lags=1, noise="uniform")
    a, b = scm.sample(n=300, seed=5, scale="raw"), scm.sample(n=300, seed=5, scale="raw")
    assert np.array_equal(a.data, b.data)
    assert a.graph == b.graph


def test_temporal_size_gate_raises():
    scm = _var_scm(d=MAX_TEMPORAL_D + 1)
    with pytest.raises(ValueError, match="MAX_TEMPORAL_D"):
        scm.sample(n=50, seed=0, scale="raw")


@pytest.mark.parametrize("scale", ["rescale", "unitless"])
def test_temporal_rejects_other_scales(scale):
    with pytest.raises(ValueError, match="temporal functionals take scale"):
        _var_scm().sample(n=100, seed=0, scale=scale)


@pytest.mark.parametrize("functional", ["var", "varma"])
def test_temporal_standardize_z_scores_the_series(functional):
    """The default z-scores each column of the raw series, with the same truth."""
    kwargs = {"functional": functional, "d": 6, "n": 400, "seed": 4, "density": 2.0}
    raw = data.sample_scm(**kwargs, scale="raw")
    standardized = data.sample_scm(**kwargs)
    assert standardized.provenance["config"]["scale"] == "standardize"
    assert np.allclose(standardized.data, standardize(raw.data), rtol=0, atol=1e-12)
    assert standardized.graph == raw.graph


def test_stabilize_stationary_at_high_lag_order():
    """Stabilization keeps the spectral radius below one at high lag order."""
    from andrey.data.temporal import _spectral_radius, stabilize

    d, p = 40, 12
    b0 = np.zeros((d, d))
    a_stack = np.zeros((p, d, d))
    a_stack[-1] = 2.0  # adversarial: all mass on the last lag
    a_stack, ib_inv = stabilize(b0, a_stack)
    assert _spectral_radius(ib_inv, a_stack) < 1.0


def test_lag_matrices_have_self_memory():
    """Every generated lag matrix has a nonzero diagonal."""
    from andrey.data.temporal import sample_lag_stack

    stack = sample_lag_stack(
        8, 2, density=0.05, weight_range=(0.5, 2.0), rng=np.random.default_rng(0)
    )
    for k in range(stack.shape[0]):
        assert np.all(np.diag(stack[k]) != 0)


@pytest.mark.parametrize("n_lags", [1, 2])
def test_truth_weights_sit_on_the_truth_edges(n_lags):
    """``lag_weights[k, i, j]`` is the weight of ``i -> j``, the edge the lag's graph has."""
    truth = _var_scm(d=6, n_lags=n_lags).sample(n=50, seed=3, scale="raw").graph
    for position, lag in enumerate(truth.lags):
        weights = truth.lag_weights[position]
        support = {(int(i), int(j)) for i, j in zip(*np.nonzero(weights), strict=True)}
        assert support == {(i, j) for i, j, _ in truth.lag(lag).oriented_edges()}
        assert support != {(j, i) for i, j in support}  # asymmetric, so a transpose would fail


def test_truth_stores_the_process_matrices_transposed():
    """The process matrices are ``[effect, cause]``; the truth stores ``[cause, effect]``."""
    from andrey.data.graphs import DAGDraw
    from andrey.data.temporal import build_b0, build_truth

    draw = DAGDraw(d=2, parents=np.array([0]), children=np.array([1]), topo_order=np.array([0, 1]))
    b0 = build_b0(draw, np.array([0.5]))  # 0 -> 1
    a_stack = np.array([[[0.3, 0.0], [0.7, 0.2]]])  # a[1, 0]: 0 at t-1 -> 1 at t
    m_stack = np.array([[[0.0, 0.4], [0.0, 0.0]]])  # m[0, 1]: noise of 1 at t-1 -> 0 at t
    truth = build_truth(draw, b0, a_stack, m_stack)
    assert truth.lag_weights[0][0, 1] == 0.5 and truth.lag_weights[0][1, 0] == 0.0
    assert truth.lag_weights[1][0, 1] == 0.7 and truth.lag_weights[1][1, 0] == 0.0
    assert truth.lag_weights_ma[0][1, 0] == 0.4 and truth.lag_weights_ma[0][0, 1] == 0.0


@pytest.mark.parametrize("functional", ["var", "varma"])
def test_shuffle_relabels_every_lag(functional):
    """Shuffling permutes the series and every lag graph and weight block on both axes."""
    kwargs = {"functional": functional, "d": 7, "n": 300, "seed": 2, "density": 2.0}
    plain = data.sample_scm(**kwargs, shuffle=False, scale="raw")
    shuffled = data.sample_scm(**kwargs, scale="raw")
    order = np.asarray(shuffled.provenance["column_order"])
    assert np.array_equal(np.sort(order), np.arange(7)) and not np.array_equal(order, np.arange(7))
    index = np.ix_(order, order)
    assert np.array_equal(shuffled.data, plain.data[:, order])
    assert shuffled.graph.lags == plain.graph.lags
    for lag in plain.graph.lags:
        assert shuffled.graph.lag(lag).kind == plain.graph.lag(lag).kind
        assert np.array_equal(
            shuffled.graph.lag(lag).to_numpy(), plain.graph.lag(lag).to_numpy()[index]
        )
    assert np.array_equal(
        shuffled.graph.lag_weights, plain.graph.lag_weights[:, order][:, :, order]
    )
    ma = plain.graph.lag_weights_ma
    if ma is not None:
        assert np.array_equal(shuffled.graph.lag_weights_ma, ma[:, order][:, :, order])
    assert np.array_equal(shuffled.params.edges, np.argsort(order)[plain.params.edges])
    assert np.array_equal(shuffled.params.weights, plain.params.weights)
    assert np.array_equal(shuffled.params.noise_scales, plain.params.noise_scales[order])


def _autocorrelated(seed: int, n: int = 60, **changes):
    """A generated dataset with stated autodependencies: seven series, three contemporaneous and
    four lagged links."""
    options = {
        "n_lags": 3,
        "lag_density": 4 / 42,
        "weight_range": (0.2, 0.8),
        "autocorrelation": (0.65, 0.95),
    }
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=7, avg_degree=6 / 7),
        functional=data.functional.var(**{**options, **changes}),
        noise=data.noise.gaussian(heteroscedastic=True),
    )
    return scm.sample(n=n, seed=seed, scale="raw", shuffle=False)


def test_autocorrelation_keeps_the_coefficients_as_sampled():
    off_diagonal = ~np.eye(7, dtype=bool)
    lags_used = set()
    for seed in range(20):
        weights = _autocorrelated(seed).graph.lag_weights  # [lag, cause, effect]
        own = np.diagonal(weights[1])
        assert np.all((own >= 0.65) & (own <= 0.95))
        assert not np.diagonal(weights[2:], axis1=1, axis2=2).any()
        lagged = weights[1:] * off_diagonal
        assert np.count_nonzero(weights[0]) == 3 and np.count_nonzero(lagged) == 4
        # A pair of series is linked one way at one lag, and not at the lag 0 of its direction.
        assert np.count_nonzero((lagged != 0).sum(axis=0) + (weights[0] != 0)) == 7
        cross = np.abs(np.concatenate([weights[0][weights[0] != 0], lagged[lagged != 0]]))
        assert np.all((cross >= 0.2) & (cross <= 0.8))
        b0, a_stack = weights[0].T, weights[1:].transpose(0, 2, 1)
        assert data.temporal._spectral_radius(np.linalg.inv(np.eye(7) - b0), a_stack) < 1.0
        lags_used.update(int(lag) + 1 for lag in np.nonzero(lagged)[0])
    assert lags_used == {1, 2, 3}


def test_autocorrelated_series_follow_their_truth():
    ds = _autocorrelated(seed=1, n=20000)
    weights, series = ds.graph.lag_weights, ds.data
    for effect in range(7):
        parents = [(k, int(i)) for k in range(4) for i in np.flatnonzero(weights[k, :, effect])]
        design = np.stack([series[3 - k : len(series) - k, i] for k, i in parents], axis=1)
        fitted = np.linalg.lstsq(design, series[3:, effect], rcond=None)[0]
        np.testing.assert_allclose(fitted, [weights[k, i, effect] for k, i in parents], atol=0.05)


def test_autocorrelation_is_reproducible_and_recorded():
    first, second = _autocorrelated(seed=3), _autocorrelated(seed=3)
    np.testing.assert_array_equal(first.data, second.data)
    assert first.provenance["config"]["functional_params"] == {"autocorrelation": [0.65, 0.95]}
    assert "functional_params" not in _var_scm().sample(n=20, seed=0).provenance["config"]


def test_varma_takes_autocorrelation():
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=5, avg_degree=1.0),
        functional=data.functional.VARMA(n_lags=2, lag_density=0.1, autocorrelation=(0.5, 0.5)),
        noise=data.noise.gaussian(),
    )
    ds = scm.sample(n=50, seed=0)
    np.testing.assert_array_equal(np.diagonal(ds.graph.lag_weights[1]), np.full(5, 0.5))
    assert ds.graph.lag_weights_ma is not None


@pytest.mark.parametrize("autocorrelation", [(0.5, 1.0), (0.9, 0.2), (-1.0, 0.0)])
def test_autocorrelation_out_of_range_raises(autocorrelation):
    with pytest.raises(ValueError, match="autocorrelation is a range"):
        data.functional.var(autocorrelation=autocorrelation)


def test_autocorrelation_raises_without_room_for_the_links():
    with pytest.raises(ValueError, match="asks for 42 lagged links, and 39 ordered pairs"):
        _autocorrelated(seed=0, lag_density=1.0)


def test_autocorrelation_raises_when_no_generated_process_is_stationary():
    with pytest.raises(ValueError, match="stationary"):
        _autocorrelated(seed=0, lag_density=0.9, weight_range=(5.0, 6.0), n_lags=1)
