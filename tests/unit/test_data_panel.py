"""Panels in ``andrey.data``: ``sample_panel``."""

from __future__ import annotations

import numpy as np
import pytest

import andrey
import andrey.data as data


def _panel(**kwargs):
    return data.sample_panel(**{"d": 3, "n_times": 5, "n": 300, "seed": 0, **kwargs})


def test_panel_is_the_same_for_the_same_seed_and_differs_for_another():
    first, again, other = _panel(), _panel(), _panel(seed=1)
    assert first.data.tobytes() == again.data.tobytes()
    assert first.graph == again.graph
    assert np.array_equal(first.graph.time_weights, again.graph.time_weights, equal_nan=True)
    assert not np.array_equal(first.data, other.data)
    assert not np.array_equal(first.graph.time_weights[1:], other.graph.time_weights[1:])


def test_panel_has_the_shape_the_method_takes_and_a_truth_of_the_kind_it_returns():
    panel = _panel(d=4)
    assert panel.data.shape == (5, 300, 4)
    assert panel.data.dtype == np.float64 and panel.data.flags.c_contiguous
    truth = panel.graph
    assert truth.type == "temporal"
    assert truth.times == (0, 1, 2, 3, 4) and truth.lags == (0, 1)
    assert truth.time_weights.shape == (5, 2, 4, 4)
    assert np.isnan(truth.time_weights[0, 1]).all()
    assert np.isfinite(truth.time_weights[1:]).all() and np.isfinite(truth.time_weights[0, 0]).all()
    assert list(truth.at(0, 1).oriented_edges(index=True)) == []
    out = andrey.longitudinal_lingam(list(panel.data)).structure
    assert out.times == truth.times[1:] and out.lags == truth.lags
    assert out.time_weights.shape == truth.time_weights[1:].shape


def test_panel_generates_every_same_time_effect_in_one_causal_order_and_new_weights_each_time():
    panel = _panel(d=4, scale="raw", shuffle=False)
    weights = panel.graph.time_weights
    upper = np.triu(np.ones((4, 4), dtype=bool), k=1)  # [cause, effect]: causes come first
    for t in range(5):
        same_time = weights[t, 0]
        assert ((same_time != 0) == upper).all()
        magnitudes = np.abs(same_time[upper])
        assert magnitudes.min() >= 0.5 and magnitudes.max() <= 1.5
        edges = {(i, j) for i, j, _ in panel.graph.at(t, 0).oriented_edges(index=True)}
        assert edges == {(int(i), int(j)) for i, j in np.argwhere(upper)}
    assert np.abs(weights[1:, 1]).max() <= 0.5 and (weights[1:, 1] != 0).all()
    assert not np.array_equal(weights[1], weights[2])


@pytest.mark.parametrize("scale", ["standardize", "raw"])
@pytest.mark.parametrize("shuffle", [True, False])
@pytest.mark.parametrize("noise", [None, data.noise.laplace(variance_range=(0.5, 2.0))])
def test_each_time_point_regresses_onto_its_true_causes_with_the_returned_weights(
    scale, shuffle, noise
):
    """Least squares of each variable on its same-time causes and on the time point before gives
    the returned weights, read as ``[cause, effect]``, and leaves residuals that do not correlate.
    Read the other way, a cause would be regressed on its effect and the weights would not match."""
    panel = _panel(n=100_000, seed=4, scale=scale, shuffle=shuffle, noise=noise)
    values, weights = panel.data, panel.graph.time_weights
    for t in range(1, 5):
        now = values[t] - values[t].mean(axis=0)
        before = values[t - 1] - values[t - 1].mean(axis=0)
        residuals = np.empty_like(now)
        for j in range(3):
            causes = np.flatnonzero(weights[t, 0, :, j])
            fitted = np.linalg.lstsq(np.hstack([now[:, causes], before]), now[:, j], rcond=None)[0]
            np.testing.assert_allclose(fitted[: causes.size], weights[t, 0, causes, j], atol=0.03)
            np.testing.assert_allclose(fitted[causes.size :], weights[t, 1, :, j], atol=0.03)
            residuals[:, j] = now[:, j] - np.hstack([now[:, causes], before]) @ fitted
        assert np.abs(np.corrcoef(residuals.T) - np.eye(3)).max() < 0.02


def test_panel_noise_has_the_recorded_scales_with_variances_between_one_and_two():
    """What is left of each variable after its causes is its noise, of the same scale at every
    time point; the variances differ between variables and lie on the paper's range."""
    panel = _panel(d=4, n=100_000, scale="raw", shuffle=False)
    weights = panel.graph.time_weights
    centered = panel.data - panel.data.mean(axis=1, keepdims=True)
    recorded = np.array([family["scale"] for family in panel.provenance["config"]["noise"]])
    assert recorded.min() >= 1.0 and recorded.max() <= np.sqrt(2.0)
    assert np.ptp(recorded) > 0.01
    for t in range(1, 5):
        noise = centered[t] - centered[t] @ weights[t, 0] - centered[t - 1] @ weights[t, 1]
        np.testing.assert_allclose(noise.std(axis=0), recorded, rtol=0.05)


def test_the_first_time_point_has_a_hidden_common_cause():
    """What is left of each variable after its same-time and lagged causes is its noise, plus the
    hidden variable at the first time point, where every pair of those remainders correlates."""
    panel = _panel(d=4, n=200_000, scale="raw", shuffle=False)
    weights = panel.graph.time_weights
    centered = panel.data - panel.data.mean(axis=1, keepdims=True)
    off_diagonal = ~np.eye(4, dtype=bool)
    first = np.cov((centered[0] - centered[0] @ weights[0, 0]).T)
    later = np.cov((centered[1] - centered[1] @ weights[1, 0] - centered[0] @ weights[1, 1]).T)
    assert first[off_diagonal].min() > 0 and first[off_diagonal].max() > 0.02
    assert np.abs(later[off_diagonal]).max() < 0.01


def test_standardized_panel_is_the_raw_panel_z_scored_at_each_time_point():
    raw, scaled = _panel(scale="raw"), _panel()
    sd = raw.data.std(axis=1)
    z = (raw.data - raw.data.mean(axis=1, keepdims=True)) / sd[:, None, :]
    np.testing.assert_allclose(scaled.data, z)
    want = raw.graph.time_weights.copy()
    want[:, 0] *= sd[:, :, None] / sd[:, None, :]
    want[1:, 1] *= sd[:-1, :, None] / sd[1:, None, :]
    np.testing.assert_allclose(scaled.graph.time_weights, want)


def test_the_shuffle_reorders_the_variables_at_every_time_point_alike():
    plain, shuffled = _panel(d=4, scale="raw", shuffle=False), _panel(d=4, scale="raw")
    order = shuffled.provenance["column_order"]
    assert sorted(order) == list(range(4)) and order != list(range(4))
    np.testing.assert_array_equal(shuffled.data, plain.data[:, :, order])
    np.testing.assert_array_equal(
        shuffled.graph.time_weights, plain.graph.time_weights[:, :, order][:, :, :, order]
    )
    families = plain.provenance["config"]["noise"]
    assert shuffled.provenance["config"]["noise"] == [families[v] for v in order]


def test_panel_provenance_records_the_noise_scale_settings():
    plain = _panel(noise=data.noise.uniform()).provenance["config"]
    ranged = _panel(noise=data.noise.uniform(variance_range=(2.0, 3.0))).provenance["config"]
    assert "variance_range" not in plain and ranged["variance_range"] == [2.0, 3.0]
    assert plain["noise_family"] == "uniform"
    assert _panel().provenance["config"]["noise_family"] is None
    assert plain["noise"] != ranged["noise"]
    assert (plain["d"], plain["n_times"], plain["n"]) == (3, 5, 300)
    assert _panel().provenance["seed_scheme"] == 1


def test_the_noise_family_changes_no_weight_of_the_panel():
    """Not the same-time or lagged weights, and not the hidden variable's at the first time point:
    with the noise scaled down to nothing, two families give the same values."""
    quiet = [
        _panel(scale="raw", noise=family(variance_range=(1e-20, 1e-20)))
        for family in (data.noise.uniform, data.noise.laplace)
    ]
    np.testing.assert_array_equal(quiet[0].graph.time_weights[1:], quiet[1].graph.time_weights[1:])
    np.testing.assert_allclose(quiet[0].data, quiet[1].data, atol=1e-8)
    default = _panel(scale="raw").graph.time_weights
    np.testing.assert_array_equal(default[1:], quiet[0].graph.time_weights[1:])


def test_lag_norm_bounds_each_step_and_keeps_every_link():
    plain = _panel(d=5, n_times=8, scale="raw", shuffle=False)
    bounded = _panel(d=5, n_times=8, scale="raw", shuffle=False, lag_norm=0.95)
    scaled = 0
    for t in range(1, 8):
        same_time, lagged = bounded.graph.time_weights[t].transpose(0, 2, 1)  # [effect, cause]
        norm = np.linalg.norm(np.linalg.solve(np.eye(5) - same_time, lagged), 2)
        assert norm <= 0.95 + 1e-9
        np.testing.assert_array_equal(same_time.T, plain.graph.time_weights[t, 0])
        ratio = bounded.graph.time_weights[t, 1] / plain.graph.time_weights[t, 1]
        np.testing.assert_allclose(ratio, ratio[0, 0])
        scaled += ratio[0, 0] < 1
    assert scaled > 0
    assert all(bounded.graph.at(t, k) == plain.graph.at(t, k) for t in range(8) for k in (0, 1))


def test_a_panel_whose_values_outgrow_double_precision_raises_and_lag_norm_bounds_it():
    with pytest.raises(ValueError, match="lag_norm"):
        _panel(d=10, n_times=20, n=50)
    panel = _panel(d=10, n_times=20, n=50, lag_norm=0.95, scale="raw")
    assert np.abs(panel.data).max() < 1e4


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d": 1},
        {"n_times": 1},
        {"n": 1.5},
        {"noise": "uniform"},
        {"lag_norm": 0.0},
        {"scale": "rescale"},
    ],
)
def test_panel_rejects_arguments_out_of_range(kwargs):
    with pytest.raises(ValueError, match=next(iter(kwargs))):
        _panel(**kwargs)
