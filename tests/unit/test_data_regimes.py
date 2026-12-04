"""Check the regime-switching series: its regime path, its truth, and its seeds."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.core.structure import TemporalStructure

MEMORY = {(0, 0, 1): 0.2, (1, 1, 1): 0.2}
#: The link ``0 -> 1`` at lag 1 in regime 0 and at lag 2, with the other sign, in regime 1.
LINKS = [{(1, 0, 1): 0.8, **MEMORY}, {(1, 0, 2): -0.8, **MEMORY}]


def _runs(regimes: np.ndarray) -> list[tuple[int, int]]:
    """The ``(regime, length)`` of each stay, in time order."""
    starts = np.flatnonzero(np.diff(regimes, prepend=-1, append=-1))
    return [(int(regimes[a]), int(b - a)) for a, b in zip(starts[:-1], starts[1:], strict=True)]


def test_same_seed_same_series_and_another_seed_another():
    one = data.sample_regime_series(links=LINKS, n=500, seed=3)
    two = data.sample_regime_series(links=LINKS, n=500, seed=3)
    other = data.sample_regime_series(links=LINKS, n=500, seed=4)
    assert one.data.tobytes() == two.data.tobytes()
    assert one.regimes.tobytes() == two.regimes.tobytes()
    assert one.data.shape == (500, 2) and one.regimes.shape == (500,)
    assert not np.array_equal(one.data, other.data)
    assert not np.array_equal(one.regimes, other.regimes)


@pytest.mark.parametrize(("n_regimes", "length"), [(2, (70, 100)), (3, (5, 9)), (1, (4, 4))])
def test_regimes_take_turns_for_lengths_in_the_range(n_regimes, length):
    links = [{(0, 0, 1): 0.1 * (k + 1)} for k in range(n_regimes)]
    series = data.sample_regime_series(links=links, n=2000, seed=0, regime_length=length)
    runs = _runs(series.regimes)
    if n_regimes == 1:
        assert runs == [(0, 2000)]
        return
    assert [regime for regime, _ in runs] == [i % n_regimes for i in range(len(runs))]
    lengths = [steps for _, steps in runs[:-1]]  # the series cuts the last stay short
    assert min(lengths) >= length[0] and max(lengths) <= length[1]
    assert len(set(lengths)) > 1
    assert runs[-1][1] <= length[1]


def test_each_graph_holds_its_regime_links_and_weights():
    series = data.sample_regime_series(links=LINKS, n=100, seed=0)
    assert len(series.graphs) == 2
    for graph, links in zip(series.graphs, LINKS, strict=True):
        assert isinstance(graph, TemporalStructure)
        assert tuple(graph.lags) == (1, 2)  # the largest lag of any regime, in every graph
        expected = np.zeros((2, 2, 2))
        for (effect, cause, lag), weight in links.items():
            expected[lag - 1, cause, effect] = weight
        np.testing.assert_array_equal(graph.lag_weights, expected)
        for lag in (1, 2):
            assert graph.lag(lag).kind == "digraph"
            assert graph.lag(lag).oriented_edges() == [
                (int(i), int(j), "directed") for i, j in np.argwhere(expected[lag - 1])
            ]


def test_regression_within_each_regime_returns_its_weights():
    """Least squares of each variable on both variables at lags 1 and 2, over the steps of one
    regime, returns the regime's weights and zeros for the links it does not have."""
    series = data.sample_regime_series(links=LINKS, n=60_000, seed=1)
    x = series.data
    design = np.hstack([x[1:-1], x[:-2]])  # lag 1, then lag 2, for the steps from 2 on
    for k, graph in enumerate(series.graphs):
        rows = series.regimes[2:] == k
        # Rows of the coefficients are lag 1's causes, then lag 2's; columns are the effects.
        coef = np.linalg.lstsq(design[rows], x[2:][rows], rcond=None)[0]
        np.testing.assert_allclose(coef.reshape(2, 2, 2), graph.lag_weights, atol=0.03)


def test_d_adds_variables_without_links():
    series = data.sample_regime_series(links=LINKS, n=50, seed=0, d=4)
    assert series.data.shape == (50, 4)
    assert series.graphs[0].n_nodes == 4
    two = data.sample_regime_series(links=LINKS, n=50, seed=0)
    assert not np.array_equal(series.data[:, :2], two.data)  # the noise is sampled for 4 columns
    for d in (1, 2.5, True):
        with pytest.raises(ValueError, match="d is an integer of at least 2"):
            data.sample_regime_series(links=LINKS, n=50, seed=0, d=d)


@pytest.mark.parametrize(
    ("links", "match"),
    [
        ([], "one mapping per regime"),
        ([{(0, 1): 0.5}], "three integers"),
        ([{0: 0.5}], "three integers"),
        ([{(True, 0, 1): 0.5}], "three integers"),
        ([{(0, 1, 1.0): 0.5}], "three integers"),
        ([{(0, 1, 0): 0.5}], "lag is at least 1"),
        ([{(0, 1, 50): 0.5}], "below n"),
        ([{(0, -1, 1): 0.5}], "at least 0"),
        ([{(0, 1, 1): float("nan")}], "finite"),
    ],
)
def test_rejects_malformed_links(links, match):
    with pytest.raises(ValueError, match=match):
        data.sample_regime_series(links=links, n=50, seed=0)


def test_rejects_bad_sizes_and_an_unbounded_series():
    for n in (0, 1.5, True):
        with pytest.raises(ValueError, match="n is an integer of at least 1"):
            data.sample_regime_series(links=LINKS, n=n, seed=0)
    long = data.sample_regime_series(
        links=LINKS, n=50, seed=0, regime_length=(2**63 - 1, 2**63 - 1)
    )
    assert not long.regimes.any()  # one stay longer than the series
    for length in [(0, 5), (9, 5), (5,), (1.5, 1.5), (True, 5)]:
        with pytest.raises(ValueError, match="regime_length"):
            data.sample_regime_series(links=LINKS, n=50, seed=0, regime_length=length)
    with pytest.raises(ValueError, match="without bound"):
        data.sample_regime_series(links=[{(0, 0, 1): 50.0}], n=2000, seed=0)


def test_rpcmci_takes_the_series_and_returns_graphs_of_the_same_form():
    series = data.sample_regime_series(links=LINKS, n=400, seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = andrey.rpcmci(
            series.data,
            max_transitions=int((np.diff(series.regimes) != 0).sum()),
            tau_max=2,
            n_starts=2,
            max_iter=3,
            seed=0,
        )
    assert out.regimes.shape == series.regimes.shape
    assert len(out.outputs) == len(series.graphs)
    for fitted, graph in zip(out.outputs, series.graphs, strict=True):
        assert tuple(fitted.structure.lags) == tuple(graph.lags)
        assert fitted.structure.lag(1).kind == graph.lag(1).kind
