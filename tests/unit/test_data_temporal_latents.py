"""Hidden series in a temporal ``sample_scm`` dataset, and the graph LPCMCI identifies from it."""

from __future__ import annotations

import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.api._temporal import _lag_graphs
from andrey.core.structure import ARROW, TAIL, GraphStructure, TemporalStructure, endpoint_marks
from andrey.data import latent

SETTING = {"functional": "var", "d": 7, "n": 300, "seed": 2, "density": 2.0, "scale": "raw"}


def _truth(lag_0: np.ndarray, lag_1: np.ndarray) -> TemporalStructure:
    """A truth from ``[cause, effect]`` weights of the same step and of lag 1."""
    weights = np.stack([lag_0, lag_1])
    graphs = [
        GraphStructure.from_numpy(endpoint_marks(lag_0 != 0), kind="dag"),
        GraphStructure.from_numpy(
            endpoint_marks(lag_1 != 0), kind="digraph", allow_self_loops=True
        ),
    ]
    return TemporalStructure.from_lag_graphs(graphs, lags=[0, 1], lag_weights=weights)


def _hidden_cause() -> TemporalStructure:
    """Series 5 is white noise behind 1 and 2; 2 -> 3 in one step; 0 -> 1 and 3 -> 4 at lag 1."""
    lag_0 = np.zeros((6, 6))
    lag_0[5, 1], lag_0[5, 2], lag_0[2, 3] = 0.7, 0.6, 0.6
    lag_1 = np.diag([0.5, 0.4, 0.5, 0.4, 0.5, 0.0])
    lag_1[0, 1] = lag_1[3, 4] = 0.5
    return _truth(lag_0, lag_1)


def _both_ways() -> TemporalStructure:
    """Series 0 and 1 drive each other at lag 1; 2 drives 0, 3 drives 1, and 4, hidden, 2 and 3."""
    lag_0 = np.zeros((5, 5))
    lag_0[4, 2] = lag_0[4, 3] = 0.6
    lag_1 = np.diag([0.5, 0.5, 0.5, 0.5, 0.0])
    lag_1[0, 1] = lag_1[1, 0] = lag_1[2, 0] = lag_1[3, 1] = 0.4
    return _truth(lag_0, lag_1)


def _link_set(links) -> set[str]:
    """Every link as ``"i<marks>j@lag"``, a same-step link once with ``i < j``."""
    return {
        f"{i}{link}{j}@{lag}"
        for lag, block in enumerate(links)
        for i, row in enumerate(block)
        for j, link in enumerate(row)
        if link and (lag > 0 or i < j)
    }


@pytest.mark.parametrize(
    ("functional", "last_row"),
    [
        ("var", [-0.5310563688140757, 1.9154735217408307, 0.7310530212609432]),
        ("varma", [-0.8747063898907396, 1.2285636525969008, 0.37918952084604424]),
    ],
)
def test_data_without_hidden_series_keep_their_recorded_values(functional, last_row):
    ds = data.sample_scm(
        functional=functional, noise="laplace", d=6, n=300, seed=11, density=2.0, scale="raw"
    )
    np.testing.assert_allclose(ds.data[-1, :3], last_row, rtol=1e-9)
    np.testing.assert_allclose(ds.graph.lag_weights.sum(), 0.8328546220049369, rtol=1e-9)
    assert ds.provenance["column_order"] == [5, 3, 2, 4, 1, 0]
    assert "latents" not in ds.provenance["config"]


@pytest.mark.parametrize("functional", ["var", "varma"])
def test_data_with_hidden_series_are_reproducible(functional):
    kwargs = {**SETTING, "functional": functional, "latents": 2}
    a, b = data.sample_scm(**kwargs), data.sample_scm(**kwargs)
    assert np.array_equal(a.data, b.data) and a.graph == b.graph
    assert a.provenance == b.provenance and a.provenance["config"]["latents"] == 2
    assert not np.array_equal(a.data, data.sample_scm(**{**kwargs, "seed": 3}).data)


@pytest.mark.parametrize("shuffle", [False, True])
def test_hiding_drops_columns_and_relabels_the_truth(shuffle):
    """The observed columns and the truth are those of the full dataset, with the hidden series
    last."""
    full = data.sample_scm(**SETTING, shuffle=False)
    ds = data.sample_scm(**SETTING, shuffle=shuffle, latents=2)
    assert ds.data.shape == (300, 5) and ds.graph.n_nodes == 7
    source = [
        next(j for j in range(7) if np.array_equal(full.data[:, j], column)) for column in ds.data.T
    ]
    hidden = sorted(set(range(7)) - set(source))
    order = source + hidden  # ``order[j]`` is the label of node ``j`` in the full dataset
    assert (source == sorted(source)) != shuffle
    assert source == np.sort(source)[ds.provenance["column_order"]].tolist()
    index = np.ix_(order, order)
    assert np.array_equal(ds.graph.lag_weights, full.graph.lag_weights[:, order][:, :, order])
    for lag in full.graph.lags:
        assert np.array_equal(ds.graph.lag(lag).to_numpy(), full.graph.lag(lag).to_numpy()[index])
    assert np.array_equal(ds.params.edges, np.argsort(order)[full.params.edges])
    assert np.array_equal(ds.params.noise_scales, full.params.noise_scales[order])
    # Each hidden series has a link, at some lag, into two other series.
    links = ds.graph.lag_weights.any(axis=0)
    np.fill_diagonal(links, False)
    assert np.all(links[5:].sum(axis=1) >= 2)


def test_the_truth_weights_are_the_regression_of_each_series_on_its_parents():
    kwargs = {**SETTING, "n": 6000, "shuffle": False}
    full, ds = data.sample_scm(**kwargs), data.sample_scm(**kwargs, latents=2)
    hidden = [j for j in range(7) if not any(np.array_equal(full.data[:, j], c) for c in ds.data.T)]
    series = np.concatenate([ds.data, full.data[:, hidden]], axis=1)
    weights = ds.graph.lag_weights
    assert ds.graph.lags == (0, 1)
    for effect in range(5):
        parents = [(k, int(i)) for k in (0, 1) for i in np.flatnonzero(weights[k, :, effect])]
        design = np.stack([series[1 - k : len(series) - k, i] for k, i in parents], axis=1)
        fitted = np.linalg.lstsq(design, series[1:, effect], rcond=None)[0]
        np.testing.assert_allclose(fitted, [weights[k, i, effect] for k, i in parents], atol=0.06)


def test_too_few_common_causes_raise():
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(4, 0.0),
        functional=data.functional.var(lag_density=0.0),
        noise=data.noise.gaussian(),
        latents=1,
    )
    with pytest.raises(ValueError, match="cannot hide 1 latent"):
        scm.sample(n=50, seed=0)


def _paper_model(**changes) -> data.SCM:
    """Seven autocorrelated series, links at lags 1 to 3, two of the series hidden at random."""
    settings = {"latents": 2, "latent_choice": "random", **changes}
    return data.SCM(
        graph=data.graphs.erdos_renyi(d=7, avg_degree=6 / 7),
        functional=data.functional.var(
            n_lags=3, lag_density=4 / 42, weight_range=(0.2, 0.8), autocorrelation=(0.65, 0.95)
        ),
        noise=data.noise.gaussian(heteroscedastic=True),
        **settings,
    )


def test_a_random_choice_hides_any_series():
    hidden_labels, fewest_effects = set(), 7
    for seed in range(30):
        full = _paper_model(latents=0).sample(n=30, seed=seed, shuffle=False)
        ds = _paper_model().sample(n=30, seed=seed, shuffle=False)
        kept = [j for j in range(7) if any(np.array_equal(full.data[:, j], c) for c in ds.data.T)]
        hidden = [j for j in range(7) if j not in kept]
        assert len(hidden) == 2
        np.testing.assert_array_equal(ds.data, full.data[:, kept])
        order = kept + hidden
        np.testing.assert_array_equal(
            ds.graph.lag_weights, full.graph.lag_weights[:, order][:, :, order]
        )
        assert ds.provenance["config"]["latent_choice"] == "random"
        hidden_labels.update(hidden)
        links = ds.graph.lag_weights.any(axis=0)
        np.fill_diagonal(links, False)
        fewest_effects = min(fewest_effects, int(links[5:].sum(axis=1).min()))
    assert hidden_labels == set(range(7))
    assert fewest_effects == 0  # not only common causes


def test_the_default_choice_is_not_recorded():
    assert "latent_choice" not in data.sample_scm(**SETTING, latents=2).provenance["config"]


def test_a_random_choice_hides_nodes_of_a_static_model():
    ds = data.sample_scm(d=6, n=40, seed=0, density=1.0, latents=2, latent_choice="random")
    assert ds.data.shape == (40, 4)
    assert latent.marginal(ds.graph).n_nodes == 4


@pytest.mark.parametrize(("latents", "match"), [(-1, "at least 0"), (6, "d - 1 = 5")])
def test_a_static_model_rejects_a_hidden_count_out_of_range(latents, match):
    with pytest.raises(ValueError, match=match):
        data.sample_scm(d=6, n=10, seed=0, latents=latents, latent_choice="random")


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"latent_choice": "children"}, "latent_choice must be one of"),
        ({"latents": 7}, "d - 1 = 6"),
    ],
)
def test_a_random_choice_rejects_its_arguments_out_of_range(changes, match):
    with pytest.raises(ValueError, match=match):
        _paper_model(**changes).sample(n=20, seed=0)


def test_window_links_take_links_at_several_lags_through_a_hidden_series():
    # 0 -> 2 -> 1, one step each, and series 2 hidden: 0 causes 1 two steps later.
    weights = np.zeros((2, 3, 3))  # [lag, cause, effect]
    weights[1, 0, 2] = weights[1, 2, 1] = 0.5
    weights[1, 0, 0] = weights[1, 1, 1] = 0.6
    graphs = [
        GraphStructure.from_numpy(np.zeros((3, 3), dtype=np.int8), kind="dag"),
        GraphStructure.from_numpy(
            endpoint_marks(weights[1] != 0), kind="digraph", allow_self_loops=True
        ),
    ]
    truth = TemporalStructure.from_lag_graphs(graphs, lags=[0, 1], lag_weights=weights)
    links = latent.window_links(truth, n_observed=2, tau_max=2)
    assert links[2][0][1][1:] == "->" and links[1][0][1] == "" and links[2][1][0] == ""
    assert links[1][0][0] == links[1][1][1] == "-->"


def test_window_links_take_data_with_series_hidden_at_random():
    for seed in range(5):
        ds = _paper_model().sample(n=30, seed=seed)
        links = latent.window_links(ds.graph, n_observed=5, tau_max=5)
        pag = latent.window_pag(ds.graph, n_observed=5, tau_max=5)
        assert np.shape(links) == (6, 5, 5) and pag.lags == tuple(range(6))
        weights = ds.graph.lag_weights[:, :5, :5]
        for lag, i, j in zip(*np.nonzero(weights), strict=True):
            assert links[lag][i][j]  # a link between two observed series stays


def test_missing_values_are_generated_in_the_observed_series():
    ds = data.sample_scm(**SETTING, latents=2, missing=data.missingness.mcar(0.2))
    assert ds.data.shape == (300, 5) and ds.missing.mask.shape == (300, 5)
    assert 0.1 < np.isnan(ds.data).mean() < 0.3
    assert np.array_equal(np.isnan(ds.data), ds.missing.mask)


def test_window_links_of_a_hidden_common_cause():
    """The hidden cause of 1 and 2 is a two-headed link; every other link is a definite cause."""
    links = latent.window_links(_hidden_cause(), n_observed=5, tau_max=2)
    assert np.shape(links) == (3, 5, 5)
    assert _link_set(links) == {
        "1<->2@0",
        "2-->3@0",
        "0-->1@1",
        "3-->4@1",
        *(f"{i}-->{i}@1" for i in range(5)),
    }
    assert links[0][2][1] == "<->" and links[0][3][2] == "<--"


def test_window_links_without_hidden_series_join_the_true_links():
    truth = _hidden_cause()
    links = latent.window_links(truth, n_observed=6, tau_max=1)
    found = {(int(link[-1]), int(link[0]), int(link[4])) for link in _link_set(links)}
    assert found == {
        (lag, min(i, j), max(i, j)) if lag == 0 else (lag, i, j)
        for lag, i, j in np.argwhere(truth.lag_weights).tolist()
    }


def test_a_hidden_series_with_memory_adds_links_as_the_window_grows():
    """An autocorrelated hidden cause links its effects at every lag the window holds."""
    lag_0 = np.zeros((3, 3))
    lag_0[2, 0] = lag_0[2, 1] = 0.6
    truth = _truth(lag_0, np.diag([0.0, 0.0, 0.5]))
    for tau_max in (0, 1, 2):
        links = latent.window_links(truth, n_observed=2, tau_max=tau_max)
        assert all(links[lag][0][1] and links[lag][1][0] for lag in range(tau_max + 1))


def test_a_hidden_cause_many_steps_back_still_links_its_effects():
    """Series 2 reaches 0 and 1 through two hidden chains of four steps each."""
    lag_1 = np.zeros((9, 9))
    for cause, effect in [(2, 3), (3, 4), (4, 5), (5, 0), (2, 6), (6, 7), (7, 8), (8, 1)]:
        lag_1[cause, effect] = 0.5
    links = latent.window_links(_truth(np.zeros((9, 9)), lag_1), n_observed=2, tau_max=0)
    assert links == [[["", "o-o"], ["o-o", ""]]]


def test_a_hidden_cause_many_steps_back_links_its_effects_beside_a_common_effect():
    """As above with memory in every series and a hidden series that every other one drives."""
    lag_1 = np.eye(10)
    for cause, effect in [(2, 3), (3, 4), (4, 5), (5, 0), (2, 6), (6, 7), (7, 8), (8, 1)]:
        lag_1[cause, effect] = 0.5
    lag_1[:9, 9] = 0.5
    truth = _truth(np.zeros((10, 10)), lag_1)
    assert latent.window_links(truth, n_observed=2, tau_max=0)[0][0][1] == "o-o"
    assert latent.window_links(truth, n_observed=2, tau_max=1)[0][0][1]


def test_series_without_a_shared_cause_stay_apart():
    """Two chains from different hidden series, and a common effect, give no link."""
    lag_1 = np.eye(5)
    lag_1[2, 0] = lag_1[3, 1] = lag_1[0, 4] = lag_1[1, 4] = 0.5
    links = latent.window_links(_truth(np.zeros((5, 5)), lag_1), n_observed=2, tau_max=2)
    assert all(not links[lag][i][j] for lag in range(3) for i, j in [(0, 1), (1, 0)])


@pytest.mark.parametrize("latents", [-1, 3])
def test_a_hidden_count_out_of_range_raises(latents):
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(3, 0.0),
        functional=data.functional.var(lag_density=1.0),
        noise=data.noise.gaussian(),
        latents=latents,
    )
    with pytest.raises(ValueError, match="latents is between 0 and d - 1"):
        scm.sample(n=10, seed=0)


@pytest.mark.parametrize("truth", [_hidden_cause(), _both_ways()], ids=["one_way", "both_ways"])
def test_window_pag_has_the_form_of_the_lpcmci_structure(truth):
    """Lag 0 is the PAG of the same-step links; lag ``k`` holds the definite causes, as a fit's."""
    n_observed, tau_max = truth.n_nodes - 1, 2
    links = latent.window_links(truth, n_observed=n_observed, tau_max=tau_max)
    pag = latent.window_pag(truth, n_observed=n_observed, tau_max=tau_max)
    assert pag.lags == (0, 1, 2) and pag.n_nodes == n_observed
    assert pag.lag(0).kind == "pag"
    start = {"-": TAIL, "<": ARROW, "o": 3}
    for i, j in np.ndindex(n_observed, n_observed):
        link = links[0][i][j]
        assert pag.lag(0).to_numpy()[i, j] == (start[link[0]] if link else 0)
    causes = np.array([[[link == "-->" for link in row] for row in block] for block in links[1:]])
    expected = _lag_graphs(causes.astype(float).transpose(0, 2, 1), instantaneous=False)
    for lag, graph in enumerate(expected, start=1):
        assert pag.lag(lag) == graph
        assert pag.lag(lag).oriented_edges() == graph.oriented_edges()


def test_window_pag_keeps_links_both_ways_at_one_lag():
    pag = latent.window_pag(_both_ways(), n_observed=4, tau_max=2)
    edges = pag.lag(1).oriented_edges()
    assert (0, 1, "directed") in edges and (1, 0, "directed") in edges


def test_window_graph_matches_a_fit_on_a_long_planted_series():
    """``lpcmci`` returns ``window_links`` and ``window_pag`` on a long series of the truth."""
    truth = _hidden_cause()
    weights = truth.lag_weights
    innovations = np.random.default_rng(1).standard_normal((1200, 6))
    series = data.temporal.generate(
        np.linalg.inv(np.eye(6) - weights[0].T), weights[1].T[None], None, innovations, 200
    )
    out = andrey.lpcmci(series[:, :5], tau_max=2)
    assert out.metadata["links"] == latent.window_links(truth, n_observed=5, tau_max=2)
    assert out.structure == latent.window_pag(truth, n_observed=5, tau_max=2)


def test_lpcmci_takes_data_with_hidden_series():
    ds = data.sample_scm(**{**SETTING, "scale": "standardize"}, latents=2)
    out = andrey.lpcmci(ds.data, tau_max=2)
    truth = latent.window_links(ds.graph, n_observed=ds.data.shape[1], tau_max=2)
    assert np.shape(out.metadata["links"]) == np.shape(truth) == (3, 5, 5)
    pag = latent.window_pag(ds.graph, n_observed=5, tau_max=2)
    assert pag.lags == out.structure.lags
    assert [pag.lag(k).kind for k in pag.lags] == [out.structure.lag(k).kind for k in pag.lags]


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"n_observed": 0}, "n_observed"),
        ({"n_observed": 7}, "n_observed"),
        ({"tau_max": -1}, "tau_max"),
        ({"max_nodes": 17}, "max_nodes"),
    ],
)
def test_window_links_reject_arguments_out_of_range(change, match):
    with pytest.raises(ValueError, match=match):
        latent.window_links(_hidden_cause(), **{"n_observed": 5, "tau_max": 2, **change})


def test_the_size_limit_counts_the_pairs_that_share_an_earlier_cause():
    """Six series with one hidden cause at lag 1: 7 nodes and one more for each of 15 pairs."""
    lag_1 = np.zeros((7, 7))
    lag_1[6, :6] = 0.5
    truth = _truth(np.zeros((7, 7)), lag_1)
    with pytest.raises(ValueError, match="max_nodes"):
        latent.window_links(truth, n_observed=6, tau_max=0, max_nodes=21)
    links = latent.window_links(truth, n_observed=6, tau_max=0, max_nodes=22)
    assert all(links[0][i][j] == "o-o" for i in range(6) for j in range(6) if i != j)


def test_window_links_reject_a_truth_they_do_not_cover():
    varma = data.sample_scm(**{**SETTING, "functional": "varma"}, latents=1)
    assert varma.data.shape == (300, 6)
    with pytest.raises(ValueError, match="moving-average"):
        latent.window_links(varma.graph, n_observed=6, tau_max=1)
    graphs = [_hidden_cause().lag(0), _hidden_cause().lag(1)]
    with pytest.raises(ValueError, match="lag_weights"):
        latent.window_pag(
            TemporalStructure.from_lag_graphs(graphs, lags=[0, 1]), n_observed=5, tau_max=1
        )
