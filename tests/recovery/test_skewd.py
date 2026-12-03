"""SkewD and SkewD-MV recover the direction of data from their own model, skew-normal
location-scale models, better than the floors of ``andrey.metrics``.

The first tests write their draws by hand. The last two draw from ``andrey.data``: a
location-scale model with ``andrey.data.noise.skew_normal`` noise and, as in the paper's
simulations, Gaussian causes for the pairs and uniform source nodes for the graph, at the paper's
1,000 rows. They run at the release gates.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest, skewnorm

import andrey.data as data
from andrey import skewd, skewd_mv
from andrey.fcm.skewd import OPTIMIZERS
from andrey.metrics import decision_rate, direction_accuracy, shd
from tests.release import release_cases

PAIRS = 12
PAIR_ROWS = 400
FIT = {"tuning_iter": 2, "max_iter": 200}
# The recovery with CMA-ES, the default optimizer, takes 12 minutes on one core, so it runs at the
# release gates (the ``release`` mark); pull requests run it with L-BFGS-B.
BY_OPTIMIZER = release_cases(OPTIMIZERS, {"cmaes"})


def _noise(seed: int, n: int) -> np.ndarray:
    """Strongly skewed skew-normal noise (shape 20, as the paper's skewed pair sets)."""
    return skewnorm.rvs(20, size=n, random_state=seed)


def _pair(seed: int) -> np.ndarray:
    """``y = f(x) + g(x) n`` with a Gaussian cause, a nonlinear mean, a scale that changes with
    the cause, and skew-normal noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(PAIR_ROWS)
    y = np.tanh(2 * x) + (0.5 + 0.3 * np.tanh(x)) * _noise(seed, PAIR_ROWS)
    return np.column_stack([x, y])


@pytest.mark.parametrize("optimizer", BY_OPTIMIZER)
def test_skewd_names_the_direction_of_skew_normal_location_scale_pairs(optimizer):
    # Both criteria read the same two fits of a pair, and the likelihood criterion's edge points
    # from the larger of the reported log-likelihoods (tests/unit/test_skewd.py), so each pair is
    # fitted once.
    by_test, by_likelihood = [], []
    for seed in range(PAIRS):
        out = skewd(_pair(seed), criterion="independence", seed=seed, optimizer=optimizer, **FIT)
        edges = out.structure.oriented_edges()
        by_test.append(1 if edges == [(0, 1, "directed")] else -1 if edges else 0)
        fits = out.metadata["log_likelihoods"]
        by_likelihood.append(1 if fits["forward"] > fits["backward"] else -1)
    for predicted in (by_test, by_likelihood):
        right = sum(p == 1 for p in predicted)
        interval = binomtest(right, PAIRS).proportion_ci(method="wilson")
        assert direction_accuracy(predicted, np.ones(PAIRS)) == right / PAIRS
        assert decision_rate(predicted) == 1.0  # with no alpha, every pair gets a direction
        assert interval.low > 0.5, f"{right} of {PAIRS} pairs: {interval}"


def _tree(seed: int, n: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """``x0 -> x1``, ``x1 -> x2``, ``x1 -> x3``: no collider, so the class is the undirected
    tree and only the likelihood can orient it."""
    rng = np.random.default_rng(seed)
    x0 = rng.standard_normal(n)
    x1 = np.tanh(2 * x0) + (0.5 + 0.3 * np.tanh(x0)) * _noise(seed, n)
    x2 = np.sin(2 * x1) + (0.5 + 0.3 * np.tanh(x1)) * _noise(seed + 1, n)
    x3 = np.tanh(2 * x1) + (0.5 - 0.3 * np.tanh(x1)) * _noise(seed + 2, n)
    truth = np.zeros((4, 4), dtype=np.int8)
    truth[0, 1] = truth[1, 2] = truth[1, 3] = 1
    return np.column_stack([x0, x1, x2, x3]), truth


@pytest.mark.parametrize("optimizer", BY_OPTIMIZER)
def test_skewd_mv_beats_the_empty_graph_on_a_skew_normal_tree(optimizer):
    data, truth = _tree(0)
    out = skewd_mv(data, seed=0, optimizer=optimizer, **FIT)
    assert out.metadata["indep_test"] == "kci"  # PC's test is the default's, not the picked one
    dag = out.structure
    assert shd(dag, truth) < shd(np.zeros((4, 4), dtype=np.int8), truth)
    assert shd(dag, truth) == 0  # the likelihood picks the true DAG among the tree's four


@pytest.mark.gate
@pytest.mark.release
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_skewd_names_the_direction_of_pairs_drawn_by_andrey_data(optimizer):
    by_test, by_likelihood, causes = [], [], set()
    for seed in range(PAIRS):
        pair = data.sample_scm(
            functional="location_scale",
            noise="skew_normal",
            root_noise="gaussian",
            d=2,
            n=1000,
            seed=seed,
            density=1.0,
        )
        ((cause, effect, _),) = pair.graph.oriented_edges()
        causes.add(cause)
        out = skewd(pair.data, criterion="independence", seed=seed, optimizer=optimizer, **FIT)
        edges = out.structure.oriented_edges()
        by_test.append(1 if edges == [(cause, effect, "directed")] else -1 if edges else 0)
        fits = out.metadata["log_likelihoods"]
        forward = fits["forward"] > fits["backward"]  # forward is column 0 -> column 1
        by_likelihood.append(1 if forward == (cause == 0) else -1)
    assert causes == {0, 1}  # the seed draws the direction
    # The likelihood criterion, the default, reads the same two fits.
    for predicted in (by_likelihood, by_test):
        right = sum(p == 1 for p in predicted)
        interval = binomtest(right, PAIRS).proportion_ci(method="wilson")
        assert interval.low > 0.5, f"{right} of {PAIRS} pairs: {interval}"


@pytest.mark.gate
@pytest.mark.release
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_skewd_mv_beats_the_empty_graph_on_a_graph_drawn_by_andrey_data(optimizer):
    # Six nodes with as many edges as nodes and 1,000 rows, the smaller graphs of the paper.
    # ``rescale`` keeps each scale a smooth function of the parents at every depth.
    graph = data.sample_scm(
        functional="location_scale",
        noise="skew_normal",
        root_noise="uniform",
        d=6,
        n=1000,
        seed=0,
        density=2.0,
        scale="rescale",
    )
    out = skewd_mv(graph.data, seed=0, optimizer=optimizer, **FIT)
    empty = np.zeros((6, 6), dtype=np.int8)
    assert shd(out.structure, graph.graph) < shd(empty, graph.graph)
