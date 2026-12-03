"""CPCM recovers the direction of pairs and small graphs drawn from each family's own model.

Each pair has a Gaussian cause and an effect drawn from one family whose parameters are smooth
functions of the cause; the direction is drawn per seed, so a fixed answer scores one in two. The
cause's column takes a Gaussian family with as many parameters as the effect's, as the paper
advises. Twelve pairs per family with at least ten right put the 95% Wilson interval of the
accuracy above one half.

The first tests write their draws by hand. The last two draw from ``andrey.data.sample_cpcm``, at
the paper's 1,000 rows, and run at the release gates: pairs with the parameter function of the
paper's Appendix B.2, and the exponential graphs of its Section 6.4.
"""

from __future__ import annotations

import numpy as np
import pytest

from andrey.api.fcm import cpcm_graph
from andrey.api.irregular import cpcm
from andrey.core import GraphStructure
from andrey.data import sample_cpcm
from andrey.metrics import shd


def _effect(family: str, x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw of the effect given the cause ``x`` under ``family``."""
    wave = np.sin(2 * x) + 0.5 * x
    if family == "gaussian":
        return wave + (0.3 + 0.25 * np.tanh(x)) * rng.standard_normal(x.size)
    if family == "gaussian_fixed_scale":
        return wave + 0.3 * rng.standard_normal(x.size)
    if family in ("gumbel", "gumbel_fixed_scale"):
        scale = 0.3 + 0.25 * np.tanh(x) if family == "gumbel" else 0.3
        return rng.gumbel(wave, scale)
    mean = np.exp(0.5 + np.sin(1.5 * x))
    if family == "exponential":
        return rng.exponential(mean)
    if family == "pareto":  # shape theta(x) = 1 + mean, scale 1
        return (1.0 - rng.random(x.size)) ** (-1.0 / (1.0 + mean))
    if family in ("gamma", "gamma_fixed_shape"):
        shape = np.exp(1.0 + 0.8 * np.tanh(x)) if family == "gamma" else 3.0
        return rng.gamma(shape, mean / shape)
    if family == "poisson":
        return rng.poisson(2 * mean).astype(float)
    assert family == "negative_binomial"
    return rng.negative_binomial(3, 3 / (3 + 2 * mean)).astype(float)


TWO_PARAMETERS = ("gaussian", "gamma", "gumbel", "negative_binomial")
FAMILIES = (
    "gaussian",
    "gaussian_fixed_scale",
    "exponential",
    "pareto",
    "poisson",
    "gamma",
    "gamma_fixed_shape",
    "gumbel",
    "gumbel_fixed_scale",
    "negative_binomial",
)


@pytest.mark.parametrize("family", FAMILIES)
def test_cpcm_names_the_direction_of_pairs_from_each_family(family):
    cause_family = "gaussian" if family in TWO_PARAMETERS else "gaussian_fixed_scale"
    right = 0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x = rng.normal(0.0, 1.4, 400)
        table, families = np.column_stack([x, _effect(family, x, rng)]), [cause_family, family]
        truth = [(0, 1, "directed")]
        if seed % 2:
            table, families, truth = table[:, ::-1], families[::-1], [(1, 0, "directed")]
        right += cpcm(table, family=families).structure.oriented_edges() == truth
    assert right >= 10


def test_the_true_direction_of_a_pareto_pair_rejects_near_the_level():
    # Model (16) at gamma 0: a heavy-tailed cause on [1, inf) with density proportional to
    # 1 / ((log x + 1) x^2), and a Pareto effect of shape log x + 1. The test of the true
    # direction rejects at the 5% level on 11 of these 100 pairs; the stiffer smoother that the
    # Laplace approximate marginal likelihood picks leaves the residual dependent on the cause
    # and rejects on 20.
    rejected = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        u = rng.exponential(size=2000)
        x = np.exp(u[rng.random(u.size) < 1.0 / (1.0 + u)][:500])
        y = rng.random(x.size) ** (-1.0 / (np.log(x) + 1.0))
        p = cpcm(np.column_stack([x, y]), family="pareto").metadata["p_values"]["forward"]
        rejected += p < 0.05
    assert rejected <= 15


def test_the_negative_binomial_family_reads_poisson_counts_as_its_limit():
    # Poisson counts are the negative binomial's limit of infinite size, where its likelihood is
    # flat: the direction holds and the forward residual stays independent of the cause.
    right = rejected = 0
    for seed in range(100, 112):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=300)
        table = np.column_stack([x, rng.poisson(np.exp(1 + np.sin(2 * x))).astype(float)])
        out = cpcm(table, family=["gaussian_fixed_scale", "negative_binomial"], seed=0)
        right += out.structure.oriented_edges() == [(0, 1, "directed")]
        rejected += out.metadata["p_values"]["forward"] < 0.01
    assert right >= 11
    assert rejected <= 1


@pytest.mark.parametrize("family", ["poisson", "negative_binomial"])
def test_the_count_families_hold_for_means_in_the_hundreds(family):
    # The working range of the rank-10 mean: counts with means up to about 740.
    rejected = 0
    for seed in range(100, 106):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=300)
        table = np.column_stack([x, rng.poisson(100.0 * np.exp(1.0 + np.sin(2.0 * x)))])
        out = cpcm(table, family=["gaussian_fixed_scale", family], seed=0)
        assert out.structure.oriented_edges() == [(0, 1, "directed")]
        rejected += out.metadata["p_values"]["forward"] < 0.01
    assert rejected <= 1


def test_overdispersed_counts_with_large_means_keep_their_family():
    # A size of exp(12.5) at means near 1e5: 1.4 times the Poisson variance, which a size bound
    # that did not follow the counts would read as Poisson.
    kept = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        x = rng.uniform(-1.0, 1.0, size=300)
        mean = 1e5 * np.exp(2.0 * x)
        size = np.exp(12.5)
        table = np.column_stack([x, rng.negative_binomial(size, size / (size + mean))])
        out = cpcm(table, family=["gaussian_fixed_scale", "negative_binomial"], alpha=0.05, seed=0)
        kept += out.structure.oriented_edges() == [(0, 1, "directed")]
    assert kept >= 5


def _exponential_graph(seed: int) -> tuple[np.ndarray, GraphStructure, list[str]]:
    """Section 6.4's exponential model on 5 variables: Gaussian roots, each child exponential
    with rate ``max(0.1, 1 / sum |parents|)``, on a random DAG of about 5 edges."""
    rng = np.random.default_rng(seed)
    d, n = 5, 600
    order = rng.permutation(d)
    adjacency = np.zeros((d, d), dtype=np.int8)
    for a in range(d):
        for b in range(a + 1, d):
            adjacency[order[a], order[b]] = rng.random() < 2 / (d - 1)
    X = np.zeros((n, d))
    for v in order:
        parents = np.flatnonzero(adjacency[:, v])
        if parents.size:
            rate = np.maximum(0.1, 1.0 / np.abs(X[:, parents]).sum(axis=1))
            X[:, v] = rng.exponential(1.0 / rate)
        else:
            X[:, v] = rng.standard_normal(n)
    families = [
        "exponential" if adjacency[:, v].any() else "gaussian_fixed_scale" for v in range(d)
    ]
    marks = np.zeros((d, d), dtype=np.int8)
    for a, b in zip(*np.nonzero(adjacency), strict=True):
        marks[a, b], marks[b, a] = 1, 2
    return X, GraphStructure.from_numpy(marks, kind="dag"), families


def test_cpcm_graph_recovers_exponential_graphs_better_than_the_empty_graph():
    errors = edges = 0
    for seed in range(3):
        X, truth, families = _exponential_graph(seed)
        errors += shd(cpcm_graph(X, family=families).structure, truth)
        edges += len(truth.oriented_edges())
    assert errors <= edges / 2


#: The parameter each of these families holds constant, as the hand-written draws above set it.
CONSTANTS = {"gumbel_fixed_scale": 0.3, "gamma_fixed_shape": 3.0}


@pytest.mark.release
@pytest.mark.parametrize("family", FAMILIES[:-1])
def test_cpcm_names_the_direction_of_pairs_drawn_by_andrey_data(family):
    # Every family but the negative binomial, whose pairs with means from 0.5 to 5 leave both
    # directions unrejected: the forced choice is right on 7 of 12 at one size of 3. At the
    # paper's size, which follows the cause and which the one-size fit does not model, it is
    # right on 1 of 12 with this Gaussian for the cause and on 9 with the fixed-scale one.
    cause_family = "gaussian" if family in TWO_PARAMETERS else "gaussian_fixed_scale"
    right, causes = 0, set()
    for seed in range(12):
        pair = sample_cpcm(family=family, n=1000, seed=seed, constant=CONSTANTS.get(family))
        ((cause, effect, _),) = pair.graph.oriented_edges()
        causes.add(cause)
        families = [cause_family, cause_family]
        families[effect] = family
        out = cpcm(pair.data, family=families)
        right += out.structure.oriented_edges() == [(cause, effect, "directed")]
    assert causes == {0, 1}  # the seed draws the direction
    assert right >= 10


def _random_dag(seed: int, d: int) -> GraphStructure:
    """The random guess of the paper's Section 6.4: a random order, each pair an edge one time in
    two."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(d)
    marks = np.zeros((d, d), dtype=np.int8)
    for a in range(d):
        for b in range(a + 1, d):
            if rng.random() < 0.5:
                marks[order[a], order[b]], marks[order[b], order[a]] = 1, 2
    return GraphStructure.from_numpy(marks, kind="dag")


@pytest.mark.release
def test_cpcm_graph_recovers_the_exponential_graphs_of_the_paper_drawn_by_andrey_data():
    # Section 6.4's setting: 5 variables, 5 edges, 1,000 rows, each rate one over the sum of the
    # parents' absolute values. Five variables take the greedy search. The paper's errors there
    # are under half of a random graph's and of the edge count; here they are 7 against 64 and 50.
    errors = empty = random = 0
    for seed in range(10):
        graph = sample_cpcm(family="exponential", parameter="inverse_sum", d=5, n=1000, seed=seed)
        out = cpcm_graph(graph.data, family=graph.provenance["config"]["families"])
        assert out.metadata["search"] == "greedy"
        errors += shd(out.structure, graph.graph)
        empty += len(graph.graph.oriented_edges())
        random += shd(_random_dag(seed, 5), graph.graph)
    assert errors <= empty / 2
    assert errors <= random / 2
