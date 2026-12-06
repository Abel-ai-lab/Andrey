"""``sample_cpcm``: its conditional laws, its recorded parameters, and its spline basis.

The distribution checks generate one large dataset per family with a fixed seed and compare each
variable with its family at the recorded parameters, at a level of ``1e-3``.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from andrey.data import sample_cpcm
from andrey.data.cpcm import natural_spline_basis, parameters
from andrey.fcm.cpcm import FAMILIES

ALPHA = 1e-3
#: A value for the parameter each of these families holds constant.
CONSTANTS = {"gumbel_fixed_scale": 0.3, "gamma_fixed_shape": 3.0, "negative_binomial": 3.0}

#: ``splines::ns(x, df = 3)`` of R 4.6.1 at the first column's values.
R_BASIS = np.array(
    [
        [-1.7, -0.110870762732879574, 0.292267201042774316, -0.170108644356927213],
        [-0.9, -0.108818904384760468, 0.526084420903544570, -0.306197573104016130],
        [-0.35, 0.046501741394616311, 0.567060532319575206, -0.330046950451627741],
        [-0.1, 0.173882788731286680, 0.541411414307748196, -0.315040337105970125],
        [0.05, 0.264432675365984637, 0.513248538498375262, -0.297013880816618503],
        [0.4, 0.462887355242828757, 0.433658803880701438, -0.225640356848314710],
        [0.75, 0.558417099559717189, 0.371894709592326400, -0.109219780502105693],
        [1.1, 0.526315694846216764, 0.342045551705113027, 0.048619593435805165],
        [1.6, 0.315057770124932468, 0.340930396934275404, 0.327532914026201549],
        [2.3, -0.160738410662795178, 0.384570403081079981, 0.776168007581715225],
        [-2.4, 0.0, 0.0, 0.0],
        [0.2, 0.355660303360104901, 0.479786352446769926, -0.271655996604453165],
    ]
)
#: The same for counts whose lower tercile is their least value, which R moves inside: rows 6 to 10.
R_TIED_COUNTS = np.array([0, 0, 0, 0, 0, 1, 1, 2, 3, 5, 0, 1], dtype=float)
R_TIED_BASIS = np.array(
    [
        [0.03929913, 0.6358820, -0.3315914],
        [0.03929913, 0.6358820, -0.3315914],
        [0.37823237, 0.4502200, -0.1053755],
        [0.38297725, 0.3656538, 0.1693176],
        [-0.16451358, 0.3650145, 0.7994991],
    ]
)


def _sample(family: str, **kwargs):
    return sample_cpcm(family=family, constant=CONSTANTS.get(family), **kwargs)


def _cdf(family, y, theta, second, u):
    """Each value's conditional distribution function; a count's is randomized by ``u``."""
    laws = {
        "gaussian": lambda: stats.norm(theta, second),
        "gaussian_fixed_scale": lambda: stats.norm(theta, second),
        "exponential": lambda: stats.expon(scale=1.0 / theta),
        "pareto": lambda: stats.pareto(theta),
        "poisson": lambda: stats.poisson(theta),
        "gamma": lambda: stats.gamma(theta, scale=1.0 / second),
        "gamma_fixed_shape": lambda: stats.gamma(second, scale=1.0 / theta),
        "gumbel": lambda: stats.gumbel_r(theta, second),
        "gumbel_fixed_scale": lambda: stats.gumbel_r(theta, second),
        "negative_binomial": lambda: stats.nbinom(second, second / (second + theta)),
    }
    law = laws[family]()
    if family in ("poisson", "negative_binomial"):
        return law.cdf(y - 1) + u * law.pmf(y)
    return law.cdf(y)


def test_the_families_are_those_cpcm_fits():
    for family in FAMILIES:
        assert _sample(family, n=50, seed=0).provenance["config"]["family"] == family


@pytest.mark.parametrize("family", list(FAMILIES))
def test_each_variable_follows_its_family_at_the_recorded_parameters(family):
    """On three variables, one with one parent and one with two.

    The distribution function of each value at its recorded parameters is uniform, and unrelated
    to each parent, which a wrong parameter function would not leave it.
    """
    ds = _sample(family, d=3, n=20_000, seed=0)
    theta, second = parameters(ds)
    config = ds.provenance["config"]
    randomizer = np.random.default_rng(1).random(ds.data.shape[0])
    n_parents = np.bincount(ds.params.edges[:, 1], minlength=3)
    assert sorted(n_parents) == [0, 1, 2]
    for c in range(3):
        y = ds.data[:, c]
        if n_parents[c] == 0:
            assert config["families"][c] == "gaussian_fixed_scale"
            assert np.isnan(theta[:, c]).all() and np.isnan(second[:, c]).all()
            assert stats.kstest(y, "norm").pvalue > ALPHA
            continue
        assert config["families"][c] == family
        assert 0.5 <= theta[:, c].min() < theta[:, c].max() <= 5.0
        p = _cdf(family, y, theta[:, c], second[:, c], randomizer)
        assert stats.kstest(p, "uniform").pvalue > ALPHA
        for parent in ds.params.edges[ds.params.edges[:, 1] == c, 0]:
            assert stats.spearmanr(p, ds.data[:, parent]).pvalue > ALPHA
            assert stats.spearmanr(np.abs(p - 0.5), np.abs(ds.data[:, parent])).pvalue > ALPHA


@pytest.mark.parametrize("family", list(FAMILIES))
def test_each_family_keeps_its_support(family):
    ds = _sample(family, d=4, n=2000, seed=3)
    children = ds.data[:, np.unique(ds.params.edges[:, 1])]
    assert np.isfinite(ds.data).all() and ds.data.dtype == np.float64
    support = FAMILIES[family].support
    if support.startswith("counts"):
        assert (children >= 0).all() and (children == np.round(children)).all()
    elif support.startswith("positive"):
        assert (children > 0).all()
    elif support.startswith("numbers greater than 1"):
        assert (children > 1).all()
    else:
        assert support == "real numbers"


def test_the_parameter_function_is_that_of_the_paper():
    """``0.5 + 4.5 (tanh(b(x) u) + 1) / 2``, with the spline terms of several parents summed."""
    ds = _sample("exponential", d=3, n=500, seed=0)
    theta, _ = parameters(ds)
    for c in np.unique(ds.params.edges[:, 1]):
        inner = np.zeros(500)
        for (parent, child), u in zip(ds.params.edges, ds.params.weights, strict=True):
            if child == c:
                inner += natural_spline_basis(ds.data[:, parent]) @ u
        expected = 0.5 + 4.5 * (np.tanh(inner) + 1.0) / 2.0
        np.testing.assert_allclose(theta[:, c], expected, rtol=1e-12)
        # The exponential quantile at rate theta, of a uniform that the rate does not move.
        uniform = -np.expm1(-ds.data[:, c] * expected)
        assert stats.kstest(uniform, "uniform").pvalue > ALPHA


def test_the_negative_binomial_without_a_constant_has_the_size_of_the_paper():
    """Size ``1 + sum |parents|``, on three variables, one with one parent and one with two."""
    ds = sample_cpcm(family="negative_binomial", d=3, n=20_000, seed=0)
    assert ds.provenance["config"]["constant"] is None
    theta, second = parameters(ds)
    randomizer = np.random.default_rng(1).random(ds.data.shape[0])
    children = np.unique(ds.params.edges[:, 1])
    assert children.size == 2
    for c in children:
        parents = ds.params.edges[ds.params.edges[:, 1] == c, 0]
        size = 1.0 + np.abs(ds.data[:, parents]).sum(axis=1)
        np.testing.assert_allclose(second[:, c], size, rtol=1e-12)
        law = stats.nbinom(size, size / (size + theta[:, c]))
        p = law.cdf(ds.data[:, c] - 1) + randomizer * law.pmf(ds.data[:, c])
        assert stats.kstest(p, "uniform").pvalue > ALPHA
        for parent in parents:
            assert stats.spearmanr(p, ds.data[:, parent]).pvalue > ALPHA
            assert stats.spearmanr(np.abs(p - 0.5), np.abs(ds.data[:, parent])).pvalue > ALPHA


def test_the_inverse_sum_rate_is_that_of_the_graphs_of_the_paper():
    """An exponential variable of rate ``max(0.1, 1 / sum |parents|)``, with no coefficients."""
    ds = sample_cpcm(family="exponential", parameter="inverse_sum", d=3, n=20_000, seed=0)
    spline = sample_cpcm(family="exponential", d=3, n=20_000, seed=0)
    assert ds.provenance["config"]["parameter"] == "inverse_sum"
    assert spline.provenance["config"]["parameter"] == "spline"
    assert ds.params.weights.size == 0
    # The option changes the rate alone: the graph, the roots, and each variable's uniform sample
    # are those of the default.
    np.testing.assert_array_equal(ds.params.edges, spline.params.edges)
    theta, second = parameters(ds)
    sampled = -np.expm1(-spline.data * parameters(spline)[0])
    assert np.isnan(second).all()
    children = np.unique(ds.params.edges[:, 1])
    assert children.size == 2
    for c in range(3):
        if c not in children:
            np.testing.assert_array_equal(ds.data[:, c], spline.data[:, c])
            continue
        parents = ds.params.edges[ds.params.edges[:, 1] == c, 0]
        rate = np.maximum(0.1, 1.0 / np.abs(ds.data[:, parents]).sum(axis=1))
        np.testing.assert_allclose(theta[:, c], rate, rtol=1e-12)
        assert rate.min() >= 0.1 and (ds.data[:, c] > 0).all()
        p = -np.expm1(-ds.data[:, c] * rate)
        np.testing.assert_allclose(p, sampled[:, c], rtol=1e-9, atol=1e-12)
        assert stats.kstest(p, "uniform").pvalue > ALPHA
        for parent in parents:
            assert stats.spearmanr(p, ds.data[:, parent]).pvalue > ALPHA
            assert stats.spearmanr(np.abs(p - 0.5), np.abs(ds.data[:, parent])).pvalue > ALPHA


def test_the_second_parameter_is_the_constant_or_follows_the_parents():
    varying = _sample("gamma", n=200, seed=0, shuffle=False)
    ((parent, child),) = varying.params.edges
    _, second = parameters(varying)
    np.testing.assert_allclose(second[:, child], 1.0 + np.abs(varying.data[:, parent]))
    for family, constant in [("gaussian_fixed_scale", 1.0), *CONSTANTS.items()]:
        ds = _sample(family, n=200, seed=0)
        assert ds.provenance["config"]["constant"] == constant
        assert np.nanmax(parameters(ds)[1]) == np.nanmin(parameters(ds)[1]) == constant
    assert np.isnan(parameters(_sample("poisson", n=200, seed=0))[1]).all()


def test_a_seed_fixes_the_generated_data():
    first, again = (_sample("gamma", d=5, n=300, seed=7) for _ in range(2))
    assert first.data.tobytes() == again.data.tobytes()
    assert first.graph.oriented_edges() == again.graph.oriented_edges()
    assert first.provenance == again.provenance
    np.testing.assert_array_equal(first.params.weights, again.params.weights)
    other = _sample("gamma", d=5, n=300, seed=8)
    assert first.data.tobytes() != other.data.tobytes()


def test_the_shuffle_moves_the_truth_and_the_parameters_with_the_data():
    plain = _sample("negative_binomial", d=6, n=300, seed=5, shuffle=False)
    shuffled = _sample("negative_binomial", d=6, n=300, seed=5)
    order = np.array(shuffled.provenance["column_order"])
    assert sorted(order) == list(range(6)) and not np.array_equal(order, np.arange(6))
    assert plain.provenance["column_order"] == list(range(6))
    np.testing.assert_array_equal(shuffled.data, plain.data[:, order])
    np.testing.assert_array_equal(order[shuffled.params.edges], plain.params.edges)
    np.testing.assert_array_equal(shuffled.params.weights, plain.params.weights)
    assert sorted(shuffled.graph.oriented_edges()) == sorted(
        (int(a), int(b), "directed") for a, b in shuffled.params.edges
    )
    families = plain.provenance["config"]["families"]
    assert shuffled.provenance["config"]["families"] == [families[i] for i in order]
    np.testing.assert_array_equal(parameters(shuffled)[0], parameters(plain)[0][:, order])


@pytest.mark.parametrize("seed", range(20))
def test_the_default_is_a_pair_with_its_one_edge(seed):
    ds = _sample("exponential", n=50, seed=seed)
    assert ds.data.shape == (50, 2) and len(ds.graph.oriented_edges()) == 1
    assert ds.params.weights.shape == (1, 3)
    assert (np.abs(ds.params.weights) <= 2.0).all()


def test_the_default_density_generates_as_many_edges_as_variables():
    for d in (3, 5, 8):
        ds = _sample("exponential", d=d, n=50, seed=0)
        assert len(ds.graph.oriented_edges()) == d
        assert ds.provenance["config"]["graph"]["density"] == 2.0
    assert len(_sample("exponential", d=8, n=50, seed=0, density=1.0).graph.oriented_edges()) == 4


def test_the_arguments_are_checked():
    with pytest.raises(ValueError, match="unknown family 'weibull'"):
        sample_cpcm(family="weibull", n=10, seed=0)
    for family in CONSTANTS:
        if family != "negative_binomial":  # whose size follows the parents without a constant
            with pytest.raises(ValueError, match=f"family '{family}' needs constant"):
                sample_cpcm(family=family, n=10, seed=0)
        with pytest.raises(ValueError, match="constant must be a positive number"):
            sample_cpcm(family=family, n=10, seed=0, constant=0.0)
    with pytest.raises(ValueError, match="unknown parameter 'linear'"):
        sample_cpcm(family="exponential", n=10, seed=0, parameter="linear")
    with pytest.raises(ValueError, match='is the rate of family "exponential"'):
        sample_cpcm(family="poisson", n=10, seed=0, parameter="inverse_sum")
    with pytest.raises(ValueError, match="family 'poisson' has no constant parameter"):
        sample_cpcm(family="poisson", n=10, seed=0, constant=1.0)
    with pytest.raises(ValueError, match="d must be at least 2"):
        sample_cpcm(family="poisson", d=1, n=10, seed=0)
    with pytest.raises(ValueError, match="unknown graph"):
        sample_cpcm(family="poisson", graph="ring", n=10, seed=0)


def test_the_spline_basis_is_that_of_r():
    np.testing.assert_allclose(
        natural_spline_basis(R_BASIS[:, 0]), R_BASIS[:, 1:], rtol=0, atol=1e-13
    )
    tied = natural_spline_basis(R_TIED_COUNTS)
    np.testing.assert_allclose(tied[5:10], R_TIED_BASIS, rtol=0, atol=5e-8)
    np.testing.assert_array_equal(tied[R_TIED_COUNTS == 0], 0.0)


def test_the_spline_basis_needs_terciles_inside_the_range():
    with pytest.raises(ValueError, match="terciles are not both its least or its greatest value"):
        natural_spline_basis(np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3], dtype=float))
    with pytest.raises(ValueError, match="terciles"):
        natural_spline_basis(np.array([0, 1, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3], dtype=float))
