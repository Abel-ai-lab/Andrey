"""LPCMCI recovery: a planted hidden common cause, the null case, and its paper's simulation."""

from __future__ import annotations

import functools

import numpy as np
import pytest

import andrey
from andrey.data import latent, temporal

# Six variables; X5 is white noise and hidden. B0[effect, cause] within one step:
# X5 -> X1, X5 -> X2, X2 -> X3. A1[effect, cause] at lag 1: memory in X0..X4, X0 -> X1, X3 -> X4.
B0 = np.zeros((6, 6))
B0[1, 5], B0[2, 5], B0[3, 2] = 0.7, 0.6, 0.6
LAG_1 = np.diag([0.5, 0.4, 0.5, 0.4, 0.5, 0.0])
LAG_1[1, 0] = LAG_1[4, 3] = 0.5

# Over X0..X4 with tau_max=2 the hidden cause is a two-headed link X1 <-> X2; every other planted
# link is a definite cause.
TRUE_LINKS = {
    "1<->2@0",
    "2-->3@0",
    "0-->1@1",
    "3-->4@1",
    *(f"{i}-->{i}@1" for i in range(5)),
}


def _links(out: andrey.StructureOutput) -> set[str]:
    """Every link as ``"i<marks>j@lag"``, a lag-0 link once with ``i < j``."""
    return {
        f"{i}{link}{j}@{lag}"
        for lag, block in enumerate(out.metadata["links"])
        for i, row in enumerate(block)
        for j, link in enumerate(row)
        if link and (lag > 0 or i < j)
    }


@pytest.fixture(scope="module")
def planted() -> np.ndarray:
    innovations = np.random.default_rng(1).standard_normal((1200, 6))
    x = temporal.generate(np.linalg.inv(np.eye(6) - B0), LAG_1[None], None, innovations, 200)
    return x[:, :5]


@pytest.fixture(scope="module")
def fit(planted):
    """``lpcmci`` on the planted data with the given settings, fitted once per module."""
    return functools.cache(lambda **settings: andrey.lpcmci(planted, tau_max=2, **settings))


@pytest.mark.parametrize("indep_test", ["student_t", "fisherz"])
def test_recovers_the_planted_graph_with_its_hidden_cause(fit, indep_test):
    out = fit(indep_test=indep_test)
    assert _links(out) == TRUE_LINKS
    assert out.structure.lag(0).oriented_edges() == [(1, 2, "bidirected"), (2, 3, "directed")]
    assert out.structure.lag(1).oriented_edges() == [
        (0, 0, "directed"),
        (0, 1, "directed"),
        (1, 1, "directed"),
        (2, 2, "directed"),
        (3, 3, "directed"),
        (3, 4, "directed"),
        (4, 4, "directed"),
    ]
    assert out.structure.lag(2).oriented_edges() == []
    assert out.metadata["conflicts"] == []


def test_the_result_does_not_depend_on_the_variable_order(planted, fit):
    order = [3, 0, 4, 2, 1]
    out = fit(indep_test="fisherz")
    permuted = andrey.lpcmci(planted[:, order], tau_max=2, indep_test="fisherz")
    back = set()
    for link in _links(permuted):
        i, marks, rest = int(link[0]), link[1:4], link[4:]
        j, lag = int(rest[0]), int(rest.split("@")[1])
        i, j = order[i], order[j]
        if lag == 0 and i > j:
            i, j, marks = j, i, marks[::-1].replace("<", "#").replace(">", "<").replace("#", ">")
        back.add(f"{i}{marks}{j}@{lag}")
    assert back == _links(out)


def test_independent_autocorrelated_series_give_only_autodependencies():
    innovations = np.random.default_rng(1).standard_normal((700, 4))
    data = temporal.generate(np.eye(4), 0.9 * np.eye(4)[None], None, innovations, burn_in=200)
    out = andrey.lpcmci(data, tau_max=2, alpha=0.01)
    assert _links(out) == {f"{i}-->{i}@1" for i in range(4)}


# The linear simulation of Gerhardus and Runge (2020), Sect. 4, at the setting of their Figure 2B
# with autocorrelation a = 0.95: seven series, five of them observed and two, chosen at random,
# hidden; three links within a time step and four at lags sampled from 1 to 3, with coefficients of
# magnitude 0.2 to 0.8; autodependencies from 0.65 to 0.95; noise scales from 0.5 to 2; 500 steps;
# a fit with ``tau_max=5``, ``alpha=0.01``, partial correlation and four preliminary iterations.
# The authors' run also caps the conditioning sets of the last removal phase at three, to limit
# its runtime; ``lpcmci`` has no cap for that phase alone, and the fit here runs without one.
# With ``max_p_global=3``, which caps that phase and the others, every count below is the same.
# The measures are the figure's, pooled over the generated datasets: the share of true links found
# and of absent links reported, and the edge marks of the links present in both graphs that agree,
# as a share of the true links' marks (recall) and of the found links' marks (precision).
# Each bar lies a little below (for the false positive rate, above) the value the figure shows
# for LPCMCI with four preliminary iterations, given beside it.
N_PAPER_DATASETS = 100
PAPER_BARS = {
    "contemporaneous": {"tpr": 0.58, "fpr": 0.02, "recall": 0.42, "precision": 0.64},
    "auto": {"tpr": 0.45, "fpr": 0.02, "recall": 0.35, "precision": 0.68},
    "lagged": {"tpr": 0.15, "fpr": 0.02, "recall": 0.10, "precision": 0.56},
}
PAPER_VALUES = {
    "contemporaneous": {"tpr": 0.66, "fpr": 0.01, "recall": 0.49, "precision": 0.72},
    "auto": {"tpr": 0.53, "fpr": 0.01, "recall": 0.42, "precision": 0.76},
    "lagged": {"tpr": 0.20, "fpr": 0.01, "recall": 0.14, "precision": 0.64},
}
# The figure's shares of the true links that are directed, two-headed, and neither.
PAPER_TRUE_LINKS = {"-->": 0.22, "<->": 0.06, "other": 0.72}


def _entries(links):
    """Yield ``(group, link)`` for every pair the measures count, a lag-0 pair once."""
    for lag, block in enumerate(links):
        for i, row in enumerate(block):
            for j, link in enumerate(row):
                if lag == 0 and i < j:
                    yield "contemporaneous", link
                elif lag > 0:
                    yield ("auto" if i == j else "lagged"), link


@pytest.fixture(scope="module")
def paper_setting():
    """The true and the fitted links of every generated dataset in the paper's setting, as ``(group,
    link)``."""
    scm = andrey.data.SCM(
        graph=andrey.data.graphs.erdos_renyi(d=7, avg_degree=6 / 7),
        functional=andrey.data.functional.var(
            n_lags=3, lag_density=4 / 42, weight_range=(0.2, 0.8), autocorrelation=(0.65, 0.95)
        ),
        noise=andrey.data.noise.gaussian(heteroscedastic=True),
        latents=2,
        latent_choice="random",
    )
    true, found = [], []
    for seed in range(N_PAPER_DATASETS):
        ds = scm.sample(n=500, seed=seed)
        out = andrey.lpcmci(ds.data, tau_max=5, alpha=0.01, n_preliminary_iterations=4)
        true += _entries(latent.window_links(ds.graph, n_observed=5, tau_max=5))
        found += _entries(out.metadata["links"])
    return true, found


@pytest.mark.release
def test_the_true_links_of_the_paper_setting_have_the_paper_shares(paper_setting):
    links = [link for _, link in paper_setting[0] if link]
    kinds = [
        "-->" if link in ("-->", "<--") else link if link == "<->" else "other" for link in links
    ]
    for kind, share in PAPER_TRUE_LINKS.items():
        assert kinds.count(kind) / len(kinds) == pytest.approx(share, abs=0.06)


@pytest.mark.release
def test_recovers_the_paper_setting_at_the_paper_rates(paper_setting):
    """In the setting of Gerhardus and Runge (2020), Fig. 2B, every measure reaches its bar."""
    measured = {}
    for group in PAPER_BARS:
        pairs = [
            (true, found)
            for (name, true), (_, found) in zip(*paper_setting, strict=True)
            if name == group
        ]
        n_true = sum(bool(true) for true, _ in pairs)
        n_found = sum(bool(found) for _, found in pairs)
        both = [(true, found) for true, found in pairs if true and found]
        matches = sum((true[0] == found[0]) + (true[2] == found[2]) for true, found in both)
        measured[group] = {
            "tpr": len(both) / n_true,
            "fpr": (n_found - len(both)) / (len(pairs) - n_true),
            "recall": matches / (2 * n_true),
            "precision": matches / (2 * n_found),
        }
    misses = {
        (group, name): (measured[group][name], bar, PAPER_VALUES[group][name])
        for group, bars in PAPER_BARS.items()
        for name, bar in bars.items()
        if (measured[group][name] > bar if name == "fpr" else measured[group][name] < bar)
    }
    assert not misses, f"(measured, bar, paper) of each miss: {misses}; all: {measured}"
