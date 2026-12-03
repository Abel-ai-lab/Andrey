"""Each method that reads environments, against the truth ``andrey.data`` gives for it.

One linear Gaussian model on 8 variables, 5 seeds, 5,000 rows per environment: GIES, IGSP, GnIES,
and UT-IGSP against :func:`~andrey.data.interventions.essential_graph`, CD-NOD against
:func:`~andrey.data.interventions.domain_cpdag`, FCI-JCI against
:func:`~andrey.data.interventions.domain_pag`, and J-PCMCI+ against
:attr:`~andrey.data.ContextSeries.graph`. FCI-JCI's truth is also the graph its engine returns
with d-separation in place of its tests.
"""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.core import ARROW, CIRCLE, NULL, TAIL, GraphStructure
from andrey.data.interventions import domain_cpdag, domain_pag, essential_graph, hard, soft
from andrey.metrics import shd
from tests.recovery.helpers.jci import oracle_fit

D, N, SEEDS = 8, 5000, range(5)
_INDEX_MARK = {"directed": TAIL, "partially_directed": CIRCLE, "bidirected": ARROW}


def _model(latents: int = 0) -> data.SCM:
    return data.SCM(
        graph=data.graphs.erdos_renyi(d=D + latents, avg_degree=2.0),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
        latents=latents,
    )


def _targets(seed: int) -> list[int]:
    return [int(j) for j in np.random.default_rng(seed).choice(D, size=3, replace=False)]


def _settings(seed: int, intervention):
    """An observational environment and three that each intervene on one variable."""
    envs = [{}, *({j: intervention} for j in _targets(seed))]
    return _model().sample(n=[N] * 4, seed=seed, envs=envs)


def _domains(seed: int, latents: int = 0):
    """An observational environment and one that shifts the mean of two variables."""
    a, b, _ = _targets(seed)
    envs = [{}, {a: soft(shift=2.0), b: soft(shift=2.0)}]
    return _model(latents).sample(n=[N] * 2, seed=seed, envs=envs)


def _errors(structure, truth) -> tuple[int, int]:
    """The SHD of a fit against its truth, and that of the graph without edges."""
    empty = GraphStructure.from_numpy(np.zeros_like(truth.to_numpy()), kind=truth.kind)
    return shd(structure, truth), shd(empty, truth)


def _gies(seed: int) -> tuple[int, int]:
    ds = _settings(seed, hard(2.0, sd=0.2))
    return _errors(andrey.gies(ds.data, ds.env, targets=ds.targets).structure, essential_graph(ds))


def _igsp(seed: int) -> tuple[int, int]:
    ds = _settings(seed, hard(2.0, sd=0.2))
    return _errors(andrey.igsp(ds.data, ds.env, targets=ds.targets).structure, essential_graph(ds))


def _gnies(seed: int) -> tuple[int, int]:
    ds = _settings(seed, soft(noise_scale=3.0))
    truth = essential_graph(ds, family="singletons")
    return _errors(andrey.gnies(ds.data, ds.env).structure, truth)


def _ut_igsp(seed: int) -> tuple[int, int]:
    ds = _settings(seed, soft(shift=2.0))
    out = andrey.ut_igsp(ds.data, ds.env, targets={0: []})
    return _errors(out.structure, essential_graph(ds))


def _cdnod(seed: int) -> tuple[int, int]:
    ds = _domains(seed)
    return _errors(andrey.cdnod(ds.data, ds.env).structure, domain_cpdag(ds))


def _fci_jci(seed: int, confounded_index: bool = True) -> tuple[int, int]:
    ds = _domains(seed, latents=1)
    out = andrey.fci_jci(ds.data, ds.env, confounded_index=confounded_index)
    return _errors(out.structure, domain_pag(ds, confounded_index=confounded_index))


def _fci_jci_randomized(seed: int) -> tuple[int, int]:
    return _fci_jci(seed, confounded_index=False)


#: Each fit's SHD against its truth on the seeds 0 to 4, as recorded. GIES, IGSP, GnIES, and
#: UT-IGSP equal it on 4 or 5 seeds. CD-NOD differs by one edge on two seeds, where the partial
#: correlation of a true edge, or of the index and a changed variable, given a set with a common
#: effect is near zero (0.001 and 0.011 at 10,000 rows). FCI-JCI differs on every seed, by an SHD
#: of 1 to 9, as FCI on the observational rows differs from the PAG of the true graph on three of
#: them. These are errors of the tests on 10,000 rows, not of the truth, which FCI-JCI returns
#: under d-separation (below).
RECORDED = {
    _gies: (0, 0, 0, 0, 0),
    _igsp: (0, 0, 0, 0, 3),
    _gnies: (0, 0, 0, 0, 0),
    _ut_igsp: (0, 0, 0, 0, 6),
    _cdnod: (1, 0, 0, 0, 1),
    _fci_jci: (3, 1, 9, 5, 1),
    _fci_jci_randomized: (3, 1, 9, 5, 1),
}


@pytest.mark.parametrize("fit", list(RECORDED), ids=lambda fit: fit.__name__.strip("_"))
def test_the_method_is_as_close_to_its_truth_as_recorded(fit):
    for seed, recorded in zip(SEEDS, RECORDED[fit], strict=True):
        found, empty = fit(seed)
        assert found <= recorded + 1
        assert found < empty


def _with_index(pag, index_edges: list) -> np.ndarray:
    """The marks over the data variables and the index, from a fit's PAG and its index edges."""
    d = pag.n_nodes
    marks = np.zeros((d + 1, d + 1), dtype=np.int8)
    marks[:d, :d] = pag.to_numpy()
    for j, kind in index_edges:
        marks[j, d], marks[d, j] = ARROW, _INDEX_MARK[kind]
    return marks


@pytest.mark.parametrize("confounded_index", [True, False])
def test_the_domain_pag_is_what_fci_jci_returns_under_d_separation(confounded_index, monkeypatch):
    """Over 20 models with zero to two hidden variables, and one or two environments that
    intervene on random variables, the engine with a d-separation oracle returns the truth."""
    for seed in range(20):
        rng = np.random.default_rng([seed, 37])
        d, latents = int(rng.integers(4, 8)), seed % 3
        scm = data.SCM(
            graph=data.graphs.erdos_renyi(d=d + latents, avg_degree=2.5),
            functional=data.functional.linear(),
            noise=data.noise.gaussian(),
            latents=latents,
        )
        envs: list[dict] = [{}]
        for _ in range(1 + seed % 2):
            chosen = rng.choice(d, size=int(rng.integers(1, 3)), replace=False)
            envs.append({int(j): soft(shift=1.0) for j in chosen})
        ds = scm.sample(n=2, seed=seed, envs=envs)
        marks = ds.graph.to_numpy()
        # Nodes 0..d-1 are the data variables, d the index, and the hidden variables follow.
        dag = nx.DiGraph()
        dag.add_nodes_from(range(d + 1 + latents))
        for cause, effect in np.argwhere((marks == TAIL) & (marks.T == ARROW)):
            dag.add_edge(*(int(v) + (v >= d) for v in (cause, effect)))
        dag.add_edges_from((d, j) for targets in ds.targets.values() for j in targets)
        found = _with_index(*oracle_fit(dag, d, monkeypatch, confounded_index=confounded_index))
        truth = domain_pag(ds, confounded_index=confounded_index, index=True).to_numpy()
        assert np.array_equal(found, truth), seed
        assert (truth != NULL).any()


def test_jpcmciplus_recovers_the_links_of_the_context_series_graph():
    """The setting of ``test_jpcmciplus.py``: the links of ``series.graph``, a lag-0 link by its
    adjacency, with recall and precision of at least 0.9 over five seeds."""
    hits = misses = extras = 0
    for seed in SEEDS:
        series = data.sample_context_series(n_datasets=10, n_steps=100, seed=seed)
        out = andrey.jpcmciplus(
            list(series.datasets),
            time_contexts=list(series.time_contexts),
            space_contexts=list(series.space_contexts),
            tau_max=2,
            alpha=0.05,
        )
        truth, found = series.graph, out.structure
        for lag in sorted(set(truth.lags) | set(found.lags)):
            # A lag-0 link is an adjacency, one per pair; a later one an arrowhead at its effect.
            pair = [
                (
                    np.triu(s.lag(lag).to_numpy() != NULL)
                    if lag == 0
                    else s.lag(lag).to_numpy() == ARROW
                )
                if lag in s.lags
                else np.zeros((5, 5), dtype=bool)
                for s in (truth, found)
            ]
            hits += int((pair[0] & pair[1]).sum())
            misses += int((pair[0] & ~pair[1]).sum())
            extras += int((~pair[0] & pair[1]).sum())
    assert hits / (hits + misses) >= 0.9
    assert hits / (hits + extras) >= 0.9
