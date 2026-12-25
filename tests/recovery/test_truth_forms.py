"""Each method that reads environments, against the truth ``andrey.data`` gives for it.

GIES, IGSP, GnIES, and UT-IGSP against :func:`~andrey.data.interventions.essential_graph`, CD-NOD
against :func:`~andrey.data.interventions.domain_cpdag`, FCI-JCI against
:func:`~andrey.data.interventions.domain_pag`, and J-PCMCI+ against
:attr:`~andrey.data.ContextSeries.graph`.

CD-NOD and FCI-JCI are checked twice. With d-separation in place of their tests, each returns
its truth exactly. On data, each runs in a setting modeled on its paper's simulations: CD-NOD
is held to the F1 score of its skeleton with the kernel test, and of the changing variables with
the conditional Gaussian test (Huang et al. 2020, Section 8.1.1), and FCI-JCI, at the 500 rows per
context of Mooij et al. (2020, Sections 5.2 to 5.4), to being closer to its truth than the empty
graph.

References
----------
Huang, B., Zhang, K., Zhang, J., Ramsey, J., Sanchez-Romero, R., Glymour, C., and Scholkopf, B.
(2020). Causal discovery from heterogeneous/nonstationary data. JMLR 21(89), 1-53.

Mooij, J. M., Magliacane, S., and Claassen, T. (2020). Joint causal inference from multiple
contexts. JMLR 21(99), 1-108.
"""

from __future__ import annotations

import gc

import networkx as nx
import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.constraint.cdnod import cdnod as cdnod_engine
from andrey.constraint.fci_jci import fci_jci as fci_jci_engine
from andrey.core import ARROW, CIRCLE, NULL, TAIL, GraphStructure, ci
from andrey.data.interventions import domain_cpdag, domain_pag, essential_graph, hard, soft
from andrey.data.latent import DSepOracle
from andrey.data.qa import FaithfulnessScreen, faithfulness_margin
from andrey.metrics import shd

D, N, SEEDS = 8, 5000, range(5)
_INDEX_MARK = {"directed": TAIL, "partially_directed": CIRCLE, "bidirected": ARROW}
#: The seeds of the paper settings, and the name the d-separation oracle is registered under.
PAPER_SEEDS, ORACLE = range(20), "truth_forms_oracle"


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


#: The fits whose truth is an essential graph equal it on at least 4 of the 5 datasets.
EXACT = (_gies, _igsp, _gnies, _ut_igsp)
FITS = (*EXACT, _cdnod, _fci_jci, _fci_jci_randomized)


@pytest.mark.parametrize("fit", FITS, ids=lambda fit: fit.__name__.strip("_"))
def test_the_method_is_closer_to_its_truth_than_the_empty_graph(fit):
    errors = [fit(seed) for seed in SEEDS]
    assert all(found < empty for found, empty in errors)
    if fit in EXACT:
        assert sum(found == 0 for found, _ in errors) >= 4


def _screened(seed: int, generate) -> data.CausalDataset:
    """The first of 20 datasets generated for ``seed`` whose observational rows pass the
    faithfulness screen.

    Attempt ``a`` generates data with the seed ``1000 * seed + a``. The screen is
    :class:`~andrey.data.qa.FaithfulnessScreen` with its defaults, on the rows of environment 0:
    every true edge between observed columns has a correlation of at least 0.05 in size. An
    attempt whose graph has too few nodes to hide is skipped.
    """
    screen = FaithfulnessScreen()
    for attempt in range(screen.max_attempts):
        rng = np.random.default_rng([seed, attempt, 81])
        try:
            ds = generate(1000 * seed + attempt, rng)
        except ValueError as error:
            if "cannot hide" not in str(error):
                raise
            continue
        edges = ds.params.edges
        observed = edges[(edges < ds.data.shape[1]).all(axis=1)]
        if screen.accepts(faithfulness_margin(ds.data[ds.env == 0], observed)):
            return ds
    raise RuntimeError(f"no dataset generated for seed {seed} passes the faithfulness screen")


def _changing_modules(seed: int, rng: np.random.Generator) -> data.CausalDataset:
    """Heterogeneous data after Section 8.1.1 of Huang et al. (2020).

    Six variables with edge probability 0.3, and 15 domains of 100 rows. Four to six variables
    change: in every domain after the first, each samples the strengths of its causes anew from
    ``U(0.5, 2.5)`` and a noise variance from ``U(1, 3)``.
    """
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=6, avg_degree=1.5),
        functional=data.functional.linear(weight_range=(0.5, 2.5), positive=True),
        noise=data.noise.gaussian(),
    )
    changing = rng.choice(6, size=int(rng.choice([4, 5, 6])), replace=False)
    envs: list[dict] = [{}]
    for _ in range(14):
        scales = np.sqrt(rng.uniform(1.0, 3.0, size=changing.size))
        envs.append(
            {
                int(j): soft(weights="new", noise_scale=float(scale))
                for j, scale in zip(changing, scales, strict=True)
            }
        )
    return scm.sample(n=[100] * 15, seed=seed, envs=envs)


def _shifted_context(seed: int, _rng: np.random.Generator) -> data.CausalDataset:
    """Two contexts of the small models of Mooij et al. (2020, Sections 5.2 and 5.4).

    ``andrey.data.sample_contexts`` with four variables, edge and confounder probabilities 0.5,
    one context variable that shifts its target, and 500 rows per context.
    """
    return data.sample_contexts(4, 1, seed=seed)


def _index_dag(ds: data.CausalDataset) -> nx.DiGraph:
    """The true DAG with the index as a cause of every target.

    Nodes ``0..d-1`` are the data columns, ``d`` is the index, and the hidden variables follow.
    """
    d = ds.data.shape[1]
    marks = ds.graph.to_numpy()
    dag = nx.DiGraph()
    dag.add_nodes_from(range(marks.shape[0] + 1))
    for cause, effect in np.argwhere((marks == TAIL) & (marks.T == ARROW)):
        dag.add_edge(*(int(v) + (v >= d) for v in (cause, effect)))
    dag.add_edges_from((d, j) for targets in ds.targets.values() for j in targets)
    return dag


def _oracle_cdnod(ds: data.CausalDataset, monkeypatch) -> GraphStructure:
    """CD-NOD over the dataset's columns and index, with d-separation in place of its tests."""
    dag = _index_dag(ds)
    monkeypatch.setitem(ci._CI_REGISTRY, ORACLE, lambda _data, **_: DSepOracle(dag))
    placeholder = np.zeros((2, ds.data.shape[1]))
    return cdnod_engine(placeholder, np.array([0.0, 1.0]), indep_test=ORACLE)


def _oracle_fci_jci(ds: data.CausalDataset, monkeypatch, confounded_index: bool) -> np.ndarray:
    """FCI-JCI's marks over the columns and the index, with d-separation in place of its tests."""
    dag, d = _index_dag(ds), ds.data.shape[1]
    monkeypatch.setitem(ci._CI_REGISTRY, ORACLE, lambda _data, **_: DSepOracle(dag))
    pag, index_edges = fci_jci_engine(
        np.zeros((2, d)),
        np.array([0.0, 1.0]),
        indep_test=ORACLE,
        possible_dsep="fast",
        confounded_index=confounded_index,
    )
    marks = np.zeros((d + 1, d + 1), dtype=np.int8)
    marks[:d, :d] = pag.to_numpy()
    for j, kind in index_edges:
        marks[j, d], marks[d, j] = ARROW, _INDEX_MARK[kind]
    return marks


def _first_run_datasets():
    return [_domains(seed) for seed in SEEDS]


def _paper_datasets(generate):
    return [_screened(seed, generate) for seed in PAPER_SEEDS]


def test_cdnod_under_d_separation_returns_the_domain_cpdag(monkeypatch):
    """On the 8-variable datasets and on the datasets of the paper's setting, exactly."""
    for ds in (*_first_run_datasets(), *_paper_datasets(_changing_modules)):
        found = _oracle_cdnod(ds, monkeypatch).to_numpy()
        assert np.array_equal(found, domain_cpdag(ds).to_numpy())


@pytest.mark.parametrize("confounded_index", [True, False])
def test_fci_jci_under_d_separation_returns_the_domain_pag(confounded_index, monkeypatch):
    """On the 8-variable datasets with one hidden variable and on the datasets adapted from the
    paper's setting, exactly, the index's edges included."""
    datasets = [_domains(seed, latents=1) for seed in SEEDS]
    for ds in (*datasets, *_paper_datasets(_shifted_context)):
        found = _oracle_fci_jci(ds, monkeypatch, confounded_index)
        truth = domain_pag(ds, confounded_index=confounded_index, index=True).to_numpy()
        assert np.array_equal(found, truth)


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
        found = _oracle_fci_jci(ds, monkeypatch, confounded_index)
        truth = domain_pag(ds, confounded_index=confounded_index, index=True).to_numpy()
        assert np.array_equal(found, truth), seed
        assert (truth != NULL).any()


def skeleton_counts(found: GraphStructure, truth: GraphStructure) -> tuple[int, int, int]:
    """The adjacencies in both graphs, only in ``found``, and only in ``truth``."""
    a, b = (np.triu(g.to_numpy() != NULL, 1) for g in (found, truth))
    return int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())


@pytest.mark.release
def test_cdnod_recovers_the_skeleton_as_in_its_paper(record_property):
    """With the kernel test the paper uses, the F1 score of the skeleton over 20 generated datasets
    is at least 0.85; Figure 8 of the paper shows about 0.88 at 1,500 rows.

    The detection of the changing variables is recorded, not held to a bar: the authors' code
    does not reach the paper's Table 2 on these generated datasets either, as it misses most changes
    of the noise variance alone.
    """
    hits = extras = misses = found_total = empty_total = 0
    detected = {True: 0, False: 0}
    changed = {True: 0, False: 0}
    false_detections = 0
    for ds in _paper_datasets(_changing_modules):
        truth = domain_cpdag(ds)
        out = andrey.cdnod(ds.data, ds.env, indep_test="kci", seed=0)
        structure = out.structure
        targets = {int(j) for chosen in ds.targets.values() for j in chosen}
        effects = {int(effect) for _, effect in ds.params.edges}
        flagged = {int(j) for j in out.metadata["changing_variables"]}
        for j in targets:
            changed[j in effects] += 1
            detected[j in effects] += j in flagged
        false_detections += len(flagged - targets)
        counts = skeleton_counts(structure, truth)
        hits, extras, misses = hits + counts[0], extras + counts[1], misses + counts[2]
        found, empty = _errors(structure, truth)
        found_total, empty_total = found_total + found, empty_total + empty
        # A fit's kernel matrices, about 1 GB, stay in reference cycles until a collection.
        gc.collect()
    true_detections = sum(detected.values())
    detection = 2 * true_detections / (true_detections + false_detections + sum(changed.values()))
    record_property("detection_f1", round(detection, 3))
    record_property("detected_without_causes", f"{detected[False]} of {changed[False]}")
    record_property("detected_with_causes", f"{detected[True]} of {changed[True]}")
    assert 2 * hits / (2 * hits + extras + misses) >= 0.85
    assert found_total < empty_total


def test_cdnod_with_the_conditional_gaussian_test_detects_the_changes_of_its_paper():
    """Over the same 20 datasets, whose effects are linear and noise Gaussian, the F1 score of the
    changing variables is at least 0.96, the value of the paper's Table 2, and most changes of a
    noise variance alone are found."""
    found = false = without_causes = found_without_causes = changed = 0
    for ds in _paper_datasets(_changing_modules):
        out = andrey.cdnod(ds.data, ds.env, indep_test="cond_gauss")
        targets = {int(j) for chosen in ds.targets.values() for j in chosen}
        only_variance = targets - {int(effect) for _, effect in ds.params.edges}
        flagged = {int(j) for j in out.metadata["changing_variables"]}
        changed += len(targets)
        found += len(flagged & targets)
        false += len(flagged - targets)
        without_causes += len(only_variance)
        found_without_causes += len(flagged & only_variance)
    assert 2 * found / (found + false + changed) >= 0.96
    assert found_without_causes > without_causes / 2


def test_fci_jci_is_closer_to_its_truth_than_the_empty_graph_in_its_papers_setting():
    """Over 20 generated datasets of 500 rows per context, for both settings of the index."""
    for confounded_index in (True, False):
        found_total = empty_total = 0
        for ds in _paper_datasets(_shifted_context):
            structure = andrey.fci_jci(ds.data, ds.env, confounded_index=confounded_index).structure
            truth = domain_pag(ds, confounded_index=confounded_index)
            found, empty = _errors(structure, truth)
            found_total, empty_total = found_total + found, empty_total + empty
        assert found_total < empty_total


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
