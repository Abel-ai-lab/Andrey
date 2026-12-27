"""Check method coverage, baselines, rejection controls, and dataset settings."""

from __future__ import annotations

import copy
import gzip
import importlib
from pathlib import Path

import numpy as np
import pytest

from andrey import GraphStructure, data
from andrey.core import LATENT
from andrey.data import real
from andrey.data.sortability import causal_depth, index_correlation
from qa import datasets as qd
from qa import quality_gate as qg

pytestmark = pytest.mark.usefixtures("offline_datasets")


def test_every_cell_has_a_baseline_and_every_method_a_tolerance() -> None:
    ledger = qg.recorded()
    assert set(ledger["tolerances"]) == set(qg.CHECKS)
    assert all(t["median_shd"] >= 1 and t["reason"] for t in ledger["tolerances"].values())
    assert {m: set(ledger["baselines"][m]) for m in qg.CHECKS} == {
        m: set(qg.CHECKS[m].datasets) for m in qg.CHECKS
    }


def empty_answer(generated: qd.Dataset, target: qg.Target) -> object:
    return qg.empty_estimate(generated, target)


def shifted_truth(generated: qd.Dataset, target: qg.Target) -> object:
    """The true graph with each variable moved one column: an off-by-one in column handling. A
    measurement model moves its indicators and keeps its latents last; learned targets move to
    the next variable."""
    if target == "targets":
        p = generated.truth.n_nodes
        return [sorted((v + 1) % p for v in t) for t in generated.targets]
    if target in qg.SERIES_TARGETS:
        return shifted_series_truth(generated.truth, target)
    truth = qg.target_truth(generated.truth, target)
    marks = truth.to_numpy()
    shift = np.arange(len(marks))
    types = None if target != "clusters" else np.asarray(truth.node_types)
    observed = shift if types is None else np.flatnonzero(types != LATENT)
    shift[observed] = np.roll(observed, 1)
    return GraphStructure.from_numpy(marks[np.ix_(shift, shift)], kind=truth.kind, node_types=types)


def shifted_series_truth(truth: object, target: qg.Target) -> object:
    """A time-series truth with each variable moved one place, over the observed variables.

    A coefficient stack swaps its same-step and lag-1 blocks instead, an off-by-one in the lag: its
    regimes' graphs can be dense, and moving every variable of a complete graph changes nothing.
    The links of each regime move one lag too: a regime of one model keeps a link on each variable
    only, so moving the variables would leave its graph as it was.
    """
    if target == "regimes":
        return qg.RegimeSeries(truth.path, np.roll(truth.graphs, 1, axis=1))
    if target == "lagged":
        links = qg.links_from_temporal(truth)
        return qg.temporal_from_links(np.roll(links, 1, axis=(1, 2)))
    if target == "window":
        n = truth.n_nodes - truth.latents
        return qg.WindowGraph(np.roll(truth.marks[:, :n, :n], 1, axis=(1, 2)), lag0="cpdag")
    if target == "window_edges":
        return qg.WindowGraph(np.roll(truth.marks, 1, axis=(1, 2)), lag0="dag")
    if target == "cross_links":
        blocks = truth.stack[[1, 0, 2]] if truth.kind == "varma" else truth.stack[:, ::-1]
        return qg.CoefficientStack(blocks, kind=truth.kind)
    return np.roll(truth, 1, axis=(1, 2))


@pytest.mark.parametrize("method", sorted(qg.CHECKS))
def test_gate_rejects_the_empty_graph(method: str) -> None:
    target = qg.CHECKS[method].target
    for dataset in qg.CHECKS[method].datasets:
        result = qg.evaluate(method, dataset, fit=lambda generated: empty_answer(generated, target))
        assert any("empty graph" in f for f in result.failures), f"{method} on {dataset}"


@pytest.mark.parametrize("method", sorted(qg.CHECKS))
def test_gate_rejects_a_broken_result(method: str) -> None:
    target = qg.CHECKS[method].target
    for dataset in qg.CHECKS[method].datasets:
        result = qg.evaluate(
            method, dataset, fit=lambda generated: shifted_truth(generated, target)
        )
        assert not result.passed, f"{method} on {dataset} accepted SHD {result.shd}"


def test_a_fit_that_edits_its_dataset_does_not_change_the_empty_estimate(monkeypatch) -> None:
    cell = qg.CHECKS["UT-IGSP targets"].datasets[0]
    records = [copy.deepcopy(record) for record in qg.load_dataset(cell)]
    empty = [qg.target_errors(qg.empty_estimate(r, "targets"), r.targets) for r in records]
    monkeypatch.setattr(qg, "load_dataset", lambda _: records)

    def fit(record: qd.Dataset) -> object:
        record.data[:, record.truth.n_nodes + 1 :] = 0  # the settings after the first
        return record.targets

    assert qg.evaluate("UT-IGSP targets", cell, fit=fit).empty_shd == empty


def test_tolerance_is_two_sided() -> None:
    def cell(median: int) -> qg.CellResult:
        return qg.CellResult("PC", "x", shd=[median], empty_shd=[20], baseline=5, tolerance=1)

    assert cell(4).passed and cell(6).passed
    assert not cell(3).passed and not cell(7).passed
    assert qg.CellResult("PC", "x", shd=[5], empty_shd=[5], baseline=5, tolerance=1).failures


def test_the_slowest_cells_are_cells_of_the_gate_and_start_first() -> None:
    every = qg.cells()
    assert len(set(qg.SLOWEST_FIRST)) == len(qg.SLOWEST_FIRST)
    assert set(qg.SLOWEST_FIRST) <= set(every)
    order = qg.start_order(every)
    assert sorted(order) == list(range(len(every)))
    started = [every[i] for i in order]
    assert started[: len(qg.SLOWEST_FIRST)] == list(qg.SLOWEST_FIRST)
    rest = [cell for cell in every if cell not in qg.SLOWEST_FIRST]
    assert started[len(qg.SLOWEST_FIRST) :] == rest


def test_several_jobs_return_the_same_results_in_the_same_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    todo = [("PC", "asia_gauss"), ("GES", "asia_gauss"), ("PC", "linear_gauss_er_d20")]
    # The last cell starts first, so the results arrive out of order and are held back.
    monkeypatch.setattr(qg, "SLOWEST_FIRST", (todo[2],))
    assert qg.start_order(todo) == [2, 0, 1]

    def rows(jobs: int) -> list[tuple]:
        return [
            (r.method, r.dataset, r.shd, r.empty_shd, r.baseline, r.tolerance)
            for r in qg.run_cells(todo, jobs)
        ]

    parallel = rows(2)
    assert parallel == rows(1)
    assert [row[:2] for row in parallel] == todo


def test_regimes_match_the_benchmark_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate generates data for each regime with the arguments the published benchmarks used."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    bench = importlib.import_module("andrey_bench.datasets")
    for regime in qd.REGIMES:
        harness = qd.BENCHMARK_REGIME.get(regime, regime)
        topology, functional, noise, standardize = bench.REGIMES[harness]
        for d, n in qg.sizes(regime):
            key = bench.DatasetKey(
                topology=topology,
                functional=functional,
                noise=noise,
                density=bench.CANONICAL_DENSITY,
                d=d,
                n=n,
                seed=3,
                standardize=standardize,
                latents=bench.latents_for(harness, d),
            )
            assert qd.regime_kwargs(regime, d, n, 3) == bench.generation_kwargs(key)


def test_model_regimes_match_the_benchmark_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate generates data for CD-NOD's, MultiGroupDirectLiNGAM's, and GIN's regimes as the
    harness does."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    bench = importlib.import_module("andrey_bench.datasets")
    for regime, (model, noise) in qd.MODEL_REGIMES.items():
        topology, functional, bench_noise, standardize = bench.REGIMES[regime]
        assert (functional, bench_noise) == (model, noise)
        d, n = qg.MODEL_SIZES[regime][0]
        spec = qd.regime_models.MODELS[model]
        key = bench.DatasetKey(
            topology=topology,
            functional=functional,
            noise=noise,
            density=getattr(spec, "indicators", bench.CANONICAL_DENSITY),
            d=d,
            n=n,
            seed=3,
            standardize=standardize,
            latents=bench.latents_for(regime, d),
        )
        data, marks, kind, _ = bench.generate_one(key)
        generated = qd.model_datasets(regime, d, n)[3]
        assert np.array_equal(generated.data, data) and np.array_equal(
            generated.truth.to_numpy(), marks
        )
        assert generated.truth.kind == kind


def test_pairs_match_the_benchmark_drivers(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate generates each cause-effect pair with the arguments its benchmark driver used."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    bench = importlib.import_module("andrey_bench.datasets")
    drivers = {"anm_pair": "anm_pairs", "pnl_pair": "pnl_pairs"}
    assert {*drivers, "lsnm_pair"} == set(qd.PAIRS)
    for regime, driver in drivers.items():
        module = importlib.import_module(driver)
        assert module.REGIME == regime
        for key in module.pair_keys([qg.PAIR_N], 3):
            assert qd.pair_kwargs(regime, qg.PAIR_N, key.seed) == bench.generation_kwargs(key)
    loci = importlib.import_module("loci_pairs")
    for key in loci.regime_keys("lsnm_pair", qg.PAIR_N, 3):
        assert qd.pair_kwargs("lsnm_pair", qg.PAIR_N, key.seed) == bench.generation_kwargs(key)


@pytest.mark.parametrize("cell", sorted(qg.WEAK_EDGE_CELLS))
def test_weak_edge_cells_are_settings_of_the_ages_driver(cell: str) -> None:
    """AGES's cells are settings of its benchmark driver at one of its sample sizes, each dataset
    with its true DAG, which has weak edges."""
    qs, qw, n = qg.WEAK_EDGE_CELLS[cell]
    assert (qs, qw) in qd.ages_cpu.CELLS and n in qd.ages_cpu.ROWS and qw > 0
    assert cell == f"ages_paper_qs{qs}_qw{qw}_n{n}"
    for seed, generated in zip(qd.SEEDS, qd.load_dataset(cell), strict=True):
        x, dag = qd.ages_cpu.sample(qs, qw, n, seed)
        assert generated.truth.kind == "dag" and np.array_equal(generated.truth.to_numpy(), dag)
        assert np.array_equal(generated.data, x) and x.shape == (n, qd.ages_cpu.D)


@pytest.mark.parametrize("cell", sorted(qd.ORDER_CELLS))
def test_order_cells_are_the_papers_simulation_at_the_drivers_size(cell: str) -> None:
    """SCORE's and NoGAM's cells are regimes of their benchmark driver, with data generated with
    z-scored columns, 1,000 rows, and ``d`` edges (``er1``) or ``4 d`` (``er4``)."""
    regime, d, density = qd.ORDER_CELLS[cell]
    assert regime in qd.stein_cpu.REGIMES
    assert regime.endswith("_standardized")
    assert cell == f"{regime}_d{d}_{density}"
    edges = d * qd.stein_cpu.DENSITIES[density] / 2
    for generated in qd.load_dataset(cell):
        assert generated.data.shape == (qd.stein_cpu.ROWS, d)
        assert np.allclose(generated.data.mean(axis=0), 0, atol=1e-9)
        assert np.allclose(generated.data.std(axis=0), 1)
        assert len(generated.truth.oriented_edges()) == edges


def test_time_series_match_the_benchmark_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gate's time-series regimes are the harness's, and its Granger datasets its driver's."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    bench = importlib.import_module("andrey_bench.datasets")
    for regime, model in qd.SERIES_MODELS.items():
        assert bench.REGIMES[regime][1] == model
    assert bench.REGIMES["longitudinal_lingam_paper"][1] == qd.PANEL_MODEL
    driver = importlib.import_module("granger_var")
    assert (driver.LAGS, driver.LAG_DEGREE) == (qg.GRANGER_LAGS, qd.GRANGER_LAG_DEGREE)
    d, n = qg.GRANGER_SIZES[0]
    generated = qd.granger_datasets(d, n)[3]
    data, truth = driver.sample(d, n, 3)
    assert np.array_equal(generated.data, data) and np.array_equal(generated.truth, truth)


def test_regime_series_are_the_agreement_harness_models_and_matched_by_their_best_regimes() -> None:
    """Each cell generates data from one model of the agreement harness; a fit that names the
    regimes the other way round, or in a different order, makes the errors of the right one."""
    for name, model in qg.REGIME_SERIES_MODELS.items():
        generated = qd.load_dataset(f"rpcmci_paper_{name}_n{qg.REGIME_SERIES_STEPS}")[3]
        series, path = qd.rpcmci_agreement.simulate(model, qg.REGIME_SERIES_STEPS, 3)
        assert np.array_equal(generated.data, series) and np.array_equal(generated.truth.path, path)
        assert generated.truth.graphs.shape == (2, qg.REGIME_TAU_MAX, 2, 2)
        swapped = qg.RegimeSeries(1 - generated.truth.path, generated.truth.graphs[::-1])
        assert qg.regime_error(swapped, generated.truth) == 0
        assert qg.regime_error(qg.empty_estimate(generated, "regimes"), generated.truth) == int(
            generated.truth.graphs.sum()
        )


def test_the_projection_holds_the_edges_and_pairs_the_benchmarks_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The gate's latent projection has the benchmark scorer's edges and confounded pairs."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    scoring = importlib.import_module("andrey_bench.scoring")
    found = 0
    for d, n in qg.sizes("latent_lingam_er"):
        for seed in range(5):
            truth = qd.data.sample_scm(**qd.regime_kwargs("latent_lingam_er", d, n, seed)).graph
            edges = qg.projection(truth).oriented_edges()
            pairs = scoring.true_confounded_pairs(truth, "hidden_cause")
            projected = {
                e for e in scoring.projected_directed(truth) if tuple(sorted(e)) not in pairs
            }
            assert {(i, j) for i, j, kind in edges if kind == "directed"} == projected
            assert {(i, j) for i, j, kind in edges if kind == "bidirected"} == pairs
            assert {kind for _, _, kind in edges} <= {"directed", "bidirected"}
            found += len(pairs)
    assert found, "no generated dataset has a confounded pair, so the check above tests nothing"


def test_the_gates_asia_is_bnlearns():
    """The gate keeps its own arc order, which fixes each run's weights; the arcs are bnlearn's."""
    bif = Path(__file__).resolve().parents[1] / "unit" / "fixtures" / "asia.bif.gz"
    nodes, arcs = real.read_bif(gzip.decompress(bif.read_bytes()).decode("utf-8"))
    assert nodes == qd.ASIA_NODES and set(arcs) == set(qd.ASIA_ARCS) and len(arcs) == 8
    assert len(set(qd.ASIA_ARCS)) == len(qd.ASIA_ARCS)


#: Seeds of the column-order checks, in place of the gate's ten; the bound is four standard
#: deviations of the mean correlation over them.
_ORDER_SEEDS = range(200)


@pytest.mark.parametrize("n", [2000, 2001, 2002, 2003])
def test_mixed_environments_keep_every_row(n) -> None:
    """The three environments hold the ``n`` rows asked for, also where ``n`` does not split into a
    half and two quarters."""
    (generated,) = qd.mixed_target_datasets(20, n, seeds=range(1))
    x, _ = qd.mixed_unstack(generated.data)
    _, env, targets = qd.known_target_unstack(x)
    assert np.bincount(env).tolist() == [n - 2 * (n // 4), n // 4, n // 4]
    assert len(env) == n
    assert [len(t) for t in targets] == [2, 2]


def _correlations(datasets, by_depth: bool = False) -> tuple[float, float]:
    """The mean rank correlation of column index and causal depth over ``datasets``, and its bound.

    Under a uniform column order the correlation on ``k`` columns has mean 0 and variance
    ``1 / (k - 1)``. ``by_depth`` sorts each dataset's columns by causal depth first: an order that
    follows the graph, the positive control where the column order is already random.
    """
    rhos, ks = [], []
    for dataset in datasets:
        truth, k = dataset.truth, dataset.data.shape[1]
        edges = np.array([e[:2] for e in truth.oriented_edges(index=True)], dtype=np.int64)
        edges = edges.reshape(-1, 2)
        if by_depth:
            depth = causal_depth(edges, truth.n_nodes)
            column = np.arange(truth.n_nodes)
            column[:k] = np.argsort(np.argsort(depth[:k], kind="stable"), kind="stable")
            edges = column[edges]
        rho = index_correlation(edges, truth.n_nodes, n_observed=k)
        if np.isfinite(rho):
            rhos.append(rho)
            ks.append(k)
    return float(np.mean(rhos)), 4 * float(np.sqrt(np.sum(1 / (np.array(ks) - 1)))) / len(ks)


def _regime_datasets(regime: str) -> list:
    """The gate's datasets of ``regime`` at its smaller size, skipping a seed that hides too
    many."""
    d = qg.sizes(regime)[0][0]
    out = []
    for seed in _ORDER_SEEDS:
        try:
            ds = data.sample_scm(**{**qd.regime_kwargs(regime, d, 5, seed), "n": 5})
        except ValueError as err:  # fewer nodes with two children than nodes to hide
            assert "cannot hide" in str(err)
            continue
        out.append(qd.Dataset(ds.data, ds.graph))
    return out


@pytest.mark.parametrize(
    "cell", [*qd.REGIMES, *qd.PAIRS, *qg.LINEAR_SEM_CELLS, *qg.WEAK_EDGE_CELLS, "asia"]
)
def test_the_gates_columns_say_nothing_of_the_causal_order(cell, monkeypatch) -> None:
    """The gate's regimes, pairs, NOTEARS cells, AGES cells, and ASIA list their columns in an order
    set by the seed.

    The control: ASIA's unshuffled columns, which follow its file; for the regimes and pairs, the
    same datasets sorted by causal depth, since a generated Erdos-Renyi graph already numbers its
    nodes at random. Sachs is measured data in its file's order, a correlation of -0.08 with the
    depth of its consensus network.
    """
    monkeypatch.setattr(qd, "SEEDS", _ORDER_SEEDS)
    monkeypatch.setattr(qd, "ASIA_N", 5)
    if cell == "asia":
        datasets = qd.asia_datasets("gaussian")
        scm = data.SCM(
            graph=data.graphs.FixedDAG(nodes=qd.ASIA_NODES, arcs=qd.ASIA_ARCS),
            functional=data.functional.linear(),
            noise=data.noise.gaussian(),
        )
        plain = [scm.sample(n=5, seed=s, shuffle=False, scale="raw") for s in _ORDER_SEEDS]
        control, _ = _correlations(qd.Dataset(ds.data, ds.graph) for ds in plain)
    else:
        if cell in qg.LINEAR_SEM_CELLS:
            datasets = qd.linear_sem_datasets(*qg.LINEAR_SEM_CELLS[cell])
        elif cell in qg.WEAK_EDGE_CELLS:
            datasets = qd.weak_edge_datasets(*qg.WEAK_EDGE_CELLS[cell])
        else:
            datasets = qd.pair_datasets(cell, 5) if cell in qd.PAIRS else _regime_datasets(cell)
        control, _ = _correlations(datasets, by_depth=True)
    mean, bound = _correlations(datasets)
    assert abs(mean) < bound
    assert abs(control) > bound
