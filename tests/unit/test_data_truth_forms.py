"""The graphs a method can identify from environments, checked against their definitions.

Each truth of :mod:`andrey.data.interventions` is compared with the union of an equivalence class
enumerated from the definition in its paper: every orientation of the true skeleton that is
acyclic, has the true v-structures, and meets the class's own condition. The enumeration shares no
code with the functions it checks.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import andrey.data as data
from andrey.core import ARROW, TAIL, TemporalStructure
from andrey.data.interventions import domain_cpdag, domain_pag, essential_graph, hard, soft

N_SEEDS = 150


def _model(seed: int) -> tuple[data.SCM, int, np.random.Generator]:
    """A linear Gaussian model on 3 to 5 columns, their number, and the random number generator
    used."""
    rng = np.random.default_rng([seed, 21])
    d = int(rng.integers(3, 6))
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=d, avg_degree=float(rng.uniform(1.0, 3.0))),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    return scm, d, rng


def _generate(seed: int, *, observational: bool | None = None):
    """A dataset of 3 to 5 columns under one to three environments with random targets, each
    column left alone in some environment; ``None`` when the generated data have no such family."""
    scm, d, rng = _model(seed)
    with_observational = bool(rng.random() < 0.5) if observational is None else observational
    envs: list[dict] = [{}] if with_observational else []
    for _ in range(int(rng.integers(1, 4))):
        size = int(rng.integers(1, d))
        envs.append({int(j): hard(0.0, sd=1.0) for j in rng.choice(d, size=size, replace=False)})
    if set.intersection(*(set(env) for env in envs)):
        return None
    return scm.sample(n=2, seed=seed, envs=envs)


def _datasets(**kwargs) -> list:
    found = [ds for ds in (_generate(seed, **kwargs) for seed in range(N_SEEDS)) if ds is not None]
    assert len(found) >= N_SEEDS // 3
    return found


def _parents(graph) -> np.ndarray:
    """``parents[i, j]`` is True for the edge ``i -> j``."""
    marks = graph.to_numpy()
    return (marks == TAIL) & (marks.T == ARROW)


def _acyclic(parents: np.ndarray) -> bool:
    reach = parents.copy()
    for _ in range(len(parents)):
        reach = reach | (reach.astype(np.int64) @ parents.astype(np.int64) > 0)
    return not reach.diagonal().any()


def _v_structures(parents: np.ndarray) -> set[tuple[int, int, int]]:
    adjacent = parents | parents.T
    return {
        (a, c, b)
        for c in range(len(parents))
        for a, b in itertools.combinations(np.flatnonzero(parents[:, c]).tolist(), 2)
        if not adjacent[a, b]
    }


def _markov_equivalent(parents: np.ndarray) -> list[np.ndarray]:
    """Every DAG with the skeleton and the v-structures of ``parents``."""
    edges = np.argwhere(np.triu(parents | parents.T))
    members = []
    for flips in itertools.product((False, True), repeat=len(edges)):
        member = np.zeros_like(parents)
        for (a, b), flip in zip(edges, flips, strict=True):
            member[(b, a) if flip else (a, b)] = True
        if _acyclic(member) and _v_structures(member) == _v_structures(parents):
            members.append(member)
    return members


def _union(members: list[np.ndarray]) -> np.ndarray:
    """The marks of the union of ``members``: an edge is directed when every member agrees."""
    every, some = np.logical_and.reduce(members), np.logical_or.reduce(members)
    marks = np.zeros(every.shape, dtype=np.int8)
    marks[some | some.T] = TAIL
    marks[every.T] = ARROW
    return marks


def _cut_skeleton(parents: np.ndarray, targets: list[int]) -> np.ndarray:
    """The skeleton of the DAG with the edges into ``targets`` removed."""
    kept = parents.copy()
    kept[:, targets] = False
    return kept | kept.T


def test_the_environments_class_is_the_union_of_theorem_10():
    """Hauser and Buhlmann (2012), Theorem 10 (iv): the DAGs with the true skeleton and
    v-structures whose skeleton stays the true one after each environment cuts its targets."""
    for ds in _datasets():
        true = _parents(ds.graph)
        members = [
            m
            for m in _markov_equivalent(true)
            if all(
                np.array_equal(_cut_skeleton(m, t), _cut_skeleton(true, t))
                for t in ds.targets.values()
            )
        ]
        assert np.array_equal(essential_graph(ds).to_numpy(), _union(members))


def test_the_singletons_class_is_the_union_of_definition_2():
    """Gamella et al. (2022), Definition 2: the DAGs with the true skeleton and v-structures that
    give every target its true parents."""
    differ = 0
    for ds in _datasets():
        true = _parents(ds.graph)
        union = sorted({j for t in ds.targets.values() for j in t})
        members = [
            m for m in _markov_equivalent(true) if np.array_equal(m[:, union], true[:, union])
        ]
        found = essential_graph(ds, family="singletons").to_numpy()
        assert np.array_equal(found, _union(members))
        differ += not np.array_equal(found, essential_graph(ds).to_numpy())
    assert differ  # two adjacent targets of one environment: the classes are not the same


def test_the_domain_cpdag_is_the_union_of_the_graphs_with_the_index_a_source():
    """The DAGs over the columns and the index, Markov equivalent to the true DAG with the index
    into every changed column, in which the index is a cause of each neighbor."""
    for ds in _datasets():
        d = ds.data.shape[1]
        changed = sorted({j for t in ds.targets.values() for j in t})
        true = np.zeros((d + 1, d + 1), dtype=bool)
        true[:d, :d] = _parents(ds.graph)
        true[d, changed] = True
        members = [m[:d, :d] for m in _markov_equivalent(true) if not m[:, d].any()]
        assert np.array_equal(domain_cpdag(ds).to_numpy(), _union(members))


def test_the_domain_cpdag_is_the_essential_graph_of_one_environment_on_every_changed_column():
    """Yang et al. (2018), Theorem 3.9, for the settings ``{}`` and the changed columns."""
    for seed in range(40):
        ds = _generate(seed, observational=True)
        if ds is None:
            continue
        changed = sorted({j for t in ds.targets.values() for j in t})
        merged = _model(seed)[0].sample(
            n=2, seed=seed, envs=[{}, dict.fromkeys(changed, hard(0.0, sd=1.0))]
        )
        assert merged.graph == ds.graph
        assert domain_cpdag(ds) == domain_cpdag(merged) == essential_graph(merged)


def test_the_domain_pag_without_hidden_variables_keeps_what_the_domain_cpdag_directs():
    for ds in _datasets():
        cpdag = domain_cpdag(ds).to_numpy()
        for confounded in (True, False):
            pag = domain_pag(ds, confounded_index=confounded).to_numpy()
            assert np.array_equal(pag != 0, cpdag != 0)
            arrows = pag == ARROW
            assert np.array_equal(cpdag[arrows], pag[arrows])  # every arrowhead is a true one
        assert np.array_equal(pag == ARROW, cpdag == ARROW)  # index set from outside: all of them


def test_the_domain_pag_puts_the_index_last_with_an_edge_into_each_changed_column():
    for ds in _datasets():
        d = ds.data.shape[1]
        changed = sorted({j for t in ds.targets.values() for j in t})
        for confounded in (True, False):
            full = domain_pag(ds, confounded_index=confounded, index=True).to_numpy()
            assert full.shape == (d + 1, d + 1)
            plain = domain_pag(ds, confounded_index=confounded).to_numpy()
            assert np.array_equal(full[:d, :d], plain)
            assert np.flatnonzero(full[d]).tolist() == changed
            assert (full[changed, d] == ARROW).all()
            if not confounded:
                assert (full[d, changed] == TAIL).all()


def test_a_truth_is_a_function_of_the_generated_dataset_and_follows_its_columns():
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=7, avg_degree=2.0),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    envs = [{}, {2: soft(shift=1.0)}, {4: hard(1.0), 5: soft(noise_scale=2.0)}]
    forms = {
        "environments": essential_graph,
        "singletons": lambda ds: essential_graph(ds, family="singletons"),
        "cpdag": domain_cpdag,
        "pag": domain_pag,
        "pag with index": lambda ds: domain_pag(ds, confounded_index=False, index=True),
    }
    ds = scm.sample(n=[30, 20, 20], seed=3, envs=envs)
    again = scm.sample(n=[30, 20, 20], seed=3, envs=envs)
    order = np.asarray(ds.provenance["column_order"])
    assert not np.array_equal(order, np.arange(7))
    # Column ``j`` of the shuffled dataset is column ``order[j]`` of the dataset in the model's
    # order, where the same interventions fall on the columns ``order[target]``.
    moved = [{int(order[j]): iv for j, iv in env.items()} for env in envs]
    plain = scm.sample(n=[30, 20, 20], seed=3, envs=moved, shuffle=False)
    assert np.array_equal(plain.graph.to_numpy()[np.ix_(order, order)], ds.graph.to_numpy())
    for name, form in forms.items():
        found = form(ds).to_numpy()
        assert np.array_equal(found, form(again).to_numpy()), name
        index = np.r_[order, 7] if name == "pag with index" else order
        assert np.array_equal(found, form(plain).to_numpy()[np.ix_(index, index)]), name


def test_the_kinds_are_those_the_methods_return():
    ds = _datasets(observational=True)[0]
    assert essential_graph(ds).kind == "cpdag"
    assert domain_cpdag(ds).kind == "cpdag"
    assert domain_pag(ds).kind == "pag"


@pytest.mark.parametrize("form", [essential_graph, domain_cpdag, domain_pag])
def test_a_dataset_without_envs_or_with_a_column_never_left_alone_raises(form):
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=5, avg_degree=2.0),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    with pytest.raises(ValueError, match="generated with envs"):
        form(scm.sample(n=20, seed=0))
    with pytest.raises(ValueError, match=r"every environment intervenes on column\(s\) \[1\]"):
        form(scm.sample(n=20, seed=0, envs=[{1: hard(0.0)}, {1: hard(1.0), 2: hard(0.0)}]))


def test_hidden_variables_raise_except_for_the_domain_pag():
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=7, avg_degree=2.5),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
        latents=2,
    )
    ds = scm.sample(n=[20, 20], seed=1, envs=[{}, {0: soft(shift=1.0)}])
    for form in (essential_graph, domain_cpdag):
        with pytest.raises(ValueError, match="without hidden variables"):
            form(ds)
    assert domain_pag(ds).n_nodes == 5
    with pytest.raises(ValueError, match="max_nodes=4"):
        domain_pag(ds, max_nodes=4)
    # Environments without an intervention: the index has no edge, and the PAG is the plain one.
    alike = scm.sample(n=[20, 20], seed=1, envs=[{}, {}])
    full = domain_pag(alike, index=True).to_numpy()
    assert not full[5].any()
    assert np.array_equal(full[:5, :5], data.latent.marginal(alike.graph, "pag").to_numpy())
    with pytest.raises(ValueError, match="family must be"):
        essential_graph(ds, family="union")


def test_a_context_series_graph_holds_its_links():
    for seed in range(5):
        series = data.sample_context_series(n_system=4, n_steps=30, tau_max=3, seed=seed)
        graph = series.graph
        assert isinstance(graph, TemporalStructure)
        assert graph.n_nodes == 4
        assert graph.lags == tuple(range(max(lag for _, _, lag in series.links) + 1))
        assert graph.lag(0).kind == "dag"
        links = set()
        for lag in graph.lags:
            assert lag == 0 or graph.lag(lag).kind == "digraph"
            for effect, cause in np.argwhere(graph.lag(lag).to_numpy() == ARROW):
                links.add((int(cause), int(effect), lag))
        assert links == series.links
        assert (
            graph == data.sample_context_series(n_system=4, n_steps=30, tau_max=3, seed=seed).graph
        )


def test_a_context_series_graph_leaves_the_fields_and_the_data_as_they_were():
    series = data.sample_context_series(n_system=3, n_time=1, n_space=1, n_steps=40, seed=4)
    assert [f for f in series.__dataclass_fields__] == [
        "datasets",
        "time_contexts",
        "space_contexts",
        "links",
        "context_links",
        "hidden_links",
    ]
    before = [block.copy() for block in series.datasets]
    assert series.graph.n_nodes == 3
    assert all(np.array_equal(a, b) for a, b in zip(before, series.datasets, strict=True))
