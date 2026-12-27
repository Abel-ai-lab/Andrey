from __future__ import annotations

import numpy as np
import pytest

import andrey
from andrey.core.orient import pdag2dag
from andrey.core.score import make_score
from andrey.core.structure import ARROW, TAIL
from andrey.core.ties import tie_ranks
from andrey.search import boss as boss_search
from andrey.search import grasp as grasp_search
from andrey.search.boss import SCORE_EPS, exact_sum
from tests.recovery.helpers import datagen

_BASELINE_LAMBDA = 2.0


def test_grasp_at_depth_2_recovers_the_depth_3_graph():
    # Both depths score with the standard BIC, where the two reach one graph on this case.
    x = datagen.generate("gauss_5v")
    depth_3 = andrey.grasp(x, penalty_discount=_BASELINE_LAMBDA, ebic_gamma=0.0)
    depth_2 = andrey.grasp(x, penalty_discount=_BASELINE_LAMBDA, ebic_gamma=0.0, grasp_depth=2)
    assert depth_2.structure.oriented_edges() == depth_3.structure.oriented_edges()
    assert depth_2.metadata["score"] == pytest.approx(depth_3.metadata["score"], abs=1e-9)


def test_boss_equal_scores_are_stable_under_input_rounding():
    # Four centered rows give every variable variance 18 and every pair covariance 15.
    # Each single parent has the same BIC; a second parent does not improve it. That holds for the
    # standard BIC: with the extended-BIC term a second parent lowers the score on three variables.
    x = np.array([[6, 6, 6], [0, -3, -3], [-3, 0, -3], [-3, -3, 0]], dtype=float)
    # Scaling each column by its own factor near 1 moves the scores in their last bits and keeps
    # each column's row-to-row pattern, which alone tells these columns apart, so its tie rank.
    rng = np.random.default_rng(10_000)
    perturbed = x * (1 + 1e-12 * rng.standard_normal(x.shape[1]))
    np.testing.assert_array_equal(tie_ranks(perturbed), tie_ranks(x))
    base = andrey.boss(x, seed=0, score_func="bic", ebic_gamma=0.0).structure
    moved = andrey.boss(perturbed, seed=0, score_func="bic", ebic_gamma=0.0).structure

    assert base.kind == moved.kind == "cpdag"
    # Both inputs give the undirected edges from the lowest-ranked column to the other two.
    hub = int(np.argmin(tie_ranks(x)))
    expected = np.zeros((3, 3), dtype=int)
    expected[hub] = expected[:, hub] = 1
    expected[hub, hub] = 0
    np.testing.assert_array_equal(base.to_numpy(), expected)
    np.testing.assert_array_equal(moved.to_numpy(), expected)


def _exact_sample(edges: dict[tuple[int, int], float], n_vars: int) -> np.ndarray:
    # Orthogonal noise columns give the sample exactly the covariance of the linear model with unit
    # noise and these edge weights, listed in a causal order.
    noise = np.random.default_rng(1).standard_normal((500, n_vars))
    x = np.linalg.qr(noise - noise.mean(axis=0))[0] * np.sqrt(500)
    for (cause, effect), weight in edges.items():
        x[:, effect] += weight * x[:, cause]
    return x


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "knowledge",
    [andrey.Knowledge(required=[(3, 2)]), andrey.Knowledge(tiers=[[3], [2]])],
    ids=["required", "tiers"],
)
def test_boss_deletes_the_extra_edge_an_order_under_knowledge_keeps(knowledge, seed):
    # The best class of 0 -> 1 -> 2 -> 3 is the chain's, whose one DAG with 3 before 2 is
    # 3 -> 2 -> 1 -> 0. From the order 0, 1, 3, 2, whose DAG has the extra edge 1 -> 3, no move of
    # one variable improves the score.
    x = _exact_sample({(0, 1): 0.9, (1, 2): 0.9, (2, 3): 0.9}, 4)
    found = andrey.boss(x, seed=seed, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == [
        (1, 0, "directed"),
        (2, 1, "directed"),
        (3, 2, "directed"),
    ]


@pytest.mark.parametrize("seed", range(3))
def test_boss_recovers_a_cycle_whose_forbidden_edges_order_nothing(seed):
    # 0 -> 1 -> 2 -> 3 and 0 -> 3. The forbidden edges do not order 0 against 1 and 3, so the
    # search visits orders that contradict them, whose DAGs lack 0's parents; it can stop at one. A
    # search without the forbidden edges finds the true class.
    x = _exact_sample({(0, 1): 0.9, (1, 2): 0.9, (0, 3): 0.9, (2, 3): 0.9}, 4)
    knowledge = andrey.Knowledge(forbidden=[(1, 0), (3, 0)])
    found = andrey.boss(x, seed=seed, knowledge=knowledge).structure
    assert {frozenset(edge[:2]) for edge in found.oriented_edges()} == {
        frozenset(pair) for pair in [(0, 1), (1, 2), (2, 3), (0, 3)]
    }


@pytest.mark.parametrize(("method", "seed"), [(andrey.boss, 6), (andrey.grasp, 87)])
def test_a_first_search_whose_class_breaks_the_knowledge_still_starts_the_search(method, seed):
    # The class the first search finds joins the pair the knowledge keeps apart, so none of its DAGs
    # meets the knowledge. The search reaches the best DAG from that search's order, and stops at a
    # worse one from its own starting order.
    rng = np.random.default_rng(seed)
    d = int(rng.integers(4, 7))
    noise = rng.normal(size=(200, d))
    x = noise @ np.triu(rng.normal(size=(d, d)), 1) + noise
    pairs = [(a, b) for a in range(d) for b in range(d) if a != b]
    a, b = pairs[rng.choice(len(pairs), 1, replace=False)[0]]
    knowledge = andrey.Knowledge(forbidden=[(a, b), (b, a)])
    found = method(x, seed=0, knowledge=knowledge).structure
    best = andrey.exact_search(x, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == sorted(best.oriented_edges())


def test_boss_keeps_the_extra_edge_when_the_deletions_are_too_many(monkeypatch):
    # The chain whose extra edge the deletions remove: without them, seed 0 keeps that edge.
    x = _exact_sample({(0, 1): 0.9, (1, 2): 0.9, (2, 3): 0.9}, 4)
    knowledge = andrey.Knowledge(required=[(3, 2)])
    monkeypatch.setattr(boss_search, "_MAX_DELETIONS", 0)
    found = andrey.boss(x, seed=0, knowledge=knowledge).structure
    assert len(found.oriented_edges()) == 4


def test_boss_deletes_no_edge_whose_class_the_order_rules_out():
    # The deletion that gains the most leaves a class no DAG of which any order allowed by the
    # knowledge has. Without it, the other deletions reach the best DAG.
    rng = np.random.default_rng(30003222)
    d = int(rng.integers(4, 7))
    noise = rng.normal(size=(200, d))
    x = noise @ np.triu(rng.normal(size=(d, d)), 1) + noise
    knowledge = andrey.Knowledge(required=[(0, 3)], tiers=[[0], [5]])
    found = andrey.boss(x, seed=0, knowledge=knowledge).structure
    best = andrey.exact_search(x, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == sorted(best.oriented_edges())


def test_boss_returns_the_better_dag_its_deletions_reach():
    # The deletions reach the DAG with the best score. The parents grown and shrunk in an order of
    # that DAG score worse than those of the search's order, so the DAG itself has to be compared.
    rng = np.random.default_rng(46)
    noise = rng.normal(size=(100, 6))
    x = noise @ np.triu(rng.normal(size=(6, 6))) + noise
    knowledge = andrey.Knowledge(required=[(1, 4)])
    found = andrey.boss(x, seed=0, max_parents=2, knowledge=knowledge).structure
    best = andrey.exact_search(x, max_parents=2, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == sorted(best.oriented_edges())


@pytest.mark.parametrize("method", [andrey.boss, andrey.grasp])
def test_a_search_ends_when_rounding_separates_two_orders_of_one_dag(method):
    # The knowledge leaves one DAG. The counts' scores are so large that adding them up in another
    # order changes the total by more than the tolerance, so a search that compared such totals
    # would move between two orders of this DAG without end.
    x = np.random.default_rng(1).integers(100, size=(200, 5))
    edges = [(cause, 4) for cause in range(4)]
    knowledge = andrey.Knowledge(required=edges, allowed=edges)
    for seed in range(3):
        found = method(x, seed=seed, knowledge=knowledge, score_func="discrete_bic").structure
        assert sorted(found.oriented_edges()) == [(*edge, "directed") for edge in edges]


@pytest.mark.parametrize("seed", range(6))
def test_grasp_recovers_a_chain_whose_reversed_edges_are_forbidden(seed):
    # 0 -> 1 -> 2. In an order that puts an effect before its cause, the forbidden parent is left
    # out, and no tuck along the remaining edges improves the score: (0, 1, 2) is the one order
    # whose DAG has both edges.
    x = _exact_sample({(0, 1): 0.9, (1, 2): 0.9}, 3)
    knowledge = andrey.Knowledge(forbidden=[(1, 0), (2, 1), (0, 2)])
    found = andrey.grasp(x, seed=seed, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == [(0, 1, "directed"), (1, 2, "directed")]


@pytest.mark.parametrize("seed", range(6))
def test_grasp_recovers_a_tree_whose_forbidden_edges_order_nothing(seed):
    # 0 -> 1, 1 -> 2, 1 -> 3. No forbidden edge orders its two ends, so the search visits orders
    # that contradict the knowledge, whose DAGs lack the forbidden parents; from some of them,
    # neither the tucks nor moving one variable improves the score. A search without the forbidden
    # edges finds the true class, and an order of its DAG that meets the knowledge starts the
    # search under them.
    x = _exact_sample({(0, 1): 0.9, (1, 2): 0.9, (1, 3): 0.9}, 4)
    knowledge = andrey.Knowledge(forbidden=[(1, 0), (2, 1), (0, 2), (0, 3), (2, 3), (3, 0)])
    found = andrey.grasp(x, seed=seed, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == [
        (0, 1, "directed"),
        (1, 2, "directed"),
        (1, 3, "directed"),
    ]


@pytest.mark.parametrize("seed", range(6))
def test_grasp_recovers_a_collider_under_tiers_that_leave_variables_out(seed):
    # 0 -> 3 <- 2, with 1 independent of the three; the tiers put 1 before 2 and leave 0 and 3
    # out. In an order that puts 1 between 3 and 2, every tuck that brings 2 ahead of 3 also
    # brings it ahead of 1, which the tiers forbid, so the tucks stop at a DAG with an extra edge;
    # moving 3 to the end of the order removes it.
    x = _exact_sample({(0, 3): 0.9, (2, 3): 0.9}, 4)
    found = andrey.grasp(x, seed=seed, knowledge=andrey.Knowledge(tiers=[[1], [2]])).structure
    assert sorted(found.oriented_edges()) == [(0, 3, "directed"), (2, 3, "directed")]


def test_grasp_starts_from_a_dag_of_the_class_that_fits_the_tiers():
    # Two components: 0 -> 1 -> {2, 3}, whose forbidden edges order nothing, and 4 -> 5 -> 6, with 4
    # in an earlier tier than 6. The chain's class also holds 6 -> 5 -> 4, which no order with 4
    # before 6 allows; the search has to start from a DAG of the class that one does.
    noise = np.random.default_rng(1).normal(size=(500, 7))
    x = np.linalg.qr(noise - noise.mean(axis=0))[0] * np.sqrt(500)
    for cause, effect in [(0, 1), (1, 2), (1, 3), (4, 5), (5, 6)]:
        x[:, effect] += 0.9 * x[:, cause]
    knowledge = andrey.Knowledge(
        tiers=[[4], [6]], forbidden=[(1, 0), (2, 1), (0, 2), (0, 3), (2, 3), (3, 0)]
    )
    found = andrey.grasp(x, seed=77, knowledge=knowledge).structure
    edges = {(a, b) for a, b, _ in found.oriented_edges()}
    assert edges == {(0, 1), (1, 2), (1, 3), (4, 5), (5, 6)}


@pytest.mark.parametrize("seed", range(1, 4))
def test_grasp_moves_on_when_a_required_edge_blocks_every_tuck(seed):
    # No tuck that keeps 3 before 0 improves the orders these searches reach, whose DAGs have extra
    # edges; moving one variable does.
    edges = [(3, 0), (3, 2), (0, 1), (0, 4), (0, 2), (1, 2), (4, 2)]
    x = _exact_sample(dict.fromkeys(edges, 0.9), 5)
    knowledge = andrey.Knowledge(required=[(3, 0)])
    found = andrey.grasp(x, seed=seed, knowledge=knowledge).structure
    assert {frozenset(edge[:2]) for edge in found.oriented_edges()} == {
        frozenset(edge) for edge in edges
    }


@pytest.mark.parametrize("method", [andrey.boss, andrey.grasp])
@pytest.mark.parametrize("seed", range(3))
def test_a_large_score_elsewhere_hides_no_improvement(method, seed):
    # A binary chain 0 -> 1 -> 2 -> 3 whose best DAG with 3 before 2 is 3 -> 2 -> 1 -> 0. The last
    # of the ten columns beside it has the other nine as required parents, which puts its score
    # above 1e19, where neighboring floats lie 2048 or more apart.
    rng = np.random.default_rng(3)
    x = rng.integers(2, size=(500, 4))
    for j in range(1, 4):
        x[:, j] = x[:, j - 1] ^ (rng.random(500) < 0.15)
    data = np.c_[x, rng.integers(100, size=(500, 10))]
    knowledge = andrey.Knowledge(required=[(3, 2), *((cause, 13) for cause in range(4, 13))])
    found = method(data, seed=seed, knowledge=knowledge, score_func="discrete_bic").structure
    chain = [edge for edge in found.oriented_edges() if max(edge[:2]) < 4]
    assert sorted(chain) == [(1, 0, "directed"), (2, 1, "directed"), (3, 2, "directed")]


def test_a_later_start_that_scores_better_is_kept_beside_a_large_score():
    # The first start ends in a worse graph over the first six variables than the next one. The
    # columns beside them score the same in both, the last one above 1e19.
    rng = np.random.default_rng(4)
    noise = rng.normal(size=(250, 6))
    x = np.sign(noise @ np.triu(rng.normal(size=(6, 6))) + noise)
    data = np.c_[x, rng.integers(80, size=(250, 10))]
    knowledge = andrey.Knowledge(required=[(cause, 15) for cause in range(6, 15)])

    def total(n_starts):
        fit = andrey.grasp(
            data, seed=0, n_starts=n_starts, knowledge=knowledge, score_func="discrete_bic"
        )
        marks = pdag2dag(fit.structure.to_numpy())
        dag = (marks == TAIL) & (marks.T == ARROW)
        score = make_score("discrete_bic", data)
        return sum(score.score(j, np.flatnonzero(dag[:, j]).tolist()) for j in range(6))

    assert total(3) < total(1) - 1


def test_grasp_accepts_no_chain_that_gains_less_than_the_tolerance(monkeypatch):
    # Two nearly equal columns give many tucks that change the score by about the tolerance.
    x = np.random.default_rng(988).normal(size=(200, 4))
    x[:, 1] = x[:, 0] + 0.00015 * x[:, 1]
    x[:, 2] += 0.7 * x[:, 1]
    x[:, 3] += 0.7 * x[:, 2] + x[:, 0]
    search = grasp_search._dfs
    gains = []

    def dfs(depth, chain, order, *args):
        first = len(chain) == 1
        before = [-score for score in order.local_scores.values()]
        improved = search(depth, chain, order, *args)
        if first and improved:
            gains.append(exact_sum([*before, *order.local_scores.values()]))
        return improved

    monkeypatch.setattr(grasp_search, "_dfs", dfs)
    for seed in range(10):
        andrey.grasp(x, seed=seed)
    assert gains and min(gains) > SCORE_EPS
