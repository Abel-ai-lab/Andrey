from __future__ import annotations

import numpy as np
import pytest

import andrey
from andrey.core.ties import tie_ranks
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


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "knowledge",
    [andrey.Knowledge(required=[(3, 2)]), andrey.Knowledge(tiers=[[3], [2]])],
    ids=["required", "tiers"],
)
def test_boss_deletes_the_extra_edge_an_order_under_knowledge_keeps(knowledge, seed):
    # Orthogonal noise columns give the sample exactly the covariance of 0 -> 1 -> 2 -> 3, so the
    # best class is the chain's, whose one DAG with 3 before 2 is 3 -> 2 -> 1 -> 0. From the order
    # 0, 1, 3, 2, whose DAG has the extra edge 1 -> 3, no move of one variable improves the score.
    noise = np.random.default_rng(1).standard_normal((500, 4))
    x = np.linalg.qr(noise - noise.mean(axis=0))[0] * np.sqrt(500)
    for child in range(1, 4):
        x[:, child] += 0.9 * x[:, child - 1]
    found = andrey.boss(x, seed=seed, knowledge=knowledge).structure
    assert sorted(found.oriented_edges()) == [
        (1, 0, "directed"),
        (2, 1, "directed"),
        (3, 2, "directed"),
    ]


def _exact_sample(edges: dict[tuple[int, int], float], n_vars: int) -> np.ndarray:
    # Orthogonal noise columns give the sample exactly the covariance of the linear model with unit
    # noise and these edge weights, listed in a causal order.
    noise = np.random.default_rng(1).standard_normal((500, n_vars))
    x = np.linalg.qr(noise - noise.mean(axis=0))[0] * np.sqrt(500)
    for (cause, effect), weight in edges.items():
        x[:, effect] += weight * x[:, cause]
    return x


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
