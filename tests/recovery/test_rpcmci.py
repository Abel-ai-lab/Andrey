"""Regime-PCMCI recovers the regimes and each regime's lagged graph.

The ground-truth cases are toy models of Saggioro et al. (2020, Table 1): two variables, each
autocorrelated at lag 1, whose lagged link changes sign, direction, or lag between two regimes of
70 to 100 steps in turn, here over 1,000 steps (the paper's 3,000) with 10 starts (its 50), generated
with :func:`andrey.data.sample_regime_series`.
"""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.metrics import temporal_scores

N_STEPS = 1000
TAU_MAX = 2

#: (effect, cause, lag) -> coefficient, per regime: Table 1's "sign X1X2", "arrow direction", and
#: "lag" examples.
MODELS = {
    "sign": [
        {(1, 0, 1): 0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
        {(1, 0, 1): -0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
    ],
    "direction": [
        {(1, 0, 1): 0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
        {(0, 1, 1): 0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
    ],
    "lag": [
        {(1, 0, 1): 0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
        {(1, 0, 2): 0.8, (0, 0, 1): 0.2, (1, 1, 1): 0.2},
    ],
}


def simulate(model: str, seed: int) -> data.RegimeSeries:
    """The series of ``MODELS[model]``, the regime of each step, and each regime's graph."""
    return data.sample_regime_series(links=MODELS[model], n=N_STEPS, seed=seed)


def fit(x: np.ndarray, regimes: np.ndarray, n_starts: int = 10):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return andrey.rpcmci(
            x,
            max_transitions=int((np.diff(regimes) != 0).sum()),
            tau_max=TAU_MAX,
            n_starts=n_starts,
            seed=0,
        )


@pytest.mark.parametrize("model", list(MODELS))
def test_recovers_the_regimes_and_their_graphs(model):
    """The regime of at least 9 steps in 10 and, for each regime, a lag-resolved SHD of at most 1
    against the true graph (the empty graph's is 3)."""
    series = simulate(model, 1000)
    regimes = series.regimes
    out = fit(series.data, regimes)
    matched = [np.array(p)[out.regimes] for p in itertools.permutations(range(2))]
    best = max(range(2), key=lambda m: (matched[m] == regimes).mean())
    accuracy = (matched[best] == regimes)[TAU_MAX:].mean()
    assert accuracy >= 0.9, accuracy
    for k, true_k in enumerate(list(itertools.permutations(range(2)))[best]):
        scores = temporal_scores(out.outputs[k], series.graphs[true_k])
        assert scores["lagged"]["shd"] <= 1, (model, k, scores["lagged"])


def test_more_starts_never_raise_the_objective():
    """The returned start has the lowest objective, so ten starts include the first one's."""
    series = simulate("sign", 1001)
    one = fit(series.data, series.regimes, n_starts=1)
    assert fit(series.data, series.regimes).metadata["objective"] <= one.metadata["objective"]
