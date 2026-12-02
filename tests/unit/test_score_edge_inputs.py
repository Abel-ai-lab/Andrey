"""A BIC score from a covariance with a constant parent, and the bound on the cached inverses of the
batched scores."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from andrey.core import score_delta
from andrey.core.score import BICScore


def test_a_constant_parent_explains_nothing():
    rng = np.random.default_rng(0)
    data = rng.standard_normal((100, 3))
    data[:, 1] = 4.0
    score = BICScore.from_cov(np.cov(data.T, bias=True), len(data))
    assert score.cov[1, 1] == 0.0
    with_parent, alone = score.score(0, [1]), score.score(0, [])
    assert np.isfinite(with_parent)
    np.testing.assert_allclose(with_parent - alone, np.log(len(data)), rtol=1e-12)


@pytest.mark.parametrize(
    ("limit", "value", "kept"),
    [("_INV_CACHE_CAP", 3, 3), ("_INV_CACHE_BYTE_CAP", 64, 2)],  # an inverse here is 32 bytes
)
def test_the_inverse_cache_keeps_its_cap_and_the_scores_stay_full_scores(
    limit, value, kept, monkeypatch
):
    monkeypatch.setattr(score_delta, limit, value)
    rng = np.random.default_rng(1)
    data = rng.standard_normal((200, 6))
    data[:, 3] += data[:, 0]
    score = BICScore(data)
    bases = list(combinations(range(1, 6), 2))
    assert len(bases) > kept
    for base in bases:
        moves = [("add", u) for u in range(1, 6) if u not in base]
        got = score_delta.score_many_with_base(score, 0, base, moves)
        want = [score.score(0, sorted((*base, u))) for _, u in moves]
        np.testing.assert_allclose(got, want, rtol=1e-9)
    cache = score_delta._inv_cache(score)
    assert list(cache) == bases[-kept:]
    assert cache.nbytes == sum(entry[0].nbytes for entry in cache.values()) == 32 * kept
