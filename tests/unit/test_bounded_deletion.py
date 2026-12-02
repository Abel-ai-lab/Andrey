"""CMIknn's early-stopping p-value over data with missing values."""

from __future__ import annotations

import numpy as np
import pytest

from andrey.core import ci_missing
from andrey.core.ci import make_indep_test


@pytest.mark.parametrize("alpha", [0.05, None])
def test_a_bounded_query_is_the_bounded_test_on_the_rows_its_columns_share(alpha):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((80, 3))
    x[:, 1] += x[:, 0]
    x[rng.random(x.shape) < 0.1] = np.nan
    test = make_indep_test("cmiknn", x, n_permutations=50, seed=3)
    assert type(test) is ci_missing.BoundedDeletion
    for a, b, cond in [(0, 1, []), (0, 2, [1]), (1, 2, [])]:
        columns = sorted({a, b, *cond})
        block = x[~np.isnan(x[:, columns]).any(axis=1)][:, columns]
        assert len(block) < len(x)
        at = {c: i for i, c in enumerate(columns)}
        whole = make_indep_test("cmiknn", block, n_permutations=50, seed=3)
        want = whole._bounded_pvalue(at[a], at[b], [at[c] for c in cond], alpha)
        assert test._bounded_pvalue(a, b, cond, alpha) == want
