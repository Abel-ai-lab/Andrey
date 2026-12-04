"""The nonlinear conditional-independence tests as the recovery tests and recorded outputs run them.

CMIknn and GPDC use fewer permutations than their defaults, which keeps the suite fast: a
permutation p-value is calibrated at any number of permutations, only coarser. :class:`PValueOnly` is the
smallest registered test: the one call, nothing else.
"""

from __future__ import annotations

from functools import partial

import numpy as np

from andrey.core.ci import FisherZ
from andrey.core.ci_cmiknn import CMIknn
from andrey.core.ci_gpdc import GPDC
from andrey.core.ci_kernel import KCI, RCoT
from andrey.core.ci_regression import GCM, PCM, WGCM
from tests.recovery.helpers import datagen

#: Recorded-output name -> ``indep_test`` name and the factory the tests build it with.
CI_TESTS = {
    "KCI": ("kci", KCI),
    "RCoT": ("rcot", partial(RCoT, seed=0)),
    "CMIknn": ("cmiknn", partial(CMIknn, n_permutations=100, seed=0)),
    "GPDC": ("gpdc", partial(GPDC, n_null=300, seed=0)),
}
#: The regression-based tests, whose recorded outputs are kept apart from the graph checks above: a
#: covariance test does not see the nonmonotone links. "PCM" averages one split and "PCM6" the
#: default six.
REGRESSION_CI_TESTS = {
    "GCM": ("gcm", partial(GCM, seed=0)),
    "WGCM": ("wgcm", partial(WGCM, seed=0)),
    "WGCM_FIX": ("wgcm", partial(WGCM, variant="fix", seed=0)),
    "PCM": ("pcm", partial(PCM, n_splits=1, seed=0)),
    "PCM6": ("pcm", partial(PCM, seed=0)),
}


class PValueOnly:
    """A registered test with the single-query call alone: the p-value of Fisher's z-test.

    ``queries`` counts the calls of every instance, so a test can see that a search asked it.
    """

    queries = 0

    def __init__(self, data: np.ndarray) -> None:
        self._test = FisherZ(data)

    def __call__(self, x: int, y: int, condition_set=()) -> float:
        type(self).queries += 1
        return float(self._test(x, y, condition_set))


def recorded_pvalues(algorithm: str, data: np.ndarray, case: str) -> dict:
    """The p-values of ``case``'s queries under the test ``algorithm``, as recorded outputs.

    ``data`` is the case's input. A query names variables as the case defines them and is asked of
    the columns that hold them.
    """
    test = {**CI_TESTS, **REGRESSION_CI_TESTS}[algorithm][1](data)
    column = datagen.column_of(case)
    return {
        "pvalues": np.asarray(
            [
                test(int(column[x]), int(column[y]), tuple(int(column[v]) for v in cond))
                for x, y, cond in datagen.CASES[case]["queries"]
            ]
        )
    }
