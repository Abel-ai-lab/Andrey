"""What the package-wide tests pass a method besides its data and its own settings.

Several package-wide tests share these tables and contexts to fit a method; a test keeps beside them
only what is particular to that test, such as the targets that name its own columns.
"""

from __future__ import annotations

import numpy as np

import andrey
from andrey.spec import REGISTRY
from andrey.spec.docstrings import first_sentence, getdoc, parameters

#: Settings that shorten a slow fit; the facade path stays the same, and the properties the
#: package-wide tests check do not depend on the fit converging.
SHORT = {
    "calm": {"max_iter": 1, "subproblem_iter": 20},
    "skewd": {"tuning_iter": 1, "max_iter": 5},
    "skewd_mv": {"tuning_iter": 1, "max_iter": 5, "indep_test": "fisherz"},
    "varma_lingam": {"max_iter": 1},
    "jpcmciplus": {"time_dummy": False},
    "cpcm_graph": {"family": "gaussian_fixed_scale"},
    "rpcmci": {"n_starts": 10, "max_transitions": 40},
}


def _must_be_given(method: str, argument: str) -> bool:
    """Whether the first sentence of ``method``'s docstring entry for ``argument`` says that it must
    be given, as the entries of an argument a method requires do."""
    entry = parameters(getdoc(getattr(andrey, method))).get(argument)
    return entry is not None and "must be given" in first_sentence(entry)


def requires_target(method: str) -> bool:
    """Whether ``method`` answers for one variable only: it must be given ``target``."""
    return _must_be_given(method, "target")


def requires_pair(method: str) -> bool:
    """Whether ``method`` answers for one treatment-outcome pair: it must be given ``treatment``."""
    return _must_be_given(method, "treatment")


def requires_variables(method: str) -> bool:
    """Whether ``method`` answers for the pairs of variables it must be given in ``variables``."""
    return _must_be_given(method, "variables")


#: The arguments a method needs beyond its inputs: a target, by position, for each method that
#: requires one, a treatment and an outcome for each method that answers for a pair, and two
#: variables for each method that answers for the pairs of the variables it is given.
REQUIRED = {
    **{method: {"target": 2} for method in REGISTRY if requires_target(method)},
    **{method: {"treatment": 1, "outcome": 2} for method in REGISTRY if requires_pair(method)},
    **{method: {"variables": [1, 2]} for method in REGISTRY if requires_variables(method)},
}


def fit_settings(method: str) -> dict:
    """The settings of a package-wide fit of ``method``: its short schedule and the arguments it
    requires."""
    return {**SHORT.get(method, {}), **REQUIRED.get(method, {})}


def environments(n: int) -> np.ndarray:
    """Three environments of about ``n / 3`` rows each, in row order: the optional context of a
    method that reads environments, such as igsp and ut_igsp."""
    return np.arange(n) * 3 // n


def domains(n: int) -> np.ndarray:
    """Two domains of ``n / 2`` rows each, as a column: a required context, such as CD-NOD's
    domain index."""
    return np.repeat([0.0, 1.0], n // 2).reshape(-1, 1)


def results(out) -> list:
    """The ``StructureOutput``s of a fit: each group's, each regime's, or the one."""
    if isinstance(out, andrey.RegimeOutput):
        return list(out.outputs)
    return out if isinstance(out, list) else [out]


def regime_paths(out) -> list[np.ndarray]:
    """The regime of each step, for a fit that returns regimes; empty for any other."""
    return [out.regimes] if isinstance(out, andrey.RegimeOutput) else []
