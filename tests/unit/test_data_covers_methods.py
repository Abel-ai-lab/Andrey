"""Every supported method has an ``andrey.data`` call that produces its input.

``DRAWS`` maps each supported method of the registry to a draw at a tiny size and to the
arguments the method's facade takes from it. A method marked supported without a row fails
``test_every_supported_method_has_a_draw``, so a new method needs a simulator before it is
supported. The test checks the input only; that a draw's truth is the graph the method can identify
is checked by the method's recovery tests.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

import andrey
import andrey.data as data
from andrey.data.interventions import hard, soft
from andrey.spec import list_specs


def _matrix(ds: Any) -> tuple[tuple, dict]:
    return (ds.data,), {}


def _environments(ds: Any) -> tuple[tuple, dict]:
    return (ds.data, ds.env), {}


def _known_targets(ds: Any) -> tuple[tuple, dict]:
    return (ds.data, ds.env), {"targets": ds.targets}


@dataclass(frozen=True)
class Draw:
    """One method's draw, the arguments its facade reads from it, and whether the test fits it."""

    sample: Callable[[], Any]
    arguments: Callable[[Any], tuple[tuple, dict]] = _matrix
    options: tuple[tuple[str, Any], ...] = ()
    # False where a fit takes a second or more at the tiny size: the test then only draws.
    fit: bool = True


def _iid(**kwargs: Any) -> Callable[[], Any]:
    settings = {"d": 4, "n": 200, "seed": 0, "density": 2.0} | kwargs
    return lambda: data.sample_scm(**settings)


def _pair(functional: str, **kwargs: Any) -> Callable[[], Any]:
    return _iid(**{"functional": functional, "d": 2, "density": 1.0} | kwargs)


def _series(**kwargs: Any) -> Callable[[], Any]:
    return _iid(**{"functional": "var", "d": 3, "n": 300} | kwargs)


def _environment_data(*envs: dict) -> Callable[[], Any]:
    scm = data.SCM(
        graph=data.graphs.erdos_renyi(d=4, avg_degree=1.5),
        functional=data.functional.linear(),
        noise=data.noise.gaussian(),
    )
    return lambda: scm.sample(n=[200] * len(envs), seed=0, envs=list(envs))


def _cpcm_families(ds: Any) -> tuple[tuple, dict]:
    return (ds.data,), {"family": ds.provenance["config"]["families"]}


_SHIFTS = _environment_data({}, {1: soft(shift=2.0)}, {2: soft(shift=2.0)})
_HARD = _environment_data({}, {1: hard(0.0, sd=1.0)}, {2: hard(0.0, sd=1.0)})
_LINEAR = Draw(_iid())
_LINEAR_DRAW_ONLY = Draw(_iid(), fit=False)
_NON_GAUSSIAN = Draw(_iid(noise="uniform"))
_ADDITIVE = Draw(_iid(functional="additive_noise"))
_HIDDEN = Draw(_iid(d=6, latents=1))
_HIDDEN_NON_GAUSSIAN = Draw(_iid(d=6, latents=1, noise="uniform"))
_VAR = Draw(_series())
_REGIMES = [{(1, 0, 1): 0.8, (0, 0, 1): 0.2}, {(1, 0, 1): -0.8, (0, 0, 1): 0.2}]

DRAWS: dict[str, Draw] = {
    "pc": _LINEAR,
    "fci": _HIDDEN,
    "gfci": _HIDDEN,
    "cdnod": Draw(_SHIFTS, _environments),
    "fci_jci": Draw(_SHIFTS, _environments),
    "icp": Draw(_SHIFTS, _environments, (("target", 0),)),
    "iamb": _LINEAR,
    "inter_iamb": _LINEAR,
    "mmpc": _LINEAR,
    "gs": _LINEAR,
    "fast_iamb": _LINEAR,
    "hiton_pc": _LINEAR,
    "hiton_mb": _LINEAR,
    "mmmb": _LINEAR,
    "pcmb": _LINEAR,
    "mb_by_mb": Draw(_iid(), options=(("target", 0),)),
    "cmb": Draw(_iid(), options=(("target", 0),)),
    "mmb_by_mmb": Draw(_iid(d=6, latents=1), options=(("target", 0),)),
    "y_structures": _HIDDEN,
    "ldecc": Draw(_iid(), options=(("treatment", 0), ("outcome", 1))),
    "local_optimal_adjustment": Draw(_iid(), options=(("variables", [0, 1]),)),
    "locpc_cde": Draw(_iid(), options=(("treatment", 0), ("outcome", 1))),
    "local_isa_ling": Draw(_iid(noise="uniform"), options=(("target", 0),), fit=False),
    "ges": _LINEAR,
    "gies": Draw(_HARD, _known_targets),
    "gnies": Draw(
        _environment_data({}, {1: soft(noise_scale=3.0)}, {2: soft(noise_scale=3.0)}),
        _environments,
    ),
    "xges": _LINEAR,
    "lges": _LINEAR,
    "ages": _LINEAR,
    "hc": _LINEAR,
    "tabu": _LINEAR,
    "exact_search": _LINEAR,
    "calm": _LINEAR_DRAW_ONLY,
    "notears": _LINEAR,
    "dagma": _LINEAR_DRAW_ONLY,
    "mmhc": _LINEAR,
    "rsmax2": _LINEAR,
    "boss": _LINEAR,
    "grasp": _LINEAR,
    "boss_fci": _HIDDEN,
    "grasp_fci": _HIDDEN,
    "igsp": Draw(_HARD, _known_targets, (("seed", 0),)),
    "ut_igsp": Draw(_HARD, _known_targets, (("seed", 0),)),
    "direct_lingam": _NON_GAUSSIAN,
    "ica_lingam": _NON_GAUSSIAN,
    "multi_group_direct_lingam": Draw(
        lambda: data.sample_groups(d=3, n=100, seed=0, n_groups=2),
        lambda groups: ((groups.groups,), {}),
    ),
    "cam": _ADDITIVE,
    "resit": _ADDITIVE,
    "cpcm_graph": Draw(
        lambda: data.sample_cpcm(family="exponential", d=3, n=200, seed=0), _cpcm_families
    ),
    "skewd_mv": Draw(
        _iid(functional="location_scale", noise="skew_normal", root_noise="uniform", d=3),
        fit=False,
    ),
    "score_matching": _ADDITIVE,
    "nogam": _ADDITIVE,
    "das": _ADDITIVE,
    "varma_lingam": Draw(_series(functional="varma", noise="uniform"), fit=False),
    "longitudinal_lingam": Draw(
        lambda: data.sample_panel(d=3, n_times=3, n=200, seed=0),
        lambda panel: ((list(panel.data),), {}),
    ),
    "pcmci": _VAR,
    "pcmciplus": _VAR,
    "jpcmciplus": Draw(
        lambda: data.sample_context_series(3, 1, 1, n_datasets=4, n_steps=60, tau_max=1, seed=0),
        lambda series: (
            (list(series.datasets),),
            {"time_contexts": series.time_contexts, "space_contexts": series.space_contexts},
        ),
        (("tau_max", 1),),
    ),
    "rpcmci": Draw(
        lambda: data.sample_regime_series(links=_REGIMES, n=400, seed=0),
        options=(("max_transitions", 6), ("n_starts", 2), ("seed", 0)),
    ),
    "lpcmci": Draw(_series(d=4, latents=1), options=(("tau_max", 1),)),
    "granger": _VAR,
    "dynotears": _VAR,
    "anm": Draw(_pair("additive_noise")),
    "pnl": Draw(_pair("post_nonlinear")),
    "loci": Draw(_pair("location_scale")),
    "cpcm": Draw(lambda: data.sample_cpcm(family="exponential", n=200, seed=0), _cpcm_families),
    "skewd": Draw(_pair("location_scale", noise="skew_normal", root_noise="gaussian"), fit=False),
    "gin": Draw(lambda: data.sample_measurement_model(n_latents=2, n=300, seed=0, indicators=2)),
    "rcd": _HIDDEN_NON_GAUSSIAN,
    "bottom_up_parce_lingam": _HIDDEN_NON_GAUSSIAN,
    "camuv": Draw(_iid(functional="additive_noise", d=5, latents=1)),
}

SUPPORTED = sorted(spec.name for spec in list_specs() if spec.status == "supported")


def test_every_supported_method_has_a_draw():
    assert sorted(DRAWS) == SUPPORTED


@pytest.mark.parametrize("method", SUPPORTED)
def test_the_draw_is_the_methods_input(method):
    draw = DRAWS[method]
    sample = draw.sample()
    assert type(sample).__module__.startswith("andrey.data."), type(sample)
    args, kwargs = draw.arguments(sample)
    arrays = args[0] if isinstance(args[0], list) else [args[0]]
    assert all(np.isfinite(np.asarray(a, dtype=float)).all() for a in arrays)
    if draw.fit:
        getattr(andrey, method)(*args, **kwargs, **dict(draw.options))
