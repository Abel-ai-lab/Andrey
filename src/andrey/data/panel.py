"""Panel data: the same units measured at several time points, with effects that change over time.

:func:`sample_panel` generates the model :func:`~andrey.longitudinal_lingam` fits [1]_: at every
time point each variable is a linear function of the other variables at that time point and of the
variables one time point earlier, plus non-Gaussian noise, and every time point has weights of its
own. The returned :class:`Panel` holds the values and the true weights of every time point.

References
----------
.. [1] Kadowaki, K., Shimizu, S., and Washio, T. (2013). Learning causal structure of longitudinal
   data with a use of non-Gaussianity. The 27th Annual Conference of the Japanese Society for
   Artificial Intelligence, 3D1-4.
.. [2] Bach, F. R., and Jordan, M. I. (2002). Kernel independent component analysis. Journal of
   Machine Learning Research 3, 1-48.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import andrey
from andrey.core.structure import GraphStructure, TemporalStructure, endpoint_marks

from .noise import Noise, exponential, laplace, student_t, uniform
from .scm import _SEED_SCHEME, NOISE, WEIGHTS, column_order, component_rng

__all__ = ["Panel", "sample_panel"]

# The simulation of Kadowaki et al. (2013), Sect. 6.1: the magnitude range of a same-time weight,
# whose sign is random; the bound of a lagged weight; the range of a noise variance.
_SAME_TIME_RANGE = (0.5, 1.5)
_LAGGED_BOUND = 0.5
_NOISE_VARIANCE = (1.0, 2.0)

# The densities of Bach and Jordan (2002), Figure 5, that are one family each: (a) to (e).
_DENSITIES: tuple[Noise, ...] = (
    student_t(df=3.0),
    laplace(),
    uniform(),
    student_t(df=5.0),
    exponential(),
)

# A least-squares fit loses a time point's noise, of standard deviation near 1, once the values
# pass about ``1 / sqrt(machine epsilon)``.
_MAX_SCALE = 1e8


@dataclass(frozen=True, kw_only=True)
class Panel:
    """Units measured at several time points, with the true weights of every time point.

    Parameters
    ----------
    data : np.ndarray of shape (n_times, n, d)
        ``data[t]`` holds the ``n`` units at time point ``t``, the same units in the same rows at
        every time point. ``list(data)`` is the input :func:`~andrey.longitudinal_lingam` takes.
    graph : TemporalStructure
        The true structure, with a time axis: ``graph.times`` is ``0`` to ``n_times - 1`` and
        ``graph.lags`` is ``(0, 1)``. ``graph.time_weights[t, k, i, j]`` is the weight of the
        effect of variable ``i`` at time point ``t - k`` on variable ``j`` at time point ``t``,
        in the units of ``data``, and ``graph.at(t, k)`` the graph of the nonzero ones. The
        first time point has no past, so its lag-1 block is ``NaN`` and its lag-1 graph empty.
    provenance : dict
        Reproducibility metadata: the seed, the column order, the settings, and the package
        versions. ``config["noise_family"]`` is the given family's name, ``None`` for the default
        noise. ``config["noise"][j]`` holds the family of the noise of column ``j`` and its standard
        deviation as generated, ``scale``.
    """

    data: np.ndarray
    graph: TemporalStructure
    provenance: dict


def _whole(name: str, value: object, least: int) -> int:
    """Return ``value`` as an ``int``, a whole number of at least ``least``, or raise."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    return int(value)


def _contract(stack: np.ndarray, target: float) -> None:
    """Scale each lagged block of ``stack`` whose reduced form has norm above ``target`` onto it.

    The reduced form of time point ``t`` is ``(I - B(t,t))^-1 B(t,t-1)``, the matrix that takes
    the values of ``t - 1`` to those of ``t``. Scaling ``B(t,t-1)`` by a positive number scales
    its reduced form by the same, and moves no link.
    """
    identity = np.eye(stack.shape[-1])
    for t in range(1, len(stack)):
        norm = float(np.linalg.norm(np.linalg.solve(identity - stack[t, 0], stack[t, 1]), 2))
        if norm > target:
            stack[t, 1] *= target / norm


def sample_panel(
    *,
    d: int,
    n_times: int,
    n: int,
    seed: int,
    noise: Noise | None = None,
    lag_norm: float | None = None,
    scale: str = "standardize",
    shuffle: bool = True,
) -> Panel:
    """Generate data for units measured at several time points, with effects that change over time.

    The model is the longitudinal linear non-Gaussian model of Kadowaki et al. [1]_, with the
    values of its simulation. At time point ``t`` each variable is a weighted sum of the
    variables before it in one causal order at ``t``, of every variable at ``t - 1``, and of its
    own noise. Every pair of variables has a contemporaneous effect, with a weight uniform in
    magnitude on ``[0.5, 1.5]`` and a random sign, and every lagged weight is uniform on ``[-0.5,
    0.5]``. Each time point samples its weights anew, so the effects change over time while the
    causal order stays. At the first time point a hidden variable, uniform on ``[0, 1]``, enters
    every variable with a weight uniform on ``[0, 1]``.

    Parameters
    ----------
    d : int
        The number of variables, at least 2. The paper's simulation has 2, 3, and 5.
    n_times : int
        The number of time points, at least 2. The paper's simulation has 20 and 50.
    n : int
        The number of units, the rows of each time point, at least 2. The paper's simulation has
        100 to 1,000.
    seed : int
        The seed of every random choice. The same arguments and seed give the same panel.
    noise : Noise or None, default=None
        The family of every variable's noise, from :mod:`andrey.data.noise`. ``None`` follows
        the paper: each variable takes one of five non-Gaussian families at random and a variance
        uniform on ``[1, 2]``, the same at every time point. The families are the Student t with 3
        and with 5 degrees of freedom, the Laplace, the uniform, and the exponential; the paper
        samples from 18 densities [2]_, of which these five are single families. A given family
        applies to every variable with the scales it sets, a variance of 1 unless it says
        otherwise.
        The model is identified with non-Gaussian noise, so Gaussian noise gives a panel whose
        contemporaneous effects a method cannot orient.
    lag_norm : float or None, default=None
        The largest spectral norm of the matrix that takes one time point's values to the next.
        It is positive. ``None`` keeps the lagged weights as sampled, as the paper does. A value
        scales down the lagged weights of each time point above it, before any standardizing;
        below 1, such as 0.95, the values no longer grow with ``n_times``. See Notes.
    scale : {"standardize", "raw"}, default="standardize"
        How the columns are scaled. ``"standardize"`` z-scores each variable at each time point
        over the units, so its variance says nothing of the causal order; ``"raw"`` keeps the
        values as generated.
    shuffle : bool, default=True
        Whether the variables come in a random order set by the seed, the same at every time
        point. With ``False`` they come in causal order.

    Returns
    -------
    Panel
        ``data`` has shape ``(n_times, n, d)``, and ``list(data)`` is the input
        :func:`~andrey.longitudinal_lingam` takes. ``graph`` is a
        :class:`~andrey.core.TemporalStructure` over time points ``0`` to ``n_times - 1`` and
        lags 0 and 1, the kind the method returns for time points ``1`` on:
        ``graph.time_weights[t, k, i, j]`` is the weight of variable ``i`` at ``t - k`` on
        variable ``j`` at ``t``, in the units of ``data``. Under ``"standardize"`` it is the
        sampled weight times the standard deviation of the cause's column over that of the
        effect's. The lag-1 block of time point ``0`` is ``NaN``. The hidden variable of the
        first time point is not in the graph. ``provenance["column_order"][j]`` is the index
        column ``j`` has with ``shuffle=False``.

    Raises
    ------
    ValueError
        If ``d``, ``n_times``, or ``n`` is below 2, ``noise`` is not a family of
        :mod:`andrey.data.noise`, ``lag_norm`` is not finite and positive, or ``scale`` is not
        one of its choices. Also if a value as generated is ``1e8`` or more in magnitude.

    Notes
    -----
    **When to use.** Generate data for :func:`~andrey.longitudinal_lingam`, or for another method
    that learns from the same units measured at a few time points: every time point has
    same-time and lagged weights of its own, and the result holds them all [1]_. The first time
    point has a hidden common cause, so a method cannot learn its contemporaneous effects without
    modeling one; the paper's method leaves that time point out. For one long series with the
    same weights at every step, use ``functional="var"`` on :func:`~andrey.data.sample_scm`.

    **Growth.** Each time point multiplies the values of the one before by a new matrix, and the
    paper does not bound it. With the paper's 2 and 3 variables the values stay small. With its
    5 variables they grow by orders of magnitude over its 50 time points, and with more
    variables at every time point, until the noise of a late time point is lost to rounding.
    A generated dataset whose values pass ``1e8``, as some seeds do with 5 variables at 50 time
    points and most do with 8 variables or more at 20, raises ``ValueError`` and names
    ``lag_norm``, whose values below 1 make every step a contraction of the values as
    generated. A scaled time point keeps every link and every same-time weight. The same-time
    effects alone still grow with ``d``, so a panel of many tens of variables can raise with
    ``lag_norm`` too.

    References
    ----------
    .. [1] Kadowaki, K., Shimizu, S., and Washio, T. (2013). Learning causal structure of
       longitudinal data with a use of non-Gaussianity. The 27th Annual Conference of the
       Japanese Society for Artificial Intelligence, 3D1-4.
    .. [2] Bach, F. R., and Jordan, M. I. (2002). Kernel independent component analysis. Journal
       of Machine Learning Research 3, 1-48.

    Examples
    --------
    >>> import andrey.data as data
    >>> panel = data.sample_panel(d=3, n_times=4, n=200, seed=0)
    >>> panel.data.shape, panel.graph.times, panel.graph.lags
    ((4, 200, 3), (0, 1, 2, 3), (0, 1))
    """
    d = _whole("d", d, 2)
    n_times = _whole("n_times", n_times, 2)
    n = _whole("n", n, 2)
    if noise is not None and not isinstance(noise, Noise):
        raise ValueError(f"noise must be a family of andrey.data.noise, got {noise!r}")
    if lag_norm is not None and not (np.isfinite(lag_norm) and lag_norm > 0):
        raise ValueError(f"lag_norm must be finite and positive, got {lag_norm!r}")
    if scale not in ("standardize", "raw"):
        raise ValueError(f"scale must be 'standardize' or 'raw', got {scale!r}")

    root = np.random.SeedSequence(seed)
    model_rng = component_rng(root, WEIGHTS)
    # stack[t, k, i, j] weights the effect of variable j at t - k on variable i at t; the
    # variables are in causal order until the columns are ordered.
    lower = np.tril(np.ones((d, d), dtype=bool), k=-1)
    stack = np.zeros((n_times, 2, d, d))
    for t in range(n_times):
        signed = model_rng.uniform(*_SAME_TIME_RANGE, (d, d)) * model_rng.choice(
            [-1.0, 1.0], (d, d)
        )
        stack[t, 0] = np.where(lower, signed, 0.0)
        if t:
            stack[t, 1] = model_rng.uniform(-_LAGGED_BOUND, _LAGGED_BOUND, (d, d))
    hidden_weights = model_rng.uniform(0.0, 1.0, d)
    if lag_norm is not None:
        _contract(stack, float(lag_norm))
    if noise is None:
        chosen = [_DENSITIES[k] for k in model_rng.integers(len(_DENSITIES), size=d)]
        scales = np.sqrt(model_rng.uniform(*_NOISE_VARIANCE, d))
    else:
        chosen = [noise] * d
        scales = noise.sample_scales(d, model_rng)

    noise_rng = component_rng(root, NOISE)
    innovations = np.stack(
        [
            family.sample(n_times * n, scales[v : v + 1], noise_rng).reshape(n_times, n)
            for v, family in enumerate(chosen)
        ],
        axis=-1,
    )
    hidden = noise_rng.uniform(0.0, 1.0, n)
    values = np.zeros((n_times, n, d))
    identity = np.eye(d)
    for t in range(n_times):
        past = np.outer(hidden, hidden_weights) if t == 0 else values[t - 1] @ stack[t, 1].T
        values[t] = np.linalg.solve(identity - stack[t, 0], (innovations[t] + past).T).T
    if not np.abs(values).max() < _MAX_SCALE:
        raise ValueError(
            f"the values of this panel grow past {_MAX_SCALE:g}, where a time point's noise is "
            "lost to rounding; pass lag_norm below 1, such as 0.95, or fewer variables or time "
            "points"
        )

    order = column_order(root, d, shuffle)  # the original variable of each column
    values = np.ascontiguousarray(values[:, :, order])
    stack = stack[:, :, order][:, :, :, order]
    if scale == "standardize":
        sd = values.std(axis=1)  # (n_times, d)
        values = (values - values.mean(axis=1, keepdims=True)) / sd[:, None, :]
        stack[:, 0] *= sd[:, None, :] / sd[:, :, None]
        stack[1:, 1] *= sd[:-1, None, :] / sd[1:, :, None]
    weights = stack.transpose(0, 1, 3, 2)  # [cause, effect], as a structure stores them
    grid = [
        (
            GraphStructure.from_numpy(endpoint_marks(weights[t, 0] != 0), kind="dag"),
            GraphStructure.from_numpy(
                endpoint_marks((weights[t, 1] != 0) & (t > 0)),
                kind="digraph",
                allow_self_loops=True,
            ),
        )
        for t in range(n_times)
    ]
    weights[0, 1] = np.nan
    return Panel(
        data=values,
        graph=TemporalStructure.from_time_lag_graphs(grid, time_weights=weights),
        provenance={
            "root_entropy": str(root.entropy),
            "spawn_key": list(root.spawn_key),
            "seed_scheme": _SEED_SCHEME,
            "column_order": order.tolist(),
            "config": {
                "model": "panel",
                "d": d,
                "n_times": n_times,
                "n": n,
                "noise": [
                    {"name": chosen[v].name, **chosen[v].options, "scale": float(scales[v])}
                    for v in order
                ],
                "noise_family": None if noise is None else noise.name,
                **(
                    {"heteroscedastic": True} if noise is not None and noise.heteroscedastic else {}
                ),
                **(
                    {}
                    if noise is None or noise.variance_range is None
                    else {"variance_range": list(noise.variance_range)}
                ),
                "lag_norm": None if lag_norm is None else float(lag_norm),
                "scale": scale,
                "shuffle": bool(shuffle),
            },
            "versions": {"andrey": andrey.__version__, "numpy": np.__version__},
        },
    )
