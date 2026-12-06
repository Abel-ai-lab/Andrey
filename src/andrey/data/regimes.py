"""A time series whose lagged causal links switch between regimes, and its truth.

:func:`sample_regime_series` generates data from the linear model of Saggioro et al. (2020), Eq. 19:
every time step belongs to one regime, and the step's value is the weighted sum of lagged values
over that regime's links plus standard normal noise. The regimes take turns, each for a random
number of steps. The truth is the regime of each time step and one lagged graph per regime, the two
things
:func:`~andrey.rpcmci` returns.

References
----------
Saggioro, E., de Wiljes, J., Kretschmer, M., and Runge, J. (2020). Reconstructing
regime-dependent causal relationships from observational time series. Chaos 30(11), 113115.
https://doi.org/10.1063/5.0020538
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from andrey.core.structure import GraphStructure, TemporalStructure, endpoint_marks

__all__ = ["RegimeSeries", "sample_regime_series"]


@dataclass(frozen=True)
class RegimeSeries:
    """A time series with regime-dependent links, the regime of each step, and each regime's graph.

    ``data`` is the ``(n, d)`` series, one row per time step. ``regimes`` holds the regime of each
    time step, ``0`` to ``len(graphs) - 1``, as :attr:`andrey.RegimeOutput.regimes` does.
    ``graphs[k]`` is the ``temporal`` structure of regime ``k`` over lags ``1`` to the largest lag
    of any regime, as the structure of ``RegimeOutput.outputs[k]``: ``graphs[k].lag(j)`` is a
    ``digraph`` whose edge ``i -> h`` is the link from variable ``i`` at time ``t - j`` to variable
    ``h`` at time ``t``, a self-loop being a variable's link to its own past, and
    ``graphs[k].lag_weights[j - 1, i, h]`` is that link's weight.
    """

    data: np.ndarray
    regimes: np.ndarray
    graphs: tuple[TemporalStructure, ...]


def _whole(value: object) -> bool:
    """Whether ``value`` is an integer and not a boolean, which would index as a mask."""
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


def _weights(
    links: Sequence[Mapping[tuple[int, int, int], float]], d: int | None, n: int
) -> tuple[np.ndarray, int]:
    """Return the ``(n_regimes, n_lags, d, d)`` weights ``[regime, lag - 1, effect, cause]``."""
    if len(links) == 0:
        raise ValueError("links needs one mapping per regime, got none")
    keys = [key for regime in links for key in regime]
    for key in keys:
        if not (isinstance(key, tuple) and len(key) == 3 and all(map(_whole, key))):
            raise ValueError(f"a link is (effect, cause, lag), three integers, got {key!r}")
        if not 1 <= key[2] < max(n, 2):
            raise ValueError(f"a link's lag is at least 1 and below n, got {key!r}")
        if min(key[:2]) < 0:
            raise ValueError(f"a link's variables are at least 0, got {key!r}")
    largest = max((max(key[:2]) for key in keys), default=0)
    if d is None:
        d = largest + 1
    elif not _whole(d) or d <= largest:
        raise ValueError(
            f"links name variable {largest}, so d is an integer of at least {largest + 1}, "
            f"got {d!r}"
        )
    n_lags = max((key[2] for key in keys), default=1)
    weights = np.zeros((len(links), n_lags, d, d))
    for k, regime in enumerate(links):
        for (effect, cause, lag), weight in regime.items():
            weights[k, lag - 1, effect, cause] = weight
    if not np.isfinite(weights).all():
        raise ValueError("every link weight must be finite")
    return weights, d


def _graph(weights: np.ndarray) -> TemporalStructure:
    """Build one regime's truth from its ``(n_lags, d, d)`` weights ``[lag - 1, effect, cause]``."""
    by_cause = weights.transpose(0, 2, 1)
    graphs = [
        GraphStructure.from_numpy(endpoint_marks(block != 0), kind="digraph", allow_self_loops=True)
        for block in by_cause
    ]
    return TemporalStructure.from_lag_graphs(
        graphs, lags=range(1, len(graphs) + 1), lag_weights=by_cause
    )


def sample_regime_series(
    *,
    links: Sequence[Mapping[tuple[int, int, int], float]],
    n: int,
    seed: int,
    d: int | None = None,
    regime_length: tuple[int, int] = (70, 100),
) -> RegimeSeries:
    """Generate a linear time series whose lagged links switch between regimes.

    The series follows the model of Saggioro et al. [1]_ (Eq. 19): at a time step ``t`` of regime
    ``k``, ``x_t[effect]`` is the sum of ``weight * x_{t - lag}[cause]`` over the links of regime
    ``k``, plus standard normal noise. The series starts in regime ``0`` and the regimes take
    turns, ``0, 1, ..., len(links) - 1, 0, ...``; each stay lasts a number of time steps sampled
    uniformly from ``regime_length``. The first time steps read no value from before the series
    starts.

    Parameters
    ----------
    links : Sequence[Mapping[tuple[int, int, int], float]]
        The links of each regime, one mapping per regime. A key ``(effect, cause, lag)`` with value
        ``weight`` adds ``weight * x_{t - lag}[cause]`` to ``x_t[effect]``; ``lag`` is at least
        ``1`` and below ``n``, and ``effect == cause`` is a variable's link to its own past.
    n : int
        The number of time steps, at least ``1``.
    seed : int
        Random seed of the regime lengths and the noise. The same seed gives the same series.
    d : int or None, default=None
        The number of variables. ``None``, the default, is one more than the largest variable
        ``links`` names; a larger value adds variables without links.
    regime_length : tuple[int, int], default=(70, 100)
        The fewest and the most time steps of one stay in a regime, both included. The default is
        the paper's [1]_ range for its models with two regimes.

    Returns
    -------
    RegimeSeries
        ``data`` is the ``(n, d)`` series, ``regimes`` the regime of each time step, and
        ``graphs[k]`` the ``temporal`` :class:`~andrey.core.TemporalStructure` of regime ``k`` with
        lags ``1`` to the largest lag in ``links`` and the links' weights as ``lag_weights``, the
        kind of structure each of :func:`~andrey.rpcmci`'s outputs holds.

    Raises
    ------
    ValueError
        If ``links`` is empty, a key is not three integers with variables from ``0`` and a lag
        from ``1`` and below ``n``, a weight is not finite, ``d`` is not an integer above every
        variable ``links`` names, ``n`` is not an integer from ``1``, ``regime_length`` is not two
        integers with ``1 <= low <= high``, or the series grows without bound, as it can when a
        regime's links or the switching between regimes are not stable.

    Notes
    -----
    **When to use.** This generates the data :func:`~andrey.rpcmci` (Regime-PCMCI) takes, with the
    truth it estimates: one series whose lagged links, linear in the variables, change between a few
    regimes that each last many time steps. The method finds the regimes only up to their order, so
    its regimes agree with ``regimes`` only under the best relabeling. In the paper's
    models of two variables [1]_, the regimes differ in the direction, the lag, the sign, or the
    strength of a link. For a series whose links do not change, use :func:`sample_scm` with
    ``functional="var"``.

    References
    ----------
    .. [1] Saggioro, E., de Wiljes, J., Kretschmer, M., and Runge, J. (2020). Reconstructing
       regime-dependent causal relationships from observational time series. Chaos 30(11),
       113115.

    Examples
    --------
    Two variables whose link ``0 -> 1`` at lag 1 changes sign between two regimes:

    >>> import andrey.data as data
    >>> memory = {(0, 0, 1): 0.2, (1, 1, 1): 0.2}
    >>> series = data.sample_regime_series(
    ...     links=[{(1, 0, 1): 0.8, **memory}, {(1, 0, 1): -0.8, **memory}], n=1000, seed=0
    ... )
    >>> series.data.shape, series.regimes[:3].tolist(), len(series.graphs)
    ((1000, 2), [0, 0, 0], 2)
    >>> series.graphs[1].lag(1).oriented_edges()
    [(0, 0, 'directed'), (0, 1, 'directed'), (1, 1, 'directed')]
    """
    if not _whole(n) or n < 1:
        raise ValueError(f"n is an integer of at least 1, got {n!r}")
    weights, d = _weights(links, d, n)
    if (
        len(regime_length) != 2
        or not all(map(_whole, regime_length))
        or not 1 <= regime_length[0] <= regime_length[1]
    ):
        raise ValueError(
            f"regime_length is two integers (low, high) with 1 <= low <= high, got {regime_length}"
        )
    rng = np.random.default_rng(seed)
    regimes = np.empty(n, dtype=np.int64)
    start, regime = 0, 0
    while start < n:
        stay = int(rng.integers(regime_length[0], regime_length[1], endpoint=True))
        regimes[start : start + stay] = regime  # the series cuts the last stay short
        start += stay
        regime = (regime + 1) % len(links)
    noise = rng.standard_normal((n, d))
    data = np.zeros((n, d))
    with np.errstate(over="ignore", invalid="ignore"):
        for t in range(n):
            data[t] = noise[t]
            for (effect, cause, lag), weight in links[regimes[t]].items():
                if t >= lag:
                    data[t, effect] += weight * data[t - lag, cause]
    if not np.isfinite(data).all():
        raise ValueError(
            "the series grew without bound; use smaller weights, so that every regime and the "
            "switching between them are stable"
        )
    return RegimeSeries(data=data, regimes=regimes, graphs=tuple(_graph(w) for w in weights))
