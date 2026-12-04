"""Measurement columns on simulated data, and a model of hidden variables with pure indicators.

:func:`sample_measurement_model` generates hidden variables that cause one another, each observed
only through indicators of its own, the model :func:`~andrey.gin` learns [3]_; its docstring
describes the generated data. The rest of this page is about measurement columns added to a
generated dataset.

:func:`noisy_children` describes measurement columns, and ``measurements=`` on
:meth:`~andrey.data.SCM.sample` and :func:`~andrey.data.sample_scm` adds them to the generated
data: each is a selected variable plus independent noise, the random measurement error model
[1]_ [2]_, and a child of that variable in the true graph. The returned
:class:`~andrey.data.dataset.Measurements` records which column each one measures:

>>> import andrey.data as data
>>> from andrey.data import measurement
>>> ds = data.sample_scm(d=5, n=500, seed=0, density=2,
...                      measurements=measurement.noisy_children([0, 3]))
>>> ds.data.shape, len(ds.measurements.parents)
((500, 7), 2)

A measurement column has no position of its own. When the columns are shuffled, the
measurement columns are shuffled with all the others, so ``measurements.parents`` is the only
record of which columns they are; with ``shuffle=False`` they follow the other columns, in the
order of the columns they measure. The other columns hold the values of the same dataset generated
without measurements, and ``provenance["column_order"]`` matches them: a column has the same entry
there in the two datasets, and a measurement column has an entry of ``n_obs`` or more, ``n_obs``
being the number of columns without measurements.

A measurement of column ``i`` is ``X_i + noise_scale * sd(X_i) * e`` with ``e`` of mean 0 and
variance 1, independent of every variable and of the other measurement noises, and ``sd(X_i)`` the
standard deviation of the returned column over the rows. The share of a measurement's variance
that comes from its variable, its reliability, is therefore ``1 / (1 + noise_scale**2)`` whatever
the units of the data. The measurement is then scaled as ``scale`` scales a
variable: z-scored under ``"standardize"``, divided by its standard deviation under ``"rescale"``,
divided by ``sqrt(1 + noise_scale**2)`` under ``"unitless"``, and kept under ``"raw"``.

To study a variable observed only with error, drop its column and keep its measurement: the
variable is then a hidden parent of the measurement.

References
----------
.. [1] Scheines, R., and Ramsey, J. (2016). Measurement error and causal discovery. CEUR Workshop
   Proceedings 1792, 1-7.
.. [2] Zhang, K., Gong, M., Ramsey, J., Batmanghelich, K., Spirtes, P., and Glymour, C. (2018).
   Causal discovery with linear non-Gaussian models under measurement error: structural
   identifiability results. Proceedings of the 34th Conference on Uncertainty in Artificial
   Intelligence.
.. [3] Xie, F., Cai, R., Huang, B., Glymour, C., Hao, Z., and Zhang, K. (2020). Generalized
   independent noise condition for estimating latent variable causal graphs. Advances in
   Neural Information Processing Systems 33 (NeurIPS 2020).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

import andrey
from andrey.core.structure import LATENT, OBSERVED

from .dataset import CausalDataset, Measurements, QAReport, SCMParams
from .graphs import dag_truth
from .noise import Noise, gaussian
from .scm import _SEED_SCHEME, MEASUREMENT, NOISE, WEIGHTS, column_order, component_rng
from .sortability import standardize

__all__ = ["Measurements", "NoisyChildren", "noisy_children", "sample_measurement_model"]

# The streams under MEASUREMENT: the choice of the measured columns and the column order, parts
# of the model, and the measurement noise, part of the rows.
_CHOICE, _NOISE, _ORDER = 0, 1, 2


@dataclass(frozen=True, kw_only=True)
class NoisyChildren:
    """Which variables get a measurement column, and its noise.

    Built by :func:`noisy_children` and applied by ``measurements=`` on
    :meth:`~andrey.data.SCM.sample`.
    """

    columns: tuple[int, ...] | None
    share: float | None
    noise_scale: float
    noise: Noise


def noisy_children(
    columns: Sequence[int] | None = None,
    *,
    share: float | None = None,
    noise_scale: float = 0.5,
    noise: Noise | None = None,
) -> NoisyChildren:
    """Measurement columns: for each selected variable, a child that is it plus independent noise.

    Parameters
    ----------
    columns : sequence of int or None, default=None
        The measured columns, as columns of the dataset generated without measurements, after its
        column shuffle. Shuffling the columns moves them again with the measurement
        columns, and ``measurements.parents`` names where each one is. ``None`` measures the
        ``share`` of the columns, or every column when ``share`` is ``None`` too.
    share : float or None, default=None
        The share of the columns to measure, in ``(0, 1]``, rounded to a whole number of at least
        one column; the columns are chosen at random using the model's seed. Given without
        ``columns``.
    noise_scale : float, default=0.5
        The standard deviation of the measurement noise as a multiple of the standard deviation
        of the measured column, finite and positive. The default gives each measurement a
        reliability of ``1 / (1 + 0.5**2) = 0.8``.
    noise : Noise or None, default=None
        The family of the measurement noise, from :mod:`andrey.data.noise`, without
        ``heteroscedastic`` or ``variance_range``. ``None`` is Gaussian.

    Returns
    -------
    NoisyChildren

    Raises
    ------
    ValueError
        If ``columns`` is empty or holds a repeated, negative, or fractional column, ``columns``
        and ``share`` are both given, ``share`` is not in ``(0, 1]``, ``noise_scale`` is not
        finite and positive, or ``noise`` sets its own scales.

    Examples
    --------
    >>> from andrey.data.measurement import noisy_children
    >>> noisy_children([0, 2], noise_scale=1.0).columns
    (0, 2)
    """
    chosen = None
    if columns is not None:
        if share is not None:
            raise ValueError("noisy_children takes columns or a share, not both")
        listed = list(columns)
        whole = all(
            isinstance(c, int | np.integer) and not isinstance(c, bool) and c >= 0 for c in listed
        )
        if not listed or not whole or len(set(listed)) != len(listed):
            raise ValueError(
                f"columns must be distinct whole numbers >= 0, at least one, got {listed!r}"
            )
        chosen = tuple(sorted(int(c) for c in listed))
    if share is not None and not (np.isfinite(share) and 0 < share <= 1):
        raise ValueError(f"share must be in (0, 1], got {share!r}")
    if not (np.isfinite(noise_scale) and noise_scale > 0):
        raise ValueError(f"noise_scale must be finite and positive, got {noise_scale!r}")
    family = gaussian() if noise is None else noise
    if not isinstance(family, Noise):
        raise ValueError(f"noise must be a family of andrey.data.noise, got {noise!r}")
    if family.heteroscedastic or family.variance_range is not None:
        raise ValueError(
            "measurement noise takes its scale from noise_scale; give a noise family without "
            "heteroscedastic=True or a variance_range"
        )
    return NoisyChildren(
        columns=chosen,
        share=None if share is None else float(share),
        noise_scale=float(noise_scale),
        noise=family,
    )


def append(
    ds: CausalDataset,
    spec: NoisyChildren,
    root: np.random.SeedSequence,
    model: np.random.SeedSequence,
    *,
    scale: str,
    shuffle: bool,
) -> CausalDataset:
    """Return ``ds`` with the measurement columns of ``spec`` among its columns.

    The measured columns and the column order come from independent random streams for measurements
    of ``model`` and the noise from that of ``root``, so no other random value depends on them. The
    measurement columns are first placed after the columns of ``ds``; under ``shuffle`` one
    permutation then orders all of them, and the graph, ``params``, ``targets``, and the record are
    relabeled by it. The latent nodes stay last.
    """
    n, n_obs = ds.data.shape
    measured = _measured(spec, n_obs, component_rng(model, MEASUREMENT, _CHOICE))
    k = measured.size
    values = ds.data[:, measured].astype(np.float64)
    sd = values.std(axis=0)
    if np.any(sd == 0):
        raise ValueError(
            f"columns {measured[sd == 0].tolist()} are constant over the rows; a measurement "
            "takes its noise scale from the measured column's standard deviation"
        )
    noise_sd = spec.noise_scale * sd
    children = values + spec.noise.sample(n, noise_sd, component_rng(root, MEASUREMENT, _NOISE))
    if scale == "standardize":
        children = standardize(children)
    elif scale == "rescale":
        children /= children.std(axis=0)
    elif scale == "unitless":
        children /= np.sqrt(1.0 + spec.noise_scale**2)
    data = np.concatenate([ds.data, children.astype(ds.data.dtype)], axis=1)

    # Before the column order, the measurement nodes take the labels n_obs .. n_obs + k - 1 and
    # the latent nodes move up. ``order[j]`` is that label of final node ``j``: the columns in
    # their output order, then the latents, as in ``SCM.sample``.
    d = ds.graph.n_nodes + k
    edges = np.where(ds.params.edges >= n_obs, ds.params.edges + k, ds.params.edges)
    nodes = n_obs + np.arange(k)
    columns = column_order(model, n_obs + k, shuffle, stream=(MEASUREMENT, _ORDER))
    order = np.concatenate([columns, np.arange(n_obs + k, d)])
    final = np.argsort(order)
    data = np.take(data, columns, axis=1)  # C order
    types = ds.graph.node_types
    if types is not None:
        types = np.concatenate([types[:n_obs], np.full(k, OBSERVED, types.dtype), types[n_obs:]])
    graph = dag_truth(
        final[np.concatenate([edges[:, 0], measured])],
        final[np.concatenate([edges[:, 1], nodes])],
        d,
        node_types=types,
    )
    scales = ds.params.noise_scales
    params = replace(
        ds.params,
        edges=final[edges],
        noise_scales=np.concatenate([scales[:n_obs], noise_sd, scales[n_obs:]])[order],
    )
    record = Measurements(
        parents=dict(sorted((int(final[v]), int(final[c])) for v, c in zip(nodes, measured))),
        noise=spec.noise.name,
        noise_scale=spec.noise_scale,
    )
    targets = ds.targets
    if targets is not None:
        targets = {env: sorted(int(final[c]) for c in cols) for env, cols in targets.items()}
    model_index = np.concatenate([np.asarray(ds.provenance["column_order"], dtype=np.int64), nodes])
    options = spec.noise.options
    config = {
        **ds.provenance["config"],
        "measurements": {
            "columns": measured.tolist(),
            "noise_scale": spec.noise_scale,
            "noise": spec.noise.name,
            **({"noise_params": options} if options else {}),
        },
    }
    return replace(
        ds,
        data=data,
        graph=graph,
        params=params,
        measurements=record,
        targets=targets,
        provenance={
            **ds.provenance,
            "column_order": model_index[columns].tolist(),
            "config": config,
        },
    )


def _measured(spec: NoisyChildren, n_obs: int, rng: np.random.Generator) -> np.ndarray:
    """Return the measured columns of ``n_obs``, ascending: the spec's own, or chosen at random."""
    if spec.columns is not None:
        if spec.columns[-1] >= n_obs:
            raise ValueError(
                f"measurements name columns {list(spec.columns)}, and the data have {n_obs}"
            )
        return np.array(spec.columns, dtype=np.int64)
    if spec.share is None:
        return np.arange(n_obs, dtype=np.int64)
    k = max(1, int(round(spec.share * n_obs)))
    return np.sort(rng.choice(n_obs, size=k, replace=False)).astype(np.int64)


# The magnitude range of every weight of a measurement model; the sign is random [3]_.
_WEIGHT_RANGE = (0.5, 2.0)


@dataclass(frozen=True, kw_only=True)
class _UniformFifthPower(Noise):
    """A uniform variable on ``[-1, 1]`` raised to the fifth power [3]_, scaled to variance 1."""

    name: str = "uniform_fifth_power"

    def _standard(self, shape, rng):
        return rng.uniform(-1.0, 1.0, size=shape) ** 5 * np.sqrt(11.0)  # E[u**10] = 1 / 11


def _signed_weights(count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` weights, uniform in magnitude on :data:`_WEIGHT_RANGE`, each with a random sign."""
    return rng.uniform(*_WEIGHT_RANGE, count) * rng.choice([-1.0, 1.0], count)


def sample_measurement_model(
    *,
    n_latents: int,
    n: int,
    seed: int,
    indicators: int = 3,
    noise: Noise | None = None,
    scale: str = "standardize",
    shuffle: bool = True,
) -> CausalDataset:
    """Generate hidden variables that cause one another, each observed through pure indicators.

    The model is linear with non-Gaussian noise, the latent-variable model of Xie et al. [1]_.
    Every hidden variable, a latent, is a cause of every later one, as in the paper's simulations
    with two and with three latents, so the latents have one causal order. Each latent has
    ``indicators`` observed children, each with that latent as its only parent, and no observed
    variable causes another variable. Every weight is uniform in magnitude on ``[0.5, 2]`` with
    a random sign, the paper's range, and every variable is the weighted sum of its parents plus
    its own noise.

    Parameters
    ----------
    n_latents : int
        The number of hidden variables, at least 1. The paper's simulations of pure indicators
        have two and three. Each latent adds the effects of every earlier one, so the values
        of the later latents grow with their number, and the model suits a few latents.
    n : int
        The number of rows, at least 2.
    seed : int
        The seed of every random choice. The same arguments and seed give the same dataset.
    indicators : int, default=3
        The number of observed indicators of each latent, at least 2. The paper's simulations
        give each latent two or three. Two is the fewest with which its method can find a
        latent, and a model of one latent needs three.
    noise : Noise or None, default=None
        The family of every variable's noise, from :mod:`andrey.data.noise`. ``None`` is the
        paper's: a uniform variable on ``[-1, 1]`` raised to the fifth power, here scaled to
        variance 1, which changes every variable by one common factor.
        The method's guarantee needs non-Gaussian noise, so Gaussian noise gives a model it
        cannot identify.
    scale : {"standardize", "raw"}, default="standardize"
        How the columns are scaled. ``"standardize"`` z-scores each column, so its variance
        says nothing of the model; ``"raw"`` keeps the values as generated.
    shuffle : bool, default=True
        Whether the columns come in a random order set by the seed. With ``False`` the indicators
        of the first latent come first, then those of the second, and so on.

    Returns
    -------
    CausalDataset
        ``data`` holds the ``n_latents * indicators`` indicators, one per column. ``graph`` is
        the DAG over the indicators and, after them, the latents in causal order, flagged in
        ``graph.node_types``: each latent points to its indicators and to every later latent.
        It is the graph :func:`~andrey.gin` returns when it finds every cluster and the
        latents' order. ``params`` holds the model as generated, before any scaling: each edge's
        weight and each node's noise standard deviation. ``provenance["column_order"][j]`` is
        the index column ``j`` has with ``shuffle=False``.

    Raises
    ------
    ValueError
        If ``n_latents`` is below 1, ``indicators`` or ``n`` below 2, ``noise`` is not a family
        of :mod:`andrey.data.noise`, or ``scale`` is not one of its choices.
    OverflowError
        If the values of the latents, which grow down their causal order, pass what a column
        and its variance can hold; this takes many hundreds of latents.

    Notes
    -----
    **When to use.** Generate data for :func:`~andrey.gin`, or for another method that learns hidden
    variables from their indicators: the graph is the one GIN can identify, the clusters of
    indicators and the causal order of their latents [1]_. The latents have no column. For
    hidden common causes of variables that also cause one another, use ``latents=`` on
    :func:`~andrey.data.sample_scm`; for a noisy copy of an observed variable, use
    :func:`noisy_children`.

    References
    ----------
    .. [1] Xie, F., Cai, R., Huang, B., Glymour, C., Hao, Z., and Zhang, K. (2020). Generalized
       independent noise condition for estimating latent variable causal graphs. Advances in
       Neural Information Processing Systems 33 (NeurIPS 2020).

    Examples
    --------
    >>> import andrey.data as data
    >>> ds = data.sample_measurement_model(n_latents=2, n=500, seed=0)
    >>> ds.data.shape, ds.graph.n_nodes, int((ds.graph.node_types == 1).sum())
    ((500, 6), 8, 2)
    """
    for name, value, least in (
        ("n_latents", n_latents, 1),
        ("indicators", indicators, 2),
        ("n", n, 2),
    ):
        whole = isinstance(value, int | np.integer) and not isinstance(value, bool)
        if not whole or value < least:
            raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    n_latents, indicators, n = int(n_latents), int(indicators), int(n)
    family = _UniformFifthPower() if noise is None else noise
    if not isinstance(family, Noise):
        raise ValueError(f"noise must be a family of andrey.data.noise, got {noise!r}")
    if scale not in ("standardize", "raw"):
        raise ValueError(f"scale must be 'standardize' or 'raw', got {scale!r}")

    root = np.random.SeedSequence(seed)
    model_rng = component_rng(root, WEIGHTS)
    n_obs = n_latents * indicators
    d = n_obs + n_latents
    # Before the column order, indicator c measures latent cluster[c], and latent j is node
    # n_obs + j, a child of every earlier latent.
    cluster = np.repeat(np.arange(n_latents), indicators)
    causes, effects = np.triu_indices(n_latents, k=1)
    latent_weights = _signed_weights(causes.size, model_rng)
    loadings = _signed_weights(n_obs, model_rng)
    noise_scales = family.sample_scales(d, model_rng)
    innovations = family.sample(n, noise_scales, component_rng(root, NOISE))

    between = np.zeros((n_latents, n_latents))  # [cause, effect]
    between[causes, effects] = latent_weights
    latent = np.zeros((n, n_latents))
    with np.errstate(over="ignore", invalid="ignore"):  # an overflow raises below
        for j in range(n_latents):
            latent[:, j] = latent[:, :j] @ between[:j, j] + innovations[:, n_obs + j]
        values = latent[:, cluster] * loadings + innovations[:, :n_obs]
        spread = values.std(axis=0)  # not finite when a value or its square overflows
    if not np.all(np.isfinite(spread)):
        raise OverflowError(
            "generated data has non-finite values: the latents' values grow down their causal "
            "order; use fewer latents"
        )

    columns = column_order(root, n_obs, shuffle)
    final = np.argsort(columns)  # the output column of each indicator
    data = np.ascontiguousarray(values[:, columns])
    if scale == "standardize":
        data = standardize(data)
    parents = np.concatenate([n_obs + cluster, n_obs + causes])
    children = np.concatenate([final, n_obs + effects])
    types = np.concatenate([np.full(n_obs, OBSERVED), np.full(n_latents, LATENT)]).astype(np.int8)
    options = family.options
    return CausalDataset(
        data=data,
        graph=dag_truth(parents, children, d, node_types=types),
        report=QAReport(scale=scale),
        provenance={
            "root_entropy": str(root.entropy),
            "spawn_key": list(root.spawn_key),
            "seed_scheme": _SEED_SCHEME,
            "column_order": columns.tolist(),
            "config": {
                "model": "measurement_model",
                "n_latents": int(n_latents),
                "indicators": int(indicators),
                "noise": family.name,
                **({"noise_params": options} if options else {}),
                **({"heteroscedastic": True} if family.heteroscedastic else {}),
                **(
                    {}
                    if family.variance_range is None
                    else {"variance_range": list(family.variance_range)}
                ),
                "n": n,
                "scale": scale,
                "shuffle": bool(shuffle),
            },
            "versions": {"andrey": andrey.__version__, "numpy": np.__version__},
        },
        params=SCMParams(
            edges=np.column_stack([parents, children]),
            weights=np.concatenate([loadings, latent_weights]),
            noise_scales=np.concatenate([noise_scales[:n_obs][columns], noise_scales[n_obs:]]),
            functional="linear",
            noise=family.name,
        ),
    )
