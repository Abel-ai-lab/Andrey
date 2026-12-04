"""Groups of datasets that share one causal graph and differ in their weights and noise.

:func:`sample_groups` generates the model :func:`~andrey.multi_group_direct_lingam` fits [1]_: every
group is a linear model with non-Gaussian noise over the same variables in the same causal order,
with weights and noise distributions of its own. The returned :class:`GroupedDataset` holds the
groups, the graph they share, and each group's weights.

References
----------
.. [1] Shimizu, S. (2012). Joint estimation of linear non-Gaussian acyclic models.
   Neurocomputing 81, 104-107.
.. [2] Bach, F. R., and Jordan, M. I. (2002). Kernel independent component analysis. Journal of
   Machine Learning Research 3, 1-48.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from andrey.core.structure import GraphStructure

from .graphs import dag_truth
from .noise import Noise, exponential, laplace, student_t, uniform
from .scm import GRAPH, NOISE, WEIGHTS, column_order, component_rng, dataset_provenance, named_graph

__all__ = ["GroupedDataset", "sample_groups"]

# The simulation of Shimizu (2012), Sect. 4: the magnitude range of a weight, whose sign is
# random; the range of a noise variance; and the standard deviation of a variable's constant mean.
_WEIGHT_RANGE = (0.5, 1.5)
_NOISE_VARIANCE = (1.0, 3.0)
_MEAN_SD = 2.0

# The densities of Bach and Jordan (2002), Figure 5, that are one family each: (a) to (e).
_DENSITIES: tuple[Noise, ...] = (
    student_t(df=3.0),
    laplace(),
    uniform(),
    student_t(df=5.0),
    exponential(),
)


@dataclass(frozen=True, kw_only=True)
class GroupedDataset:
    """Groups of datasets over the same variables, with the graph they share and their weights.

    Parameters
    ----------
    groups : tuple of np.ndarray, each of shape (n_g, d)
        One dataset per group, the columns in the same order in every group. The tuple is the
        input :func:`~andrey.multi_group_direct_lingam` takes.
    graph : GraphStructure
        The true DAG, the same in every group.
    weights : np.ndarray of shape (n_groups, d, d)
        ``weights[g, i, j]`` is the weight of the edge ``i -> j`` in group ``g``. It is in the
        units of ``groups[g]``, and ``0`` where the graph has no such edge.
    provenance : dict
        Reproducibility metadata: the seed, the column order, the settings, and the package
        versions. ``config["noise_family"]`` is the given family's name, ``None`` for the default
        noise. ``config["noise"][g][j]`` holds the family of the noise of column ``j`` in group
        ``g`` and its standard deviation as generated, ``scale``.
    """

    groups: tuple[np.ndarray, ...]
    graph: GraphStructure
    weights: np.ndarray
    provenance: dict


def _whole(name: str, value: object, least: int) -> int:
    """Return ``value`` as an ``int``, a whole number of at least ``least``, or raise."""
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < least:
        raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    return int(value)


def sample_groups(
    *,
    d: int,
    n: int | Sequence[int],
    seed: int,
    n_groups: int = 10,
    density: float | None = None,
    noise: Noise | None = None,
    scale: str = "standardize",
    shuffle: bool = True,
) -> GroupedDataset:
    """Generate grouped datasets that share one causal graph, each with its own weights and noise.

    Every group is a linear model over the same ``d`` variables: each variable is the weighted
    sum of its parents plus independent non-Gaussian noise, the model of Shimizu [1]_. The groups
    share one Erdos-Renyi DAG, so one causal order. Each group samples its own weights, uniform in
    magnitude on ``[0.5, 1.5]`` with a random sign, and its own noise, the values of the paper's
    simulation. The paper's simulation also generates a separate edge set for each group; here
    every group has every edge of the graph.

    Parameters
    ----------
    d : int
        The number of variables, at least 2. The paper's simulation has 10.
    n : int or sequence of int
        The number of rows of each group, at least 2: one number for all, or one per group. The
        paper's simulation gives five groups 50 rows and five groups 100.
        :func:`~andrey.multi_group_direct_lingam` takes groups of at least ``d + 1`` rows.
    seed : int
        The seed of every random choice. The same arguments and seed give the same groups.
    n_groups : int, default=10
        The number of groups, at least 1. The default is the paper's.
        :func:`~andrey.multi_group_direct_lingam` takes two or more.
    density : float or None, default=None
        The mean number of neighbors of a variable in the graph, which has
        ``round(density * d / 2)`` edges. ``None`` is ``d / 2``, the paper's mean, where a
        variable is adjacent to half of the variables on average; the paper samples each edge on
        its own, so its number of edges varies.
    noise : Noise or None, default=None
        The family of every variable's noise, from :mod:`andrey.data.noise`. ``None`` follows
        the paper: each variable of each group takes one of five non-Gaussian families at random and
        a variance uniform on ``[1, 3]``. The families are the Student t with 3 and with 5 degrees
        of freedom, the Laplace, the uniform, and the exponential; the paper samples from 18
        densities [2]_, of which these five are single families. A given family applies to
        every variable of every group with the scales it sets, a variance of 1 unless it says
        otherwise.
        The model is identified with non-Gaussian noise, so Gaussian noise gives groups whose
        causal order a method cannot learn from them.
    scale : {"standardize", "raw"}, default="standardize"
        How the columns are scaled. ``"standardize"`` z-scores each column of each group, so its
        variance says nothing of the causal order; ``"raw"`` keeps the values as generated, with
        the constant sampled from ``N(0, 4)`` that the paper adds to each variable as its mean.
    shuffle : bool, default=True
        Whether the columns come in a random order set by the seed, the same in every group. With
        ``False`` they keep the order in which the graph was generated.

    Returns
    -------
    GroupedDataset
        ``groups`` holds one ``(n_g, d)`` array per group, ``graph`` the DAG they share, and
        ``weights[g, i, j]`` the weight of ``i -> j`` in group ``g`` in the units of the returned
        columns: under ``"standardize"`` the sampled weight times the standard deviation of column
        ``i`` over that of column ``j``. ``provenance["column_order"][j]`` is the index column
        ``j`` has with ``shuffle=False``.

    Raises
    ------
    ValueError
        If ``d`` or a group's ``n`` is below 2, ``n_groups`` below 1, ``n`` does not have one
        entry per group, ``density`` is outside ``[0, d - 1]``, ``noise`` is not a family of
        :mod:`andrey.data.noise`, or ``scale`` is not one of its choices.
    OverflowError
        If the values, whose variance grows down the causal order, pass what a column and its
        variance can hold, as on a dense graph of thousands of variables.

    Notes
    -----
    **When to use.** Generate data for :func:`~andrey.multi_group_direct_lingam`, or for another
    method that learns one causal order from several datasets: every group has the same graph
    and its own weights, and the result holds each group's weights [1]_. For one dataset, use
    :func:`~andrey.data.sample_scm`. For environments that differ by interventions on chosen
    variables, use ``envs=`` on :meth:`~andrey.data.SCM.sample`.

    References
    ----------
    .. [1] Shimizu, S. (2012). Joint estimation of linear non-Gaussian acyclic models.
       Neurocomputing 81, 104-107.
    .. [2] Bach, F. R., and Jordan, M. I. (2002). Kernel independent component analysis. Journal
       of Machine Learning Research 3, 1-48.

    Examples
    --------
    >>> import andrey.data as data
    >>> grouped = data.sample_groups(d=5, n=200, seed=0, n_groups=3)
    >>> [group.shape for group in grouped.groups], grouped.weights.shape
    ([(200, 5), (200, 5), (200, 5)], (3, 5, 5))
    """
    d = _whole("d", d, 2)
    n_groups = _whole("n_groups", n_groups, 1)
    if isinstance(n, Sequence | np.ndarray):
        sizes = [_whole("n", size, 2) for size in n]
        if len(sizes) != n_groups:
            raise ValueError(f"n must have one entry per group, {n_groups}, got {len(sizes)}")
    else:
        sizes = [_whole("n", n, 2)] * n_groups
    if noise is not None and not isinstance(noise, Noise):
        raise ValueError(f"noise must be a family of andrey.data.noise, got {noise!r}")
    if scale not in ("standardize", "raw"):
        raise ValueError(f"scale must be 'standardize' or 'raw', got {scale!r}")
    try:
        spec = named_graph("erdos_renyi", d, d / 2 if density is None else density)
    except ValueError as error:
        raise ValueError(f"density: {error}") from None

    root = np.random.SeedSequence(seed)
    _, draw = spec.materialize(component_rng(root, GRAPH))
    order = column_order(root, d, shuffle)  # the original node index of each column
    column = np.argsort(order)

    # Each group is generated over the nodes as the graph numbers them, then listed in column order,
    # so the shuffle moves the columns and changes no value.
    groups, weights, families = [], np.zeros((n_groups, d, d)), []
    for g, size in enumerate(sizes):
        model_rng = component_rng(root, WEIGHTS, g)
        m = draw.parents.size
        weight_matrix = np.zeros((d, d))
        weight_matrix[draw.parents, draw.children] = model_rng.uniform(
            *_WEIGHT_RANGE, m
        ) * model_rng.choice([-1.0, 1.0], m)
        if noise is None:
            chosen = [_DENSITIES[k] for k in model_rng.integers(len(_DENSITIES), size=d)]
            scales = np.sqrt(model_rng.uniform(*_NOISE_VARIANCE, d))
        else:
            chosen = [noise] * d
            scales = noise.sample_scales(d, model_rng)
        means = _MEAN_SD * model_rng.standard_normal(d)
        noise_rng = component_rng(root, NOISE, g)
        values = np.column_stack(
            [
                family.sample(size, scales[v : v + 1], noise_rng)[:, 0]
                for v, family in enumerate(chosen)
            ]
        )
        with np.errstate(over="ignore", invalid="ignore"):  # an overflow raises below
            for v in draw.topo_order:
                into = np.flatnonzero(weight_matrix[:, v])
                values[:, v] += values[:, into] @ weight_matrix[into, v]
            sd = values.std(axis=0)  # not finite when a value or its square overflows
        if not np.all(np.isfinite(sd)):
            raise OverflowError(
                "generated data has non-finite values: the variance grows down the causal "
                "order; reduce the density or the number of variables"
            )
        if scale == "standardize":
            values = (values - values.mean(axis=0)) / sd
            weight_matrix *= sd[:, None] / sd[None, :]
        else:
            values += means
        groups.append(np.ascontiguousarray(values[:, order]))
        weights[g] = weight_matrix[np.ix_(order, order)]
        families.append(
            [
                {"name": chosen[v].name, **chosen[v].options, "scale": float(scales[v])}
                for v in order
            ]
        )

    provenance = dataset_provenance(
        root,
        root,
        order,
        spec,
        d,
        {
            "functional": "linear",
            "noise": families,
            "noise_family": None if noise is None else noise.name,
            **({"heteroscedastic": True} if noise is not None and noise.heteroscedastic else {}),
            **(
                {}
                if noise is None or noise.variance_range is None
                else {"variance_range": list(noise.variance_range)}
            ),
            "n": sizes,
            "scale": scale,
            "shuffle": bool(shuffle),
        },
    )
    return GroupedDataset(
        groups=tuple(groups),
        graph=dag_truth(column[draw.parents], column[draw.children], d),
        weights=weights,
        provenance=provenance,
    )
