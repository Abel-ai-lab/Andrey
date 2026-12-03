"""Conditionally parametric causal models: each variable's law given its parents is in one family.

:func:`sample_cpcm` draws a DAG whose roots are standard Gaussian and whose other variables follow
one parametric family (Gaussian, Gumbel, exponential, Pareto, Poisson, Gamma, or negative binomial)
with parameters that are smooth functions of the parents: the conditionally parametric causal model
of Bodik and Chavez-Demoulin (2025), which :func:`~andrey.cpcm` and :func:`~andrey.cpcm_graph` fit.
The values are raw, so positive and count variables keep their support. ``parameters`` returns
the parameters each value was drawn with.

As in :mod:`andrey.data.scm`, the graph, the coefficients, and the samples each come from their own
stream of the seed, so a change to one leaves the others' draws unchanged.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import interpolate, special, stats

from . import qa
from .dataset import CausalDataset, SCMParams
from .graphs import dag_truth
from .scm import (
    GRAPH,
    NOISE,
    WEIGHTS,
    column_order,
    component_rng,
    dataset_provenance,
    named_graph,
)

__all__ = ["sample_cpcm"]

# The parameter function of Bodik and Chavez-Demoulin (2025), Appendix B.2: values from 0.5 to 5,
# from spline coefficients uniform on (-2, 2).
_THETA_RANGE = (0.5, 5.0)
_COEFFICIENT_RANGE = (-2.0, 2.0)
# The least rate of the exponential graphs of the same paper's Section 6.4, as its code draws them.
_LEAST_RATE = 0.1
_PARAMETERS = ("spline", "inverse_sum")
_ROOT = "gaussian_fixed_scale"

Quantile = Callable[[np.ndarray, np.ndarray, "np.ndarray | float"], np.ndarray]

# Each family's quantile function of a uniform ``u`` at the parameter function ``theta`` and the
# family's second parameter ``second``; ``theta`` is the parameter named in :func:`sample_cpcm`.
_QUANTILES: dict[str, Quantile] = {
    "gaussian": lambda u, theta, second: theta + second * special.ndtri(u),
    "gaussian_fixed_scale": lambda u, theta, second: theta + second * special.ndtri(u),
    "exponential": lambda u, theta, second: -np.log1p(-u) / theta,
    "pareto": lambda u, theta, second: np.exp(-np.log1p(-u) / theta),
    "poisson": lambda u, theta, second: stats.poisson.ppf(u, theta),
    "gamma": lambda u, theta, second: special.gammaincinv(theta, u) / second,
    "gamma_fixed_shape": lambda u, theta, second: special.gammaincinv(second, u) / theta,
    "gumbel": lambda u, theta, second: theta - second * np.log(-np.log(u)),
    "gumbel_fixed_scale": lambda u, theta, second: theta - second * np.log(-np.log(u)),
    "negative_binomial": lambda u, theta, second: stats.nbinom.ppf(
        u, second, second / (second + theta)
    ),
}
# The families whose second parameter varies with the parents, and those where it is a constant;
# the negative binomial's size varies unless a constant is given.
_VARYING = ("gaussian", "gamma", "gumbel", "negative_binomial")
_CONSTANT = ("gaussian_fixed_scale", "gamma_fixed_shape", "gumbel_fixed_scale", "negative_binomial")
_LEAST = {"exponential": 0.0, "gamma": 0.0, "gamma_fixed_shape": 0.0, "pareto": 1.0}


def natural_spline_basis(x: np.ndarray) -> np.ndarray:
    """Return the natural cubic spline basis of ``x`` with three degrees of freedom.

    The basis is that of R's ``splines::ns(x, df = 3)``: cubic B-splines with interior knots at the
    terciles of ``x`` and boundary knots at its least and greatest value, without the intercept,
    restricted to the functions whose second derivative is 0 at both boundary knots. An interior
    knot equal to a boundary knot moves inside by one eighth of the distance to the nearest other
    knot, as in R.

    Parameters
    ----------
    x : np.ndarray of shape (n,)
        The values; the knots come from them.

    Returns
    -------
    np.ndarray of shape (n, 3)
        The basis at each value of ``x``.

    Raises
    ------
    ValueError
        If more than two thirds of ``x`` are its least value, or its greatest: the terciles then
        equal a boundary knot and no basis exists.
    """
    x = np.asarray(x, dtype=np.float64)
    low, high = float(x.min()), float(x.max())
    knots = np.quantile(x, [1 / 3, 2 / 3])
    for boundary in (low, high):
        tied = knots == boundary
        if tied.all():
            raise ValueError(
                "the natural spline basis needs a variable whose terciles are not both its "
                f"least or its greatest value; both are {boundary:g}"
            )
        if tied.any():  # two knots, so the other one is the nearest
            knots[tied] += (knots[~tied][0] - boundary) / 8.0
    all_knots = np.concatenate([np.full(4, low), knots, np.full(4, high)])
    splines = interpolate.BSpline(all_knots, np.eye(6), 3)
    # The functions with no curvature at the boundaries are the null space of the two constraints.
    constraints = splines.derivative(2)(np.array([low, high]))[:, 1:]
    q, _ = np.linalg.qr(constraints.T, mode="complete")
    return splines(x)[:, 1:] @ q[:, 2:]


def _node_parameters(
    family: str, parents: np.ndarray, coefficients: np.ndarray | None, constant: float | None
) -> tuple[np.ndarray, np.ndarray | float]:
    """Return a node's parameter function and second parameter at its parents' values.

    ``parents`` holds one column per parent and ``coefficients`` one row of three spline
    coefficients per parent, or ``None`` for the rate ``max(0.1, 1 / sum |parent|)``. The second
    parameter is ``constant`` when one is set, ``1 + sum |parent|`` for a family where it varies,
    and ``nan`` for a one-parameter family.
    """
    total = np.abs(parents).sum(axis=1)
    if coefficients is None:
        with np.errstate(divide="ignore"):
            theta = np.maximum(_LEAST_RATE, 1.0 / total)
    else:
        inner = sum(
            natural_spline_basis(parents[:, k]) @ coefficients[k] for k in range(parents.shape[1])
        )
        low, high = _THETA_RANGE
        theta = low + (high - low) * (np.tanh(inner) + 1.0) / 2.0
    if constant is not None:
        return theta, constant
    return theta, 1.0 + total if family in _VARYING else np.nan


def _constant(family: str, constant: float | None) -> float | None:
    """Return the constant second parameter of ``family``, or ``None`` if it has none."""
    if family not in _QUANTILES:
        raise ValueError(f"unknown family {family!r}; supported: {sorted(_QUANTILES)}")
    if family not in _CONSTANT:
        if constant is not None:
            raise ValueError(f"family {family!r} has no constant parameter; leave constant unset")
        return None
    if constant is None:
        if family in _VARYING:
            return None
        if family != "gaussian_fixed_scale":
            raise ValueError(
                f"family {family!r} needs constant, the value of its constant parameter: the "
                "model's paper sets none"
            )
        return 1.0
    if not (np.isfinite(constant) and constant > 0):
        raise ValueError(f"constant must be a positive number, got {constant}")
    return float(constant)


def sample_cpcm(
    *,
    family: str,
    graph: str = "erdos_renyi",
    d: int = 2,
    n: int,
    seed: int,
    density: float | None = None,
    constant: float | None = None,
    parameter: str = "spline",
    shuffle: bool = True,
) -> CausalDataset:
    """Sample a conditionally parametric causal model: each effect given its causes is in a family.

    Parameters
    ----------
    family : str
        The family of each variable that has parents, given them; one of the ten in Notes.
    graph : {"erdos_renyi", "scale_free", "small_world", "hub"}, default="erdos_renyi"
        The random graph the DAG is drawn from, as for :func:`~andrey.data.sample_scm`.
    d : int, default=2
        Node count. The default is a cause and its effect.
    n : int
        Sample count.
    seed : int
        Root seed.
    density : float or None, default=None
        Mean total degree (``2 * |E| / d``) of the graph. ``None`` takes ``min(2, d - 1)``: the
        one edge of a pair, and ``d`` edges on more variables, the number the random graphs of
        Bodik and Chavez-Demoulin (2025, Section 6.4) have on average. A ``graph`` that cannot
        draw that degree on ``d`` nodes, as ``"scale_free"`` on a pair, needs ``density``.
    constant : float or None, default=None
        The value of the parameter a family holds constant, positive. It is the standard
        deviation of ``"gaussian_fixed_scale"``, where ``None`` takes 1, the scale of
        ``"gumbel_fixed_scale"``, and the shape of ``"gamma_fixed_shape"``; these two need it.
        Under ``"negative_binomial"`` it is one size for all rows, and ``None`` takes the size of
        the paper's simulations, ``s`` in Notes, which follows the parents. No other family takes
        it.
    parameter : {"spline", "inverse_sum"}, default="spline"
        The parameter function ``theta`` of a variable with parents; see Notes. ``"spline"`` is
        that of the paper's pairs (Appendix B.2). ``"inverse_sum"``, under ``"exponential"`` only,
        is the rate of the paper's graphs (Section 6.4): one over the sum of the parents' absolute
        values, and at least 0.1.
    shuffle : bool, default=True
        Shuffle the columns with a permutation from the seed's own column stream, and relabel the
        true graph and the parameters to match, as for :func:`~andrey.data.sample_scm`.
        ``provenance["column_order"][j]`` is the index column ``j`` has with ``shuffle=False``.

    Returns
    -------
    CausalDataset
        ``data``, shape ``(n, d)``, holds the raw values, counts as whole floating-point numbers;
        ``graph`` is the true DAG. ``params.weights``, shape ``(m, 3)``, holds the three spline
        coefficients of each edge, and is empty under ``parameter="inverse_sum"``, which has
        none; ``params.noise_scales`` is 1 for a root and ``nan`` elsewhere.
        ``provenance["config"]["families"]`` names each column's family, a root's being
        ``"gaussian_fixed_scale"``, ``provenance["config"]["constant"]`` holds the constant
        parameter, ``None`` where there is none, and ``provenance["config"]["parameter"]`` the
        parameter function. ``andrey.data.cpcm.parameters`` returns the parameters of every
        value.

    Raises
    ------
    ValueError
        If ``family`` or ``graph`` names none, ``d`` is less than 2, ``density`` is outside what
        the graph can draw, ``constant`` is missing for a family that needs it, given for one that
        has none, or not positive, ``parameter`` names none or is ``"inverse_sum"`` under a family
        other than ``"exponential"``, or the terciles of a parent both equal its least or its
        greatest value, so that it has no spline basis.
    OverflowError
        If a value is not finite or is outside the family's support, as a Gamma value that
        underflows to 0 below a parent with very large values.

    Notes
    -----
    **When to use.** The sample scores :func:`~andrey.cpcm` on a pair (``d=2``) and
    :func:`~andrey.cpcm_graph` on a graph: data from the model the two fit, with a known
    direction or DAG. The one draw outside it is ``"negative_binomial"`` without ``constant``,
    whose size follows the parents. ``provenance["config"]["families"]`` is the ``family``
    argument that names each column's own family. :func:`~andrey.data.sample_scm` standardizes
    by default, which moves a positive or count variable off its support; these values are raw.

    A root is standard Gaussian. A variable with parents ``x_1, ..., x_p`` is the quantile function
    of its family at a uniform draw (Bodik and Chavez-Demoulin, 2025, Definition 2), with the
    parameter function of the paper's Appendix B.2,
    ``theta = 0.5 + 4.5 * (tanh(sum_k b(x_k) @ u_k) + 1) / 2``, between 0.5 and 5. ``b`` is the
    natural cubic spline basis with three degrees of freedom of
    ``andrey.data.cpcm.natural_spline_basis``, and each of the three coefficients ``u_k`` of
    an edge is uniform on ``(-2, 2)``. With one parent this is the paper's function. The sum over
    several parents, and ``s = 1 + sum_k |x_k|`` below for more than one parent, extend it. The
    knots of ``b`` are quantiles of the sampled parent, so ``theta`` at a given value depends on
    the sample, as in the paper's simulations.

    ================================  ==============================================
    ``family``                        Law of a variable given its parents
    ================================  ==============================================
    ``"gaussian"``                    Gaussian, mean ``theta``, standard deviation ``s``
    ``"gaussian_fixed_scale"``        Gaussian, mean ``theta``, standard deviation ``constant``
    ``"exponential"``                 exponential, rate ``theta``
    ``"pareto"``                      Pareto, scale 1, shape ``theta``
    ``"poisson"``                     Poisson, mean ``theta``
    ``"gamma"``                       Gamma, shape ``theta``, rate ``s``
    ``"gamma_fixed_shape"``           Gamma, shape ``constant``, rate ``theta``
    ``"gumbel"``                      Gumbel, location ``theta``, scale ``s``
    ``"gumbel_fixed_scale"``          Gumbel, location ``theta``, scale ``constant``
    ``"negative_binomial"``           negative binomial, mean ``theta``, size ``s`` or ``constant``
    ================================  ==============================================

    The Gaussian, exponential, Pareto, Poisson, Gamma, and negative binomial laws are those of the
    paper's simulations. The Gumbel laws follow the Gaussian ones, and ``"gamma_fixed_shape"`` is
    the exponential law at ``constant=1``. The negative binomial of the paper's simulations has
    the size ``s``, which follows the parent; with ``constant`` it has one size for all rows, the
    law :func:`~andrey.cpcm` fits.

    Under ``parameter="inverse_sum"`` the rate of an exponential variable is
    ``theta = max(0.1, 1 / sum_k |x_k|)``, so that its mean is the sum of its parents' absolute
    values, up to 10: the exponential graphs of the paper's Section 6.4 and Appendix B.1.1, as
    the code published with the paper draws them. No coefficient is drawn. The default
    ``graph`` and ``density`` on three or more variables draw exactly ``d`` edges, where each of
    the paper's graphs has ``d`` on average.

    **Limitations.** One family serves every variable with parents. The ``"spline"`` parameter
    function is bounded, so an effect depends on a parent with very large values, as a Pareto
    one, mostly through that parent's central values. Its sum over several parents is not a
    setting of the paper: :func:`~andrey.cpcm_graph` misses edges of exponential graphs drawn
    with it, and recovers the same graphs under ``parameter="inverse_sum"``. On negative binomial
    pairs :func:`~andrey.cpcm` rejects neither direction for most and names the direction less
    often than on the other families' pairs. At the default size, which follows the parent where
    the fit has one size for all rows, it mostly names the wrong one when the cause's column
    takes ``"gaussian"``, the family with as many parameters, and not when it takes
    ``"gaussian_fixed_scale"``.

    References
    ----------
    Bodik, J., & Chavez-Demoulin, V. (2025). Identifiability of causal graphs under
    non-additive conditionally parametric causal models. *Journal of Machine Learning Research*,
    26(264), 1-55.

    Examples
    --------
    >>> from andrey.data import sample_cpcm
    >>> ds = sample_cpcm(family="poisson", n=500, seed=0)
    >>> ds.data.shape, ds.graph.kind, ds.provenance["config"]["families"]
    ((500, 2), 'dag', ['poisson', 'gaussian_fixed_scale'])
    """
    constant = _constant(family, constant)
    if parameter not in _PARAMETERS:
        raise ValueError(f"unknown parameter {parameter!r}; supported: {list(_PARAMETERS)}")
    if parameter == "inverse_sum" and family != "exponential":
        raise ValueError(
            f'parameter="inverse_sum" is the rate of family "exponential", got family {family!r}'
        )
    if d < 2:
        raise ValueError(f"d must be at least 2, got {d}")
    spec = named_graph(graph, d, min(2.0, d - 1.0) if density is None else density)
    root = np.random.SeedSequence(seed)
    _, draw = spec.materialize(component_rng(root, GRAPH))
    coefficients = None
    if parameter == "spline":
        coefficients = component_rng(root, WEIGHTS).uniform(
            *_COEFFICIENT_RANGE, size=(draw.parents.shape[0], 3)
        )
    # A uniform draw of exactly 0 has an infinite Gaussian or Gumbel quantile.
    uniforms = np.maximum(component_rng(root, NOISE).random((n, draw.d)), np.finfo(float).tiny)
    values = np.empty((n, draw.d))
    has_parents = np.zeros(draw.d, dtype=bool)
    for c in draw.topo_order.tolist():
        own = np.flatnonzero(draw.children == c)
        if own.size == 0:
            values[:, c] = special.ndtri(uniforms[:, c])
            continue
        has_parents[c] = True
        theta, second = _node_parameters(
            family,
            values[:, draw.parents[own]],
            None if coefficients is None else coefficients[own],
            constant,
        )
        column = _QUANTILES[family](uniforms[:, c], theta, second)
        if not (np.all(np.isfinite(column)) and np.all(column > _LEAST.get(family, -np.inf))):
            raise OverflowError(
                f"a {family} value is not finite or is outside the family's support (a parameter "
                "overflowed or underflowed below a parent with very large values); change the "
                "seed, the family, or the graph"
            )
        values[:, c] = column

    order = column_order(root, draw.d, shuffle)  # the drawn node of each column
    edges = np.argsort(order)[np.stack([draw.parents, draw.children], axis=1)]
    data = np.take(values, order, axis=1)
    has_parents = has_parents[order]
    params = SCMParams(
        edges=edges,
        weights=np.empty(0) if coefficients is None else coefficients,
        noise_scales=np.where(has_parents, np.nan, 1.0),
        functional="cpcm",
        noise=family,
    )
    provenance = dataset_provenance(
        root,
        root,
        order,
        spec,
        draw.d,
        {
            "functional": "cpcm",
            "family": family,
            "families": [family if child else _ROOT for child in has_parents.tolist()],
            "constant": constant,
            "parameter": parameter,
            "n": int(n),
            "shuffle": bool(shuffle),
        },
    )
    return CausalDataset(
        data=data,
        graph=dag_truth(edges[:, 0], edges[:, 1], draw.d),
        report=qa.report(data, edges, draw.d, scale="raw"),
        provenance=provenance,
        params=params,
    )


def parameters(dataset: CausalDataset) -> tuple[np.ndarray, np.ndarray]:
    """Return the parameters each value of a :func:`sample_cpcm` dataset was drawn with.

    Parameters
    ----------
    dataset : CausalDataset
        A dataset :func:`sample_cpcm` returned.

    Returns
    -------
    theta : np.ndarray of shape (n, d)
        The parameter function of each variable at each row's parent values: the parameter the
        table of :func:`sample_cpcm` calls ``theta``. A root's column is ``nan``.
    second : np.ndarray of shape (n, d)
        The family's second parameter, ``s`` or ``constant`` in that table: ``nan`` for a root and
        for a family of one parameter.
    """
    config = dataset.provenance["config"]
    edges = dataset.params.edges
    theta = np.full(dataset.data.shape, np.nan)
    second = np.full(dataset.data.shape, np.nan)
    for c in np.unique(edges[:, 1]).tolist():
        own = np.flatnonzero(edges[:, 1] == c)
        theta[:, c], second[:, c] = _node_parameters(
            config["family"],
            dataset.data[:, edges[own, 0]],
            dataset.params.weights[own] if config["parameter"] == "spline" else None,
            config["constant"],
        )
    return theta, second
