"""LiNGAM-family facade adapters.

Each wraps a fitted LiNGAM estimator's causal order + weighted adjacency into a ``StructureOutput``.
The LiNGAM coefficient matrix ``B`` follows ``x_i = sum_j B[i, j] x_j``, so ``B[i, j]`` weights edge
``j -> i`` -- the transpose of a standard adjacency. Andrey exposes one convention:
``weighted_adjacency[i, j]`` is the weight of edge ``i -> j`` (row = source), matching
``GraphStructure`` and every other adapter -- so the adapter stores ``B.T`` and builds the ``dag``
from it (:func:`_canonical_weights`). ``ica_lingam`` is the one estimator that draws random numbers;
it takes a ``seed``, resolved from the explicit argument else the global ``ANDREY_SEED``.

``multi_group_direct_lingam`` is the one multi-output member: joint estimation over a list of
datasets yields one shared causal order plus a *per-group* weighted adjacency, so it returns a
``list[StructureOutput]`` -- one envelope per group, each with the shared ordering and that group's
own DAG + weights.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from andrey.api._adapt import (
    column_labels,
    dag_from_adjacency,
    data_matrix,
    label_of,
    shared_labels,
    structure_output,
    target_columns,
)
from andrey.api._local import target_column, target_metadata
from andrey.api._marks import directed_marks
from andrey.api._method import method_spec
from andrey.core import GraphStructure
from andrey.core.backend import one_blas_thread
from andrey.core.knowledge import Knowledge, resolve

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from andrey.core import StructureOutput
    from andrey.core.knowledge import Constraints


def _canonical_weights(B: npt.ArrayLike) -> np.ndarray:
    """Transpose a LiNGAM ``B`` to Andrey's canonical adjacency (``W[i, j]`` weights ``i -> j``).

    The LiNGAM coefficient ``B[i, j]`` is the weight of edge ``j -> i`` (from ``x_i = sum_j B[i, j]
    x_j``), so ``B.T`` gives the standard row-is-source adjacency the public API guarantees. The
    ``dag`` built from ``W`` and the stored ``weighted_adjacency`` then share one orientation.
    """
    return np.ascontiguousarray(np.asarray(B, dtype=np.float64).T)


def lingam_output(
    order: npt.ArrayLike,
    B: npt.ArrayLike,
    constraints: Constraints | None,
    labels: tuple[str, ...] | None,
    metadata: Mapping[str, object] | None = None,
) -> StructureOutput:
    """Return a LiNGAM fit as a ``dag`` with its causal ``order``, weights, and ``metadata``.

    The weights are ``B`` in Andrey's orientation (:func:`_canonical_weights`), and the ``dag`` has
    an edge for each nonzero weight and each edge ``constraints`` requires, which stays an edge
    when its weight is ``0``.
    """
    weighted = _canonical_weights(B)
    edges = weighted != 0 if constraints is None else (weighted != 0) | constraints.required
    return structure_output(
        dag_from_adjacency(edges),
        labels=labels,
        ordering=order,
        weighted_adjacency=weighted,
        metadata=metadata,
    )


def _pruning_rows(X: np.ndarray, name: str = "data") -> np.ndarray:
    """Return ``X``, checked to have the rows the adaptive-Lasso pruning step needs.

    The step regresses the last variable of the causal order on the other ``d - 1`` with a
    BIC-tuned Lasso, whose noise variance comes from a least-squares fit with an intercept. That fit
    needs more rows than its ``d`` coefficients, so ``X`` needs at least ``d + 1`` rows. Raises
    ``ValueError``, naming ``name``, with fewer.
    """
    n, d = X.shape
    if n <= d:
        raise ValueError(
            f"{name} needs at least {d + 1} rows (samples) over {d} variables, got {n}: the "
            f"pruning step regresses the last variable of the causal order on the other {d - 1} "
            "and estimates the noise variance from that least-squares fit, which needs more rows "
            "than coefficients"
        )
    return X


@method_spec("direct_lingam")
def direct_lingam(
    data: npt.ArrayLike,
    *,
    measure: str = "pwling",
    knowledge: Knowledge | None = None,
) -> StructureOutput:
    """Learn a fully oriented DAG with DirectLiNGAM (linear, non-Gaussian noise).

    DirectLiNGAM uses non-Gaussianity - noise that is not Gaussian - to determine a complete causal
    order, then estimates linear edge weights. It returns a single fully oriented DAG (directed
    acyclic graph), with edge weights and a total ordering. PC and GES instead return an equivalence
    class.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_variables)
        Observed data, one row per sample. Coerced to ``float64``. A DataFrame's column names
        become the structure's ``labels``.
    measure : {"pwling", "skew", "tanh"}, default="pwling"
        How the order search picks the most exogenous remaining variable at each step. Each choice
        is an approximation of the pairwise likelihood ratios [2]_. ``"pwling"`` approximates them
        by the entropy of each variable and of each regression residual. ``"tanh"`` and ``"skew"``
        replace them by a correlation of nonlinear functions of the standardized variables, ``tanh``
        for sparse (heavy-tailed) noise and the square after a sign correction for skewed noise,
        which costs far less; the Notes say when each applies. ``"pwling"`` favors any non-Gaussian
        noise: it is the only one of the three that did not fail under any noise measured; it gives
        up time, and a little accuracy to each of the others in the setting that one suits.
        ``"tanh"`` favors logistic-like noise, symmetric with tails a little heavier than the
        Gaussian's: there it orders more edges correctly than ``"pwling"`` with few rows or with
        added measurement noise, and matches it on a larger graph at a fraction of the time; it
        gives up noise with tails lighter than the Gaussian's, such as uniform noise, where it
        orients most edges backwards, and skewed noise, where it does worse than ``"pwling"``.
        ``"skew"`` favors skewed noise with rare large values, such as a mixture that adds a large
        shock now and then, on small graphs: there it orders more edges correctly than ``"pwling"``,
        most clearly with added measurement noise; it gives up symmetric noise, where it orients
        edges about at random, and does a little worse than ``"pwling"`` under skewed noise without
        heavy tails. The `0.20.0 release card
        <https://andrey.abel.ai/docs/benchmarks/0.20.0.html#directlingam-s-measures>`__ has the
        comparisons.
    knowledge : Knowledge or None, default=None
        Background knowledge, a :class:`~andrey.Knowledge`, whose parts are all honored. Its parts
        are required and forbidden edges, the pairs allowed to be adjacent, and temporal tiers. The
        causal order puts the cause of each required edge, and each earlier tier, first; the
        regression on that order drops the forbidden parents and does not penalize the required
        ones. A variable with a required parent takes least-squares weights on the parents it keeps;
        the others keep the adaptive Lasso's. Every required edge is in the DAG, even where its
        least-squares weight is ``0``. ``required_paths`` and ``forbidden_paths`` narrow the
        variables the causal order may place next, and a forbidden path is no parent, as
        :class:`~andrey.Knowledge` describes; a claim the DAG does not meet is dropped with a
        :class:`~andrey.KnowledgeWarning` and listed in ``metadata["unmet_knowledge"]``.

    Returns
    -------
    StructureOutput
        Wraps a ``dag`` :class:`~andrey.core.GraphStructure`; ``metadata["algorithm"]`` is
        ``"direct_lingam"``. ``ordering`` is the causal order as a tuple of column indices, causes
        first. ``weighted_adjacency[i, j]`` is the coefficient of edge ``i -> j``, estimated by
        adaptive Lasso, or by least squares for a copy (see Notes) and for a variable with a
        required parent; the DAG has an edge where the coefficient is nonzero and at every required
        edge. ``metadata["tie_break"]`` is the tie-break rule the fit ran under,
        ``andrey.config.tie_break``.

    Raises
    ------
    TypeError
        If an argument has the wrong type, such as a string for a number; the message names the
        method, the argument, what it accepts, and the value. Also if ``knowledge`` is neither
        ``None`` nor a :class:`~andrey.Knowledge`.
    ValueError
        If an argument lies outside its range or is not one of its choices; the message names the
        method, the argument, what it accepts, and the value. Also if ``data`` is not a usable 2-D
        matrix: not numeric, holding ``NaN`` or ``inf``, or with a constant column, named in the
        message. Also if it has fewer than ``n_variables + 1`` rows, the fewest with which the
        pruning step can estimate the edge weights. Also if ``knowledge`` names a column ``data``
        lacks or contradicts itself, as :class:`~andrey.Knowledge` lists.

    Warns
    -----
    DataTypeWarning
        When a column holds at most 10 distinct whole numbers and so may hold category codes, which
        the fit reads as numbers. Each message warns once per process.
    BoundaryWarning
        When the data are larger than the largest size whose fits finished within the time and
        memory caps of the published benchmark, at the measured setting nearest the data's rows, and
        fits of the next size ran past a cap. It warns once per process and names that size and the
        release card; the size is a reference, not a hard limit.

    Notes
    -----
    **When to use.** DirectLiNGAM suits i.i.d. continuous observational data in which each variable
    is a linear function of its causes plus independent non-Gaussian noise, with no unmeasured
    common causes [1]_; under these assumptions the causal order is identified. It is designed for
    more rows than variables and a moderate number of variables, as its order search compares them
    in pairs. It returns a DAG with every edge oriented, the edge weights, and the causal order.
    With Gaussian noise the order cannot be identified: use :func:`~andrey.pc` or
    :func:`~andrey.ges`, which return the equivalence class. When unmeasured common causes are
    plausible, use :func:`~andrey.rcd` or :func:`~andrey.fci`.

    **Cost.** Each step compares the remaining variables in pairs, so runtime grows quickly with the
    number of variables. With the ``torch`` extra and a CUDA GPU, entropy computations move to the
    GPU once they are large enough.

    **Choosing the measure.** Each measure scores a candidate by how far its pairwise statistics
    with the other variables fall below zero, and picks the candidate with the fewest violations
    [2]_; they differ in the statistic. ``"pwling"``, the default, compares the entropies of each
    variable and of each regression residual, and asks only that the noise is not Gaussian.
    ``"tanh"`` takes the correlation ``rho * E[x tanh(y) - tanh(x) y]`` of the standardized pair,
    which needs one matrix product per step; it orients correctly when the noise is sparse, with
    positive excess kurtosis as for Laplace noise, and backwards when the kurtosis is negative, as
    for uniform noise. ``"skew"`` takes ``rho * E[x^2 y - x y^2]`` after multiplying each variable
    by the sign of its skewness; it orients correctly when the noise is skewed, whatever the sign
    of the skewness, and says little when the noise is symmetric, where the skewness is near zero.
    All three center the columns once and standardize them at each step, so none depends on their
    units.

    **Ties.** Two candidates that are interchangeable in the sample, such as two binary columns
    with the same number of ones, have equal scores up to rounding, which differs between CPUs.
    Each step treats candidates as tied when the square roots of their negated scores lie within
    ``1e-10`` of the best one, and picks among them by a rank computed from the data,
    as :func:`~andrey.hc` does. The :doc:`column-order guide </docs/guides/column-order>` says what
    the rank keeps under a new column order and on another machine.

    **Copies.** Two columns are copies when one leaves at most ``1e-12`` of the other's variance
    unexplained, as for a column and a rescaled or rank-reversed copy of it. Each step scores one
    column per group of copies, the one that ranks first by the same rank, and when it is picked
    the other copies follow it directly in the order. Each of them gets a single edge from it,
    weighted by the scale between the two, and no edges to later columns, which take their edges
    from the column it copies.

    **Missing values.** A ``NaN`` in ``data`` raises ``ValueError``: the causal order compares the
    residuals of every variable over the same rows, so a row with a missing value has no place in
    it. Drop the incomplete rows yourself, which suits values missing completely at random, or use
    :func:`~andrey.pc` or :func:`~andrey.fci`, whose tests delete rows per test.

    **Limitations.** On linear data with uniform noise it made fewer errors than the empty graph on
    graphs of hundreds of variables at every density, while :func:`~andrey.ica_lingam` made more
    errors than the empty graph beyond small graphs. Its time grows quickly with the number of
    variables, as it compares them in pairs, so large fits are slow. On exactly symmetric columns,
    such as balanced binary ones, the skewness is zero up to rounding and ``"skew"`` takes its sign
    from the rounding, so its order can change with the order of the rows. The
    `0.10.0 release card <https://andrey.abel.ai/docs/benchmarks/0.10.0.html#the-boundary>`__ has
    every size.

    References
    ----------
    .. [1] Shimizu, S., Inazumi, T., Sogawa, Y., Hyvarinen, A., Kawahara, Y., Washio, T., Hoyer,
       P. O., and Bollen, K. (2011). DirectLiNGAM: A direct method for learning a linear
       non-Gaussian structural equation model. JMLR 12, 1225-1248.
    .. [2] Hyvarinen, A., and Smith, S. M. (2013). Pairwise likelihood ratios for estimation of
       non-Gaussian structural equation models. JMLR 14, 111-152.

    Examples
    --------
    >>> import numpy as np
    >>> from andrey import direct_lingam
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(-1, 1, 500)
    >>> y = 0.8 * x + rng.uniform(-1, 1, 500)
    >>> out = direct_lingam(np.column_stack([x, y]))
    >>> out.structure.kind, out.ordering
    ('dag', (0, 1))
    """
    from andrey.lingam.direct import direct_lingam as _native

    X = _pruning_rows(data_matrix(data, method="direct_lingam"))
    labels = column_labels(data)
    constraints = resolve(knowledge, X.shape[1], labels, method="direct_lingam")
    order, B = _native(X, measure=measure, constraints=constraints)
    return lingam_output(order, B, constraints, labels)


@method_spec("ica_lingam")
def ica_lingam(
    data: npt.ArrayLike,
    *,
    seed: int | None = None,
    max_iter: int = 1000,
    knowledge: Knowledge | None = None,
) -> StructureOutput:
    """Learn a fully oriented DAG with ICA-LiNGAM (linear, non-Gaussian noise).

    ICA-LiNGAM uses FastICA to estimate an unmixing matrix, which separates mixed signals. It
    reorders this matrix into a causal order [1]_. It estimates edge weights by regressing each
    variable on those before it, using adaptive Lasso. Like DirectLiNGAM, it returns one weighted
    DAG (directed acyclic graph) with a total ordering, rather than an equivalence class. FastICA
    starts from a random point, so the order can change with ``seed``.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_variables)
        Observed data, one row per sample. Coerced to ``float64``. A DataFrame's column names
        become the structure's ``labels``.
    seed : int or None, default=None
        Random seed of the fit; ``None``, the default, is the configured seed. It is not a fresh
        random one, so a fit repeats; the configured seed is ``ANDREY_SEED``, or ``0`` when it is
        unset. Seed for FastICA's starting point, from ``0`` to ``2**32 - 1``. ``metadata["seed"]``
        records the seed used.
    max_iter : int, default=1000
        Most FastICA iterations, at least ``1``. Reaching it before FastICA converges warns with
        :class:`~andrey.SearchLimitWarning`.
    knowledge : Knowledge or None, default=None
        Background knowledge, a :class:`~andrey.Knowledge`, whose parts are all honored. Its parts
        are required and forbidden edges, the pairs allowed to be adjacent, and temporal tiers. The
        order search reads the unmixing weight of every edge the knowledge forbids as ``0``, the
        reverse of each required edge and every edge into an earlier tier included, and puts the
        cause of each required edge, and each earlier tier, first. The regression on that order
        drops the forbidden parents and does not penalize the required ones. A variable with a
        required parent takes least-squares weights on the parents it keeps; the others keep the
        adaptive Lasso's. Every required edge is in the DAG, even where its least-squares weight is
        ``0``.

    Returns
    -------
    StructureOutput
        Wraps a ``dag`` :class:`~andrey.core.GraphStructure`; ``metadata["algorithm"]`` is
        ``"ica_lingam"`` and ``metadata["seed"]`` the seed used. ``ordering`` is the causal order as
        a tuple of column indices, causes first. ``weighted_adjacency[i, j]`` is the coefficient of
        edge ``i -> j``, estimated by adaptive Lasso, or by least squares for a variable with a
        required parent; the DAG has an edge where the coefficient is nonzero and at every required
        edge. ``metadata["tie_break"]`` is the tie-break rule the fit ran under,
        ``andrey.config.tie_break``.

    Raises
    ------
    RuntimeError
        If no causal order can be read from the FastICA result.
    TypeError
        If an argument has the wrong type, such as a string for a number; the message names the
        method, the argument, what it accepts, and the value. Also if ``knowledge`` is neither
        ``None`` nor a :class:`~andrey.Knowledge`.
    ValueError
        If an argument lies outside its range or is not one of its choices; the message names the
        method, the argument, what it accepts, and the value. Also if ``data`` has fewer than
        ``n_variables + 1`` rows, the fewest with which the pruning step can estimate the edge
        weights. Also if ``knowledge`` names a column ``data`` lacks or contradicts itself, as
        :class:`~andrey.Knowledge` lists.

    Warns
    -----
    SearchLimitWarning
        When FastICA does not converge within ``max_iter`` iterations, or the adaptive Lasso's LARS
        path reports that it stopped early (scikit-learn's ``ConvergenceWarning``, raised again).
    DataTypeWarning
        When a column holds at most 10 distinct whole numbers and so may hold category codes, which
        the fit reads as numbers. Each message warns once per process.
    BoundaryWarning
        When the data are larger than the largest size whose fits finished within the time and
        memory caps of the published benchmark, at the measured setting nearest the data's rows, and
        fits of the next size ran past a cap. It warns once per process and names that size and the
        release card; the size is a reference, not a hard limit.

    Notes
    -----
    **When to use.** ICA-LiNGAM suits i.i.d. continuous observational data in which each variable is
    a linear function of its causes plus independent non-Gaussian noise, with no unmeasured common
    causes [1]_, the model of :func:`~andrey.direct_lingam`. It needs more rows than variables, and
    FastICA converges less reliably with few rows per variable. It returns a DAG with every edge
    oriented, the edge weights, and the causal order. FastICA is an iterative search from a random
    starting point that may not reach the correct solution, so the order can change with ``seed``
    [2]_: prefer :func:`~andrey.direct_lingam`, whose order search is deterministic, unless ICA
    itself is needed, and with Gaussian noise use :func:`~andrey.pc` or :func:`~andrey.ges`.

    **Choosing seed and max_iter.** Different seeds can give different orders; compare a few when
    the result matters. If FastICA reaches ``max_iter`` before converging, the fit warns with
    :class:`~andrey.SearchLimitWarning`; then raise ``max_iter``.

    **Column order and machines.** When several variables can come next in the causal order, the one
    whose column ranks first by its own values goes first. FastICA itself can reach another solution
    under a new column order or on another machine when it converges slowly, at few rows per
    variable; the :doc:`column-order guide </docs/guides/column-order>` gives the measured limit.

    **Missing values.** A ``NaN`` in ``data`` raises ``ValueError``: the independent components
    require complete rows to unmix every variable.
    Drop the incomplete rows yourself, which suits values missing completely at random, or use
    :func:`~andrey.pc` or :func:`~andrey.fci`, whose tests delete rows per test.

    **Limitations.** On linear data with uniform noise it made fewer errors than the empty graph
    only on small graphs, and on the densest graphs at no size, while :func:`~andrey.direct_lingam`
    stayed below it on graphs of hundreds of variables. Its causal order depends on the columns'
    units, as its authors note [2]_; :func:`~andrey.direct_lingam` finds the order in a way that
    does not depend on the scale. The
    `0.10.0 release card <https://andrey.abel.ai/docs/benchmarks/0.10.0.html#the-boundary>`__ has
    every size.

    References
    ----------
    .. [1] Shimizu, S., Hoyer, P. O., Hyvarinen, A., and Kerminen, A. (2006). A linear
       non-Gaussian acyclic model for causal discovery. JMLR 7, 2003-2030.
    .. [2] Shimizu, S., Inazumi, T., Sogawa, Y., Hyvarinen, A., Kawahara, Y., Washio, T., Hoyer,
       P. O., and Bollen, K. (2011). DirectLiNGAM: A direct method for learning a linear
       non-Gaussian structural equation model. JMLR 12, 1225-1248.

    Examples
    --------
    >>> import numpy as np
    >>> from andrey import ica_lingam
    >>> rng = np.random.default_rng(0)
    >>> x = rng.uniform(-1, 1, 500)
    >>> y = 0.8 * x + rng.uniform(-1, 1, 500)
    >>> out = ica_lingam(np.column_stack([x, y]), seed=0)
    >>> out.structure.kind
    'dag'
    """
    from andrey.lingam.ica import ica_lingam as _native

    assert seed is not None  # method_spec resolves it
    X = _pruning_rows(data_matrix(data, method="ica_lingam"))
    labels = column_labels(data)
    constraints = resolve(knowledge, X.shape[1], labels, method="ica_lingam")
    order, B = _native(X, seed=seed, max_iter=max_iter, constraints=constraints)
    return lingam_output(order, B, constraints, labels)


@method_spec("multi_group_direct_lingam")
def multi_group_direct_lingam(
    data: Sequence[npt.ArrayLike],
    *,
    measure: str = "pwling",
    knowledge: Knowledge | None = None,
) -> list[StructureOutput]:
    """Jointly learn one fully oriented DAG per group with multi-group DirectLiNGAM.

    All groups share the same ``d`` variables. The estimator exploits non-Gaussianity across the
    datasets to fix a single shared causal order, then estimates a separate weighted adjacency for
    each group [1]_. It applies when several datasets share one causal order but may differ in
    edge weights.

    Parameters
    ----------
    data : sequence of array-like, each of shape (n_samples, n_variables)
        Two or more datasets over the same ``d`` variables; sample counts may differ per group.
        Each is coerced to ``float64``. DataFrames must name their columns alike; the names become
        the structures' ``labels``.
    measure : {"pwling", "skew", "tanh"}, default="pwling"
        How the order search picks the most exogenous variable at each step, as in
        :func:`~andrey.direct_lingam`. The measures are those of [2]_; the groups' scores, each from
        the group's own standardized columns, are weighted by their share of the samples.
    knowledge : Knowledge or None, default=None
        Background knowledge, a :class:`~andrey.Knowledge`, whose parts are all honored. Its parts
        are required and forbidden edges, the pairs allowed to be adjacent, and temporal tiers. It
        holds for every group. The shared causal order puts the cause of each required edge, and
        each earlier tier, first. The regression on that order drops the forbidden parents and does
        not penalize the required ones. A variable with a required parent takes least-squares
        weights on the parents it keeps; the others keep the adaptive Lasso's. Every required edge
        is in every group's DAG, even where its least-squares weight is ``0``. ``required_paths``
        and ``forbidden_paths`` narrow the variables the causal order may place next, and a
        forbidden path is no parent, as :class:`~andrey.Knowledge` describes; a claim the DAG does
        not meet is dropped with a :class:`~andrey.KnowledgeWarning` and listed in
        ``metadata["unmet_knowledge"]``.

    Returns
    -------
    list[StructureOutput]
        One envelope per group, in input order. Each wraps a ``dag``
        :class:`~andrey.core.GraphStructure`; all share the same ``ordering`` (the joint causal
        order) while carrying that group's own ``weighted_adjacency`` (``W[i, j]`` weights
        ``i -> j``). ``metadata["algorithm"]`` is ``"multi_group_direct_lingam"``, and
        ``metadata["group_index"]`` is the group's position in ``data``. ``metadata["tie_break"]``
        is the tie-break rule the fit ran under, ``andrey.config.tie_break``.

    Raises
    ------
    TypeError
        If an argument has the wrong type, such as a string for a number; the message names the
        method, the argument, what it accepts, and the value. Also if ``knowledge`` is neither
        ``None`` nor a :class:`~andrey.Knowledge`.
    ValueError
        If an argument lies outside its range or is not one of its choices; the message names the
        method, the argument, what it accepts, and the value. Also if fewer than two groups are
        given, if the groups disagree on the variable count or on their column names, or if a group
        is not a usable 2-D matrix or has fewer than ``n_variables + 1`` rows, the fewest with which
        the pruning step can estimate the edge weights. Also if ``knowledge`` names a column the
        groups lack or contradicts itself, as :class:`~andrey.Knowledge` lists.

    Warns
    -----
    DataTypeWarning
        When a column holds at most 10 distinct whole numbers and so may hold category codes, which
        the fit reads as numbers. Each message warns once per process.

    Notes
    -----
    **When to use.** Multi-group DirectLiNGAM suits two or more i.i.d. continuous observational
    datasets over the same variables, such as one per condition or population, that share one
    causal order but may differ in edge weights [1]_. In every group each variable is a linear
    function of its causes plus independent non-Gaussian noise, with no unmeasured common causes.
    It fits the shared order on more rows than any one group holds, and like
    :func:`~andrey.direct_lingam` suits a moderate number of variables. It returns a list with one
    DAG per group, all with the same causal order and each with its own edge weights. For a single
    dataset, use :func:`~andrey.direct_lingam`; when the graph itself may change across domains,
    use :func:`~andrey.cdnod`.

    **Choosing the measure.** ``"skew"`` and ``"tanh"`` suit the noise they suit in
    :func:`~andrey.direct_lingam`, whose Notes say when and whose ``measure`` entry compares them;
    each group is standardized, and for ``"skew"`` sign-corrected, on its own.

    **Ties.** Each step sums the groups' scores and breaks ties as :func:`~andrey.direct_lingam`
    does, ranking each column by its data stacked over the groups. Columns that are copies in any
    group are handled as copies are in :func:`~andrey.direct_lingam`; a copy gets its single edge
    only in the groups where it is one.

    **Missing values.** A ``NaN`` in a dataset raises ``ValueError``: the causal order compares the
    residuals of every variable over the same rows, so a row with a missing value has no place in
    it. Drop the incomplete rows yourself, which suits values missing completely at random, or use
    :func:`~andrey.pc` or :func:`~andrey.fci`, whose tests delete rows per test.

    **Limitations.** On linear data with uniform noise in several groups that share one graph it
    made fewer errors than the empty graph at every size, into the hundreds of variables. It gives
    every group the one shared causal order, even when a group's own order differs. The
    `0.10.0 release card <https://andrey.abel.ai/docs/benchmarks/0.10.0.html#the-boundary>`__ has
    every size.

    References
    ----------
    .. [1] Shimizu, S. (2012). Joint estimation of linear non-Gaussian acyclic models.
       Neurocomputing 81, 104-107.
    .. [2] Hyvarinen, A., and Smith, S. M. (2013). Pairwise likelihood ratios for estimation of
       non-Gaussian structural equation models. JMLR 14, 111-152.

    Examples
    --------
    >>> import numpy as np
    >>> from andrey import multi_group_direct_lingam
    >>> rng = np.random.default_rng(0)
    >>> def group(weight):
    ...     x = rng.uniform(-1, 1, 1000)
    ...     y = weight * x + rng.uniform(-1, 1, 1000)
    ...     return np.column_stack([y, x])
    >>> outs = multi_group_direct_lingam([group(0.8), group(-1.5)])
    >>> [out.ordering for out in outs]
    [(1, 0), (1, 0)]
    >>> [round(float(out.weighted_adjacency[1, 0]), 1) for out in outs]
    [0.8, -1.5]

    :func:`~andrey.data.sample_groups` draws groups of this kind along with their shared graph and
    each group's true weights.
    """
    from andrey.lingam.multi_group import multi_group_direct_lingam as _native

    groups = [
        _pruning_rows(
            data_matrix(X, name=f"data[{k}]", method="multi_group_direct_lingam"),
            name=f"data[{k}]",
        )
        for k, X in enumerate(data)
    ]
    if len(groups) < 2:
        raise ValueError(f"data must hold at least two datasets, got {len(groups)}")
    if len({X.shape[1] for X in groups}) > 1:
        widths = [X.shape[1] for X in groups]
        raise ValueError(f"every dataset in data needs the same columns, got {widths}")
    labels = shared_labels(column_labels(X) for X in data)
    constraints = resolve(knowledge, groups[0].shape[1], labels, method="multi_group_direct_lingam")
    order, adjacency_matrices = _native(groups, measure=measure, constraints=constraints)
    return [
        lingam_output(order, B, constraints, labels, {"group_index": k})
        for k, B in enumerate(adjacency_matrices)
    ]


def _local_weights(edges: Mapping[tuple[int, int], float], std: np.ndarray, d: int) -> np.ndarray:
    """Return the ``(d, d)`` data-unit weights of edges weighed on standardized columns."""
    weights = np.zeros((d, d))
    for (k, j), w in edges.items():
        weights[k, j] = w * std[j] / std[k]
    return weights


@method_spec("local_isa_ling")
def local_isa_ling(
    data: npt.ArrayLike,
    *,
    target: str | int | Sequence[str | int] | None = None,
    acyclic: bool = False,
    w_threshold: float = 0.05,
    alpha: float = 0.05,
) -> StructureOutput | list[StructureOutput]:
    """Learn the weighted edges into one variable and into its children, with cycles allowed.

    Local ISA-LiNG [1]_ reads a linear model with independent non-Gaussian noise whose graph may
    hold cycles, from the target and its Markov blanket alone. It finds the blanket as the support
    of the target's row of the precision matrix, separates the local variables into independent
    subspaces with a sparse ICA [2]_ and HSIC tests, and reads every model of the equivalence class
    that matches them: the direct causes of the target, its direct effects, and the direct causes
    of each effect, with their weights.

    Parameters
    ----------
    data : array-like of shape (n_samples, n_variables)
        Observed data, one row per sample. Coerced to ``float64``. A DataFrame's column names
        become the structure's ``labels``.
    target : str, int, list of them, or None, default=None
        The variable to answer for, which must be given. It is a column label (a string) or a
        0-based position (an integer), or a list of them, each answered in turn. ``None`` raises
        ``ValueError``.
    acyclic : bool, default=False
        Read the edges by peeling sink columns of the demixing matrix (the paper's Appendix C). It
        is used instead of enumerating the admissible assignments (Algorithm 1), assumes that
        neither the target nor a child lies on a cycle, and needs no subspace tests. When no
        remaining column is a sink, the column with the fewest nonzero entries is read as one (the
        authors' rule), so the fit always gives one model.
    w_threshold : float, default=0.05
        Zero and singularity threshold for the demixing matrix of the standardized columns. Entries
        of it at most this in magnitude read as zero, and a block of it whose smallest singular
        value is at most this reads as singular; at least 0. The paper's value.
    alpha : float, default=0.05
        Significance level of the HSIC tests that group the ICA's components into subspaces. A pair
        whose p-value is at most ``alpha`` shares a subspace. In ``(0, 1)``.

    Returns
    -------
    StructureOutput or list of StructureOutput
        With a list of targets, a list holding each target's result, in its order, as that target
        alone gives it. Otherwise, wraps a ``digraph`` :class:`~andrey.core.GraphStructure` over
        every column holding the
        edges of the first model alone: those into ``target`` and into each of its children, where
        a 2-cycle is two directed edges. An absent edge between two other columns means nothing.
        ``weighted_adjacency[i, j]`` is the weight of edge ``i -> j`` in the data's units.
        ``metadata["algorithm"]`` is ``"local_isa_ling"``; ``metadata["target"]`` names the
        target, ``metadata["markov_blanket"]`` its blanket, and ``metadata["parents"]`` and
        ``metadata["children"]`` the columns with an edge into and out of it in the first model.
        ``metadata["equivalent_models"]`` lists every model the data allow, the first being the
        graph's, each as ``{"edges": [[source, target, weight], ...], "stable": bool}``, where
        ``stable`` says whether the model's local coefficient matrix is convergent (spectral radius
        below 1). Stable models come first, then the model with the weakest cycles. Without
        ``acyclic``, ``metadata["subspaces"]`` lists the variables of each independent subspace of
        the first model, each subspace a list.

    Raises
    ------
    TypeError
        If an argument has the wrong type, such as a string for a number; the message names the
        method, the argument, what it accepts, and the value.
    ValueError
        If an argument lies outside its range or is not one of its choices; the message names the
        method, the argument, what it accepts, and the value. Also if ``target`` is missing or
        names a column ``data`` lacks, or if ``data`` holds a missing value.

    Warns
    -----
    DataTypeWarning
        When a column holds at most 10 distinct whole numbers and so may hold category codes, which
        the fit reads as numbers. Each message warns once per process.

    Notes
    -----
    **When to use.** Local ISA-LiNG suits i.i.d. continuous observational data in which each
    variable is a linear function of its direct causes plus independent non-Gaussian noise, where
    the graph may hold cycles (no self-loops) and every variable is measured, when only the edges at
    one variable matter [1]_. It identifies every model of the equivalence class [3]_ at the target:
    one answer when neither the target nor a child lies on a cycle, several otherwise, and with
    disjoint cycles one stable answer [1]_. On data without cycles use
    :func:`~andrey.direct_lingam` and read the target's edges: on the paper's 50-variable DAGs it
    is more accurate and faster from 300 rows up. For the edges at a target with Gaussian noise use
    :func:`~andrey.mb_by_mb`.

    **Units and column order.** The ICA and both thresholds read standardized columns, so the
    answer does not depend on the columns' units; the weights are reported in them. The sparse ICA
    starts from a regression, not at random, and runs on one BLAS thread, so a fit repeats
    exactly; under a new column order its rounding differs, which can move an entry within rounding
    of ``w_threshold`` across it.

    **Missing values.** A ``NaN`` in ``data`` raises ``ValueError``: the independent components
    unmix every local variable over the same rows, so a row with a missing value has no place in
    them. Drop the incomplete rows yourself, which suits values missing completely at random, or use
    :func:`~andrey.pc` or :func:`~andrey.fci`, whose tests delete rows per test.

    **Limitations.** Its claim is graphs with cycles, where it tied the authors' code on the paper's
    simulations. Data without cycles are outside the claim, small samples among them. On the paper's
    50-variable DAGs, global :func:`~andrey.direct_lingam` read at the target was both more accurate
    and faster from 300 rows up; the `local discovery release card
    <https://andrey.abel.ai/docs/benchmarks/local-discovery.html#local-isa-ling>`_ has the numbers.
    The blanket step keeps every column whose standardized Lasso coefficient exceeds 0.01, often
    many more than the true blanket, and the time grows with them. Algorithm 1 tries every
    assignment of the demixing matrix's rows to the local variables that its zero pattern allows, a
    number that grows quickly with the blanket when the matrix is dense. The numbers are a
    reference, not a hard limit: they change with the data generator, the density, the method's
    settings, and the machine.

    References
    ----------
    .. [1] Dai, H., Ng, I., Zheng, Y., Gao, Z., and Zhang, K. (2024). Local causal discovery with
       linear non-Gaussian cyclic models. AISTATS, PMLR 238.
    .. [2] Zhang, K., and Chan, L.-W. (2006). ICA with sparse connections. Intelligent Data
       Engineering and Automated Learning (IDEAL 2006), LNCS 4224, 530-537.
    .. [3] Lacerda, G., Spirtes, P., Ramsey, J., and Hoyer, P. O. (2008). Discovering cyclic causal
       models by independent components analysis. UAI, 366-374.

    Examples
    --------
    >>> import numpy as np
    >>> from andrey import local_isa_ling
    >>> rng = np.random.default_rng(0)
    >>> e = rng.uniform(-1, 1, (1000, 3)) ** 3
    >>> x = e[:, 0]
    >>> y = 0.8 * x + e[:, 1]
    >>> z = -0.7 * y + e[:, 2]
    >>> out = local_isa_ling(np.column_stack([x, y, z]), target=1)
    >>> out.metadata["parents"], out.metadata["children"]
    ([0], [2])
    """
    from andrey.lingam.local import local_isa_ling as _native

    X = data_matrix(data, method="local_isa_ling")
    labels = column_labels(data)
    d = X.shape[1]
    if target_columns(target, labels, d, "local_isa_ling") is not None:
        return [
            cast(
                "StructureOutput",
                local_isa_ling(
                    data, target=each, acyclic=acyclic, w_threshold=w_threshold, alpha=alpha
                ),
            )
            for each in cast("Sequence[str | int]", target)
        ]
    t = target_column(target, labels, d, "local_isa_ling")
    with one_blas_thread():
        fit = _native(X, t, acyclic=acyclic, w_threshold=w_threshold, alpha=alpha)
    std = X.std(axis=0, ddof=1)
    name = label_of(labels)
    first = fit.models[0] if fit.models else None
    weights = _local_weights({} if first is None else first.edges, std, d)
    sets = {
        "markov_blanket": fit.blanket,
        "parents": [k for k in range(d) if weights[k, t] != 0],
        "children": [j for j in range(d) if weights[t, j] != 0],
    }
    metadata = target_metadata(t, sets, name)
    metadata["equivalent_models"] = [
        {
            "edges": [
                [name(k), name(j), float(w * std[j] / std[k])]
                for (k, j), w in sorted(model.edges.items())
            ],
            "stable": model.stable,
        }
        for model in fit.models
    ]
    if first is not None and first.subspaces:
        metadata["subspaces"] = [[name(j) for j in space] for space in first.subspaces]
    structure = GraphStructure.from_numpy(directed_marks(weights.T), kind="digraph")
    return structure_output(structure, labels=labels, weighted_adjacency=weights, metadata=metadata)
