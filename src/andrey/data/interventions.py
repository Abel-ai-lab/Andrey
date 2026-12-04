"""Interventions on a simulated model: hard and soft changes to one variable's mechanism.

:func:`hard` cuts a variable from its parents and sets it from outside; :func:`soft` changes its
mechanism and keeps its parents. :meth:`~andrey.data.SCM.do` applies them to a model, and
``envs=`` on :meth:`~andrey.data.SCM.sample`, :func:`~andrey.data.sample_discrete`, and
:func:`~andrey.data.sample_mixed` generates data for several environments, each with its own
interventions, in one dataset:

>>> import andrey.data as data
>>> from andrey.data.interventions import hard, soft
>>> scm = data.SCM(graph=data.graphs.erdos_renyi(d=8, avg_degree=2),
...                functional=data.functional.linear(),
...                noise=data.noise.gaussian())
>>> ds = scm.sample(n=[500, 200, 200], seed=0, envs=[{}, {3: hard(2.0)}, {5: soft(shift=1.0)}])
>>> ds.data.shape, ds.targets
((900, 8), {0: [], 1: [3], 2: [5]})

A variable is named by its column in the returned data, after the column shuffle.

A method that reads the environments cannot tell the true DAG from every other DAG, so its result
is scored against the graph it can identify, computed from the generated dataset:
:func:`essential_graph` for :func:`~andrey.gies`, :func:`~andrey.igsp`, :func:`~andrey.ut_igsp`,
and :func:`~andrey.gnies`, :func:`domain_cpdag` for :func:`~andrey.cdnod`, and :func:`domain_pag`
for :func:`~andrey.fci_jci`.

>>> from andrey.data.interventions import essential_graph
>>> essential_graph(ds).kind
'cpdag'
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from andrey.core.warning_policy import DeprecatedArgumentWarning, warn_each

if TYPE_CHECKING:
    from andrey.core.structure import GraphStructure

    from .dataset import CausalDataset

__all__ = [
    "HardIntervention",
    "SoftIntervention",
    "hard",
    "soft",
    "essential_graph",
    "domain_cpdag",
    "domain_pag",
]


@dataclass(frozen=True, kw_only=True)
class HardIntervention:
    """A hard intervention: the variable's parents no longer act on it (see :func:`hard`)."""

    value: float | None = None
    sd: float = 0.0
    probs: tuple[float, ...] | None = None


@dataclass(frozen=True, kw_only=True)
class SoftIntervention:
    """A soft intervention: the mechanism changes and the parents still act (:func:`soft`)."""

    shift: float = 0.0
    weight_scale: float = 1.0
    noise_scale: float | tuple[float, float] = 1.0
    weights: str = "keep"

    def __post_init__(self) -> None:
        """Read ``weights="redraw"``, the value's name before 0.22.0, as ``"new"``."""
        object.__setattr__(self, "weights", _weights_now(self.weights))


def _weights_now(weights: str) -> str:
    """Return ``"new"`` for ``"redraw"``, with a warning until 0.23.0, and any other value as is."""
    if weights != "redraw":
        return weights
    warn_each(
        "soft(weights='redraw') is named weights='new' since 0.22.0, and 'redraw' is removed in "
        "0.23.0",
        DeprecatedArgumentWarning,
    )
    return "new"


Intervention = HardIntervention | SoftIntervention


def hard(
    value: float | None = None, *, sd: float = 0.0, probs: Sequence[float] | None = None
) -> HardIntervention:
    """Build a hard intervention: the variable is set from outside, and its parents no longer act.

    Parameters
    ----------
    value : float or None, default=None
        A continuous variable: its value, or the mean of its values when ``sd`` is positive, in
        the units of the returned data, whatever the ``scale``. A discrete variable: the category
        every row takes. ``None`` takes ``probs`` for a discrete variable.
    sd : float, default=0.0
        A continuous variable: the standard deviation of a Gaussian the values are sampled from,
        in the units of the returned data. ``0`` sets every row to ``value``.
    probs : sequence of float or None, default=None
        A discrete variable: the probability of each category, the same for every row. ``None``
        with ``value=None`` gives every category the same probability.

    Returns
    -------
    HardIntervention

    Raises
    ------
    ValueError
        If ``value`` or ``sd`` is not finite, ``sd`` is negative, ``probs`` is given with
        ``value`` or ``sd``, or ``probs`` has a negative entry or does not sum to 1.

    Examples
    --------
    >>> from andrey.data.interventions import hard
    >>> hard(2.0, sd=0.2)
    HardIntervention(value=2.0, sd=0.2, probs=None)
    """
    if value is not None and not np.isfinite(value):
        raise ValueError(f"hard() takes a finite value, got {value}")
    if not (np.isfinite(sd) and sd >= 0):
        raise ValueError(f"hard() takes a finite sd >= 0, got {sd}")
    if probs is None:
        return HardIntervention(value=None if value is None else float(value), sd=float(sd))
    if value is not None or sd:
        raise ValueError("hard() takes probs, or a value and an sd, not both")
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 1 or p.size < 2 or not np.all(p >= 0) or not np.isclose(p.sum(), 1.0):
        raise ValueError(f"probs must hold two or more probabilities that sum to 1, got {probs}")
    return HardIntervention(probs=tuple(float(v) for v in p))


def soft(
    *,
    shift: float = 0.0,
    weight_scale: float = 1.0,
    noise_scale: float | Sequence[float] = 1.0,
    weights: str = "keep",
) -> SoftIntervention:
    """Build a soft intervention: the variable's mechanism changes, and its parents still act.

    On a continuous variable, its noise is multiplied by ``noise_scale`` and moved by ``shift``,
    and the weights of its parents are multiplied by ``weight_scale`` or sampled anew. On a discrete
    variable, ``soft()`` takes no arguments: every row of its conditional probability table is
    sampled anew, from the Dirichlet the original table came from.

    Parameters
    ----------
    shift : float, default=0.0
        Added to the variable's noise, in the units of the returned data, whatever the ``scale``.
        Under the linear and additive-noise functionals it moves the variable's mean by
        ``shift``.
    weight_scale : float, default=1.0
        Multiplies the weight of each of the variable's parents; under the location-scale
        functional, its weights in the location and in the scale, and in mixed data, a categorical
        parent's shifts. A variable without parents has no weights to change.
    noise_scale : float or (float, float), default=1.0
        Multiplies the variable's noise, so its noise standard deviation. A pair ``(low, high)``,
        ``low < high``, multiplies the noise of each row by its own value sampled from ``U[low,
        high]``, so the noise follows a new distribution, a scale mixture of the one it had (Peters
        et al. 2016, Appendix G).
    weights : {"keep", "new"}, default="keep"
        ``"new"`` samples the weight of each of the variable's parents anew, each on its own, from
        the functional's own weight distribution: magnitude ``U[weight_range]``, with a random sign,
        or positive when the functional samples positive weights. The new weights come from that
        ``weight_range``, not from a range of their own as in Peters et al. (2016, Appendix G).
        Under the location-scale functional, the weights in the location and in the scale are
        sampled anew, and in mixed data, each continuous parent's weight and categorical parent's
        shifts, as
        :func:`~andrey.data.sample_mixed` samples them. A variable without parents has no weights to
        sample anew. The new weights are part of the model: datasets generated with the same model
        seed have the same ones. Each environment samples its own: the dataset generated under
        :meth:`~andrey.data.SCM.do` and each environment of ``envs=`` get different new weights for
        the same intervention, and the dataset's ``params`` holds the weights without interventions.
        ``"new"`` takes ``weight_scale=1``.

    Returns
    -------
    SoftIntervention

    Raises
    ------
    ValueError
        If an argument is not finite, ``noise_scale`` is negative or a pair not ordered
        ``0 <= low < high``, ``weights`` is not ``"keep"`` or ``"new"``, or ``"new"`` is
        given with a ``weight_scale`` other than 1.

    References
    ----------
    Peters, J., Buhlmann, P., and Meinshausen, N. (2016). Causal inference by using invariant
    prediction: identification and confidence intervals. Journal of the Royal Statistical
    Society, Series B, 78(5), 947-1012.

    Examples
    --------
    >>> from andrey.data.interventions import soft
    >>> soft(shift=1.0)
    SoftIntervention(shift=1.0, weight_scale=1.0, noise_scale=1.0, weights='keep')
    >>> soft(noise_scale=(1.0, 3.0), weights="new")
    SoftIntervention(shift=0.0, weight_scale=1.0, noise_scale=(1.0, 3.0), weights='new')
    """
    values = np.asarray(noise_scale, dtype=float)
    if values.ndim == 0:
        noise = float(values)
        if not (np.isfinite(noise) and noise >= 0):
            raise ValueError(f"soft() takes a finite noise_scale >= 0, got {noise_scale}")
    else:
        if values.shape != (2,) or not (np.all(np.isfinite(values)) and 0 <= values[0] < values[1]):
            raise ValueError(
                f"soft() takes noise_scale as a number or a pair 0 <= low < high, got {noise_scale}"
            )
        noise = (float(values[0]), float(values[1]))
    if not all(np.isfinite(v) for v in (shift, weight_scale)):
        raise ValueError(
            f"soft() takes finite arguments, got shift={shift}, weight_scale={weight_scale}"
        )
    weights = _weights_now(weights)
    if weights not in ("keep", "new"):
        raise ValueError(f"soft() takes weights 'keep' or 'new', got {weights!r}")
    if weights == "new" and weight_scale != 1:
        raise ValueError("soft() takes weights='new' or a weight_scale, not both")
    return SoftIntervention(
        shift=float(shift), weight_scale=float(weight_scale), noise_scale=noise, weights=weights
    )


def as_interventions(spec: Mapping, n_columns: int | None = None) -> dict[int, Intervention]:
    """Check one environment's ``{column: intervention}`` and return it sorted by column.

    A number stands for ``hard(number)``. A column is a whole number, from 0 to ``n_columns - 1``
    when ``n_columns`` is given.
    """
    if not isinstance(spec, Mapping):
        raise TypeError(
            f"an environment is a mapping {{column: hard(...) or soft(...)}}, got {spec!r}"
        )
    out: dict[int, Intervention] = {}
    for column, intervention in spec.items():
        if isinstance(column, bool) or not isinstance(column, int | np.integer):
            raise TypeError(f"a target is a column number, got {column!r}")
        if column < 0 or (n_columns is not None and column >= n_columns):
            raise ValueError(
                f"target column {column} is not one of the observed columns 0..{n_columns - 1}"
                if n_columns is not None
                else f"a target is a column number >= 0, got {column}"
            )
        if isinstance(intervention, int | float | np.integer | np.floating) and not isinstance(
            intervention, bool
        ):
            intervention = hard(float(intervention))
        if not isinstance(intervention, HardIntervention | SoftIntervention):
            raise TypeError(
                f"column {column}: an intervention is hard(...), soft(...), or a number, got "
                f"{intervention!r}"
            )
        out[int(column)] = intervention
    return dict(sorted(out.items()))


#: One environment: its interventions by column, and its number of rows.
Environment = tuple[dict[int, Intervention], int]


def environments(envs: Sequence[Mapping], n: int | Sequence[int]) -> list[Environment]:
    """Check ``envs`` and ``n``; return each environment's interventions and rows.

    ``n`` gives every environment ``n`` rows, or environment ``k`` ``n[k]`` rows.
    """
    if isinstance(envs, Mapping) or not isinstance(envs, Sequence) or not envs:
        raise TypeError(
            "envs is a non-empty list of mappings {column: intervention}, one per environment; "
            f"got {envs!r}"
        )
    sizes = [n] * len(envs) if isinstance(n, int | np.integer) else list(n)
    if len(sizes) != len(envs):
        raise ValueError(f"n gives {len(sizes)} row counts for {len(envs)} environments")
    if not all(
        isinstance(s, int | np.integer) and not isinstance(s, bool) and s >= 1 for s in sizes
    ):
        raise ValueError(f"every environment takes a whole number of rows >= 1, got n={n}")
    return [(as_interventions(spec), int(size)) for spec, size in zip(envs, sizes, strict=True)]


def pooled_rows(
    envs: Sequence[Mapping] | None, n: int | Sequence[int]
) -> tuple[int, list[Environment] | None]:
    """Return a generated dataset's rows and its :func:`environments`, ``None`` without ``envs``.

    Without ``envs``, ``n`` is one row count; with them, the rows are those of every environment.
    """
    if envs is None:
        if not isinstance(n, int | np.integer):
            raise TypeError(f"n is one row count without envs, got {n!r}")
        return int(n), None
    pooled = environments(envs, n)
    return sum(size for _, size in pooled), pooled


def check_columns(envs: Sequence[Environment], n_columns: int) -> None:
    """Raise unless every target of ``envs`` is one of ``n_columns`` columns."""
    for spec, _ in envs:
        as_interventions(spec, n_columns)


def continuous_hard_values(
    intervention: HardIntervention, column: int, size: int, intervention_rng: np.random.Generator
) -> np.ndarray:
    """Return the ``size`` values ``hard`` sets a continuous variable to, from ``intervention_rng``.

    Raise when it has no value: a continuous variable takes one.
    """
    if intervention.value is None:
        raise ValueError(f"column {column}: hard() on a continuous variable takes a value")
    values = np.full(size, intervention.value)
    if intervention.sd > 0:
        values += intervention.sd * intervention_rng.standard_normal(size)
    return values


def check_continuous_soft(intervention: SoftIntervention, column: int) -> None:
    """Raise when ``soft`` changes nothing on a continuous variable."""
    if intervention == SoftIntervention():
        raise ValueError(
            f"column {column}: soft() changes nothing on a continuous variable; give shift, "
            "weight_scale, noise_scale, or weights"
        )


def env_labels(envs: Sequence[Environment]) -> np.ndarray:
    """Return the environment of each pooled row, ``0`` to ``K - 1``, in order."""
    return np.repeat(np.arange(len(envs), dtype=np.int64), [rows for _, rows in envs])


def env_targets(envs: Sequence[Environment]) -> dict[int, list[int]]:
    """Return each environment's intervened columns: ``{k: [columns]}``, ``[]`` for none."""
    return {k: sorted(spec) for k, (spec, _) in enumerate(envs)}


def record(envs: Sequence[Environment]) -> list[dict]:
    """Return the provenance record of the environments: each one's rows and interventions."""
    return [
        {
            "n": rows,
            "interventions": {
                str(column): {"kind": type(intervention).__name__.lower(), **asdict(intervention)}
                for column, intervention in spec.items()
            },
        }
        for spec, rows in envs
    ]


def _target_rows(dataset: CausalDataset, name: str, *, latents: bool = False) -> np.ndarray:
    """Return the boolean ``(environments, columns)`` matrix of the dataset's targets.

    Raise unless ``dataset`` was generated with ``envs``, without hidden variables unless
    ``latents``, and every column has an environment that leaves it alone.
    """
    from andrey.core.structure import LATENT

    targets = dataset.targets
    if targets is None:
        raise ValueError(
            f"{name} takes a dataset generated with envs=, and this one has no targets"
        )
    types = dataset.graph.node_types
    if not latents and types is not None and bool(np.any(types == LATENT)):
        raise ValueError(
            f"{name} takes a dataset without hidden variables; domain_pag gives the truth with them"
        )
    rows = np.zeros((len(targets), dataset.data.shape[1]), dtype=bool)
    for row, columns in zip(rows, targets.values(), strict=True):
        row[columns] = True
    everywhere = np.flatnonzero(rows.all(axis=0))
    if everywhere.size:
        raise ValueError(
            f"{name} needs, for every column, an environment without an intervention on it; "
            f"every environment intervenes on column(s) {everywhere.tolist()}"
        )
    return rows


def essential_graph(dataset: CausalDataset, *, family: str = "environments") -> GraphStructure:
    """Return the interventional essential graph of a dataset generated with ``envs``.

    The environments cannot tell the true DAG from every other DAG. The DAGs they leave are an
    interventional Markov equivalence class, and its essential graph is their union: an edge is
    directed when every DAG of the class directs it that way, and undirected otherwise. Every DAG
    of a class has the skeleton and the v-structures of the true DAG, and ``family`` names what
    else its DAGs share.

    Parameters
    ----------
    dataset : CausalDataset
        A dataset generated with ``envs=``, whose ``graph`` is the true DAG and whose ``targets``
        give each environment's intervened columns. Every column needs an environment that leaves it
        alone, and one environment without interventions is enough for that.
    family : {"environments", "singletons"}, default="environments"
        Which class the graph stands for. ``"environments"`` is the class of the family of the
        environments' target sets (Hauser and Buhlmann 2012, Theorem 10): its DAGs direct alike
        every edge with exactly one end among some environment's targets. An edge between two
        variables intervened on in the same environments gets no direction from them.
        ``"singletons"`` is the class of the set of all targets (Gamella et al. 2022,
        Definition 2): its DAGs give every target the same parents, so they direct alike every edge
        with a target at an end, also one between two targets of the same environment. It is the
        ``"environments"`` class of the family that intervenes on each target alone, and never
        larger than that of the dataset's own family (Gamella et al. 2022, Proposition 3).

    Returns
    -------
    GraphStructure
        The essential graph, of kind ``"cpdag"``, over the dataset's columns by position:
        ``->`` where every DAG of the class agrees, ``--`` elsewhere.

    Raises
    ------
    ValueError
        If the dataset was generated without ``envs``, has hidden variables, or has a column that
        every environment intervenes on; or if ``family`` is not one of its choices.

    Notes
    -----
    **When to use.** Score :func:`~andrey.gies`, :func:`~andrey.igsp`, and
    :func:`~andrey.ut_igsp` against ``family="environments"``, and :func:`~andrey.gnies` against
    ``family="singletons"``; each returns the essential graph of its class, also of kind
    ``"cpdag"``.

    The ``"environments"`` class is that of hard interventions under any family that leaves every
    column alone in some environment, with or without an environment free of interventions (Hauser
    and Buhlmann 2012, Definition 6), the data :func:`~andrey.gies` reads. With an environment
    free of interventions it is also the class of soft interventions (Yang et al. 2018, Corollary
    3.12), the data :func:`~andrey.igsp` and :func:`~andrey.ut_igsp` (Squires et al. 2020) read:
    both need that environment. Soft interventions without it identify less: each environment
    then stands in for the missing one, and a pair of environments directs only the edges with
    exactly one end in the union of the pair's targets (Yang et al. 2018, Theorem 3.14), a class
    this function does not compute.

    The ``"singletons"`` class is that of a linear Gaussian model whose environments change the
    noise variances of the targets, such as ``soft(noise_scale=...)``, with or without an
    environment free of interventions; its target set is every variable whose noise variance
    differs between two environments (Gamella et al. 2022, Section 3). The data identify this
    class, and no smaller one, under the paper's two further assumptions (its Theorem 1): between
    any two environments the variances that change do so by different factors, and the model is
    what the paper calls truthful. Two targets whose noise is scaled by the same factor in one
    environment break the first: ``envs=[{}, {0: soft(noise_scale=2), 1: soft(noise_scale=2)}]``
    can leave an edge between columns 0 and 1 without a direction in the data, where this graph
    directs it.

    The graph is a function of the true DAG and the targets alone. It assumes that every
    intervention changes the distribution of its target given its parents: one that does not,
    such as a hard intervention that samples a variable without parents from the distribution it
    already had, directs nothing in the data.

    References
    ----------
    Hauser, A., and Buhlmann, P. (2012). Characterization and greedy learning of interventional
    Markov equivalence classes of directed acyclic graphs. JMLR 13, 2409-2464.

    Yang, K. D., Katcoff, A., and Uhler, C. (2018). Characterizing and learning equivalence
    classes of causal DAGs under interventions. ICML, PMLR 80, 5537-5546.

    Squires, C., Wang, Y., and Uhler, C. (2020). Permutation-based causal structure learning with
    unknown intervention targets. UAI, PMLR 124, 1039-1048.

    Gamella, J. L., Taeb, A., Heinze-Deml, C., and Buhlmann, P. (2022). Characterization and
    greedy learning of Gaussian structural causal models under unknown interventions.
    arXiv:2211.14897.

    Examples
    --------
    >>> import andrey.data as data
    >>> from andrey.data.interventions import essential_graph, soft
    >>> scm = data.SCM(graph=data.graphs.FixedDAG(nodes=("a", "b", "c"),
    ...                                           arcs=(("a", "b"), ("b", "c"))),
    ...                functional=data.functional.linear(), noise=data.noise.gaussian())
    >>> ds = scm.sample(n=[100, 100], seed=0, envs=[{}, {0: soft(shift=1.0)}], shuffle=False)
    >>> essential_graph(ds).oriented_edges()
    [(0, 1, 'directed'), (1, 2, 'directed')]
    """
    from andrey.core.structure import GraphStructure
    from andrey.search.gies import cut_pairs, replace_unprotected
    from andrey.search.gnies import singleton_cut

    if family not in ("environments", "singletons"):
        raise ValueError(f"family must be 'environments' or 'singletons', got {family!r}")
    rows = _target_rows(dataset, "essential_graph")
    if family == "environments":
        cut = cut_pairs(rows)
    else:
        cut = singleton_cut(np.flatnonzero(rows.any(axis=0)).tolist(), rows.shape[1])
    marks = replace_unprotected(np.array(dataset.graph.to_numpy(), dtype=np.int8), cut)
    return GraphStructure.from_numpy(marks, kind="cpdag")


def domain_cpdag(dataset: CausalDataset) -> GraphStructure:
    """Return the graph the environment index identifies in a dataset generated with ``envs``.

    The environment index joins the true DAG as one more node, a cause of every changed variable,
    the union of the dataset's targets, and of nothing else. The result holds what every DAG
    Markov equivalent to that graph, with the index a cause of its neighbors, agrees on: the
    v-structures, the index's own edges, and the edges Meek's rules direct from them, with the
    index then left out. The index directs every edge between a changed variable and one that is
    not, and an edge between two changed variables only through a v-structure or Meek's rules.

    Parameters
    ----------
    dataset : CausalDataset
        A dataset generated with ``envs=``, whose ``graph`` is the true DAG and whose ``targets``
        give each environment's intervened columns. Every column needs an environment that leaves it
        alone, and one environment without interventions is enough for that.

    Returns
    -------
    GraphStructure
        A partially directed graph over the dataset's columns by position, tagged ``"cpdag"`` as
        :func:`~andrey.cdnod` tags its result: ``->`` where every such DAG agrees, ``--``
        elsewhere. It can direct edges that the CPDAG of the true DAG leaves undirected.

    Raises
    ------
    ValueError
        If the dataset was generated without ``envs``, has hidden variables, or has a column that
        every environment intervenes on.

    Notes
    -----
    **When to use.** Score :func:`~andrey.cdnod` against it; the changed variables are the truth of
    its ``metadata["changing_variables"]``. CD-NOD directs the index's edges, the unshielded
    triples at the index, and the edges Meek's rules give (Huang et al. 2020, Algorithm 2), which
    is this graph when every test is right. Its ``dependence_threshold`` step (Huang et al. 2020,
    Algorithm 3) can direct more edges between changed variables, which this graph leaves
    undirected. With hidden variables, use :func:`domain_pag`.

    The graph equals ``essential_graph`` of one environment without interventions and one that
    intervenes on every changed variable (Yang et al. 2018, Theorem 3.9). It assumes that every
    intervention changes the distribution of its target given its parents, and that the test sees
    the change: the default test of :func:`~andrey.cdnod` sees a change of the mean that follows
    the index's values. The changed variables are read from the targets alone, which is why every
    column needs an environment that leaves it alone: whether a column that every environment
    intervenes on changes depends on the interventions, which the targets do not record.

    References
    ----------
    Huang, B., Zhang, K., Zhang, J., Ramsey, J., Sanchez-Romero, R., Glymour, C., and Scholkopf,
    B. (2020). Causal discovery from heterogeneous/nonstationary data. JMLR 21(89), 1-53.

    Yang, K. D., Katcoff, A., and Uhler, C. (2018). Characterizing and learning equivalence
    classes of causal DAGs under interventions. ICML, PMLR 80, 5537-5546.

    Examples
    --------
    >>> import andrey.data as data
    >>> from andrey.data.interventions import domain_cpdag, soft
    >>> scm = data.SCM(graph=data.graphs.FixedDAG(nodes=("a", "b", "c"),
    ...                                           arcs=(("a", "b"), ("b", "c"))),
    ...                functional=data.functional.linear(), noise=data.noise.gaussian())
    >>> ds = scm.sample(n=[100, 100], seed=0, envs=[{}, {1: soft(shift=1.0)}], shuffle=False)
    >>> domain_cpdag(ds).oriented_edges()
    [(0, 1, 'directed'), (1, 2, 'directed')]
    """
    from andrey.core.orient import dag2cpdag, meek
    from andrey.core.structure import ARROW, TAIL, GraphStructure

    changed = np.flatnonzero(_target_rows(dataset, "domain_cpdag").any(axis=0))
    d = dataset.data.shape[1]
    augmented = np.zeros((d + 1, d + 1), dtype=np.int8)
    augmented[:d, :d] = dataset.graph.to_numpy()
    augmented[d, changed], augmented[changed, d] = TAIL, ARROW
    cpdag = dag2cpdag(augmented)
    cpdag[d, changed], cpdag[changed, d] = TAIL, ARROW
    marks = np.ascontiguousarray(meek(cpdag)[:d, :d])
    return GraphStructure.from_numpy(marks, kind="cpdag")


def domain_pag(
    dataset: CausalDataset,
    *,
    confounded_index: bool = True,
    index: bool = False,
    max_nodes: int = 500,
) -> GraphStructure:
    """Return the PAG the environment index identifies in a dataset generated with ``envs``.

    The environment index joins the true DAG, hidden variables included, as one more observed
    node, a cause of every changed variable, the union of the dataset's targets, and of nothing
    else. The result is the PAG that FCI with the index as a context variable returns when every
    test is answered by d-separation in that graph: the adjacencies of its maximal ancestral
    graph over the observed nodes, the marks ``confounded_index`` sets on the index's edges, the
    unshielded colliders, and the orientation rules without those for selection bias.

    Parameters
    ----------
    dataset : CausalDataset
        A dataset generated with ``envs=``, whose ``graph`` is the true DAG, with or without hidden
        variables, and whose ``targets`` give each environment's intervened columns. Every column
        needs an environment that leaves it alone, and one environment without interventions is
        enough for that.
    confounded_index : bool, default=True
        The assumption on the index, as for :func:`~andrey.fci_jci`. ``True`` only assumes that no
        variable causes the index (Mooij et al. 2020, JCI Assumption 1): each of its edges gets an
        arrowhead at the variable. ``False`` also assumes that no hidden variable causes both the
        index and a variable (JCI Assumptions 1 to 3): each of its edges also gets a tail at the
        index, which can direct more edges. Both hold in a dataset generated with ``envs``, so
        ``False`` favors more oriented edges and gives up nothing here; pass the value the fit
        ran with.
    index : bool, default=False
        Whether the result keeps the index, as its last node. Its edges are the truth of
        ``metadata["index_edges"]`` of :func:`~andrey.fci_jci`: ``index -> x`` is ``"directed"``,
        ``index o-> x`` ``"partially_directed"``, and ``index <-> x`` ``"bidirected"``.
    max_nodes : int, default=500
        The most columns the dataset may have, as for :func:`andrey.data.latent.marginal`. The
        work and the memory grow with the square of the number of columns, so a larger dataset
        raises unless a larger value is given.

    Returns
    -------
    GraphStructure
        The PAG, of kind ``"pag"``, over the dataset's columns by position, then the index when
        ``index`` is ``True``.

    Raises
    ------
    ValueError
        If the dataset was generated without ``envs``, has a column that every environment
        intervenes on, or has more than ``max_nodes`` columns.

    Notes
    -----
    **When to use.** Score :func:`~andrey.fci_jci` against it, with the ``confounded_index`` of
    the fit: the method returns a PAG over the data variables and lists the index's edges in its
    metadata (Mooij et al. 2020). Without hidden variables :func:`~andrey.cdnod` and
    :func:`domain_cpdag` say more. It assumes that every intervention changes the distribution of
    its target given its parents, and that the test sees the change.

    The steps are those of :func:`andrey.data.latent.marginal` for the PAG of a graph with hidden
    variables, with the marks of the index set before the colliders, as FCI-JCI sets them.

    References
    ----------
    Mooij, J. M., Magliacane, S., and Claassen, T. (2020). Joint causal inference from multiple
    contexts. JMLR 21(99), 1-108.

    Examples
    --------
    >>> import andrey.data as data
    >>> from andrey.data.interventions import domain_pag, soft
    >>> scm = data.SCM(graph=data.graphs.FixedDAG(nodes=("a", "b", "c"),
    ...                                           arcs=(("a", "b"), ("b", "c"))),
    ...                functional=data.functional.linear(), noise=data.noise.gaussian())
    >>> ds = scm.sample(n=[100, 100], seed=0, envs=[{}, {0: soft(shift=1.0)}], shuffle=False)
    >>> domain_pag(ds).oriented_edges()
    [(0, 1, 'directed'), (1, 2, 'directed')]
    >>> domain_pag(ds, index=True).oriented_edges()
    [(0, 1, 'directed'), (3, 0, 'partially_directed'), (1, 2, 'directed')]
    """
    import networkx as nx

    from andrey.constraint.fci import circle_pag, fci_orient, mark_index, orient_colliders
    from andrey.core.structure import GraphStructure

    from .latent import (
        DSepOracle,
        _AncestorSepsets,
        _ancestral_adjacency,
        _observed_dag,
        observed_ancestors,
    )

    changed = np.flatnonzero(_target_rows(dataset, "domain_pag", latents=True).any(axis=0))
    graph = dataset.graph
    n_obs, dag, _ = _observed_dag(graph, max_nodes)
    # The index takes position ``n_obs``, after the observed nodes; the hidden ones move up by one.
    dag = nx.relabel_nodes(dag, {j: j + 1 for j in range(n_obs, graph.n_nodes)})
    dag.add_node(n_obs)
    dag.add_edges_from((n_obs, int(j)) for j in changed)
    observed = range(n_obs + 1)
    support = _ancestral_adjacency(dag, observed, ())
    sepsets = _AncestorSepsets(support, observed, observed_ancestors(dag, observed), set())
    marks = circle_pag(support)
    mark_index(marks, n_obs, confounded_index)
    orient_colliders(marks, sepsets)
    fci_orient(marks, DSepOracle(dag, observed, ()), 0.5, sepsets, selection_bias=False)
    if not index:
        marks = marks[:n_obs, :n_obs]
    return GraphStructure.from_numpy(np.ascontiguousarray(marks, dtype=np.int8), kind="pag")
