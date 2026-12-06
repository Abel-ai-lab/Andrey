"""Data from several contexts, and their true graphs.

:func:`sample_context_series` generates the linear time series that Gunther, Ninad, and Runge
(2023) describe: each system variable depends on its own past, on other system variables at lag
``0`` or a positive lag, and on at most one context. A time context varies over time and is the
same in every dataset; a space context is fixed within a dataset. Contexts are standard normal and
have no parents. Each context drives exactly one system variable here, so no hidden context is a
common cause of two.

:func:`sample_contexts` generates pooled data from the linear-Gaussian model that Mooij,
Magliacane, and Claassen (2020) simulate, with hidden confounders and context variables in a
diagonal design.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import andrey
from andrey.core.structure import LATENT, OBSERVED, TemporalStructure

from . import qa
from .dataset import CausalDataset, SCMParams
from .graphs import dag_truth
from .scm import column_order
from .sortability import standardize
from .temporal import _lag_digraph

__all__ = ["ContextSeries", "sample_context_series", "sample_contexts"]

_ATTEMPTS = 1000  # attempts to sample the weights before giving up on a stationary model
_BURN_IN = 100  # steps dropped from the start of each series


@dataclass(frozen=True)
class ContextSeries:
    """Datasets of system variables and observed contexts, with the model's links.

    ``datasets`` holds one ``(n_steps, n_columns)`` array per dataset: the system variables, then
    the observed time contexts, then the observed space contexts, whose positions are
    ``time_contexts`` and ``space_contexts``. ``links`` holds the ``(cause, effect, lag)`` links
    between system variables, a variable's link to its own past included. ``context_links`` holds
    the ``(context, lag, variable)`` links from the observed contexts, by column position, and
    ``hidden_links`` the ``(lag, variable)`` links from the contexts the datasets leave out.
    :attr:`graph` holds ``links`` as a :class:`~andrey.core.TemporalStructure`.
    """

    datasets: tuple[np.ndarray, ...]
    time_contexts: tuple[int, ...]
    space_contexts: tuple[int, ...]
    links: frozenset[tuple[int, int, int]]
    context_links: frozenset[tuple[int, int, int]]
    hidden_links: frozenset[tuple[int, int]]

    @property
    def graph(self) -> TemporalStructure:
        """The true links between the system variables, one graph per lag.

        Returns
        -------
        TemporalStructure
            Over the system variables, by column position: ``graph.lag(0)`` is the true DAG of the
            links within a time step, of kind ``"dag"``, and ``graph.lag(k)``, for each ``k`` from
            1 to the largest lag of ``links``, a ``"digraph"`` whose edge ``i -> j`` is the link
            from variable ``i`` at ``t - k`` to variable ``j`` at ``t``, a variable's link to its
            own past a self-loop. The links from the contexts stay in ``context_links`` and
            ``hidden_links``.

        Notes
        -----
        **When to use.** Score :func:`~andrey.jpcmciplus` against it, with
        :func:`~andrey.metrics.temporal_scores`: the method returns the same structure over the
        system variables, and its ``metadata["context_links"]`` compares with ``context_links``.
        The two together are the graph Gunther et al. (2023, Definition 1) call the method's
        target: the system variables, the observed contexts, and the contexts' links into them.
        A link at a positive lag is directed by time, so those graphs compare as they are. At lag
        0 this is the true DAG, while the method returns a ``"cpdag"``: it directs a link when a
        v-structure, a context, or Meek's rules decide it, and leaves the others undirected. An
        undirected link of the estimate on a true link has the right adjacency and no direction;
        ``temporal_scores`` counts only directed links, so compare the adjacencies of ``lag(0)``
        apart when that difference matters.

        References
        ----------
        Gunther, W., Ninad, U., and Runge, J. (2023). Causal discovery for time series from
        multiple datasets with latent contexts. Proceedings of the 39th Conference on Uncertainty
        in Artificial Intelligence (UAI), PMLR 216, 766-776.

        Examples
        --------
        >>> from andrey.data import sample_context_series
        >>> series = sample_context_series(n_system=3, n_steps=50, seed=0)
        >>> series.graph.lags, series.graph.lag(0).kind, series.graph.lag(1).kind
        ((0, 1, 2), 'dag', 'digraph')
        """
        n_system = self.datasets[0].shape[1] - len(self.time_contexts) - len(self.space_contexts)
        support = np.zeros((max(lag for _, _, lag in self.links) + 1, n_system, n_system), bool)
        for cause, effect, lag in self.links:
            support[lag, effect, cause] = True
        effects, causes = np.nonzero(support[0])
        return TemporalStructure.from_lag_graphs(
            [dag_truth(causes, effects, n_system), *(_lag_digraph(block) for block in support[1:])]
        )


def _lag(rng: np.random.Generator, tau_max: int) -> int:
    """Lag ``0`` half the time, else a uniform lag from ``1`` to ``tau_max``."""
    return 0 if rng.random() < 0.5 else int(rng.integers(1, tau_max + 1))


def _system_weights(
    n_system: int, n_links: int, tau_max: int, rng: np.random.Generator
) -> np.ndarray:
    """Return the ``(tau_max + 1, n_system, n_system)`` weights ``[lag, effect, cause]``."""
    weights = np.zeros((tau_max + 1, n_system, n_system))
    weights[1][np.diag_indices(n_system)] = rng.uniform(0.3, 0.8, n_system)
    position = np.argsort(rng.permutation(n_system))
    placed = 0
    while placed < n_links:
        cause, effect = (int(i) for i in rng.choice(n_system, 2, replace=False))
        lag = _lag(rng, tau_max)
        if lag == 0 and position[cause] > position[effect]:
            cause, effect = effect, cause
        if weights[:, effect, cause].any() or weights[:, cause, effect].any():
            continue
        weights[lag, effect, cause] = rng.uniform(0.5, 0.9)
        placed += 1
    return weights


def _stationary(weights: np.ndarray) -> bool:
    """Whether the reduced form of ``weights`` has spectral radius below one."""
    n = weights.shape[1]
    mixing = np.linalg.inv(np.eye(n) - weights[0])
    blocks = [mixing @ block for block in weights[1:]]
    top = np.hstack(blocks)
    lower = np.eye(n * (len(blocks) - 1), n * len(blocks))
    return bool(np.abs(np.linalg.eigvals(np.vstack([top, lower]))).max() < 1)


def sample_context_series(
    n_system: int = 5,
    n_time: int = 2,
    n_space: int = 1,
    *,
    n_datasets: int = 10,
    n_steps: int = 100,
    tau_max: int = 2,
    n_links: int | None = None,
    observed: float = 1.0,
    seed: int = 0,
) -> ContextSeries:
    """Generate linear time series from ``n_datasets`` datasets with shared contexts.

    Each system variable has a link to its own past with weight in ``[0.3, 0.8]``. ``n_links``
    further links, ``n_system`` by default, and one link from each context, into distinct system
    variables, have weights in ``[0.5, 0.9]``; half are at lag ``0`` and the rest uniform in ``1``
    to ``tau_max``, and a space context's is at lag ``0``. The noise is standard normal. Each
    system variable is rescaled to variance one across the datasets, so its variance does not tell
    the causal order. ``observed`` is the fraction of the contexts the datasets hold, the rest
    chosen at random.

    Raises :class:`ValueError` when there are more contexts than system variables or more links
    than pairs of them, or when no set of sampled weights yields a stationary model.
    """
    n_contexts = n_time + n_space
    if n_contexts > n_system:
        raise ValueError(f"at most {n_system} contexts, one per system variable, got {n_contexts}")
    pairs = n_system * (n_system - 1) // 2
    n_links = n_system if n_links is None else n_links
    if n_links > pairs:
        raise ValueError(f"at most {pairs} links between {n_system} variables, got {n_links}")
    rng = np.random.default_rng(seed)
    for _ in range(_ATTEMPTS):
        weights = _system_weights(n_system, n_links, tau_max, rng)
        if _stationary(weights):
            break
    else:
        raise ValueError(f"no stationary model in {_ATTEMPTS} attempts; lower n_links or tau_max")

    targets = rng.permutation(n_system)[:n_contexts].tolist()
    lags = [_lag(rng, tau_max) for _ in range(n_time)] + [0] * n_space
    strengths = rng.uniform(0.5, 0.9, n_contexts)
    shown = rng.permutation(n_contexts)[: round(observed * n_contexts)].tolist()

    steps = n_steps + _BURN_IN
    time_values = rng.standard_normal((steps, n_time))
    space_values = rng.standard_normal((n_datasets, n_space))
    mixing = np.linalg.inv(np.eye(n_system) - weights[0])
    series = np.zeros((steps, n_datasets, n_system))
    for t in range(steps):
        drive = rng.standard_normal((n_datasets, n_system))
        for lag in range(1, tau_max + 1):
            if t >= lag:
                drive += series[t - lag] @ weights[lag].T
        for k in range(n_time):
            if t >= lags[k]:
                drive[:, targets[k]] += strengths[k] * time_values[t - lags[k], k]
        for k in range(n_space):
            drive[:, targets[n_time + k]] += strengths[n_time + k] * space_values[:, k]
        series[t] = drive @ mixing.T
    series = series[_BURN_IN:]
    series /= series.reshape(-1, n_system).std(axis=0)

    time_shown = [k for k in range(n_time) if k in shown]
    space_shown = [k for k in range(n_space) if n_time + k in shown]
    start = n_system + len(time_shown)
    time_columns = tuple(range(n_system, start))
    space_columns = tuple(range(start, start + len(space_shown)))
    datasets = tuple(
        np.column_stack(
            [
                series[:, m],
                time_values[_BURN_IN:, time_shown],
                np.tile(space_values[m, space_shown], (n_steps, 1)),
            ]
        )
        for m in range(n_datasets)
    )
    column = {
        **{k: time_columns[i] for i, k in enumerate(time_shown)},
        **{n_time + k: space_columns[i] for i, k in enumerate(space_shown)},
    }
    return ContextSeries(
        datasets=datasets,
        time_contexts=time_columns,
        space_contexts=space_columns,
        links=frozenset(
            (int(cause), int(effect), int(lag)) for lag, effect, cause in np.argwhere(weights != 0)
        ),
        context_links=frozenset(
            (column[k], lags[k], targets[k]) for k in range(n_contexts) if k in column
        ),
        hidden_links=frozenset((lags[k], targets[k]) for k in range(n_contexts) if k not in column),
    )


_INTERVENTIONS = ("mechanism", "perfect")


def sample_contexts(
    n_system: int = 4,
    n_contexts: int = 2,
    *,
    n: int = 500,
    edge_prob: float = 0.5,
    confounder_prob: float = 0.5,
    intervention: str = "mechanism",
    scale: str = "standardize",
    shuffle: bool = True,
    seed: int,
) -> CausalDataset:
    """Generate data from multiple contexts as in the simulations of Mooij et al. (2020).

    The model is the acyclic linear-Gaussian model of Section 5.2 of the paper, as the authors'
    ``simul_linear_stochastic.R`` generates it. Each pair of system variables ``i < j`` gets the
    edge ``i -> j`` with probability ``edge_prob``. Each unordered pair gets a hidden confounder
    with probability ``confounder_prob``, with those two variables as its only children. Each
    context variable targets one system variable, with distinct targets while enough system
    variables remain. Every weight is uniform on ``[-1.5, -0.5]`` or ``[0.5, 1.5]``, and every
    noise term is standard normal. As in the authors' code, each system variable's incoming
    weights are divided by the square root of 1 plus the sum of its squared weights from system
    variables and confounders.

    The design is diagonal, with ``n_contexts + 1`` contexts of ``n`` rows each. Context 0 is
    observational. In context ``k``, context variable ``k`` is 1 and all others are 0. When a
    context variable is 1, its target's noise has mean 1, and the context variable adds its weight
    to the target. A ``"perfect"`` intervention instead sets every incoming weight of the target to
    0, the context variable's included, so the target is its noise alone. As in the paper's
    simulations, JCI Assumptions 1 to 3 hold: no system variable or confounder causes a context
    variable.

    Parameters
    ----------
    n_system : int, default=4
        The number of system variables, the columns of the data, at least 1. The paper uses 4 for
        its small models and 10 for its larger ones.
    n_contexts : int, default=2
        The number of context variables, at least 0. The paper uses 0 to 4 for its small models,
        2 by default, and 10 for its larger ones. With more context variables than system
        variables, targets repeat.
    n : int, default=500
        The number of rows per context, at least 1. The default is the paper's.
    edge_prob : float, default=0.5
        The probability of each edge between system variables (epsilon in the paper), in
        ``[0, 1]``. The paper uses 0.5 for its small models and 0.25 for its larger ones.
    confounder_prob : float, default=0.5
        The probability that a pair of system variables shares a hidden confounder (eta in the
        paper), in ``[0, 1]``. The paper sets it equal to ``edge_prob``.
    intervention : {"mechanism", "perfect"}, default="mechanism"
        The effect of a context variable that is 1 on its target, as in the paper: ``"mechanism"``
        shifts the target and keeps its causes; ``"perfect"`` also removes its causes.
    scale : {"standardize", "raw"}, default="standardize"
        ``"standardize"`` scales each column to mean 0 and variance 1 over all rows; ``"raw"``
        keeps the generated values.
    shuffle : bool, default=True
        Whether the columns come in a random order set by the seed. With ``False``, column ``i``
        is system variable ``i``, and every edge points from a lower column to a higher one.
    seed : int
        The seed of every random choice. The same arguments and seed give the same dataset.

    Returns
    -------
    CausalDataset
        ``data`` holds the rows of every context, context 0 first, and ``env`` the context of each
        row. ``targets[k]`` lists the target column of context variable ``k`` for ``k >= 1``, and
        ``targets[0]`` is empty. ``graph`` is the true DAG over the columns and then the hidden
        confounders, which are marked latent. The context variables are not in the graph.
        ``params`` holds the graph's edges and their weights in the units of ``"raw"``.
        ``provenance["column_order"][j]`` is the index column ``j`` has with ``shuffle=False``.

    Raises
    ------
    ValueError
        If ``n_system`` or ``n`` is below 1, ``n_contexts`` below 0, a probability is outside
        ``[0, 1]``, or ``intervention`` or ``scale`` is not one of its choices.

    Notes
    -----
    **When to use.** Generate data for :func:`~andrey.fci_jci`, which takes ``data`` with ``env``
    as its environment. Score the fit against :func:`~andrey.data.interventions.domain_pag` of
    the dataset. ``env`` is one index for all context variables. With more than one, it numbers
    the contexts 0 to ``n_contexts``, and under its default test :func:`~andrey.fci_jci` reads
    those values as numbers, as its ``env`` parameter describes. For other interventions or
    another graph, use ``envs=`` on :meth:`~andrey.data.SCM.sample`.

    References
    ----------
    Mooij, J. M., Magliacane, S., and Claassen, T. (2020). Joint causal inference from multiple
    contexts. JMLR 21(99), 1-108.

    Examples
    --------
    >>> from andrey.data import sample_contexts
    >>> ds = sample_contexts(seed=0)
    >>> ds.data.shape, sorted(set(ds.env.tolist())), ds.targets[0]
    ((1500, 4), [0, 1, 2], [])
    """
    for name, value, least in (
        ("n_system", n_system, 1),
        ("n_contexts", n_contexts, 0),
        ("n", n, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < least:
            raise ValueError(f"{name} must be a whole number of at least {least}, got {value!r}")
    for name, value in (("edge_prob", edge_prob), ("confounder_prob", confounder_prob)):
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    if intervention not in _INTERVENTIONS:
        raise ValueError(f"intervention must be one of {_INTERVENTIONS}, got {intervention!r}")
    if scale not in ("standardize", "raw"):
        raise ValueError(f"scale must be 'standardize' or 'raw', got {scale!r}")

    # The authors' order of random choices, on one stream: confounded pairs, edges, targets,
    # weights, then each context's noise. Nodes are the system variables, the context variables,
    # then the confounders, one per confounded pair.
    p, q = int(n_system), int(n_contexts)
    rng = np.random.default_rng(seed)
    pairs = np.argwhere(np.triu(rng.random((p, p)) < confounder_prob, 1))
    h = len(pairs)
    m = p + q + h
    adjacency = np.zeros((m, m))
    adjacency[:p, :p] = np.triu(rng.random((p, p)) < edge_prob, 1)
    for i, pair in enumerate(pairs):
        adjacency[p + q + i, pair] = 1
    targets = rng.choice(p, size=q, replace=q > p)
    adjacency[p + np.arange(q), targets] = 1
    weights = np.sign(rng.standard_normal((m, m))) * (rng.random((m, m)) + 0.5)
    b = adjacency * weights
    system = np.r_[0:p, p + q : m]
    for i in range(p):
        b[:, i] /= np.sqrt((b[system, i] ** 2).sum() + 1)
    blocks = []
    for k in range(q + 1):
        noise = rng.standard_normal((n, m))
        noise[:, p : p + q] = np.arange(1, q + 1) == k
        b_k = b.copy()
        if k > 0:
            target = targets[k - 1]
            noise[:, target] = rng.standard_normal(n) + 1.0
            if intervention == "perfect":
                b_k[:, target] = 0.0
        blocks.append(np.linalg.solve(np.eye(m) - b_k.T, noise.T).T[:, :p])

    # Output nodes are the columns, then the confounders; ``node[j]`` is output node j's node.
    columns = column_order(np.random.SeedSequence(seed), p, shuffle)
    node = np.r_[columns, p + q + np.arange(h)]
    output = np.full(m, -1)
    output[node] = np.arange(p + h)
    parents, children = np.nonzero(adjacency[:, :p])
    keep = (parents < p) | (parents >= p + q)  # the context variables leave the graph
    parents, children = parents[keep], children[keep]
    edges = np.stack([output[parents], output[children]], axis=1)
    data = np.take(np.vstack(blocks), columns, axis=1)
    if scale == "standardize":
        data = standardize(data)
    node_types = np.r_[np.full(p, OBSERVED), np.full(h, LATENT)].astype(np.int8)
    observed = (edges < p).all(axis=1)
    return CausalDataset(
        data=data,
        graph=dag_truth(edges[:, 0], edges[:, 1], p + h, node_types=node_types),
        report=qa.report(data, edges[observed], p, scale=scale),
        provenance={
            "seed": int(seed),
            "column_order": columns.tolist(),
            "config": {
                "simulation": "contexts",
                "n_system": p,
                "n_contexts": q,
                "n": int(n),
                "edge_prob": float(edge_prob),
                "confounder_prob": float(confounder_prob),
                "intervention": intervention,
                "scale": scale,
                "shuffle": bool(shuffle),
            },
            "versions": {"andrey": andrey.__version__, "numpy": np.__version__},
        },
        params=SCMParams(
            edges=edges,
            weights=b[parents, children],
            noise_scales=np.ones(p + h),
            functional="linear",
            noise="gaussian",
        ),
        env=np.repeat(np.arange(q + 1, dtype=np.int64), n),
        targets={0: [], **{k: [int(output[targets[k - 1]])] for k in range(1, q + 1)}},
    )
