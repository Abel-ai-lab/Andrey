"""Time series from several datasets with shared contexts, and their true links.

:func:`sample_context_series` generates the linear model that Gunther, Ninad, and Runge (2023)
describe: each system variable depends on its own past, on other system variables at lag ``0`` or a
positive lag, and on at most one context. A time context varies over time and is the same in every
dataset; a space context is fixed within a dataset. Contexts are standard normal and have no
parents. Each context drives exactly one system variable here, so no hidden context is a common
cause of two.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from andrey.core.structure import TemporalStructure

from .graphs import dag_truth
from .temporal import _lag_digraph

__all__ = ["ContextSeries", "sample_context_series"]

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
