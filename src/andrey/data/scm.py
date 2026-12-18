"""The structural causal model: compose a graph, functional forms, and noise; generate data.

An :class:`SCM` pairs a lazy graph spec with functional and noise specs. ``sample(n, seed)`` derives
**independent** RNG streams from the seed, keyed by component -- one each for the graph, the
weights, the noise, and the column shuffle -- so a dataset is reproducible bit for bit from
``(root_entropy, spawn_key)`` alone and a change to one model component cannot shift another's
stream. Every random operation takes an explicit ``np.random.Generator``; the module never touches
``np.random.*`` or ``ANDREY_SEED``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import numpy.typing as npt

    from .measurement import NoisyChildren
    from .missingness import Mechanism

import andrey
from andrey.core.structure import LATENT, OBSERVED

from . import qa
from .dataset import CausalDataset, QAReport, SCMParams
from .functional import (
    Functional,
    Linear,
    additive_noise,
    linear,
    location_scale,
    nonmonotone,
    post_nonlinear,
    random_features,
    var,
    varma,
)
from .graphs import (
    DAGDraw,
    GraphSpec,
    dag_truth,
    erdos_renyi,
    hub,
    params_for_density,
    scale_free,
    small_world,
)
from .interventions import (
    Environment,
    HardIntervention,
    Intervention,
    as_interventions,
    check_columns,
    check_continuous_soft,
    continuous_hard_values,
    env_labels,
    env_targets,
    pooled_rows,
    record,
)
from .latent import LATENT_CHOICES, latent_order
from .noise import (
    Noise,
    exponential,
    gaussian,
    gaussian_mixture,
    gumbel,
    laplace,
    skew_normal,
    student_t,
    uniform,
)
from .qa import FaithfulnessScreen
from .sortability import standardize
from .temporal import relabel_truth

__all__ = ["SCM", "sample_scm"]

_SCALES = ("raw", "standardize", "rescale", "unitless")
_TEMPORAL_SCALES = ("raw", "standardize")
_TEMPORAL_BURN_IN = 200  # discarded prefix so the returned window is stationary

# Per-component sub-keys off the root SeedSequence: the graph, the weights, the noise, the latent
# selection, the temporal lag matrices, the column shuffle, the intervention values, the missing
# values, and the measurement columns each get an independent stream, so a change to one
# component's random numbers never shifts another's. Missingness mask ``k`` comes from
# ``(MISSING, k)``, the choice of the measured columns from ``(MEASUREMENT, 0)`` of the model, the
# measurement noise from ``(MEASUREMENT, 1)``, and the column order of a dataset with measurement
# columns from ``(MEASUREMENT, 2)`` of the model. Environment
# ``k >= 1`` samples its noise from ``(NOISE, k)`` and environment ``k`` its intervention values
# from ``(INTERVENTION, k)`` and its new weights from ``(WEIGHTS, k)``; environment 0 samples from
# ``NOISE``, as data without interventions do. The model's streams (graph, weights, noise scales,
# latents, lags, columns) come off the model seed's root, the rows' streams off the seed's root;
# without a model seed the two are one root.
GRAPH, WEIGHTS, NOISE, _LATENT, _LAG, _COLUMNS, INTERVENTION, MISSING = 0, 1, 2, 3, 4, 5, 6, 7
MEASUREMENT = 8
ROOT_NOISE = (
    9  # the noise of the nodes without parents under ``root_noise``; ``(9, k)`` in environment k
)
_SEED_SCHEME = 1  # bump if the seed-derivation layout ever changes (recorded in provenance)


def component_rng(root: np.random.SeedSequence, *component: int) -> np.random.Generator:
    """Derive an independent ``Generator`` for one pipeline component, statelessly from ``root``.

    Uses ``spawn_key`` extension rather than ``root.spawn()`` (which mutates a counter), so the
    stream for task ``i`` component ``c`` is a pure function of ``(root.entropy, (*root.spawn_key,
    c))`` -- reproducible regardless of submission order or worker count. A component of several
    keys, such as ``(NOISE, k)``, names a stream of its own.
    """
    seq = np.random.SeedSequence(entropy=root.entropy, spawn_key=(*root.spawn_key, *component))
    return np.random.default_rng(seq)


def column_order(
    root: np.random.SeedSequence,
    n_observed: int,
    shuffle: bool,
    *,
    stream: tuple[int, ...] = (_COLUMNS,),
) -> np.ndarray:
    """Return the original node index of each output column; the identity unless ``shuffle``.

    The permutation comes from the column-shuffle RNG stream of ``root``, or from ``stream`` of
    ``root`` when given, so no other random value depends on it.
    """
    if not shuffle:
        return np.arange(n_observed)
    return component_rng(root, *stream).permutation(n_observed)


def dataset_provenance(
    root: np.random.SeedSequence,
    model: np.random.SeedSequence,
    columns: np.ndarray,
    graph: GraphSpec,
    d: int,
    config: dict,
) -> dict:
    """Return a generated dataset's provenance: its seeds, column order, settings, and versions.

    ``columns`` is the original node index of each output column, ``graph`` the spec the ``d``-node
    graph was generated from, and ``config`` the generating function's own settings, listed after
    the graph's. The model's seed is recorded when it is not the root's.
    """
    return {
        "root_entropy": str(root.entropy),
        "spawn_key": list(root.spawn_key),
        **({} if model is root else {"model_entropy": str(model.entropy)}),
        "seed_scheme": _SEED_SCHEME,
        "column_order": columns.tolist(),
        "config": {
            "graph": {
                "model": graph.name,
                "num_nodes": d,
                "density": graph.density,
                "params": graph.params,
            },
            **config,
        },
        "versions": {"andrey": andrey.__version__, "numpy": np.__version__},
    }


def _options(functional: Functional, noise: Noise) -> dict:
    """Return the functional and noise options the provenance names beside the two names.

    Each option appears only when it is set, so a record of a model without them is unchanged.
    """
    return {
        **({"functional_params": functional.options} if functional.options else {}),
        **({"noise_params": noise.options} if noise.options else {}),
        **({"positive": True} if functional.positive else {}),
        **({"heteroscedastic": True} if noise.heteroscedastic else {}),
        **({} if noise.variance_range is None else {"variance_range": list(noise.variance_range)}),
    }


def _latent_choice_option(latent_choice: str) -> dict:
    """Return the provenance entry of ``latent_choice``; empty at its default."""
    return {} if latent_choice == "common_cause" else {"latent_choice": latent_choice}


def _root_noise_options(root_noise: Noise | None) -> dict:
    """Return the provenance entries of ``root_noise``; empty without one."""
    if root_noise is None:
        return {}
    params = {"root_noise_params": root_noise.options} if root_noise.options else {}
    return {"root_noise": root_noise.name, **params}


@dataclass(frozen=True, kw_only=True)
class SCM:
    """A structural causal model: a causal graph, functional forms, and exogenous noise.

    Parameters
    ----------
    graph : GraphSpec
        A lazy graph spec (for example, ``andrey.data.graphs.erdos_renyi(...)``). A concrete
        ``GraphStructure`` is not accepted.
    functional : Functional
        The structural-equation family (for example, ``andrey.data.functional.linear()``).
    noise : Noise
        The exogenous-noise family (for example, ``andrey.data.noise.gaussian()``).
    latents : int, default=0
        How many of the ``d`` nodes to hide as latent confounders, chosen among nodes with at least
        two children: ``data`` drops them, and the true graph lists them last. With a temporal
        functional, a hidden series is one with a link, at any lag, into at least two other
        series, and ``graph`` covers all ``d`` series. For ``"var"``,
        :func:`andrey.data.latent.window_links` gives the graph over the observed series that
        :func:`~andrey.lpcmci` identifies; it does not take the true graph of a ``"varma"``
        model.
    latent_choice : {"common_cause", "random"}, default="common_cause"
        Which nodes ``latents`` may hide. ``"common_cause"`` hides nodes with at least two
        children, as described there. ``"random"`` hides any of the ``d`` nodes with equal
        probability: a hidden node can then also lie on a path between two observed ones, or
        touch none of them. :func:`andrey.data.functional.var` shows a model that uses it.
    interventions : tuple of (int, HardIntervention or SoftIntervention) pairs, default=()
        The interventions :meth:`do` applied, by column, in column order.
    root_noise : Noise or None, default=None
        The noise family of the nodes without parents, when it differs from ``noise``. A node
        without parents equals its noise, so this is the law of every such variable, such as the
        Gaussian cause of a pair whose effect has skewed noise. Each node keeps the scale ``noise``
        samples for it, and the family samples from a stream of its own, so the other nodes' noise
        is the same with and without it. ``None`` samples every node's noise from ``noise``.
        Temporal functionals take only ``None``.

    Examples
    --------
    >>> import andrey.data as data
    >>> scm = data.SCM(graph=data.graphs.erdos_renyi(d=8, avg_degree=2),
    ...                functional=data.functional.linear(),
    ...                noise=data.noise.gaussian())
    >>> ds = scm.sample(n=100, seed=0)
    >>> ds.data.shape
    (100, 8)
    >>> ds.graph.kind
    'dag'
    """

    graph: GraphSpec
    functional: Functional
    noise: Noise
    latents: int = 0
    latent_choice: str = "common_cause"
    interventions: tuple[tuple[int, Intervention], ...] = ()
    root_noise: Noise | None = None

    def do(self, interventions: Mapping[int, Intervention | float]) -> SCM:
        """Return the model under interventions; its :meth:`sample` generates data from it.

        Parameters
        ----------
        interventions : mapping of int to HardIntervention, SoftIntervention, or float
            Each intervened column of the data :meth:`sample` returns, after the column shuffle,
            with its intervention: :func:`~andrey.data.interventions.hard`, which cuts the variable
            from its parents, :func:`~andrey.data.interventions.soft`, which changes its mechanism
            and keeps them, or a number, which stands for ``hard(number)``. A column this model
            already intervenes on takes the new intervention.

        Returns
        -------
        SCM
            The same graph, functional, and noise under the interventions. Its ``sample(n, seed)``
            generates the graph, the weights, and the noise as this model's does, so the two
            datasets are equal in every column the interventions do not reach, and ``targets`` is
            ``{0: [the intervened columns]}``. The true graph is the graph without interventions.

        Raises
        ------
        TypeError
            If a column is not a whole number or an intervention is not one of the three forms.
        ValueError
            If a column is negative.

        Examples
        --------
        >>> import andrey.data as data
        >>> from andrey.data.interventions import hard
        >>> scm = data.SCM(graph=data.graphs.erdos_renyi(d=8, avg_degree=2),
        ...                functional=data.functional.linear(),
        ...                noise=data.noise.gaussian())
        >>> ds = scm.do({3: hard(2.0)}).sample(n=100, seed=0)
        >>> bool((ds.data[:, 3] == 2.0).all()), ds.targets
        (True, {0: [3]})
        """
        merged = {**dict(self.interventions), **as_interventions(interventions)}
        return replace(self, interventions=tuple(sorted(merged.items())))

    def sample(
        self,
        n: int | Sequence[int],
        seed: int,
        *,
        model_seed: int | None = None,
        envs: Sequence[Mapping[int, Intervention | float]] | None = None,
        scale: str = "standardize",
        screen: FaithfulnessScreen | None = None,
        dtype: npt.DTypeLike = np.float64,
        shuffle: bool = True,
        missing: Mechanism | None = None,
        measurements: NoisyChildren | None = None,
    ) -> CausalDataset:
        """Generate ``n`` rows; return a :class:`~andrey.data.dataset.CausalDataset`.

        Parameters
        ----------
        n : int or sequence of int
            Number of rows. With ``envs``, the rows of each environment: ``n`` each, or
            ``n[k]`` for environment ``k``.
        seed : int
            Root seed of the rows, and of the model when ``model_seed`` is None; the streams it
            seeds are derived from it statelessly.
        model_seed : int or None, default=None
            The seed of the model: the graph, the weights, the noise scales, the latent variables,
            the column order, the lag matrices of a temporal functional, and the weights
            ``soft(weights="new")`` samples. ``seed`` then generates only the rows: the noise and
            the values interventions sample for each row. Data generated with one ``model_seed`` and
            different seeds are datasets of one model, with the same true graph, ``params``, and
            column order. ``None`` takes ``seed``, as ``model_seed=seed`` does.
        envs : sequence of mappings of int to intervention or float, or None, default=None
            One mapping per environment, ``{column: intervention}`` as for :meth:`do`; ``{}`` is
            an environment without interventions, and the first environment is the observational
            one by convention. Every environment shares the graph and the weights, and samples its
            own noise; environment 0 uses the same noise as data generated without ``envs``. The
            rows come pooled, environment 0 first, with ``env`` and ``targets`` set. ``None``
            generates data from this model: observational data, or, after :meth:`do`, data under its
            interventions.
        scale : {"standardize", "unitless", "rescale", "raw"}, default="standardize"
            How the generated values are scaled; no mode changes the graph. In raw linear data a
            variable's variance grows down the causal order, so sorting the columns by variance
            recovers much of that order (var-sortability, Reisach et al. 2021). The default
            removes it for every functional at any size, so no method gains from the units the
            generator happens to produce.

            - ``"standardize"`` standardizes each column after generation: every column has mean 0
              and variance 1, and var-sortability is exactly 0.5. R^2-sortability, the share of a
              variable's variance the other variables explain, is the same under any rescaling of
              the columns, so it stays as high as in the raw data (Reisach et al. 2023).
            - ``"unitless"`` samples the weights and noise scales of the linear model so that every
              node has variance 1 in the population, with each node's parameters depending only on
              its number of parents and no bound on the ratio of a parent's share of the variance
              to the noise's (Algorithm 1 of Herman et al. 2025;
              :meth:`~andrey.data.functional.Linear.sample_unitless`). Var-sortability and
              R^2-sortability are near 0.5, R^2-sortability a little below it on denser graphs,
              and the sample variances differ from 1 by sampling error. It takes the linear
              functional without heteroscedastic noise, does not use the functional's
              ``weight_range``, and keeps a dense ``(d, d)`` correlation matrix, so it takes at
              most 1,000 nodes (``andrey.data.functional.UNITLESS_MAX_NODES``).
            - ``"rescale"`` divides each node by its sample standard deviation as it is generated,
              before its children use it, so variance does not accumulate down the causal order:
              var-sortability is exactly 0.5 and R^2-sortability near 0.5 on sparse graphs. The
              model then depends on the generated data, and the weights keep their ``weight_range``
              relative to the noise.
            - ``"raw"`` returns the generated values as they are.

            Temporal functionals take ``"standardize"`` and ``"raw"``. Under interventions, every
            mode scales the data as it would without them: ``"standardize"`` takes each column's
            mean and standard deviation, and ``"rescale"`` each node's divisor, from the model
            without interventions on the same noise, and applies them to every row.
        screen : FaithfulnessScreen or None, default=None
            If given, reject a near-unfaithful dataset and generate another (bounded; raises after
            ``max_attempts``); the acceptance rate is recorded in
            ``report.faithfulness_accept_rate``. With ``envs``, the screen checks the rows of
            environment 0, which must have no interventions.
        dtype : npt.DTypeLike, default=np.float64
            Output dtype of ``data``. The structural equations are always solved in ``float64``;
            this only controls the final cast. Every discovery method converts to ``float64``, so
            the default avoids a lossy round-trip; ``np.float32`` gives an array using half the
            memory.
        shuffle : bool, default=True
            Shuffle the observed columns with a permutation from the seed's own column-shuffle RNG
            stream, and relabel the true graph and the per-node parameters to match; latent nodes
            stay last. The graph, weights, and noise are the same either way, so the dataset differs
            from ``shuffle=False`` only in its column order. ``provenance["column_order"][j]`` is
            the index column ``j`` has with ``shuffle=False``, where the order follows how the graph
            was generated (a scale-free graph's hubs come first, a small-world graph keeps its ring
            order).
        missing : Mechanism or None, default=None
            Missing values, from :func:`~andrey.data.missingness.mcar`,
            :func:`~andrey.data.missingness.mar`, :func:`~andrey.data.missingness.mnar`, or
            :func:`~andrey.data.missingness.self_masking`: the mask is generated over the returned
            values, after the scaling and the column shuffle, from the seed's own stream, so the
            observed values, the true graph, and ``params`` are those of the dataset generated
            without ``missing``. Columns in its ``parents`` are columns of the returned data.
            ``None`` gives complete data.
        measurements : NoisyChildren or None, default=None
            Measurement columns, from :func:`~andrey.data.measurement.noisy_children`: for each
            selected column, a new column that is it plus independent noise, generated over the
            values of the dataset generated without ``measurements``, after its scaling, from the
            seed's own streams. With ``shuffle``, the measurement columns are then shuffled together
            with every other column, by a permutation from a stream of their own, so no position
            marks a measurement; without it they follow the other columns. The other columns hold
            the values of the dataset generated without ``measurements``, at the positions
            ``provenance["column_order"]`` matches: a column has the same entry there in the two
            datasets, and a measurement column an entry of ``n_obs`` or more. In the true graph
            each measurement column is a child of the column it measures and the latent nodes
            stay last; ``measurements.parents``, ``targets``, the graph, and ``params`` name the
            columns of the returned data, and ``params`` keeps the model's edges and gains each
            measurement's noise scale. ``missing`` then introduces missing values in every column,
            the measurement columns included. Temporal functionals take none. ``None`` adds nothing.

        Returns
        -------
        CausalDataset
            Under interventions, ``env`` holds each row's environment and ``targets`` each
            environment's intervened columns; the true graph is the graph without interventions.
            With ``missing``, ``data`` holds ``NaN`` where a value is missing, ``missing`` holds
            the mask and the parents of each missingness indicator, ``provenance["config"]
            ["missing"]`` records the mechanism, and ``report`` describes the complete values.
            With ``measurements``, ``measurements`` holds the column each measurement column
            measures, ``provenance["config"]["measurements"]`` records the measured columns and
            the noise, and ``report`` describes the data without the measurement columns.

        Raises
        ------
        ValueError
            If ``scale`` is not one of the modes, a temporal functional is given a mode other than
            ``"standardize"`` or ``"raw"``, ``"unitless"`` is given a functional other than linear,
            heteroscedastic noise, or more than 1,000 nodes; or, under interventions, if the
            functional is temporal, ``screen`` is given and environment 0 has interventions, this
            model is under :meth:`do` and ``envs`` is given, ``n`` does not give each environment
            at least one row, a target is not an observed column, ``hard()`` on a variable has no
            ``value``, or ``soft()`` changes nothing. Also if ``"unitless"`` is given a
            positive-weight functional, noise with a ``variance_range``, or
            ``soft(weights="new")``, or ``screen`` is given with ``model_seed``. Also as
            :func:`~andrey.data.missingness.generate` raises on ``missing``, and if
            ``measurements`` is given with a temporal functional, names a column the dataset
            lacks, or measures a column that is constant over the rows.
            Also if ``latents`` is negative, or above ``d - 1`` with a temporal functional or
            with ``latent_choice="random"``, ``latent_choice`` is not one of its names, or, with
            ``"common_cause"``, fewer than ``latents`` variables are a cause of at least two
            others. Also if a ``"var"`` functional with ``autocorrelation`` asks for more lagged
            links than there are pairs of series, or generates no stationary process.

        References
        ----------
        Reisach, A. G., Seiler, C., and Weichwald, S. (2021). Beware of the Simulated DAG! Causal
        Discovery Benchmarks May Be Easy to Game. Advances in Neural Information Processing
        Systems 34.

        Reisach, A. G., Tami, M., Seiler, C., Chambaz, A., and Weichwald, S. (2023). A
        Scale-Invariant Sorting Criterion to Find a Causal Order in Additive Noise Models.
        Advances in Neural Information Processing Systems 36.

        Herman, R. J., Wahl, J., Ninad, U., and Runge, J. (2025). Unitless Unrestricted
        Markov-Consistent SCM Generation: Better Benchmark Datasets for Causal Discovery.
        Proceedings of the Fourth Conference on Causal Learning and Reasoning, PMLR 275,
        1506-1531.
        """
        if scale not in _SCALES:
            raise ValueError(f"scale must be one of {_SCALES}, got {scale!r}")
        if self.latent_choice not in LATENT_CHOICES:
            raise ValueError(
                f"latent_choice must be one of {LATENT_CHOICES}, got {self.latent_choice!r}"
            )
        if self.functional.is_temporal and scale not in _TEMPORAL_SCALES:
            raise ValueError(
                f"temporal functionals take scale in {_TEMPORAL_SCALES}, got {scale!r}"
            )
        if self.root_noise is not None:
            if self.functional.is_temporal:
                raise ValueError("temporal functionals take root_noise=None")
            if self.root_noise.heteroscedastic or self.root_noise.variance_range is not None:
                raise ValueError(
                    "root_noise takes its scales from noise; use a root_noise without "
                    "heteroscedastic=True or a variance_range"
                )
        if scale == "unitless" and not isinstance(self.functional, Linear):
            raise ValueError(
                f"scale='unitless' takes the linear functional, got {self.functional.name!r}"
            )
        if scale == "unitless" and (
            self.noise.heteroscedastic or self.noise.variance_range is not None
        ):
            raise ValueError(
                "scale='unitless' samples the noise scales itself; use noise without "
                "heteroscedastic=True or a variance_range"
            )
        if scale == "unitless" and self.functional.positive:
            raise ValueError(
                "scale='unitless' samples the weights itself; use linear() without positive=True"
            )
        if screen is not None and model_seed is not None:
            raise ValueError(
                "screen regenerates the model, which model_seed fixes; give one of them"
            )
        if not isinstance(self.graph, GraphSpec):
            raise NotImplementedError(
                "SCM.sample currently supports a GraphSpec; concrete-graph input is not supported"
            )
        if self.interventions and envs is not None:
            raise ValueError(
                "a model under do(...) takes no envs; give each environment its interventions"
            )
        if self.interventions:
            envs = [dict(self.interventions)]
        if envs is not None and self.functional.is_temporal:
            raise ValueError("temporal functionals take no interventions")
        if measurements is not None and self.functional.is_temporal:
            raise ValueError("temporal functionals take no measurements")
        rows, pooled = pooled_rows(envs, n)
        if screen is not None and pooled is not None and pooled[0][0]:
            raise ValueError(
                "screen checks the rows of environment 0, which must have no interventions"
            )
        root = np.random.SeedSequence(seed)
        if screen is None:
            model = root if model_seed is None else np.random.SeedSequence(model_seed)
            ds = self._sample_once(
                rows, root, model, scale=scale, dtype=dtype, shuffle=shuffle, envs=pooled
            )
        else:  # the accepted attempt's root, whose streams cannot meet another attempt's
            ds, root = self._screened(
                rows, root, screen, scale=scale, dtype=dtype, shuffle=shuffle, envs=pooled
            )
            model = root
        if measurements is not None:
            from .measurement import append

            ds = append(ds, measurements, root, model, scale=scale, shuffle=shuffle)
        return ds if missing is None else with_missing(ds, missing, root)

    def _screened(
        self,
        n: int,
        root: np.random.SeedSequence,
        screen: FaithfulnessScreen,
        *,
        scale: str,
        dtype: npt.DTypeLike,
        shuffle: bool,
        envs: list[Environment] | None = None,
    ) -> tuple[CausalDataset, np.random.SeedSequence]:
        """Generate datasets from ``root``'s attempt streams until ``screen`` accepts one.

        Return it with the root of its attempt. With ``envs``, the screen checks environment 0.
        """
        rows = n
        for attempt in range(screen.max_attempts):
            attempt_root = np.random.SeedSequence(
                entropy=root.entropy, spawn_key=(*root.spawn_key, attempt)
            )
            ds = self._sample_once(
                rows,
                attempt_root,
                attempt_root,
                scale=scale,
                dtype=dtype,
                shuffle=shuffle,
                envs=envs,
            )
            edges = ds.params.edges
            n_obs = ds.data.shape[1]
            obs_edges = edges[
                (edges[:, 0] < n_obs) & (edges[:, 1] < n_obs)
            ]  # latents dropped from data
            screened = ds.data if envs is None else ds.data[ds.env == 0]
            if screen.accepts(qa.faithfulness_margin(screened, obs_edges)):
                rate = 1.0 / (attempt + 1)
                return replace(ds, report=replace(ds.report, faithfulness_accept_rate=rate)), (
                    attempt_root
                )
        raise RuntimeError(
            f"faithfulness screen (min_abs_corr={screen.min_abs_corr}) "
            f"failed after {screen.max_attempts} attempts"
        )

    def _sample_once(
        self,
        n: int,
        root: np.random.SeedSequence,
        model: np.random.SeedSequence,
        *,
        scale: str,
        dtype: npt.DTypeLike,
        shuffle: bool,
        envs: list[Environment] | None = None,
    ) -> CausalDataset:
        """Generate one dataset: the model from ``model``'s streams, the rows from ``root``'s."""
        _, draw = self.graph.materialize(component_rng(model, GRAPH))
        noise_rng = component_rng(root, NOISE)
        scale_weights = np.empty(0)
        if scale == "unitless":
            weights, scales = self.functional.sample_unitless(  # ty: ignore[missing-attribute]  # checked in sample: Linear only
                draw, component_rng(model, WEIGHTS)
            )
        else:
            weight_rng = component_rng(model, WEIGHTS)
            weights = self.functional.sample_weights(draw, weight_rng)
            # The scale weights follow the location weights in their stream, so they leave the
            # location weights and every other stream as they are.
            scale_weights = self.functional.sample_scale_weights(draw, weight_rng)
            scales = self.noise.sample_scales(draw.d, noise_rng)
            if model is not root:  # the rows' stream moves past its own scales, as without a model
                scales = self.noise.sample_scales(draw.d, component_rng(model, NOISE))
        if self.functional.is_temporal:
            return self._sample_temporal(
                n, draw, weights, scales, noise_rng, root, model, scale, dtype, shuffle
            )
        # ``order[j]`` is the original label of output node ``j``: the observed nodes in column
        # order, then the latents. Edge rows keep their order, so ``weights`` stays aligned with
        # ``edges``.
        edges = np.stack([draw.parents, draw.children], axis=1)
        if self.latents < 0:
            raise ValueError(f"latents is at least 0, got {self.latents}")
        n_obs = draw.d - self.latents
        order = np.arange(draw.d)
        node_types = None
        if self.latents > 0:
            order = latent_order(
                edges,
                draw.d,
                self.latents,
                component_rng(model, _LATENT),
                choice=self.latent_choice,
            )
            node_types = np.full(draw.d, OBSERVED, dtype=np.int8)
            node_types[n_obs:] = LATENT
        columns = column_order(model, n_obs, shuffle)
        order[:n_obs] = order[columns]
        if envs is None:
            innovations = self._innovations(n, scales, noise_rng, draw, root)
            values = self.functional.evaluate(
                draw,
                weights,
                innovations,
                rescale=(scale == "rescale"),
                scale_weights=scale_weights,
            )
            if scale == "standardize":
                values = standardize(values)
        else:
            check_columns(envs, n_obs)
            values = self._evaluate_envs(
                draw, weights, scale_weights, scales, noise_rng, root, model, envs, scale, order
            )
        data = values.astype(dtype)
        if not np.all(np.isfinite(data)):  # deep weighted paths can overflow float32
            raise OverflowError(
                "generated data has non-finite values (variance grew past float32 down a "
                "deep causal path); reduce the weight range / density, or use "
                "scale='rescale' to bound it"
            )
        data = np.take(data, order[:n_obs], axis=1)  # C order; data[:, order] is Fortran order
        edges = np.argsort(order)[edges]
        truth = dag_truth(edges[:, 0], edges[:, 1], draw.d, node_types=node_types)
        params = SCMParams(
            edges=edges,
            weights=weights,
            scale_weights=scale_weights,
            noise_scales=scales[order],
            functional=self.functional.name,
            noise=self.noise.name,
        )
        provenance = dataset_provenance(
            root,
            model,
            columns,
            self.graph,
            draw.d,
            {
                "functional": self.functional.name,
                "noise": self.noise.name,
                **_options(self.functional, self.noise),
                **_root_noise_options(self.root_noise),
                "n": int(n),
                "scale": scale,
                "dtype": np.dtype(dtype).name,
                "latents": int(self.latents),
                **_latent_choice_option(self.latent_choice),
                "shuffle": bool(shuffle),
                **({} if envs is None else {"envs": record(envs)}),
            },
        )
        # Sortability is a property of the observed data over observed-observed edges.
        obs_mask = (edges[:, 0] < n_obs) & (edges[:, 1] < n_obs)
        report = qa.report(data, edges[obs_mask], n_obs, scale=scale)
        return CausalDataset(
            data=data,
            graph=truth,
            report=report,
            provenance=provenance,
            params=params,
            env=None if envs is None else env_labels(envs),
            targets=None if envs is None else env_targets(envs),
        )

    def _innovations(
        self,
        n: int,
        scales: np.ndarray,
        rng: np.random.Generator,
        draw: DAGDraw,
        root: np.random.SeedSequence,
        *stream: int,
    ) -> np.ndarray:
        """Sample the ``(n, d)`` noise; under ``root_noise``, the nodes without parents from it.

        The noise sampled from ``noise`` is the noise of a model without ``root_noise``, so the
        other nodes and every later random number of ``rng`` are unchanged; the root nodes' columns
        are then replaced by noise sampled from the ``(ROOT_NOISE, *stream)`` stream of ``root``.
        """
        innovations = self.noise.sample(n, scales, rng)
        if self.root_noise is not None:
            roots = np.setdiff1d(np.arange(draw.d), draw.children)
            root_rng = component_rng(root, ROOT_NOISE, *stream)
            innovations[:, roots] = self.root_noise.sample(n, scales[roots], root_rng)
        return innovations

    def _evaluate_envs(
        self,
        draw: DAGDraw,
        weights: np.ndarray,
        scale_weights: np.ndarray,
        scales: np.ndarray,
        noise_rng: np.random.Generator,
        root: np.random.SeedSequence,
        model: np.random.SeedSequence,
        envs: list[Environment],
        scale: str,
        order: np.ndarray,
    ) -> np.ndarray:
        """Evaluate each environment on its own noise; return the pooled rows, scaled.

        The reference is the model without interventions, evaluated on each environment's noise
        separately and stacked, so in raw units environment 0's rows equal those of a dataset
        generated without ``envs``. Its column means and standard deviations over all rows
        (``"standardize"``) or the divisors from one evaluation over all rows (``"rescale"``) scale
        every environment. A ``hard`` value or a ``soft`` shift, given in the units of the returned
        data, is converted to the model's units with them. ``order[j]`` is the node of column ``j``.
        New weights come from ``model``'s streams, every other intervention value from ``root``'s.
        """
        noise = np.concatenate(
            [
                self._innovations(
                    size,
                    scales,
                    noise_rng if k == 0 else component_rng(root, NOISE, k),
                    draw,
                    root,
                    *((k,) if k else ()),
                )
                for k, (_, size) in enumerate(envs)
            ]
        )
        rescale = scale == "rescale"
        divisors = np.ones(draw.d)
        if rescale:
            divisors = self.functional.propagate(
                draw, weights, noise, rescale=True, scale_weights=scale_weights
            )[1]
        # BLAS rounds a row by its place in the matrix: pooled rows can differ in the last bits.
        bounds = np.cumsum([0] + [size for _, size in envs])
        values = np.concatenate(
            [
                self.functional.propagate(
                    draw,
                    weights,
                    noise[start:end],
                    rescale=rescale,
                    scale_weights=scale_weights,
                    divisors=divisors,
                )[0]
                for start, end in zip(bounds[:-1], bounds[1:], strict=True)
            ]
        )
        loc, unit = np.zeros(draw.d), np.ones(draw.d)
        if scale == "standardize":
            loc, unit = values.mean(axis=0), values.std(axis=0)
            unit = np.where(unit == 0, 1.0, unit)
        set_values = []  # (rows, node, values in the units of the returned data)
        end = 0
        for k, (spec, size) in enumerate(envs):
            rows, end = slice(end, end + size), end + size
            if not spec:
                continue  # its rows are the reference's
            env_weights, env_scale_weights = weights.copy(), scale_weights.copy()
            env_noise, fixed = noise[rows].copy(), {}
            intervention_rng = component_rng(root, INTERVENTION, k)
            weights_rng = component_rng(model, WEIGHTS, k)
            for column, intervention in spec.items():
                c = int(order[column])
                if isinstance(intervention, HardIntervention):
                    target = continuous_hard_values(intervention, column, size, intervention_rng)
                    set_values.append((rows, c, target))
                    fixed[c] = loc[c] + unit[c] * target
                    continue
                check_continuous_soft(intervention, column)
                into = draw.children == c
                if intervention.weights == "new":
                    if scale == "unitless":
                        raise ValueError(
                            f"column {column}: soft(weights='new') samples from the functional's "
                            "weight_range, which scale='unitless' does not use"
                        )
                    env_weights[into] = self.functional.sample_weights(draw, weights_rng)[into]
                    if env_scale_weights.size:
                        env_scale_weights[into] = self.functional.sample_scale_weights(
                            draw, weights_rng
                        )[into]
                env_weights[into] = self.functional.scale_effect(
                    env_weights[into], intervention.weight_scale
                )
                if env_scale_weights.size:
                    env_scale_weights[into] *= intervention.weight_scale
                noise_scale = intervention.noise_scale
                if isinstance(noise_scale, tuple):  # one factor per row
                    noise_scale = intervention_rng.uniform(*noise_scale, size=size)
                env_noise[:, c] = (
                    env_noise[:, c] * noise_scale + intervention.shift * unit[c] * divisors[c]
                )
            values[rows] = self.functional.propagate(
                draw,
                env_weights,
                env_noise,
                rescale=rescale,
                scale_weights=env_scale_weights,
                divisors=divisors,
                fixed=fixed,
            )[0]
        if scale == "standardize":
            values = (values - loc) / unit
        for rows, c, target in set_values:  # exact, free of the rounding of the scaling
            values[rows, c] = target
        return values

    def _sample_temporal(
        self, n, draw, weights, scales, noise_rng, root, model, scale, dtype, shuffle
    ):
        """Generate a VAR/VARMA series; ``n`` is the number of time steps, truth temporal."""
        if not 0 <= self.latents < draw.d:
            raise ValueError(f"latents is between 0 and d - 1 = {draw.d - 1}, got {self.latents}")
        innovations = self.noise.sample(n + _TEMPORAL_BURN_IN, scales, noise_rng)
        series, temporal_truth = self.functional.generate_temporal(  # ty: ignore[missing-attribute]  # gated by is_temporal (VAR/VARMA only)
            draw, weights, innovations, component_rng(model, _LAG), burn_in=_TEMPORAL_BURN_IN
        )
        if scale == "standardize":
            series = standardize(series)
        data = series.astype(dtype)
        if not np.all(np.isfinite(data)):
            raise OverflowError(
                "temporal generation produced non-finite values (unstable process); "
                "reduce lag_density or the weight range"
            )
        # ``order[j]`` is the original label of output node ``j``: the observed series in column
        # order, then the hidden ones. It relabels the lag-0 DAG and every lag block on both axes.
        n_obs = draw.d - self.latents
        order = np.arange(draw.d)
        if self.latents > 0:
            # A series is a common cause when it has a link, at any lag, into two other series.
            causes, effects = np.nonzero(temporal_truth.lag_weights.any(axis=0))
            links = np.stack([causes, effects], axis=1)[causes != effects]
            order = latent_order(
                links,
                draw.d,
                self.latents,
                component_rng(model, _LATENT),
                choice=self.latent_choice,
            )
        columns = column_order(model, n_obs, shuffle)
        order[:n_obs] = order[columns]
        data = np.take(data, order[:n_obs], axis=1)
        temporal_truth = relabel_truth(temporal_truth, order)
        edges = np.stack([draw.parents, draw.children], axis=1)  # the instantaneous (lag-0) DAG
        params = SCMParams(
            edges=np.argsort(order)[edges],
            weights=weights,
            noise_scales=scales[order],
            functional=self.functional.name,
            noise=self.noise.name,
        )
        provenance = dataset_provenance(
            root,
            model,
            columns,
            self.graph,
            draw.d,
            {
                "functional": self.functional.name,
                "noise": self.noise.name,
                **_options(self.functional, self.noise),
                "n": int(n),
                "scale": scale,
                "dtype": np.dtype(dtype).name,
                **({"latents": int(self.latents)} if self.latents else {}),
                **_latent_choice_option(self.latent_choice),
                "temporal": True,
                "n_lags": self.functional.n_lags,  # ty: ignore[missing-attribute]  # gated by is_temporal (VAR/VARMA only)
                "ma_lags": getattr(
                    self.functional, "ma_lags", None
                ),  # VARMA MA order (None for VAR)
                "shuffle": bool(shuffle),
            },
        )
        # Sortability targets iid data; it does not apply to a time series.
        report = QAReport(scale=scale)
        return CausalDataset(
            data=data,
            graph=temporal_truth,  # ty: ignore[invalid-argument-type]  # temporal truth is a TemporalStructure
            report=report,
            provenance=provenance,
            params=params,
        )


_GRAPH_BUILDERS = {
    "erdos_renyi": erdos_renyi,
    "scale_free": scale_free,
    "small_world": small_world,
    "hub": hub,
}


def with_missing(
    ds: CausalDataset, mechanism: Mechanism, root: np.random.SeedSequence
) -> CausalDataset:
    """Return ``ds`` with the missing values of ``mechanism`` generated from ``root``'s streams."""
    from .missingness import generate_from

    record = generate_from(ds.data, mechanism, root)
    data = ds.data.copy()
    data[record.mask] = np.nan
    config = {
        **ds.provenance["config"],
        "missing": {
            "mechanism": record.mechanism,
            "form": record.form,
            "rate": record.rate,
            "observed": mechanism.observed,
            "parents": {str(c): pa for c, pa in record.parents.items()},
        },
    }
    return replace(ds, data=data, missing=record, provenance={**ds.provenance, "config": config})


def named_graph(graph: str, d: int, density: float) -> GraphSpec:
    """Return the graph spec ``graph`` names, on ``d`` nodes at mean total degree ``density``.

    Raises ``ValueError`` for an unknown name, listing the known ones.
    """
    if graph not in _GRAPH_BUILDERS:
        raise ValueError(f"unknown graph {graph!r}; supported: {sorted(_GRAPH_BUILDERS)}")
    return _GRAPH_BUILDERS[graph](d, **params_for_density(graph, d, density))


def sample_scm(
    *,
    graph: str = "erdos_renyi",
    functional: str = "linear",
    noise: str = "gaussian",
    d: int,
    n: int,
    seed: int,
    density: float = 4.0,
    scale: str = "standardize",
    latents: int = 0,
    latent_choice: str = "common_cause",
    dtype: npt.DTypeLike = np.float64,
    shuffle: bool = True,
    missing: Mechanism | None = None,
    measurements: NoisyChildren | None = None,
    root_noise: str | None = None,
) -> CausalDataset:
    """Build an :class:`SCM` from component names and generate data from it.

    Parameters
    ----------
    graph, functional, noise : str
        Component names; see ``graphs`` / ``functional`` / ``noise`` for the available names.
        ``graph`` is one of ``"erdos_renyi"``, ``"scale_free"``, ``"small_world"``, and
        ``"hub"``; ``functional`` one of ``"linear"``, ``"additive_noise"``,
        ``"post_nonlinear"``, ``"nonmonotone"``, ``"location_scale"``, ``"random_features"``,
        ``"var"``, and ``"varma"``; ``noise`` one of ``"gaussian"``, ``"uniform"``,
        ``"laplace"``, ``"exponential"``, ``"gumbel"``, ``"student_t"``,
        ``"gaussian_mixture"``, and ``"skew_normal"``. Each name takes its family's defaults;
        build an :class:`SCM` to set a family's parameters.
    d, n : int
        Node count and row count.
    seed : int
        Root seed.
    density : float, default=4.0
        Mean total degree (``2 * |E| / d``), for every ``graph``. Each builder rounds it to the
        nearest achievable value.
    scale : {"standardize", "unitless", "rescale", "raw"}, default="standardize"
        How the generated values are scaled; forwarded to :meth:`SCM.sample`, which describes each
        mode. ``"standardize"`` standardizes the columns; ``"unitless"`` (linear functional, at most
        1,000 nodes) gives every node variance 1 by the weights and noise scales it samples, with
        R^2-sortability near 0.5; ``"rescale"`` divides each node by its sample standard deviation
        as it is generated; ``"raw"`` keeps the generated values. Temporal functionals take
        ``"standardize"`` and ``"raw"``.
    latents : int, default=0
        How many of the ``d`` nodes to hide as latent confounders, chosen among nodes with at least
        two children: ``data`` drops them, and the true graph lists them last. With a temporal
        functional, a hidden series is one with a link, at any lag, into at least two other
        series, and ``graph`` covers all ``d`` series. For ``"var"``,
        :func:`andrey.data.latent.window_links` gives the graph over the observed series that
        :func:`~andrey.lpcmci` identifies; it does not take the true graph of a ``"varma"``
        model.
    latent_choice : {"common_cause", "random"}, default="common_cause"
        Which nodes ``latents`` may hide. ``"common_cause"`` hides nodes with at least two
        children, as described there. ``"random"`` hides any of the ``d`` nodes with equal
        probability: a hidden node can then also lie on a path between two observed ones, or
        touch none of them. :func:`andrey.data.functional.var` shows a model that uses it.
    dtype : npt.DTypeLike, default=np.float64
        Output dtype of ``data``; forwarded to :meth:`SCM.sample`.
    shuffle : bool, default=True
        Shuffle the column order with the true graph; forwarded to :meth:`SCM.sample`.
    missing : Mechanism or None, default=None
        Missing values introduced into the generated data, from :mod:`andrey.data.missingness`;
        forwarded to
        :meth:`SCM.sample`.
    measurements : NoisyChildren or None, default=None
        Measurement columns appended to the data, from
        :func:`andrey.data.measurement.noisy_children`; forwarded to :meth:`SCM.sample`.
    root_noise : str or None, default=None
        The noise family of nodes without parents, one of the ``noise`` names. ``None`` samples
        noise for them from ``noise``, as every other node. With ``noise="skew_normal"``,
        ``"gaussian"`` gives the Gaussian causes and ``"uniform"`` the uniform ones of the SkewD
        simulations; see :class:`SCM`.

    Returns
    -------
    CausalDataset

    Raises
    ------
    ValueError
        If ``graph``, ``functional``, ``noise``, or ``root_noise`` is not one of its names, and as
        :meth:`SCM.sample` raises.
    """
    functional_specs = {
        "linear": linear,
        "additive_noise": additive_noise,
        "post_nonlinear": post_nonlinear,
        "nonmonotone": nonmonotone,
        "location_scale": location_scale,
        "random_features": random_features,
        "var": var,
        "varma": varma,
    }
    noise_specs = {
        "gaussian": gaussian,
        "uniform": uniform,
        "laplace": laplace,
        "exponential": exponential,
        "gumbel": gumbel,
        "student_t": student_t,
        "gaussian_mixture": gaussian_mixture,
        "skew_normal": skew_normal,
    }
    graph_spec = named_graph(graph, d, density)
    if functional not in functional_specs:
        raise ValueError(
            f"unknown functional {functional!r}; supported: {sorted(functional_specs)}"
        )
    if noise not in noise_specs:
        raise ValueError(f"unknown noise {noise!r}; supported: {sorted(noise_specs)}")
    if root_noise is not None and root_noise not in noise_specs:
        raise ValueError(f"unknown root_noise {root_noise!r}; supported: {sorted(noise_specs)}")
    scm = SCM(
        graph=graph_spec,
        functional=functional_specs[functional](),
        noise=noise_specs[noise](),
        latents=latents,
        latent_choice=latent_choice,
        root_noise=None if root_noise is None else noise_specs[root_noise](),
    )
    return scm.sample(
        n=n,
        seed=seed,
        scale=scale,
        dtype=dtype,
        shuffle=shuffle,
        missing=missing,
        measurements=measurements,
    )
