"""The datasets of the quality gate and the identity check, each with the truth it is scored by.

The calls follow Hugging Face's datasets. :func:`load_dataset` takes a dataset's name and one of its
configurations, or the id that joins the two with an underscore, and returns every dataset of that
configuration, built once per process: generated from a seed, or, for Sachs, read from
``andrey.data``. Keyword arguments set or override a configuration's parameters, and ``count``
builds the first datasets only. :func:`list_datasets` names the datasets, and :func:`dataset_info`
describes one, its configurations included, without building it. The gate's baselines and the
identity check's rows are keyed by id.

    load_dataset("linear_gauss_er", "d20")       # 10 datasets of 20 variables and 1,000 rows
    load_dataset("linear_gauss_er_d20")          # the same, by id
    load_dataset("linear_gauss_er", d=100, n=5000, count=2)
    dataset_info("linear_gauss_er").configs      # {"d20": {"d": 20, "n": 1000}, ...}
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from andrey import GraphStructure, data
from andrey.core import ARROW, LATENT, OBSERVED, TAIL
from andrey.data import DatasetInfo
from andrey.data.interventions import hard
from andrey.data.real import SACHS_ARCS, SACHS_NODES
from andrey.search.gnies import singleton_cut

# Most regimes, their published settings, and their truths live in the benchmark harness.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import ages_cpu  # noqa: E402
import camuv_cpu  # noqa: E402
import fci_jci_cpu  # noqa: E402
import gies_cpu  # noqa: E402
import gnies_cpu  # noqa: E402
import igsp_cpu  # noqa: E402
import jpcmciplus_cpu  # noqa: E402
import notears_cpu  # noqa: E402
import rpcmci_agreement  # noqa: E402
import stein_cpu  # noqa: E402
import ut_igsp_cpu  # noqa: E402

from andrey_bench import datasets as bench_datasets  # noqa: E402
from andrey_bench import (  # noqa: E402
    lingam_models,
    regime_models,
    svar_models,
    temporal_models,
)
from andrey_bench.adapters.andrey_gies import stack  # noqa: E402
from andrey_bench.coefficients import CoefficientStack  # noqa: E402
from andrey_bench.contracts import temporal_from_links  # noqa: E402
from andrey_bench.window import WindowGraph  # noqa: E402


@dataclass(frozen=True)
class Dataset:
    """Data and the truth they are scored against. Hidden nodes come last and have no column.

    A time series's truth is the benchmark harness's: lag links, a window graph, a coefficient
    stack, or the lagged edges as a ``(lag, cause, effect)`` boolean stack.
    """

    data: np.ndarray
    truth: Any
    #: Each setting's true targets, where the dataset's settings have targets to learn.
    targets: Any = None
    #: The seed that generated the dataset; ``None`` for measured data.
    seed: int | None = None
    #: The :class:`andrey.data.DatasetInfo` of the dataset's name.
    info: DatasetInfo | None = None


#: The published regimes as ``andrey.data.sample_scm`` arguments: mean degree 2 and standardized
#: columns, linear unless a regime names its functional, with hidden nodes in the ``latent_*``
#: regimes (:data:`HIDDEN`).
REGIMES: dict[str, dict[str, str]] = {
    "linear_gauss_er": {"graph": "erdos_renyi", "noise": "gaussian"},
    "latent_gauss_er": {"graph": "erdos_renyi", "noise": "gaussian"},
    "lingam_sf": {"graph": "scale_free", "noise": "uniform"},
    "latent_lingam_er": {"graph": "erdos_renyi", "noise": "uniform"},
    "anm_er": {"graph": "erdos_renyi", "functional": "additive_noise", "noise": "gaussian"},
    "nonmonotone_er": {"graph": "erdos_renyi", "functional": "nonmonotone", "noise": "gaussian"},
    "anm_er_n1000": {"graph": "erdos_renyi", "functional": "additive_noise", "noise": "gaussian"},
}

#: One node in this many is hidden, at least one.
HIDDEN: dict[str, int] = {"latent_gauss_er": 10, "latent_lingam_er": 5}

#: ``(d, n)`` for a regime. The benchmarks use ``n = 10d``, where ICA-LiNGAM scores worse than the
#: empty graph. At ``n = 50d`` every method's correct output beats it, so the check has power.
SIZES: tuple[tuple[int, int], ...] = ((20, 1000), (50, 2500))
#: The nonlinear regimes run at ``n = 50d`` on fewer variables: PC with a nonlinear test costs far
#: more per test, and at ``d = 10`` one fit takes 30 to 50 seconds with GPDC and over three minutes
#: with CMIknn on one core, and the wGCM and PCM take seconds to minutes at ``d = 5``, so those
#: four run on the smaller size only. RCoT warns with ``SampleSizeWarning`` under 500 rows, so it
#: runs on the larger size only.
NONLINEAR_SIZES: tuple[tuple[int, int], ...] = ((5, 250), (10, 500))
#: ``latent_lingam_er`` keeps its benchmark's 2,000 rows; ``d`` counts the hidden nodes. At
#: ``d = 20`` BottomUpParceLiNGAM's median SHD is no lower than the empty graph's (37.5 and 36 over
#: ten datasets), so the check would have no power there.
#: ``anm_er_n1000`` is the additive-noise regime of CAM's and RESIT's benchmark, at its 1,000 rows:
#: CAM on 20 and 50 variables, RESIT, whose claim stops at 10, on 5 and 10.
REGIME_SIZES: dict[str, tuple[tuple[int, int], ...]] = {
    "latent_lingam_er": ((10, 2000), (15, 2000)),
    "anm_er": NONLINEAR_SIZES,
    "nonmonotone_er": NONLINEAR_SIZES,
    "anm_er_n1000": ((5, 1000), (10, 1000), (20, 1000), (50, 1000)),
}
#: The benchmark regime corresponding to a gate regime named for its row count: ``anm_er_n1000`` is
#: ``anm_er`` at 1,000 rows.
BENCHMARK_REGIME: dict[str, str] = {"anm_er_n1000": "anm_er"}
#: Smaller ``linear_gauss_er`` datasets, at ``n = 50d``, for exact search, whose run time at least
#: doubles with each variable, and CALM, whose optimizer step's cost grows with the cube of the
#: variable count, so it runs on the smaller one and ASIA only.
SMALL_SIZES: tuple[tuple[int, int], ...] = ((10, 500), (15, 750))
#: The size of the mixed-data cells: variables and rows.
MIXED_SIZES: tuple[tuple[int, int], ...] = ((20, 2000),)
#: The categories of each categorical variable of :func:`mixed_datasets`. Reading the codes of three
#: categories in no order as numbers loses part of their effect; two would lose nothing.
CATEGORIES = 3
#: The range of the effect sizes of each regime of :func:`mixed_datasets`.
MIXED_EFFECTS: dict[str, tuple[float, float]] = {
    "logit_mixed_er": (0.5, 1.5),
    "cond_gauss_er": (0.3, 1.0),
}
SEEDS = range(10)
#: The seeds of the mixed-data cells. Over ten datasets the median SHD of ``PC DG`` and ``HC CG``
#: changes by more than the tolerance when ties are broken in another order; over twenty no mixed
#: row's does.
MIXED_SEEDS = range(20)
ASIA_N = 1000

#: ASIA (Lauritzen and Spiegelhalter, 1988): 8 variables and 8 arcs, the same as
#: ``andrey.data.load_dataset("asia").graph`` (a test checks). This arc order fixes each run's
#: weights, and so the baselines.
ASIA_NODES = ("asia", "tub", "smoke", "lung", "bronc", "either", "xray", "dysp")
ASIA_ARCS = (
    ("asia", "tub"),
    ("smoke", "lung"),
    ("smoke", "bronc"),
    ("tub", "either"),
    ("lung", "either"),
    ("either", "xray"),
    ("either", "dysp"),
    ("bronc", "dysp"),
)


#: The published cause-effect pair regimes as ``andrey.data.sample_scm`` arguments: two
#: standardized nodes at mean degree 1, so every pair has one edge, in a direction the seed chooses.
PAIRS: dict[str, dict[str, str]] = {
    "anm_pair": {"functional": "additive_noise", "noise": "gaussian"},
    "pnl_pair": {"functional": "post_nonlinear", "noise": "laplace"},
    "lsnm_pair": {"functional": "location_scale", "noise": "gaussian"},
}
#: Rows per pair. The empty graph's SHD on a pair is 1, so a method passes only when its median SHD
#: is 0: it names the true direction on most generated datasets, as ANM, PNL, and LOCI do from 1,000
#: rows.
PAIR_N = 1000

#: ``(d, n)`` of GIES's published regime, ``interventional_gauss_er``, at ``n = 50d``, generated by
#: its benchmark driver: a share :data:`TARGET_SHARE` of the variables, rounded, are intervention
#: targets, and the rows split evenly between no intervention and each target.
INTERVENTION_SIZES: tuple[tuple[int, int], ...] = ((20, 1000), (50, 2500))
TARGET_SHARE = 0.4
#: GnIES's published regime, generated by its benchmark driver (``benchmarks/gnies_cpu.py``) as the
#: comparison's cells: an observational environment and three that each change the noise variance
#: of one variable, 1,000 rows each, at 10 variables (A1000) and at 20, the variable ladder's first.
NOISE_INTERVENTION_CELLS: dict[str, str] = {
    "noise_interventional_gauss_er_d10": "A1000",
    "noise_interventional_gauss_er_d20": "O6-20",
}

#: IGSP's published regime, generated by its benchmark driver (``benchmarks/igsp_cpu.py``) as two of
#: the comparison's cells, Wang et al. (2017), Figure 2, at 20 variables: an observational
#: environment and settings of 1,000 rows each, every target cut from its causes and given, one
#: setting of 10 targets (``K`` 1) or two disjoint settings of 8 (``K`` 2). At ``igsp``'s defaults
#: alpha, one over the observational rows, is ``1e-3``, the level of the comparison's rows here.
KNOWN_TARGET_CELLS: dict[str, str] = {
    "known_targets_one_setting_gauss_er_d20": "W_K1_p20_n1000",
    "known_targets_two_settings_gauss_er_d20": "W_K2_p20_n1000",
}

#: The published regimes that :mod:`andrey_bench.regime_models` generates, as its model and noise,
#: and the ``(d, n)`` the gate generates each at: two published sizes, with the published rows.
#: CD-NOD's rows come from four domains, MultiGroupDirectLiNGAM's from three groups side by side,
#: and in ``latent_measurement``, ``d`` counts the latents and their three indicators each. GIN's
#: number of tests grows combinatorially with the indicator count, so it runs at the two smaller
#: sizes.
MODEL_REGIMES: dict[str, tuple[str, str]] = {
    "domain_shift_er": ("domain_shift", "gaussian"),
    "multi_group_er": ("multi_group", "uniform"),
    "latent_measurement": ("measurement", "uniform"),
}
MODEL_SIZES: dict[str, tuple[tuple[int, int], ...]] = {
    "domain_shift_er": ((20, 2000), (50, 2000)),
    "multi_group_er": ((10, 1000), (20, 1000)),
    "latent_measurement": ((8, 1000), (12, 1000)),
}
#: UT-IGSP's published regime, generated by its benchmark driver (``benchmarks/ut_igsp_cpu.py``) as
#: two of the comparison's cells: 20 variables, an observational environment and 5 settings of
#: 1,000 rows, each setting with one given target and more it is not told: a mean shift with 1 more
#: per setting (G1, ``l`` 1) and a doubled noise standard deviation with 3 (G4, ``l`` 3).
UNKNOWN_TARGET_CELLS: dict[str, str] = {
    "unknown_target_shift_gauss_er_d20": "G1_shift_l1_n1000",
    "unknown_target_variance_gauss_er_d20": "G4_variance_l3_n1000",
}

#: CAM-UV's published regimes, generated by its benchmark driver (``benchmarks/camuv_cpu.py``) at
#: two in-claim cells of the comparison where its errors are below the empty graph's: the paper's
#: simulation at 1,000 rows, 10 observed variables and 4 hidden, and additive noise with one node in
#: ten hidden, 20 observed and 2 hidden at 1,000 rows. ``d`` counts the hidden nodes too.
HIDDEN_CAUSE_CELLS: dict[str, tuple[str, int, int]] = {
    "camuv_paper_d14_n1000": ("camuv_paper", 14, 1000),
    "latent_anm_er_tenth_d22_n1000": ("latent_anm_er_tenth", 22, 1000),
}

#: SCORE's and NoGAM's published regimes, generated by their benchmark driver
#: (``benchmarks/stein_cpu.py``) as in-claim cells of the comparison: the papers' simulation, a
#: Gaussian process for each link and noise variances uniform on [0.4, 0.8], z-scored, 1,000 rows,
#: at ``d`` variables and ``d`` edges (``er1``) or ``4 d`` (``er4``). SCORE's claim is Gaussian
#: noise, at 10 and 20 variables here; NoGAM's is any additive noise, shown with Laplace and Gumbel
#: noise at 10 variables, where a fit takes seconds.
ORDER_CELLS: dict[str, tuple[str, int, str]] = {
    "score_paper_standardized_d10_er1": ("score_paper_standardized", 10, "er1"),
    "score_paper_standardized_d20_er4": ("score_paper_standardized", 20, "er4"),
    "score_paper_laplace_standardized_d10_er1": ("score_paper_laplace_standardized", 10, "er1"),
    "score_paper_gumbel_standardized_d10_er4": ("score_paper_gumbel_standardized", 10, "er4"),
}

#: FCI-JCI's published regimes, generated by its benchmark driver (``benchmarks/fci_jci_cpu.py``) at
#: the two in-claim cells of mechanism changes: the paper's small setting, 4 variables, and its
#: larger one, 10, each with one context variable and 500 rows per regime. The environment is the
#: last column of the data.
INDEX_PAG_CELLS: dict[str, str] = {"fci_jci_s4": "S4", "fci_jci_l10": "L10"}

#: J-PCMCI+'s published cells, generated by its benchmark driver (``benchmarks/jpcmciplus_cpu.py``)
#: from the model of its authors' experiment script: 5 system variables and 10 datasets of 100
#: steps, with every context observed, and with one time and one space context observed, the
#: generated datasets where Assumption 3 holds.
CONTEXT_CELLS: dict[str, str] = {
    "jpcmciplus_all_m10_t100": "all-M10-T100",
    "jpcmciplus_half_m10_t100": "half-M10-T100",
}

#: NOTEARS's published regime, generated by its benchmark driver (``benchmarks/notears_cpu.py``) as
#: two of its comparison's cells, as ``(scale, d)``: the simulation of the NOTEARS paper, a linear
#: model on an Erdos-Renyi graph with ``2 d`` edges, Gaussian noise of unit variance, and 1,000
#: rows. On standardized columns, the scale of the comparison's decision cells, the median SHD over
#: the gate's seeds is below the empty graph's by a clear margin only at 50 variables: at 10 it is
#: 18.5 against 20, and at 20 it is 40 against 40. On raw columns the variances grow along the
#: causal order, which the least-squares fit reads, so that cell holds the fit to a near-exact
#: recovery.
LINEAR_SEM_CELLS: dict[str, tuple[str, int]] = {
    "notears_paper_standardized_d50": ("standardized", 50),
    "notears_paper_raw_d10": ("raw", 10),
}

#: AGES's published regime, generated by its benchmark driver (``benchmarks/ages_cpu.py``) as two of
#: its comparison's cells, as ``(qs, qw, n)``: the simulation of the AGES paper, a linear Gaussian
#: model on 10 variables where each pair holds a strong edge with probability ``qs`` and a weak one
#: with probability ``qw``. AGES directs edges beyond the CPDAG, so its graph is scored against the
#: true DAG. Both cells leave pairs without an edge: on a complete graph, the paper's ``(0.3,
#: 0.7)``, any complete DAG is about as close to the truth as the fit, so the gate could not tell a
#: broken result from a good one there.
WEAK_EDGE_CELLS: dict[str, tuple[float, float, int]] = {
    "ages_paper_qs0.1_qw0.3_n10000": (0.1, 0.3, 10000),
    "ages_paper_qs0.3_qw0.3_n10000": (0.3, 0.3, 10000),
}

#: ``(d, n)`` of the invariance datasets, ``d`` variables and ``n`` rows in each environment, as in
#: ICP's published ``icp_do`` regime: observation and do-interventions ``N(2, 0.2^2)`` at 6 or 10
#: variables and 200 rows per environment. The gate intervenes on every variable but the target
#: instead of on 2 or 3, so the target's parents are identifiable (Peters, Buhlmann and Meinshausen
#: 2016, Theorem 2). With 2 or 3, the published median error equals the empty set's, so the check
#: would have no power.
INVARIANCE_SIZES: tuple[tuple[int, int], ...] = ((6, 200), (10, 200))
#: The do-intervention's mean and standard deviation, in the standardized units of the data.
INVARIANCE_DO = (2.0, 0.2)


def sizes(regime: str) -> tuple[tuple[int, int], ...]:
    """Return the ``(d, n)`` pairs the gate generates ``regime`` at."""
    return REGIME_SIZES.get(regime, SIZES)


def regime_kwargs(regime: str, d: int, n: int, seed: int) -> dict[str, Any]:
    """Return the ``andrey.data.sample_scm`` arguments for one generated dataset of ``regime``."""
    kwargs: dict[str, Any] = {
        "functional": "linear",
        **REGIMES[regime],
        "d": d,
        "n": n,
        "seed": seed,
        "scale": "standardize",
        "density": 2.0,
        "shuffle": True,
    }
    if regime in HIDDEN:
        kwargs["latents"] = max(1, d // HIDDEN[regime])
    return kwargs


def pair_kwargs(regime: str, n: int, seed: int) -> dict[str, Any]:
    """Return the ``andrey.data.sample_scm`` arguments for one generated dataset of the pair
    ``regime``."""
    return {
        "graph": "erdos_renyi",
        **PAIRS[regime],
        "d": 2,
        "n": n,
        "seed": seed,
        "scale": "standardize",
        "density": 1.0,
        "shuffle": True,
    }


def arc_indices(
    nodes: tuple[str, ...], arcs: tuple[tuple[str, str], ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the parent and child index of each arc."""
    index = {name: i for i, name in enumerate(nodes)}
    return np.array([index[a] for a, _ in arcs]), np.array([index[b] for _, b in arcs])


def regime_datasets(regime: str, d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    seeds = SEEDS if seeds is None else seeds
    samples = (data.sample_scm(**regime_kwargs(regime, d, n, s)) for s in seeds)
    return tuple(Dataset(ds.data, ds.graph, seed=s) for s, ds in zip(seeds, samples))


def mixed_datasets(regime: str, d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """Mixed data in the form of :func:`mixed_stack`, on Erdos-Renyi graphs of mean degree 2 with
    half of the variables categorical.

    In ``logit_mixed_er`` any variable can be categorical, whatever its causes: its category is
    sampled from a multinomial logit model of its parents' values, and a continuous variable adds up
    its parents' effects, so a category moves its mean only. In ``cond_gauss_er`` the first half of
    the causal order is categorical, by the same logit model, and each combination of a continuous
    variable's categorical parents has its own mean, slopes, and noise scale. The effects have the
    sizes of :data:`MIXED_EFFECTS`.
    """
    effects = MIXED_EFFECTS[regime]
    out = []
    for seed in MIXED_SEEDS if seeds is None else seeds:
        rng = np.random.default_rng(seed)
        graph, draw = data.graphs.erdos_renyi(d, avg_degree=2.0).materialize(rng)
        order = draw.topo_order if regime == "cond_gauss_er" else rng.permutation(d)
        categorical = np.isin(np.arange(d), order[: d // 2])
        x = np.zeros((n, d))
        for j in draw.topo_order:
            parents = draw.parents[draw.children == j]
            if categorical[j]:
                logits = _added_effects(rng, x, parents, categorical, effects, CATEGORIES)
                x[:, j] = (logits + rng.gumbel(size=logits.shape)).argmax(axis=1)
            elif regime == "logit_mixed_er":
                x[:, j] = _added_effects(rng, x, parents, categorical, effects, 1)[:, 0]
                x[:, j] += rng.standard_normal(n)
            else:
                x[:, j] = _group_regression(rng, x, parents, categorical, effects)
        out.append(Dataset(mixed_stack(x, np.flatnonzero(categorical).tolist()), graph, seed=seed))
    return tuple(out)


def _added_effects(
    rng: np.random.Generator,
    x: np.ndarray,
    parents: np.ndarray,
    categorical: np.ndarray,
    effects: tuple[float, float],
    k: int,
) -> np.ndarray:
    """The sum of the parents' effects on each row's ``k`` values: per category of a categorical
    parent, ``k`` values, and per unit of a continuous one. Of each parent's effects the largest has
    a size uniform on ``effects``."""
    total = np.zeros((len(x), k))
    for p in parents:
        effect = rng.standard_normal((CATEGORIES, k) if categorical[p] else (1, k))
        effect -= effect.mean() if effect.size > 1 else 0
        effect *= rng.uniform(*effects) / np.abs(effect).max()
        total += effect[x[:, p].astype(int)] if categorical[p] else x[:, [p]] * effect
    return total


def _group_regression(
    rng: np.random.Generator,
    x: np.ndarray,
    parents: np.ndarray,
    categorical: np.ndarray,
    effects: tuple[float, float],
) -> np.ndarray:
    """A variable whose mean, slopes, and noise scale each combination of its categorical parents'
    categories sets anew: a mean uniform on ``[-1, 1]``, slopes of a size uniform on ``effects``
    with a random sign, and a noise scale uniform on ``[0.5, 2]``."""
    causes = x[:, parents[~categorical[parents]]]
    codes = x[:, parents[categorical[parents]]].astype(int)
    group = codes @ CATEGORIES ** np.arange(codes.shape[1])
    groups = CATEGORIES ** codes.shape[1]
    slopes = rng.uniform(*effects, (groups, causes.shape[1]))
    slopes *= rng.choice([-1, 1], slopes.shape)
    mean, scale = rng.uniform(-1, 1, groups), rng.uniform(0.5, 2, groups)
    noise = scale[group] * rng.standard_normal(len(x))
    return mean[group] + (slopes[group] * causes).sum(axis=1) + noise


def mixed_target_datasets(d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """Mixed data from ``andrey.data.sample_mixed`` in three environments: two settings with a
    quarter of the ``n`` rows each, rounded down, that each cut two given targets from their causes,
    and an observational one with the other rows. The data are :func:`known_target_stack`'s below
    the row of :func:`mixed_stack`, the truth the interventional essential graph."""
    out = []
    rows = [n - 2 * (n // 4), n // 4, n // 4]
    for seed in MIXED_SEEDS if seeds is None else seeds:
        targets = np.random.default_rng(seed).permutation(d)[:4].reshape(2, 2).tolist()
        categorical = data.sample_mixed(d=d, n=1, seed=seed).provenance["config"]["categorical"]
        settings = [
            {t: hard() if t in categorical else hard(1.5, sd=1.0) for t in setting}
            for setting in targets
        ]
        ds = data.sample_mixed(d=d, n=rows, seed=seed, envs=[{}, *settings])
        x = known_target_stack(ds.data, np.repeat(range(3), rows), targets)
        essential = igsp_cpu.essential(ds.graph.to_numpy(), targets)
        truth = GraphStructure.from_numpy(essential, kind="cpdag")
        out.append(Dataset(mixed_stack(x, categorical), truth, seed=seed))
    return tuple(out)


def mixed_stack(x: np.ndarray, categorical: list[int]) -> np.ndarray:
    """A 0/1 row marking the ``categorical`` columns, above the data."""
    return np.vstack([np.isin(np.arange(x.shape[1]), categorical), x])


def mixed_unstack(x: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The data and the categorical columns of :func:`mixed_stack`."""
    return x[1:], np.flatnonzero(x[0]).tolist()


def pair_datasets(regime: str, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    seeds = SEEDS if seeds is None else seeds
    samples = (data.sample_scm(**pair_kwargs(regime, n, s)) for s in seeds)
    return tuple(Dataset(ds.data, ds.graph, seed=s) for s, ds in zip(seeds, samples))


def intervention_datasets(d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The data beside their 0/1 intervention matrix (:func:`stack`), with the interventional
    essential graph of the true DAG under the rows' targets."""
    out = []
    for seed in SEEDS if seeds is None else seeds:
        x, interventions, dag = gies_cpu.sample(
            d, seed, rows_per_variable=n // d, target_share=TARGET_SHARE
        )
        truth = gies_cpu.essential_graph(dag, interventions)
        out.append(
            Dataset(
                stack(x, interventions), GraphStructure.from_numpy(truth, kind="cpdag"), seed=seed
            )
        )
    return tuple(out)


def noise_intervention_datasets(cell: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The data with each row's environment as the last column, and the interventional essential
    graph of the true DAG under the true targets."""
    spec = gnies_cpu.BY_NAME[cell]
    out = []
    for seed in SEEDS if seeds is None else seeds:
        ds = gnies_cpu.draw(spec, seed)
        truth = gnies_cpu.essential_graph(ds.dag, singleton_cut(ds.true_targets, spec.d))
        x = np.column_stack([ds.X, ds.env])
        out.append(Dataset(x, GraphStructure.from_numpy(truth, kind="cpdag"), seed=seed))
    return tuple(out)


def known_target_stack(x: np.ndarray, env: np.ndarray, targets: list[list[int]]) -> np.ndarray:
    """The data, each row's environment, and a 0/1 matrix marking, in each row of a setting, its
    targets: the benchmark driver's ``known`` matrix."""
    known = np.zeros(x.shape)
    for k, setting in enumerate(targets, start=1):
        known[np.ix_(env == k, setting)] = 1
    return np.column_stack([x, env, known])


def known_target_unstack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """The data, the environments, and each setting's targets of :func:`known_target_stack`."""
    p = (x.shape[1] - 1) // 2
    env = x[:, p].astype(int)
    known = x[:, p + 1 :]
    targets = [np.flatnonzero(known[env == k][0]).tolist() for k in range(1, env.max() + 1)]
    return x[:, :p], env, targets


def known_target_datasets(cell: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The stacked data (:func:`known_target_stack`) with the interventional essential graph of
    the true DAG under the targets."""
    spec = igsp_cpu.cell_named(cell)
    out = []
    for seed in SEEDS if seeds is None else seeds:
        x, env, truth = igsp_cpu.dataset(spec, seed)
        graph = igsp_cpu.essential(np.asarray(truth["dag"]), truth["effective"])
        out.append(
            Dataset(
                known_target_stack(x, env, truth["given"]),
                GraphStructure.from_numpy(graph, kind="cpdag"),
                seed=seed,
            )
        )
    return tuple(out)


def model_datasets(regime: str, d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """One generated dataset per seed of a :mod:`andrey_bench.regime_models` regime, with its truth:
    CD-NOD's identifiable CPDAG, the groups' block-diagonal DAG, or the measurement DAG, latents
    last."""
    model, noise = MODEL_REGIMES[regime]
    latents = regime_models.latents_for(model, d)
    types = None
    if latents:
        types = np.full(d, OBSERVED, dtype=np.int8)
        types[d - latents :] = LATENT
    out = []
    for seed in SEEDS if seeds is None else seeds:
        # Mean degree 2, as the published keys; the measurement model takes no density.
        x, marks, kind, _ = regime_models.sample(
            model, d=d, n=n, seed=seed, density=2.0, noise=noise
        )
        out.append(
            Dataset(x, GraphStructure.from_numpy(marks, kind=kind, node_types=types), seed=seed)
        )
    return tuple(out)


def hidden_cause_datasets(
    regime: str, d: int, n: int, seeds: range | None = None
) -> tuple[Dataset, ...]:
    """The observed columns of one CAM-UV lane dataset per seed, with the true DAG over every node,
    the hidden ones last. A seed whose graph cannot hide its nodes is skipped and the next one
    taken, as the benchmark driver does."""
    seeds, out = SEEDS if seeds is None else seeds, []
    for key in camuv_cpu.regime_keys(regime, d, n, seeds=len(seeds), seed_start=seeds.start):
        x, marks, kind, _ = bench_datasets.generate_one(key)
        types = bench_datasets.latent_node_types(len(marks), key.latents)
        out.append(
            Dataset(x, GraphStructure.from_numpy(marks, kind=kind, node_types=types), seed=key.seed)
        )
    return tuple(out)


def order_datasets(
    regime: str, d: int, density: str, seeds: range | None = None
) -> tuple[Dataset, ...]:
    """One dataset per seed of a SCORE and NoGAM regime, with its true DAG, as the benchmark driver
    generates it."""
    out = []
    for key in stein_cpu.regime_keys(
        regime, d, stein_cpu.DENSITIES[density], SEEDS if seeds is None else seeds
    ):
        x, marks, kind, _ = bench_datasets.generate_one(key)
        out.append(Dataset(x, GraphStructure.from_numpy(marks, kind=kind), seed=key.seed))
    return tuple(out)


def weak_edge_datasets(
    qs: float, qw: float, n: int, seeds: range | None = None
) -> tuple[Dataset, ...]:
    """One dataset per seed of the AGES lane's setting ``(qs, qw)`` with ``n`` rows, with its true
    DAG."""
    out = []
    for seed in SEEDS if seeds is None else seeds:
        x, dag = ages_cpu.sample(qs, qw, n, seed)
        out.append(Dataset(x, GraphStructure.from_numpy(dag, kind="dag"), seed=seed))
    return tuple(out)


def linear_sem_datasets(scale: str, d: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """One dataset per seed of the NOTEARS lane's Erdos-Renyi cell with Gaussian noise at ``scale``
    and ``d`` variables, with its true DAG."""
    out = []
    for seed in SEEDS if seeds is None else seeds:
        key = notears_cpu.cell_key("er2", d, "gaussian", scale, seed)
        x, marks, kind, _ = bench_datasets.generate_one(key)
        out.append(Dataset(x, GraphStructure.from_numpy(marks, kind=kind), seed=seed))
    return tuple(out)


def index_pag_datasets(cell: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The data with the environment as the last column, and FCI-JCI's PAG at the true
    distribution over the variables and the environment, under ``confounded_index=True``."""
    out = []
    for seed in SEEDS if seeds is None else seeds:
        ds = fci_jci_cpu.draw(fci_jci_cpu.CELLS[cell], seed)
        marks = fci_jci_cpu.truth(ds)["1"]
        out.append(Dataset(ds.full, GraphStructure.from_numpy(marks, kind="pag"), seed=seed))
    return tuple(out)


def context_datasets(cell: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The datasets of a J-PCMCI+ cell, ``(datasets, steps, columns)``: the system variables, then
    the observed time contexts, then the observed space contexts, as many of each kind; and the
    window graph of the system variables over lags 0 to 2. A seed whose generated data break
    Assumption 3 is skipped and the next one taken, as the driver's claimed rows leave it out."""
    out: list[Dataset] = []
    seeds = SEEDS if seeds is None else seeds
    seed = seeds.start
    while len(out) < len(seeds):
        ds = jpcmciplus_cpu.draw(jpcmciplus_cpu.CELLS[cell], seed)
        if not ds.draw.breaks_assumption_3:
            out.append(Dataset(ds.draw.datasets, ds.truth, seed=seed))
        seed += 1
    return tuple(out)


def parents_of(graph: Any, node: int) -> set[int]:
    """Return the nodes with an edge into ``node`` in ``graph``, a structure or an output."""
    marks = getattr(graph, "structure", graph).to_numpy()
    return {int(j) for j in np.flatnonzero((marks[:, node] == TAIL) & (marks[node] == ARROW))}


def invariance_datasets(d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """One dataset per seed of linear-Gaussian data in environments, with its true DAG.

    The seed sets the graph, standardized as in :data:`REGIMES`, and the target, a variable with
    parents. The environments are observation and :data:`INVARIANCE_DO` on each other variable,
    ``n`` rows each. The data are each row's environment, then the variables with the target last,
    the layout :func:`icp_fit` and the ``parents`` score read.
    """
    out = []
    for seed in SEEDS if seeds is None else seeds:
        scm = data.SCM(
            graph=data.graphs.erdos_renyi(d, avg_degree=2.0),
            functional=data.functional.linear(),
            noise=data.noise.gaussian(),
        )
        graph = scm.sample(
            n=2, seed=seed
        ).graph  # the same graph and columns as the generated dataset below
        rng = np.random.default_rng([seed, d])
        target = int(rng.choice([j for j in range(d) if parents_of(graph, j)]))
        others = [j for j in range(d) if j != target]
        envs = [{}, *({j: hard(INVARIANCE_DO[0], sd=INVARIANCE_DO[1])} for j in others)]
        ds = scm.sample(n=n, seed=seed, envs=envs)
        order = [*others, target]
        marks = ds.graph.to_numpy()[np.ix_(order, order)]
        x = np.column_stack([np.asarray(ds.env), ds.data[:, order]])
        out.append(Dataset(x, GraphStructure.from_numpy(marks, kind="dag"), seed=seed))
    return tuple(out)


def asia_datasets(noise: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    scm = data.SCM(
        graph=data.graphs.FixedDAG(nodes=ASIA_NODES, arcs=ASIA_ARCS),
        functional=data.functional.linear(),
        noise=getattr(data.noise, noise)(),
    )
    seeds = SEEDS if seeds is None else seeds
    samples = (scm.sample(n=ASIA_N, seed=s, scale="standardize") for s in seeds)
    return tuple(Dataset(ds.data, ds.graph, seed=s) for s, ds in zip(seeds, samples))


def unknown_target_stack(x: np.ndarray, env: np.ndarray, given: list[list[int]]) -> np.ndarray:
    """The data, each row's environment, and a 0/1 matrix marking, in each row of a setting, the
    targets the fit is given: the benchmark driver's ``known`` matrix."""
    known = np.zeros(x.shape)
    for k, targets in enumerate(given, start=1):
        known[np.ix_(env == k, targets)] = 1
    return np.column_stack([x, env, known])


def unknown_target_unstack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
    """The data, the environments, and each setting's given targets of
    :func:`unknown_target_stack`."""
    p = (x.shape[1] - 1) // 2
    env = x[:, p].astype(int)
    known = x[:, p + 1 :]
    given = [np.flatnonzero(known[env == k][0]).tolist() for k in range(1, env.max() + 1)]
    return x[:, :p], env, given


def unknown_target_datasets(cell: str, seeds: range | None = None) -> tuple[Dataset, ...]:
    """The stacked data (:func:`unknown_target_stack`), the interventional essential graph of the
    true DAG under the true targets, and the true targets."""
    spec = ut_igsp_cpu.cell_named(cell)
    out = []
    for seed in SEEDS if seeds is None else seeds:
        x, env, truth = ut_igsp_cpu.dataset(spec, seed)
        graph = ut_igsp_cpu.essential(np.asarray(truth["dag"]), truth["true"])
        out.append(
            Dataset(
                unknown_target_stack(x, env, truth["given"]),
                GraphStructure.from_numpy(graph, kind="cpdag"),
                targets=truth["true"],
                seed=seed,
            )
        )
    return tuple(out)


#: The published time-series regimes and the benchmark harness's model of each; a test checks the
#: names against the harness's regime table.
SERIES_MODELS: dict[str, str] = {
    "pcmci_paper": "pcmci2019",
    "pcmciplus_paper": "pcmciplus2020",
    "lpcmci_paper": "lpcmci2020",
    "varma_lingam_paper": "varma2010",
    "dynotears_paper": "dynotears2020",
}
#: ``(d, n)``, the variables and time steps, of each time-series regime the gate generates: sizes of
#: the published summary at which the method's median error is below the empty graph's on most
#: series. PCMCI's is only at ``d = 10``; from ``d = 20`` its median error is near or above the
#: empty graph's. VARMA-LiNGAM's fit takes seconds, so it runs at the two smaller sizes. DYNOTEARS
#: runs at 500 steps, its defaults' length, at 10 and 20 variables, where a fit takes a second or a
#: few.
SERIES_SIZES: dict[str, tuple[tuple[int, int], ...]] = {
    "pcmci_paper": ((10, 500), (10, 1000)),
    "pcmciplus_paper": ((10, 500), (20, 1000)),
    "lpcmci_paper": ((5, 500), (10, 1000)),
    "varma_lingam_paper": ((3, 300), (5, 300)),
    "dynotears_paper": ((10, 500), (20, 500)),
}
#: ``(d, n, m)`` of the longitudinal LiNGAM panel: variables, time points, and units.
PANEL_MODEL = "panel2013"
PANEL_SIZES: tuple[tuple[int, int, int], ...] = ((3, 20, 200), (5, 20, 500))
#: The Granger regime ``var2_lagged``: lags of the true process, and the expected number of other
#: variables entering each lag of a variable. A test checks the generated datasets against its
#: benchmark driver.
GRANGER_LAGS = 2
GRANGER_LAG_DEGREE = 2.0
#: ``(d, n)`` of the Granger datasets. At the published 1,000 steps the median error is above the
#: empty graph's at every published ``d``, so the check would have no power there; at ``d = 5`` it
#: is below.
GRANGER_SIZES: tuple[tuple[int, int], ...] = ((5, 1000), (5, 2000))


def series_datasets(regime: str, d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """One series per seed of a paper regime, with its truth as the benchmark harness scores it."""
    model = SERIES_MODELS[regime]
    out = []
    for seed in SEEDS if seeds is None else seeds:
        if model in svar_models.MODELS:
            _, _, noise, scale = bench_datasets.REGIMES[regime]
            series, window = svar_models.sample(model, d, n, seed, noise, scale)
            out.append(Dataset(series, WindowGraph(window, lag0="dag"), seed=seed))
            continue
        if model in lingam_models.MODELS:
            series, stack, _ = lingam_models.sample_varma(model, d, n, seed)
            out.append(Dataset(series, CoefficientStack(stack, kind="varma"), seed=seed))
            continue
        series, window = temporal_models.sample(model, d, n, seed)
        if temporal_models.MODELS[model].same_step:
            latents = temporal_models.hidden_count(model, d)
            truth = WindowGraph(window, lag0="dag", latents=latents)
        else:  # lagged links only, as ``(lag, cause, effect)`` links over lags 1..L
            truth = temporal_from_links(window[1:] != 0)
        out.append(Dataset(series, truth, seed=seed))
    return tuple(out)


@dataclass(frozen=True)
class RegimeSeries:
    """The regime of each time step and each regime's lagged links, as ``[regime, lag - 1, cause,
    effect]`` booleans: a truth of a series whose links switch between regimes, or an estimate."""

    path: np.ndarray
    graphs: np.ndarray


#: Regime-PCMCI's published regimes, the two-variable models of Table 1 of its paper that its
#: agreement harness (``benchmarks/rpcmci_agreement.py``) generates: two regimes of 70 to 100 steps
#: in turn, and the lagged links of each regime as its truth. Each runs once, on every model, at the
#: harness's default length and largest lag; the gate does not choose among the models.
REGIME_SERIES_MODELS: dict[str, str] = {
    "arrow_direction": "arrow direction",
    "causal_effect": "causal effect",
    "lag": "lag",
    "sign_x1": "sign X1",
    "sign_x1x2": "sign X1X2",
}
REGIME_SERIES_STEPS = 1000
#: The fit's largest lag, the harness's and the paper's, which holds the lag-2 link of ``lag``.
REGIME_TAU_MAX = rpcmci_agreement.TAU_MAX


def regime_series_datasets(model: str, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """One series of the harness's ``model`` per seed, with its regimes and their lagged links."""
    graphs = np.stack(
        [
            rpcmci_agreement.truth(model, k, REGIME_TAU_MAX)
            for k in range(len(rpcmci_agreement.MODELS[model]))
        ]
    )
    out = []
    for seed in SEEDS if seeds is None else seeds:
        series, path = rpcmci_agreement.simulate(model, n, seed)
        out.append(Dataset(series, RegimeSeries(path, graphs), seed=seed))
    return tuple(out)


def panel_datasets(
    d: int, n: int, m: int, scale: float = 1.0, seeds: range | None = None
) -> tuple[Dataset, ...]:
    """One panel of ``m`` units at ``n`` time points per seed, shaped ``(n, m, d)``.

    ``scale`` multiplies every coefficient of the panel model.
    """
    seeds = SEEDS if seeds is None else seeds
    samples = (lingam_models.sample_panel(PANEL_MODEL, d, n, m, s, scale=scale) for s in seeds)
    return tuple(
        Dataset(panel, CoefficientStack(stack, kind="panel"), seed=s)
        for s, (panel, stack) in zip(seeds, samples)
    )


def granger_datasets(d: int, n: int, seeds: range | None = None) -> tuple[Dataset, ...]:
    """A z-scored VAR(2) series per seed with no same-step links, and its lagged edges."""
    out = []
    for seed in SEEDS if seeds is None else seeds:
        scm = data.SCM(
            graph=data.graphs.erdos_renyi(d, avg_degree=0.0),
            functional=data.functional.var(
                n_lags=GRANGER_LAGS, lag_density=min(1.0, GRANGER_LAG_DEGREE / (d - 1))
            ),
            noise=data.noise.gaussian(),
        )
        ds = scm.sample(n=n, seed=seed, scale="raw")
        x = np.asarray(ds.data, dtype=np.float64)
        weights = np.asarray(ds.graph.lag_weights)  # (1 + lags, cause, effect), lag 0 first
        out.append(Dataset((x - x.mean(axis=0)) / x.std(axis=0), weights[1:] != 0, seed=seed))
    return tuple(out)


def sachs_dataset(seeds: range | None = None) -> tuple[Dataset, ...]:
    """The Sachs observational rows and consensus network, downloaded once and cached."""
    sachs = data.load_dataset("sachs", as_frame=False)
    parents, children = arc_indices(SACHS_NODES, SACHS_ARCS)
    truth = data.graphs.dag_truth(parents, children, len(SACHS_NODES))
    return (Dataset(sachs.data, truth),)[: len(SEEDS if seeds is None else seeds)]


# ==================================================================================================
# The registry -- each dataset's info and builder, and the calls that read them.
# ==================================================================================================


@dataclass(frozen=True)
class Entry:
    """A dataset's info, the function that builds its datasets from a configuration's parameters and
    ``seeds``, and the seeds of a full load."""

    info: DatasetInfo
    build: Callable[..., tuple[Dataset, ...]]
    seeds: range = SEEDS


def _entry(
    name: str,
    description: str,
    input: str,
    truth_kind: str | None,
    source: str,
    configs: dict[str, dict[str, Any]],
    build: Callable[..., tuple[Dataset, ...]],
    seeds: range = SEEDS,
) -> Entry:
    """Return the entry of a generated dataset."""
    info = DatasetInfo(
        name, description, "generated", input, truth_kind, (source,), None, None, configs
    )
    return Entry(info, build, seeds)


def _sizes(pairs: tuple[tuple[int, int], ...]) -> dict[str, dict[str, Any]]:
    """Return a configuration ``d<d>`` of ``d`` variables and ``n`` rows per pair."""
    return {f"d{d}": {"d": d, "n": n} for d, n in pairs}


def _by_id(name: str, cells: dict[str, Any], params: Callable[[Any], dict]) -> dict[str, dict]:
    """Return the configurations of a table keyed by id: each id less ``name`` and its underscore,
    with the parameters ``params`` reads from the table's value."""
    assert all(key.startswith(f"{name}_") for key in cells), (name, list(cells))
    return {key[len(name) + 1 :]: params(cell) for key, cell in cells.items()}


_SCM = "andrey.data.sample_scm"
_REGIME_TEXT = {
    "linear_gauss_er": "Linear Gaussian data on Erdos-Renyi graphs",
    "latent_gauss_er": "Linear Gaussian data on Erdos-Renyi graphs, one node in ten hidden",
    "lingam_sf": "Linear data with uniform noise on scale-free graphs",
    "latent_lingam_er": "Linear data with uniform noise on Erdos-Renyi graphs, one node in five "
    "hidden",
    "anm_er": "Additive-noise data with Gaussian noise on Erdos-Renyi graphs",
    "nonmonotone_er": "Data with nonmonotone links and Gaussian noise on Erdos-Renyi graphs",
    "anm_er_n1000": "The additive-noise regime of CAM's and RESIT's benchmark at its 1,000 rows",
}
_MIXED_TEXT = {
    "logit_mixed_er": "Mixed data whose categorical variables have continuous causes",
    "cond_gauss_er": "Conditional Gaussian data, each combination of categories with its own mean, "
    "slopes, and noise scale",
}
_PAIR_TEXT = {
    "anm_pair": "additive noise with Gaussian noise",
    "pnl_pair": "a post-nonlinear model with Laplace noise",
    "lsnm_pair": "a location-scale model with Gaussian noise",
}
_SERIES_TEXT = {
    "pcmci_paper": "PCMCI's",
    "pcmciplus_paper": "PCMCI+'s",
    "lpcmci_paper": "LPCMCI's",
    "varma_lingam_paper": "VARMA-LiNGAM's",
    "dynotears_paper": "DYNOTEARS's",
}
_SERIES_TRUTH = {
    "pcmci_paper": "lag_links",
    "pcmciplus_paper": "window_graph",
    "lpcmci_paper": "window_graph",
    "varma_lingam_paper": "coefficients",
    "dynotears_paper": "window_graph",
}
_ORDER_TEXT = {
    "score_paper_standardized": "Gaussian",
    "score_paper_laplace_standardized": "Laplace",
    "score_paper_gumbel_standardized": "Gumbel",
}
_HIDDEN_CAUSE_TEXT = {
    "camuv_paper": "CAM-UV's simulation: 10 observed variables and 4 hidden",
    "latent_anm_er_tenth": "Additive-noise data with one node in ten hidden",
}

DATASETS: dict[str, Entry] = {
    **{
        regime: _entry(
            regime,
            f"{_REGIME_TEXT[regime]}: mean degree 2, standardized columns.",
            "iid",
            "dag",
            _SCM,
            _sizes(sizes(regime) + (SMALL_SIZES if regime == "linear_gauss_er" else ())),
            functools.partial(regime_datasets, regime),
        )
        for regime in REGIMES
    },
    **{
        regime: _entry(
            regime,
            f"Two standardized variables, one causing the other through {text}.",
            "two_variables",
            "dag",
            _SCM,
            {f"n{PAIR_N}": {"n": PAIR_N}},
            functools.partial(pair_datasets, regime),
        )
        for regime, text in _PAIR_TEXT.items()
    },
    "interventional_gauss_er": _entry(
        "interventional_gauss_er",
        "GIES's regime: rows without an intervention and rows under each of the intervention "
        "targets, beside their 0/1 intervention matrix; scored against the interventional "
        "essential graph.",
        "environments",
        "cpdag",
        "benchmarks/gies_cpu.py",
        _sizes(INTERVENTION_SIZES),
        intervention_datasets,
    ),
    "noise_interventional_gauss_er": _entry(
        "noise_interventional_gauss_er",
        "GnIES's regime: an observational environment and three that each change one variable's "
        "noise variance, the environment as the last column.",
        "environments",
        "cpdag",
        "benchmarks/gnies_cpu.py",
        _by_id("noise_interventional_gauss_er", NOISE_INTERVENTION_CELLS, lambda c: {"cell": c}),
        noise_intervention_datasets,
    ),
    "known_targets": _entry(
        "known_targets",
        "IGSP's regime: an observational environment and settings whose targets are cut from "
        "their causes and given.",
        "environments",
        "cpdag",
        "benchmarks/igsp_cpu.py",
        _by_id("known_targets", KNOWN_TARGET_CELLS, lambda c: {"cell": c}),
        known_target_datasets,
    ),
    "domain_shift_er": _entry(
        "domain_shift_er",
        "CD-NOD's regime: rows from four domains; scored against the CPDAG the domain index "
        "orients.",
        "environments",
        "cpdag",
        "benchmarks/andrey_bench/regime_models.py",
        _sizes(MODEL_SIZES["domain_shift_er"]),
        functools.partial(model_datasets, "domain_shift_er"),
    ),
    "multi_group_er": _entry(
        "multi_group_er",
        "MultiGroupDirectLiNGAM's regime: three groups side by side.",
        "datasets",
        "dag",
        "benchmarks/andrey_bench/regime_models.py",
        _sizes(MODEL_SIZES["multi_group_er"]),
        functools.partial(model_datasets, "multi_group_er"),
    ),
    "latent_measurement": _entry(
        "latent_measurement",
        "GIN's regime: latent variables measured by three indicators each, the latents last.",
        "iid",
        "dag",
        "benchmarks/andrey_bench/regime_models.py",
        _sizes(MODEL_SIZES["latent_measurement"]),
        functools.partial(model_datasets, "latent_measurement"),
    ),
    "icp_do": _entry(
        "icp_do",
        "ICP's regime: observation and a do-intervention on each variable but the target, each "
        "row's environment first and the target last.",
        "environments",
        "dag",
        "andrey.data.SCM",
        _sizes(INVARIANCE_SIZES),
        invariance_datasets,
    ),
    **{
        regime: _entry(
            regime,
            f"{_HIDDEN_CAUSE_TEXT[regime]}; the hidden nodes come last in the truth.",
            "iid",
            "dag",
            "benchmarks/camuv_cpu.py",
            {
                f"d{d}_n{n}": {"d": d, "n": n}
                for r, d, n in HIDDEN_CAUSE_CELLS.values()
                if r == regime
            },
            functools.partial(hidden_cause_datasets, regime),
        )
        for regime in _HIDDEN_CAUSE_TEXT
    },
    **{
        regime: _entry(
            regime,
            f"SCORE's and NoGAM's simulation: a Gaussian process for each link and {noise} noise, "
            "z-scored, 1,000 rows.",
            "iid",
            "dag",
            "benchmarks/stein_cpu.py",
            {
                f"d{d}_{density}": {"d": d, "density": density}
                for r, d, density in ORDER_CELLS.values()
                if r == regime
            },
            functools.partial(order_datasets, regime),
        )
        for regime, noise in _ORDER_TEXT.items()
    },
    "fci_jci": _entry(
        "fci_jci",
        "FCI-JCI's regime of mechanism changes, the environment as the last column; scored "
        "against the PAG over the variables and the environment.",
        "environments",
        "pag",
        "benchmarks/fci_jci_cpu.py",
        _by_id("fci_jci", INDEX_PAG_CELLS, lambda c: {"cell": c}),
        index_pag_datasets,
    ),
    "notears_paper": _entry(
        "notears_paper",
        "NOTEARS's simulation: a linear model on an Erdos-Renyi graph with 2d edges, Gaussian "
        "noise, and 1,000 rows, its columns standardized or raw.",
        "iid",
        "dag",
        "benchmarks/notears_cpu.py",
        _by_id("notears_paper", LINEAR_SEM_CELLS, lambda c: {"scale": c[0], "d": c[1]}),
        linear_sem_datasets,
    ),
    "ages_paper": _entry(
        "ages_paper",
        "AGES's simulation: a linear Gaussian model on 10 variables with strong and weak edges.",
        "iid",
        "dag",
        "benchmarks/ages_cpu.py",
        _by_id("ages_paper", WEAK_EDGE_CELLS, lambda c: {"qs": c[0], "qw": c[1], "n": c[2]}),
        weak_edge_datasets,
    ),
    "jpcmciplus": _entry(
        "jpcmciplus",
        "J-PCMCI+'s cells: datasets of system variables, then the observed time and space "
        "contexts; scored against the window graph of the system variables.",
        "datasets",
        "window_graph",
        "benchmarks/jpcmciplus_cpu.py",
        _by_id("jpcmciplus", CONTEXT_CELLS, lambda c: {"cell": c}),
        context_datasets,
    ),
    **{
        regime: _entry(
            regime,
            f"{text}, on Erdos-Renyi graphs of mean degree 2, half of the variables categorical "
            "with 3 categories, below a row that marks them.",
            "iid",
            "dag",
            "qa/datasets.py",
            _sizes(MIXED_SIZES),
            functools.partial(mixed_datasets, regime),
            MIXED_SEEDS,
        )
        for regime, text in _MIXED_TEXT.items()
    },
    "known_targets_mixed_er": _entry(
        "known_targets_mixed_er",
        "Conditional linear Gaussian data in an observational environment and two settings that "
        "each cut two given targets from their causes, half of the variables categorical with 2 or "
        "3 categories, below a row that marks them.",
        "environments",
        "cpdag",
        "andrey.data.sample_mixed",
        _sizes(MIXED_SIZES),
        mixed_target_datasets,
        MIXED_SEEDS,
    ),
    "asia": Entry(
        DatasetInfo(
            "asia",
            "A linear SCM on the ASIA network's 8 variables and 8 arcs, standardized, with "
            "Gaussian or uniform noise.",
            "published_network",
            "iid",
            "dag",
            ("andrey.data.SCM",),
            None,
            data.dataset_info("asia").citation,
            {"gauss": {"noise": "gaussian"}, "lingam": {"noise": "uniform"}},
        ),
        asia_datasets,
    ),
    "sachs": Entry(data.dataset_info("sachs"), sachs_dataset),
    "unknown_target": _entry(
        "unknown_target",
        "UT-IGSP's regime: an observational environment and settings each with one given target "
        "and more it is not told; the true targets are recorded.",
        "environments",
        "cpdag",
        "benchmarks/ut_igsp_cpu.py",
        _by_id("unknown_target", UNKNOWN_TARGET_CELLS, lambda c: {"cell": c}),
        unknown_target_datasets,
    ),
    **{
        regime: _entry(
            regime,
            f"{text} published time-series regime.",
            "time_series",
            _SERIES_TRUTH[regime],
            "benchmarks/andrey_bench",
            {f"d{d}_n{n}": {"d": d, "n": n} for d, n in SERIES_SIZES[regime]},
            functools.partial(series_datasets, regime),
        )
        for regime, text in _SERIES_TEXT.items()
    },
    "longitudinal_lingam_paper": _entry(
        "longitudinal_lingam_paper",
        "Longitudinal LiNGAM's panel: units at a few time points each, shaped (n, m, d).",
        "panel",
        "coefficients",
        "benchmarks/andrey_bench/lingam_models.py",
        {f"d{d}_n{n}_m{m}": {"d": d, "n": n, "m": m} for d, n, m in PANEL_SIZES},
        panel_datasets,
    ),
    "var2_lagged": _entry(
        "var2_lagged",
        "A z-scored VAR(2) series with no same-step links; scored against its lagged edges.",
        "time_series",
        "lagged_edges",
        "andrey.data.SCM",
        {f"d{d}_n{n}": {"d": d, "n": n} for d, n in GRANGER_SIZES},
        granger_datasets,
    ),
    "rpcmci_paper": _entry(
        "rpcmci_paper",
        "Regime-PCMCI's two-variable models: two regimes in turn, each with its lagged links.",
        "time_series",
        "regimes",
        "benchmarks/rpcmci_agreement.py",
        {
            f"{key}_n{REGIME_SERIES_STEPS}": {"model": model, "n": REGIME_SERIES_STEPS}
            for key, model in REGIME_SERIES_MODELS.items()
        },
        regime_series_datasets,
    ),
}

#: Each dataset's id, the name joined to a configuration by an underscore, or the name alone for a
#: dataset without configurations, with its name and configuration.
IDS: dict[str, tuple[str, str | None]] = {
    (f"{name}_{config}" if config else name): (name, config)
    for name, entry in DATASETS.items()
    for config in (entry.info.configs or [None])
}
assert len(IDS) == sum(len(e.info.configs) or 1 for e in DATASETS.values()), "an id repeats"
assert not (set(IDS) & set(DATASETS)) - {n for n, e in DATASETS.items() if not e.info.configs}


def list_datasets() -> tuple[str, ...]:
    """Return the names :func:`load_dataset` accepts besides the ids of :data:`IDS`."""
    return tuple(DATASETS)


def dataset_info(name: str) -> DatasetInfo:
    """Return the info of a dataset name or id, its configurations included, without building
    any dataset."""
    return DATASETS[_resolve(name, None)[0]].info


def _resolve(name: str, config: str | None) -> tuple[str, str | None]:
    """Return the name and configuration of a name, or of an id when ``config`` is ``None``."""
    if name not in DATASETS and config is None and name in IDS:
        return IDS[name]
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose one of {list(DATASETS)} or an id")
    return name, config


def load_dataset(
    name: str, config: str | None = None, *, count: int | None = None, **params: Any
) -> tuple[Dataset, ...]:
    """Return the datasets of a configuration, built once per process.

    ``name`` is a dataset's name or id. Without ``config`` the parameters are the default
    configuration's, the first of :func:`dataset_info`'s ``configs``. ``params`` set or override
    them. ``count`` (at least 1) builds only the first ``count`` datasets, the same as the first
    ``count`` of a full load.
    """
    if count is not None and count < 1:
        raise ValueError(f"count must be at least 1, not {count}")
    name, config = _resolve(name, config)
    configs = DATASETS[name].info.configs
    if config is not None and config not in configs:
        raise ValueError(f"{name!r} has no configuration {config!r}; choose one of {list(configs)}")
    base = configs[config] if config is not None else next(iter(configs.values()), {})
    return _load(name, count, tuple(sorted({**base, **params}.items())))


@functools.cache
def _load(name: str, count: int | None, params: tuple[tuple[str, Any], ...]) -> tuple[Dataset, ...]:
    entry = DATASETS[name]
    built = entry.build(**dict(params), seeds=entry.seeds[:count])
    return tuple(dataclasses.replace(ds, info=entry.info) for ds in built)
