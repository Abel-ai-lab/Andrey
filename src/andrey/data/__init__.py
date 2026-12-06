"""Real and synthetic data for causal discovery.

:func:`load_dataset` returns a real dataset, or data simulated on a published network, with its
reference graph; it downloads the file on first use, checks its SHA-256, and caches it in
``ANDREY_DATA_DIR`` or ``~/.cache/andrey``. :func:`list_datasets` names them; ``"tuebingen"`` loads
the cause-effect pairs of Mooij et al. (2016) as :class:`CausePairs`. A structural causal
model built from a ``graph``, a ``functional`` form, and ``noise`` generates synthetic data with its
true graph:

>>> import andrey.data as data
>>> scm = data.SCM(graph=data.graphs.erdos_renyi(d=10, avg_degree=2),
...                functional=data.functional.linear(),
...                noise=data.noise.gaussian())
>>> ds = scm.sample(n=500, seed=0)
>>> ds.data.shape, ds.graph.kind
((500, 10), 'dag')

:func:`sample_discrete` generates category codes from a discrete Bayesian network with random
conditional probability tables, the data for the discrete tests and scores. :func:`sample_mixed`
generates categorical and continuous variables from a conditional linear Gaussian network, the data
for the mixed-data tests and scores. :meth:`SCM.do` and ``envs=`` on :meth:`SCM.sample`,
:func:`sample_discrete`, and :func:`sample_mixed` generate data under the hard and soft
interventions of :mod:`interventions`, which also gives the graph a method can identify from the
environments, the truth to score it against. ``missing=`` on :meth:`SCM.sample` and
:func:`sample_scm` generates missing values with a known missingness graph, from :mod:`missingness`.
:func:`sample_context_series` generates time series from several datasets with shared contexts, the
data for :func:`~andrey.jpcmciplus`. :func:`sample_contexts` generates data from multiple contexts
with hidden confounders, as in the simulations of the FCI-JCI paper, the data for
:func:`~andrey.fci_jci`. :func:`sample_regime_series` generates one time series whose
lagged links switch between regimes, with the regime of each time step and one graph per regime,
the data for :func:`~andrey.rpcmci`. ``measurements=`` on :meth:`SCM.sample` and
:func:`sample_scm` appends noisy measurement columns of chosen variables, from :mod:`measurement`.
:func:`sample_cpcm` generates data from a conditionally parametric causal model, each variable given
its parents in one family (Gaussian, Gumbel, exponential, Pareto, Poisson, Gamma, or negative
binomial), the data for :func:`~andrey.cpcm` and :func:`~andrey.cpcm_graph`.
:func:`~andrey.data.measurement.sample_measurement_model` generates hidden variables observed only
through indicators of their own, the data for :func:`~andrey.gin`.
:func:`sample_groups` generates groups that share one causal graph, each with its own weights, the
data for :func:`~andrey.multi_group_direct_lingam`.
:func:`sample_panel` generates observations of the same units at several time points, with
contemporaneous and lagged effects that change over time, the data for
:func:`~andrey.longitudinal_lingam`. ``latents=`` with a temporal ``functional`` hides series of a
time series, and
:func:`latent.window_links` gives the graph over the observed ones that :func:`~andrey.lpcmci`
identifies. ``autocorrelation=`` on :func:`functional.var` states each series' dependence on its
own last value and puts each lagged link at one lag, and ``latent_choice="random"`` hides any
series; :func:`functional.var` shows the two in the linear simulation of the LPCMCI paper.
"""

from __future__ import annotations

from . import (
    benchmarks,
    functional,
    graphs,
    interventions,
    latent,
    measurement,
    missingness,
    noise,
    qa,
    sortability,
    temporal,
)
from .contexts import ContextSeries, sample_context_series, sample_contexts
from .cpcm import sample_cpcm
from .dataset import CausalDataset, Measurements, Missingness, QAReport, SCMParams
from .discrete import sample_discrete
from .groups import GroupedDataset, sample_groups
from .measurement import sample_measurement_model
from .mixed import sample_mixed
from .panel import Panel, sample_panel
from .qa import FaithfulnessScreen
from .real import (
    CausePair,
    CausePairs,
    DatasetInfo,
    RealDataset,
    dataset_info,
    list_datasets,
    load_dataset,
)
from .regimes import RegimeSeries, sample_regime_series
from .scm import SCM, sample_scm

__all__ = [
    "SCM",
    "sample_scm",
    "sample_discrete",
    "sample_mixed",
    "sample_cpcm",
    "sample_context_series",
    "sample_contexts",
    "sample_measurement_model",
    "ContextSeries",
    "sample_regime_series",
    "RegimeSeries",
    "sample_groups",
    "GroupedDataset",
    "sample_panel",
    "Panel",
    "CausalDataset",
    "Missingness",
    "Measurements",
    "QAReport",
    "SCMParams",
    "FaithfulnessScreen",
    "RealDataset",
    "CausePair",
    "CausePairs",
    "DatasetInfo",
    "dataset_info",
    "list_datasets",
    "load_dataset",
    "graphs",
    "functional",
    "noise",
    "interventions",
    "missingness",
    "measurement",
    "latent",
    "sortability",
    "qa",
    "benchmarks",
    "temporal",
]
