"""Andrey -- accelerated, accurate, agentic causal discovery.

Install ``andrey-core``; the import name is ``andrey``. Quick start, with ``data`` a pandas
DataFrame or a NumPy array of one row per sample and one column per variable::

    import andrey

    out = andrey.pc(data)  # a StructureOutput; the graph is out.structure
    print(out)

Algorithms (``andrey.ges``, ``andrey.fci``, ...) return a ``StructureOutput`` wrapping a first-class
``Structure`` (``GraphStructure`` or ``TemporalStructure``): ``multi_group_direct_lingam`` returns
one per group; ``rpcmci`` returns a ``RegimeOutput`` with one per regime. Public types
(``andrey.GraphStructure``) are re-exported here alongside ``andrey.core.*``.

For a coding agent, the command line carries the same methods: ``andrey --skill`` prints the guide
to save as its ``SKILL.md``, and ``andrey --help --json`` prints every method's contract as JSON.
"""

from .api import (
    ages,
    anm,
    boss,
    boss_fci,
    bottom_up_parce_lingam,
    calm,
    cam,
    camuv,
    cdnod,
    cmb,
    cpcm,
    cpcm_graph,
    dagma,
    das,
    direct_lingam,
    dynotears,
    exact_search,
    fast_iamb,
    fci,
    fci_jci,
    fges,
    ges,
    gfci,
    gies,
    gin,
    gnies,
    granger,
    grasp,
    grasp_fci,
    gs,
    hc,
    hiton_mb,
    hiton_pc,
    iamb,
    ica_lingam,
    icp,
    igsp,
    inter_iamb,
    jpcmciplus,
    ld3,
    ldecc,
    ldp,
    lges,
    local_isa_ling,
    local_optimal_adjustment,
    loci,
    locpc_cde,
    longitudinal_lingam,
    lpcmci,
    mb_by_mb,
    mmb_by_mmb,
    mmhc,
    mmmb,
    mmpc,
    multi_group_direct_lingam,
    nogam,
    notears,
    pc,
    pcmb,
    pcmci,
    pcmciplus,
    pnl,
    rcd,
    resit,
    rpcmci,
    rsmax2,
    score_matching,
    skewd,
    skewd_mv,
    tabu,
    ut_igsp,
    varma_lingam,
    xges,
    y_structures,
)
from .core import (
    GraphStructure,
    RegimeOutput,
    Structure,
    StructureOutput,
    SummaryGraph,
    TemporalStructure,
)
from .core.backend import config, describe
from .core.knowledge import Knowledge
from .core.seeding import seed_all
from .core.warning_policy import (
    AndreyWarning,
    BackendFallbackWarning,
    BoundaryWarning,
    DataTypeWarning,
    DeprecatedArgumentWarning,
    ExperimentalWarning,
    KnowledgeWarning,
    PerformanceWarning,
    SampleSizeWarning,
    SearchLimitWarning,
)
from .markov import MarkovCheckOutput, markov_check
from .resample import BootstrapOutput, bootstrap

__version__ = "0.21.0"

__all__ = [
    "__version__",
    "Structure",
    "GraphStructure",
    "TemporalStructure",
    "SummaryGraph",
    "StructureOutput",
    "RegimeOutput",
    # Background knowledge every search takes as knowledge=.
    "Knowledge",
    # Refit a method on resamples of the rows: edge frequencies and an averaged graph.
    "bootstrap",
    "BootstrapOutput",
    # Test the independences a DAG or CPDAG implies against data: p-values and a uniformity verdict.
    "markov_check",
    "MarkovCheckOutput",
    # Seeds random, NumPy's global generator, and torch for the caller's own draws.
    "seed_all",
    # Backend grammar: pick the backend + n_jobs, layered selection (see ANDREY_BACKEND).
    "config",
    "describe",
    # Warning categories: every warning Andrey raises is an AndreyWarning.
    "AndreyWarning",
    "BackendFallbackWarning",
    "BoundaryWarning",
    "DataTypeWarning",
    "DeprecatedArgumentWarning",
    "ExperimentalWarning",
    "KnowledgeWarning",
    "PerformanceWarning",
    "SearchLimitWarning",
    "SampleSizeWarning",
    # Algorithm facades - one uniform StructureOutput each.
    "pc",
    "fci",
    "gfci",
    "cdnod",
    "fci_jci",
    "icp",
    "y_structures",
    "ldp",
    "ld3",
    "ldecc",
    "local_optimal_adjustment",
    "locpc_cde",
    "iamb",
    "inter_iamb",
    "gs",
    "fast_iamb",
    "mmpc",
    "hiton_mb",
    "hiton_pc",
    "mmmb",
    "pcmb",
    "mb_by_mb",
    "cmb",
    "mmb_by_mmb",
    "ges",
    "fges",
    "ages",
    "gies",
    "gnies",
    "xges",
    "lges",
    "hc",
    "tabu",
    "exact_search",
    "calm",
    "notears",
    "dagma",
    "mmhc",
    "rsmax2",
    "boss",
    "grasp",
    "boss_fci",
    "grasp_fci",
    "igsp",
    "ut_igsp",
    "direct_lingam",
    "ica_lingam",
    "local_isa_ling",
    "cam",
    "resit",
    "cpcm_graph",
    "skewd_mv",
    "score_matching",
    "nogam",
    "das",
    # Latent-variable structure - observed indicators plus discovered latents in causal order.
    "gin",
    # Multi-output: one StructureOutput per group (shared order, per-group weights).
    "multi_group_direct_lingam",
    # Temporal family - one StructureOutput over a per-lag stack.
    "varma_lingam",
    "longitudinal_lingam",
    "pcmci",
    "pcmciplus",
    "jpcmciplus",
    "lpcmci",
    "rpcmci",
    "granger",
    "dynotears",
    # Pairwise direction tests.
    "anm",
    "pnl",
    "loci",
    "cpcm",
    "skewd",
    # Hidden common causes: a PAG over the observed variables.
    "rcd",
    "bottom_up_parce_lingam",
    "camuv",
]
