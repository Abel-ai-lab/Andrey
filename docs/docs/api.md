---
name: api
description: The Andrey public API reference, generated from the source docstrings.
meta:
  type: code
---

# API reference

The public API of Andrey - everything exported by `andrey`, `andrey.metrics`, and `andrey.viz`,
the dataset loaders and simulators of `andrey.data`, and the conditional-independence tests of
`andrey.core` - generated from the source docstrings.
`andrey.__version__` gives the installed version.

## Structure-learning methods

Every method has the same shape:

- **Data in.** The first argument, `data`, is a table: a pandas DataFrame, whose column names
  become the node labels, or a NumPy array with one row per sample and one column per variable.
  `jpcmciplus`, `longitudinal_lingam`, and `multi_group_direct_lingam` take a list of tables
  instead.
- **One call.** Each method is one function, such as `andrey.pc(data)`, with its settings as
  keyword arguments. `andrey run pc --data data.csv` runs it from the shell, with `--data` once per
  table for a method that takes a list ([Command-line interface](#command-line-interface)).
- **A result out.** Each call returns a {py:class}`~andrey.StructureOutput`, one per table for
  `multi_group_direct_lingam` and one per column of a list `target`: the graph in `out.structure`
  and, where the method gives them, a causal order in `out.ordering`, edge weights in
  `out.weighted_adjacency`, and run details such as the test, the score, and the seed in
  `out.metadata`. `rpcmci` returns a {py:class}`~andrey.RegimeOutput` instead: the regime of each
  time step in `out.regimes`, run details in `out.metadata`, and one such result per regime in
  `out.outputs[k]`.
- **Supported or experimental.** A [supported](#supported-methods) method is benchmarked against
  other packages and checked against known graphs before each release; an
  [experimental](#experimental-methods) one is not yet. `andrey list` prints each method's status.
- **Tests and scores.** A method that tests conditional independence takes `indep_test`, and one
  that scores graphs takes `score_func`. Left as `None`, each is picked from the column types, as
  described below; [Conditional-independence tests](#conditional-independence-tests) lists the
  tests.

% concept: env
`boss`, `boss_fci`, `cdnod`, `fci_jci`, `ges`, `gfci`, `gies`, `gnies`, `grasp`, `grasp_fci`, `hc`,
`icp`, `igsp`, `tabu`, and `ut_igsp` take `env`, each row's environment, and `gies`, `gnies`,
`icp`, `igsp`, and `ut_igsp` also take `targets`, the variables intervened on in each environment.
[Environments and interventions](guides/getting-started.md#environments-and-interventions) gives
the forms both take, how each method reads them, and how to pass each environment as its own table.

Every method checks its arguments first: a value of the wrong type raises `TypeError`, and a value
outside its range or not one of its choices raises `ValueError`, each with a message that names the
method, the argument, what it accepts, and the value, such as
`pc: alpha must be a number in (0, 1), got 1.5`. `andrey --help --json` lists each
argument's type, range, and choices. Where `indep_test` takes the shipped tests, it also takes the
ones you register with `register_indep_test`.

Every method checks its data before the fit: a numeric `(n_samples, n_variables)` matrix with at
least 2 rows, no infinity, no constant column, and, for a DataFrame, column names that differ as
text. A `NaN` is a missing value, which only the methods that delete rows per test accept (see
below). Each column name becomes its node's label as text, `str(name)`, so columns named
`1` and `"1"` would share the label `"1"`, and the `ValueError` names it with both positions.
Where an argument names columns, as `Knowledge` and `categorical` do, a string is a label and an
integer is a 0-based position: the column named `1` is `"1"`, and `1` is the second column.
A constant column holds no information about the other variables, so one `ValueError` names every
constant column and asks you to drop them; resampling or subsetting rows can make a column
constant. `direct_lingam`, `ica_lingam`, and `multi_group_direct_lingam` also need at least
`n_variables + 1` rows in each dataset, the fewest with which their pruning step can estimate the
edge weights. That pruning step, an adaptive Lasso in `direct_lingam`, `ica_lingam`,
`multi_group_direct_lingam`, `varma_lingam`, `longitudinal_lingam`, and `bottom_up_parce_lingam`,
picks the edges by BIC over the whole Lasso path, so for a given causal order it keeps the same
edges in any unit of the data. A step that would read the units only through a numerical shortcut,
such as a least-squares rank cutoff, the linear combination that `gin` tests, or the VARMA fit of
`varma_lingam`, runs on columns brought to unit scale, with its results mapped back to the data's
units. Rescaling each column by its own positive factor changes the graph of no method but
{{ reads_units_names }}, whose published algorithms read the units, as their pages describe. The
causal order of `ica_lingam`, for example, reads the magnitudes of its unmixing matrix.
The categorical settings, `indep_test="chisq"` or `"gsq"` and `score_func="bdeu"` or
`"discrete_bic"`, read text, boolean, and `category` columns as categories and need whole numbers in
a column of numbers, each distinct value of a column one category. Every method that takes
`indep_test` or `score_func` defaults it to `None`, which picks from the column types you declare,
with `categorical` or a DataFrame's `category`, `bool`, or text columns: `"gsq"` and `"bdeu"` when
every column is categorical, `"cond_gauss"` when some are, and otherwise `"fisherz"` and the
linear-Gaussian BIC, `"bic"`; the result's `metadata["indep_test"]` and `metadata["score_func"]`
name the test and the score the fit used. Values never decide: a column of a few whole numbers reads
as numbers, with a `DataTypeWarning` that it may hold category codes, from every method that reads
columns as numbers, as [Data types](guides/getting-started.md#data-types) describes. The mixed-data
settings, `indep_test="degen_gauss"` or `"cond_gauss"` and `score_func="degen_gauss"` or
`"cond_gauss"`, read the categorical columns that `categorical` lists, or a DataFrame's `category`,
`bool`, and text columns, and never a column by its values; a categorical column of numbers needs
whole numbers. A test or score for continuous data, such as `"fisherz"` or `"bic"`, raises a
`ValueError` on a column declared categorical, by `categorical` or by its type. Methods that score
with BIC also reject a column that repeats another up to scale and shift or, given more rows than
columns, is a linear function of other columns. Copies of one variable cannot be told apart, so one
`ValueError` names every group of copies, such as `x2` and `x7` repeating `x1`, and asks you to keep
one column per group and read its edges as the group's; no option drops or merges the copies for
you. Every method that takes `indep_test`, with a partial-correlation test, `"fisherz"` or
`"student_t"`, rejects copies the same way before any test runs, and so do `icp` and `dynotears`.
The local methods, which compute only the rows of the correlation matrix their search reads
(`ANDREY_LAZY_CORRELATION`), reject copies that a computed row shows, when the search reads it;
copies among columns whose rows are never computed do not raise.
`pcmci`, `pcmciplus`, and `lpcmci` with those tests also reject a series that repeats another up to
`2 * tau_max` steps back and name its lagged value, such as `'a' at lag 1 repeats 'd'`. `cam`,
`resit`, `score_matching`, `nogam`, `das`, and `camuv` reject copies the same way, and a column of
fewer than 3 distinct values, such as a binary one, on which no smooth term can be fit; `resit`,
`score_matching`, `nogam`, and `camuv` also need at least twice as many rows as columns (`das`
twice as many as `max_parents + 1`), and `camuv` rejects a column that is a linear function of
other columns, such as a total, as the BIC methods do.
Other data raises a `ValueError` that names the argument and, for a bad cell, its row and column. A
single column gives a one-node graph.

% concept: missing
`pc`, `fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`,
`hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`, `y_structures`, `ldp`, `ld3`, `ldecc`,
`local_optimal_adjustment`, `locpc_cde`, `pcmci`, `pcmciplus`, and `lpcmci` accept missing values, a
`NaN` cell, pandas' `NA`, or an empty, `NA`, or `N/A` field of a CSV file: each
conditional-independence test reads only the rows where all of its variables are observed (test-wise
deletion), as do the pair tests `anm`, `pnl`, `loci`, and `skewd`, which read the rows where both
columns are observed; `metadata["rows_tested"]` gives the fewest (`min`) and the median rows a test
read. Test-wise deletion is valid when values are missing completely at random, which means that
whether a value is missing depends on no value in the data; the rows a test reads are then a random
sample of all rows, and otherwise they are a selected sample that more rows do not correct. Their
argument `missing` names the handling: `"testwise"` is test-wise deletion, and `None`, the default,
picks `"testwise"` and logs one notice per process naming it; `metadata["missing"]` records the one
a fit used. In the conditional-independence searches, a test with fewer rows than it needs, or with
zero degrees of freedom left, is not tested: it never separates a pair and never confirms a link;
the pair methods instead raise `ValueError` when fewer than 2 rows observe both columns.
`metadata["p_one_tests"]`, present when it is not zero, counts the tests that returned a p-value of
1. `metadata["not_tested"]` counts the conditioning sets not tested, including those the search
skipped because no row can test them, `metadata["undecided_pairs"]` lists the pairs no tested query
could decide, which the graph leaves out and no orientation reads, and
`metadata["never_observed_together"]` the pairs of columns no row observes together. In PC, FCI,
CD-NOD, FCI-JCI, the Markov-blanket searches, MB-by-MB, CMB, MMB-by-MMB, LDECC, LOAD, LocPC-CDE,
PCMCI, PCMCI+, and LPCMCI, `metadata["possibly_separable"]` lists the edges drawn although a
conditioning set that could not be tested might have separated their pair. With
`possibly_separable="ambiguous"`, FCI, FCI-JCI, and PCMCI+ read no triple with such a side as a
collider or a non-collider; PC, CD-NOD, and the Markov-blanket searches' CPDAG so read a side when
one of its untested conditioning sets lies within the other nodes adjacent to an end or undecided
with it, and orient through the others as before. LPCMCI lists such links but does not read them.
The notice gives the number of those pairs and edges, not of the sets. `pc` also takes
`missing="mvpc"`: Missing-Value PC (Tu et al., 2019) finds the parents of each missingness indicator
and tests again the edges they could have kept; `metadata["corrected_edges"]["rows_tested"]` gives
the fewest and the median rows such a test read, and `metadata["corrected_edges"]["p_one_tests"]`,
present when it is not zero, counts those that returned a p-value of 1. `ges`, `xges`, `hc`, `tabu`,
`exact_search`, `boss`, `grasp`, `notears`, `dagma`, and `calm`, whose fits read only the data's
covariance, refuse missing values under `None` and take `missing="em"`: structural EM runs the
search on the expected covariance of the data in rounds, refitting a linear-Gaussian model of each
graph it returns, with 5 parameter-only EM steps on that graph before the next search (Friedman's
alternating scheme). `metadata["em"]` records the rounds, the observed-data log-likelihood after
each, and whether each changed the graph; a fit whose last round changed it logs a warning. A row
that observes no value is dropped first, and `metadata["em"]` records how many (`rows_dropped`) and
the fewest rows that observe both columns of a pair (`min_shared_rows`); two columns that share no
observed row raise a `ValueError`. It takes `score_func="bic"` only and no `env`, and it assumes
values missing completely at random or at random given observed values. `missing="mvpc"` is
supported, and so is `missing="em"` in every method that takes it: in the [missing-data
comparison](https://github.com/Abel-ai-lab/Andrey/blob/main/benchmarks/comparisons/missing-data.md),
none was less accurate than its reference in a setting that repeated on fresh datasets. For `ges`,
`boss`, and `grasp` the reference estimates one covariance by EM before its search, a simpler method
than structural EM, and the comparison is at `ebic_gamma=0.0`, up to 50 variables, at two settings
of the sample size the reference's score counts. The reference of `xges`, `exact_search`, and
`dagma` is the same search as the M-step of MissDAG's EM (Gao et al., 2022). `calm` has no
reference, as its search is too slow to run inside another structural EM loop; it was judged against
the empty graph and its fit on the complete data. In the benchmark of `ges`, `hc`, `tabu`, `boss`,
`grasp`, and `notears` the last round still changed the graph in 2 to 6% of the fits, and in 20% of
`grasp`'s, most often with 50 variables and 100 rows. An unlisted value raises a `ValueError` naming
the accepted values. A column with no observed value, or a constant one over its observed values,
raises a `ValueError` before the fit. A test needs, where its variables are observed, `|S| + 4` rows
for `"fisherz"` and `"normal_scores"`, `|S| + 3` for `"student_t"` and `"cond_gauss"`, 4 for `"gcm"`
and for `"wgcm"` with `variant="fix"`, 17 for `"wgcm"`'s default `variant="est"`, 12 for `"pcm"`,
and 2 for most other tests; a test with fewer is not tested. With a partial-correlation test
(`"fisherz"`, `"student_t"`, or `"normal_scores"`), the `"total_conditioning"` blanket learner needs
`d + 2` rows with every variable observed and raises before the fit without them, unless `max_depth`
is below `d - 2` or there is one column, where it runs no such test. `cdnod` and `fci_jci` need a
complete `env`. Every other method raises a `ValueError` that names it and says what to do instead,
as the [Missing values](guides/missing-values.md) guide describes; each method's Notes say why.

% concept: n_em_iterations
`ges`, `xges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp`, `notears`, `dagma`, and `calm` take
`n_em_iterations`, the number of rounds `missing="em"` runs on data with missing values, each with
one search. The default, 10, is the number Gao et al. (2022) run. If the last round changed the
graph, the fit logs a warning naming the argument: more rounds let some fits settle while others
keep changing graphs, and each round adds time. Values other than 10 are not benchmarked yet. On
complete data or without `missing="em"` it changes nothing.

% concept: indep_test
`pc`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`,
`mmhc`, `rsmax2`, `igsp`, `ut_igsp`, `y_structures`, `ldp`, `ld3`, `ldecc`,
`local_optimal_adjustment`, `locpc_cde`, `pcmci`, `pcmciplus`, and `lpcmci` take the same
`indep_test` choices: `"fisherz"`, `"student_t"`, and `"normal_scores"` for continuous data,
`"chisq"` and `"gsq"` for categorical data, `"degen_gauss"` and `"cond_gauss"` for mixed data, and
the nonlinear tests `"kci"`, `"rcot"`, `"cmiknn"`, `"gpdc"`, `"gcm"`, `"wgcm"`, and `"pcm"`
([Conditional-independence tests](#conditional-independence-tests)). `None`, the default, picks from
the declared column types, `"fisherz"` for continuous data. `jpcmciplus` takes the continuous and
nonlinear tests, as its dummies enter a test as numeric columns. `skewd_mv` takes them without
`"normal_scores"`, as its likelihood stage reads the values, and its default is `"kci"`. `rpcmci`
takes `"student_t"`, its default, and `"fisherz"`, as its regime step fits linear models. `pcmci`,
`pcmciplus`, `jpcmciplus`, `lpcmci`, and `rpcmci` run each test on the lagged values of the series,
and order the candidate conditions by the test's statistic, as tigramite does: the partial
correlation, the chi-square statistic, the likelihood ratio, CMIknn's conditional mutual information
estimate, or GPDC's distance correlation. A registered test reporting only p-values is ordered by
p-value, smallest first.

% concept: degrees_of_freedom
`pc`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`,
`mmhc`, `rsmax2`, `igsp`, `ut_igsp`, `y_structures`, `ldp`, `ld3`, `ldecc`,
`local_optimal_adjustment`, `locpc_cde`, `pcmci`, `pcmciplus`, and `lpcmci` take
`degrees_of_freedom`, the degrees of freedom of the categorical tests, `"chisq"` and `"gsq"`:
`"mean"`, the default, is the mean of the statistic when `y` is shuffled within each configuration
of the conditioning set, and `"nonempty"` is `(r_x - 1) * (r_y - 1)` per configuration over the
values of `x` and `y` present in it, excluding the table's empty rows and columns (Spirtes, Glymour
and Scheines 1993). The two differ only on sparse tables. There `"mean"` favors a level near the
nominal one: over 35,808 true independences of random discrete networks, a test at 0.05 rejected
4.9% (`"chisq"`) and 3.8% (`"gsq"`). With `"gsq"` it gives up time, a sum of hypergeometric terms
per cell, and rejects below the nominal rate in the sparsest tables (0.8% at 3,125 cells).
`"nonempty"` favors the degrees of freedom of Spirtes, Glymour and Scheines, read from the table
alone; it gives up the level: 11.1% and 21.7% of the same true independences were rejected. Their
time and power were not compared. `pcmb` and `mmmb` default to `"nonempty"`, the test their papers
run. Only `"chisq"` and `"gsq"` read it, so passing `degrees_of_freedom` with another test raises a
`ValueError`.

% concept: knowledge
`pc`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`,
`locpc_cde`, `ges`, `fges`, `gies`, `gnies`, `xges`, `hc`, `tabu`, `mmhc`, `rsmax2`, `boss`,
`grasp`, `igsp`, `ut_igsp`, `exact_search`, `calm`, `notears`, `dagma`, `cam`, `resit`,
`score_matching`, `nogam`, `das`, `direct_lingam`, `ica_lingam`, `multi_group_direct_lingam`,
`varma_lingam`,
`longitudinal_lingam`, `pcmci`, `pcmciplus`, `jpcmciplus`, `lpcmci`, `granger`, `dynotears`, `rcd`,
`bottom_up_parce_lingam`, and `camuv` take `knowledge`, a {py:class}`~andrey.Knowledge` of required
and forbidden edges, the pairs allowed to be adjacent, and temporal tiers; each method's `knowledge`
parameter says how it honors them. Every required edge is in the result, whatever its weight, test,
or score says. For the time-series methods, an edge `(cause, effect, lag)` is the link from `cause`
at time `t - lag` to `effect` at time `t`. Three more parts state causal paths and hidden common
causes: `required_paths` and `forbidden_paths` list the pairs `(cause, effect)` with and without a
directed path from `cause` to `effect`, and `confounded` the pairs with a hidden common cause. `pc`,
`cdnod`, `ges`, `xges`, `hc`, `tabu`, `mmhc`, `rsmax2`, `boss`, `grasp`, `exact_search`, and `iamb`,
`inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, and `pcmb` with
`structure="cpdag"` and no `target` honor `required_paths` and `forbidden_paths`: the result is the
MPDAG of the DAGs of the class found that meet them (Fang et al. 2025), and
`metadata["ancestor_clauses"]` lists the claims no MPDAG can show. `fci`, `fci_jci`, `gfci`,
`boss_fci`, `grasp_fci`, and `lpcmci` honor all three: on a pair the tests keep, a required path
makes the edge `a -> b` and a forbidden path puts an arrowhead at the cause, before Zhang's rules
(Richardson and Spirtes 2002; Zhang 2008), and no test removes a `confounded` pair. These marks and
checks assume no selection bias. `lpcmci` takes each claim with its lag. `direct_lingam` and
`multi_group_direct_lingam` honor `required_paths` and `forbidden_paths` as the order search's prior
knowledge (Shimizu et al. 2011, Section 3.4).

These parts are supported wherever [true claims measured no
worse](https://github.com/Abel-ai-lab/Andrey/blob/main/benchmarks/comparisons/knowledge-paths.md)
than the same fit without them and than a reference package given the same knowledge: in every
supported method that honors them except `gs`, `fast_iamb`, `hiton_pc`, `hiton_mb`, `mmmb`, and
`pcmb`, which that measurement did not cover. `tabu` supports `required_paths`, and `iamb`,
`inter_iamb`, and `mmpc` support `forbidden_paths`, each with a difference. With the plain BIC
(`ebic_gamma=0`), `tabu` can end at a lower-scoring graph with more errors where ties between
equally scoring moves break another way, and over many datasets the default order-free ties are as
accurate. The blanket methods return a graph with no consistent extension more often than `pc` on
larger graphs: a claim there acts only on an edge, so the class the claims define can move farther
than the graph does, though the graph itself moves toward it. `mmhc` and `rsmax2` support both parts
with one difference: with the plain BIC (`ebic_gamma=0`) and most true edges given as required, a
few more false edges can stay than in a reference package's fit; with the default score no such
difference was measured. The [0.20.0 release
card](https://andrey.abel.ai/docs/benchmarks/0.20.0.html) has the comparisons. Both parts are
experimental in those six and in an experimental method. An experimental part warns with
{py:class}`~andrey.ExperimentalWarning`, and its meaning may change without deprecation. A CPDAG
method reads the claims on the graph it found, so where that graph is wrong, a true claim can direct
an edge the wrong way, and a required path cannot restore an edge the search left out. A path claim
says less than an edge and so directs less: when you know the edge itself, state it as `required`.

Knowledge that no graph meets, such as required paths that form a cycle with the required edges,
raises `ValueError` before the search. A claim the rest of the knowledge allows can still be one the
graph a fit finds does not meet: the tests remove an edge on the only path a required path needs, or
the class found has no DAG without a path a forbidden path denies. The fit then keeps its graph,
drops each such claim, warns once with `KnowledgeWarning`, naming the claims, and lists them in
`metadata["unmet_knowledge"]`, each `[part, a, b]`, or `[part, a, b, lag]` for `lpcmci`; the list is
empty when every claim is met. A CPDAG method takes the claims in order, `required_paths` and then
`forbidden_paths`, each by column position, and keeps a claim when some DAG of the class meets it
together with those kept before it. A PAG method drops a required path that `forbidden` or the tiers
deny on an adjacent pair before the rules, and then each claim the final PAG does not meet. A method
given a part it does not honor raises `NotImplementedError`, naming the methods that honor it, and
so do `iamb`, `inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, and `pcmb`
given the paths with a `target` or an undirected `structure`.

A search that directs edges by tests (`pc`, `cdnod`, `iamb`, `inter_iamb`, `gs`, `fast_iamb`,
`mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`) can return a CPDAG with no consistent extension when
its tests contradict each other on finite data. Such a graph stands for no DAG, and no published
result says how a path claim restricts it. A claim then acts on one edge: in any DAG that joins `a`
and `b` by an edge, `a` causes `b` exactly when the edge is `a -> b` (Fang and He 2020; Fang et al.
2025). A claim on a pair joined by an undirected edge directs it, `a -> b` for a required path and
`b -> a` for a forbidden one, and Meek's rules follow (Meek 1995). A claim is dropped, and listed in
`metadata["unmet_knowledge"]`, when its pair is not adjacent, when its edge is directed the other
way, and when it conflicts with other claims: claims that ask for both directions of one edge, and
claims whose edges would lie on a directed cycle with the graph's directed edges and the edges the
other claims ask for, are all dropped. The claims left are applied together, so neither their order
nor the column order changes the result. `metadata["edge_claims"]` lists the claims applied to an
edge this way, each `[part, a, b]`, and is empty when the graph has a consistent extension. The
result is not guaranteed to stand for a DAG, as the graph found did not. The score-based and
permutation searches return the CPDAG of a DAG, which always has a consistent extension. [Background
knowledge](guides/getting-started.md#background-knowledge) shows them in use.

% concept: tau_max
`pcmci`, `pcmciplus`, `jpcmciplus`, `lpcmci`, `rpcmci`, `granger`, `longitudinal_lingam`, and
`dynotears` take `tau_max`, the largest lag, at least 1, with a default of 1; for
`longitudinal_lingam` a lag counts time points of the panel. VARMA-LiNGAM takes the ARMA order,
`order=(p, q)`, instead.

% concept: measure
`direct_lingam`, `multi_group_direct_lingam`, `varma_lingam`, and `longitudinal_lingam` run
DirectLiNGAM's order search and take `measure`, how it picks the most exogenous variable at each
step, by an approximation of the pairwise likelihood ratios of Hyvarinen and Smith (2013).
`"pwling"`, the default, uses the entropies of each variable and of each regression residual.
`"tanh"` uses a correlation of the standardized pair through `tanh`, which suits sparse noise such
as Laplace, and `"skew"` one through the square after a sign correction, which suits skewed noise;
they cost less, and the `measure` entry of `direct_lingam` gives where each fails.

% concept: confounded_index
`fci_jci`, `gfci`, `boss_fci`, and `grasp_fci` take `confounded_index`, whether a hidden variable
may cause both the environment index and a data variable; `gfci`, `boss_fci`, and `grasp_fci` read
it only with `env`. `True`, the default (Mooij, Magliacane, and Claassen 2020's FCI-JCI1), leaves
the index end of an edge a circle until a rule orients it. `False` assumes the environment is set
from outside, as in a randomized experiment (FCI-JCI123), so every edge the index keeps points out
of it. `False` favors finding which variables the environments act on directly, when they are
assigned from outside; it gives up correct marks at the index when a hidden variable drives both the
environment and a variable, where it reports the environment as a cause of that variable. `True`
favors correct marks at the index when a hidden variable may drive both; it gives up the direct
targets of randomized environments, whose edges it leaves partly undetermined. The graph over the
data variables is the same or nearly so.

% concept: fdr_method
`pcmci`, `pcmciplus`, `jpcmciplus`, `rpcmci`, and `granger` take `fdr_method`, tigramite's name for
correcting lagged links' p-values for the number tested. `"fdr_bh"`, the default, replaces them with
their Benjamini-Hochberg adjusted values over all the lagged links together, which holds the false
discovery rate at or below the level when the tests are independent or positively dependent.
`"none"` keeps each p-value as tested, so about `alpha` of the absent links appear as links. `pcmci`
and `granger` keep a link when its adjusted p-value is at most `alpha`, and so does `rpcmci` in each
regime, whose default is `"none"`, as in its paper's experiments; `pcmciplus` and `jpcmciplus`
decide their links in the skeleton phase and report the adjusted values in `metadata["p_values"]`
without changing them. LPCMCI takes none, as tigramite's LPCMCI does not.

% concept: max_depth
`pc`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`,
`mmhc`, `rsmax2`, `ldecc`, `locpc_cde`, `pcmci`, `pcmciplus`, `jpcmciplus`, `rcd`, and `camuv` take
`max_depth`, the maximum conditioning-set size of their conditional-independence tests; `None`, the
default, sets no cap, except in `hiton_pc` and `hiton_mb`, whose default 3 is the cap of their
paper's Markov-blanket experiments; a spouse test of `hiton_mb`, `mmmb`, and `pcmb` conditions on
the common child as well. `mb_by_mb` and `mmb_by_mmb` also take `local_max_depth`, a cap on their
local structures' tests alone: 5 by default for `mb_by_mb`, the cap of its paper's runs, and 10 for
`mmb_by_mmb`, the cap of its authors' code. `mmhc` and `rsmax2` cap their restrict phase and
`pcmci`, `pcmciplus`, and `jpcmciplus` their PC1 step; the blankets of `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mb_by_mb`, and `mmb_by_mmb` stop growing at the cap, and the blanket of `ldecc` at
`max_depth + 1` members, except under the `total_conditioning` blanket, which conditions every test
on all the other variables and so, under a smaller cap, keeps every variable in the blanket. `rcd`'s
cap is the most variables it regresses out together, and `camuv`'s the most variables a sink test
adds together as a variable's candidate parents, each with a default of 2, its paper's setting.

% concept: max_p_global
`lpcmci`, `pcmciplus`, and `jpcmciplus` take `max_p_global`, tigramite's name for the most
conditions a test takes beyond the default conditions, the parents of both ends, which every test
includes. `lpcmci` caps all of its removal phases with it. `pcmciplus` and `jpcmciplus` split their
caps by phase: `max_depth` caps the lagged phase, whose sets hold no default conditions, and
`max_p_global` caps the same-step skeleton and collider phases, whose sets add the lagged parents of
both ends.

% concept: structure
`iamb`, `inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, and `pcmb` take
`structure`, the graph they return without a `target`. `"cpdag"` is the CPDAG of the Grow-Shrink
structure learner (Margaritis 2003): the skeleton, with each unshielded triple tested for a collider
and Meek's rules applied. `"skeleton"` is the same adjacencies, undirected. `iamb`, `inter_iamb`,
`gs`, `fast_iamb`, `hiton_mb`, `mmmb`, and `pcmb` default to `"cpdag"` and also take `"moral"`, the
moral graph, each variable joined to its Markov blanket, a child's other parents included. `mmpc`
and `hiton_pc` default to `"skeleton"`, the graph their sets give; their parents-and-children sets
hold no child's other parents, so they have no moral graph. These are the defaults of the
corresponding learners of the R package bnlearn. With a `target`, each returns that variable's set,
whatever `structure` is.

% concept: collider_rule
`pc`, `cdnod`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, and `fci_jci` take `collider_rule`, which
decides whether the middle node of an unshielded triple `x - z - y` is a collider. `"sepsets"` reads
the separating set that removed the edge `x - y`; it orients the most edges, with the most false
arrowheads. `"conservative"` (Ramsey, Zhang, and Spirtes 2006) and `"majority"` (Colombo and
Maathuis 2014) test `x` and `y` again given every subset of either one's neighbors and, if at least
one subset separates them, make `z` a collider when none, or fewer than half, of the separating
subsets contain it. `"conservative"` gives the fewest false arrowheads and leaves more edges
undirected; `"majority"` lies between the two, with far fewer false arrowheads than `"sepsets"`. A
triple the vote cannot decide is ambiguous: no rule orients through it, and
`metadata["ambiguous_triples"]` lists it. Each method's Notes give every outcome. The default is
`"majority"` in `pc` and `fci`, where the rules were compared on simulated data, and `"sepsets"` in
`cdnod`, `gfci`, `boss_fci`, `grasp_fci`, and `fci_jci`, until the rules are compared in them.
`pcmciplus` and `jpcmciplus` take the same three rules for their same-step colliders, with
`"majority"` as their default, as in tigramite, since their orientations do not depend on the order
of the variables.

% concept: edge_removal
`gfci`, `boss_fci`, and `grasp_fci` take `edge_removal`: which edges of the score search's CPDAG
their tests may remove. `"all"`, the default, tests every edge. `"triangles"` tests only the edges
in a triangle of the CPDAG, whose ends share a neighbor in it, as Section 5 of Ogarrio, Spirtes, and
Ramsey (2016) does to save time; an edge in no triangle stays in the PAG and still conditions the
tests of the other pairs. `gfci` applies it to its adjacency search and its possible-d-separation
step, and `boss_fci` and `grasp_fci`, which run no possible-d-separation step, to their adjacency
search. The triangles come from the CPDAG, so the option adds no dependence on the column order. On
finite samples it keeps both the true edges in no triangle that a test would remove and the false
ones the score search adds: it helps with a strict penalty and alpha on dense graphs and hurts at
the defaults on sparse graphs. It did not shorten the fit in our runs. Each method's Notes give the
details.

% concept: max_parents
`ges`, `fges`, `gies`, `gnies`, `xges`, `hc`, `tabu`, `exact_search`, `boss`, `grasp`, `mmhc`,
`rsmax2`, `gfci`, `boss_fci`, `grasp_fci`, `cam`, `das`, and `icp` take `max_parents`, a cap on
every node's parents: no DAG the returned graph represents gives a node more than that many parents.
`None`, the default, sets no cap, except in `das`, whose default is its paper's 20. `ges`, `fges`,
`gies`, `gnies`, `xges`, `hc`, `tabu`, and the score phase of `mmhc` and `rsmax2` take no move past
the cap, `boss` and `grasp` grow no parent set past it, `exact_search` scores only the parent sets
within it, `cam`'s order search adds no edge past it, and `das`'s edge screen keeps no candidate
past it. `icp` tests only the sets of at most that many variables, and its guarantee then needs the
target to have no more parents. `gfci`, `boss_fci`, and `grasp_fci` cap their GES, BOSS, or GRaSP
phase; the PAG their tests then orient can put more arrowheads at a node.

% concept: seed
`pc`, `fci`, `gfci`, `boss_fci`, `grasp_fci`, `cdnod`, `fci_jci`, `iamb`, `inter_iamb`, `gs`,
`fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`, `cmb`, `mmb_by_mmb`,
`mmhc`, `rsmax2`, `y_structures`, `ldp`, `ld3`, `ldecc`, `local_optimal_adjustment`, `locpc_cde`,
`pcmci`, `pcmciplus`, `jpcmciplus`, `lpcmci`, `rpcmci`, `boss`, `grasp`, `igsp`, `ut_igsp`, `hc`,
`tabu`, `calm`, `ica_lingam`, `cpcm`, `cpcm_graph`, `skewd`, and `skewd_mv` take `seed`, a whole
number from 0 to 2**32 - 1 that fixes their random draws. `None`, the default, uses the configured
seed, `ANDREY_SEED` or 0 when unset, so a call repeats exactly. Apart from `boss_fci` and
`grasp_fci`, whose BOSS or GRaSP phase visits the variables in a random order on every fit, the
methods that test independence draw random numbers only under `indep_test="rcot"`, `"cmiknn"`,
`"gpdc"`, `"gcm"`, `"wgcm"`, or `"pcm"`, `pc` also with `missing="mvpc"` on data with missing
values, `igsp` and `ut_igsp` also with `n_starts` above 1, `hc` and `tabu` only with `n_starts`
above 1, and `cpcm` and `cpcm_graph` only for a column under `family="poisson"` or
`"negative_binomial"`; `skewd` and `skewd_mv` draw in every fit, in their Bayesian optimization and,
under `optimizer="cmaes"`, CMA-ES, whatever test PC runs, and `rpcmci` draws the first regime
weights of every start. Otherwise `seed` changes nothing, and `metadata["seed"]` is not set. A call
that gives `seed` does not depend on `ANDREY_SEED`. Every other method is deterministic and takes no
seed.

% concept: n_starts
`boss`, `grasp`, `boss_fci`, `grasp_fci`, `igsp`, `ut_igsp`, `hc`, `tabu`, and `rpcmci` take
`n_starts`, the number of searches a fit runs: the first from the start the method describes, each
later one from a start drawn from `seed` and the search's index. `boss`, `grasp`, `boss_fci`, and
`grasp_fci` start it from a random order, `igsp` and `ut_igsp` from a minimum-degree order with its
ties drawn from `seed`, and `hc` and `tabu` from the best DAG so far after `n_perturbations` random
edge changes. The fit returns the best-scoring search; a later one replaces an earlier one only when
it scores better by more than `1e-6` (for `igsp`, fewer edges, then fewer I-contradicting edges; for
`ut_igsp`, a lower count of edges and targets), and `boss_fci` and `grasp_fci` run their tests on
the best search's CPDAG. `igsp` and `ut_igsp` run 10 by default. On one set of simulated datasets in
`igsp`'s papers' settings, at `alpha=1e-3`, 10 searches and 5 had a lower SHD than one in 21 and 19
of 87 groups and were worse in none, and tied with each other in every group; for `ut_igsp`, on 15
groups of simulated datasets, 12 of them in its paper's setting, 10 searches had fewer SHD errors
than 5 in 4 groups, 2 of them in that setting, and more in none. On dense graphs one `grasp` search
can stop at a much worse order: with 50 variables, mean degree 4, and 500 rows at the standard BIC,
its mean SHD over 40 datasets was 29.6 with one start, 18.8 with `n_starts=4`, and 16.3 with
`n_starts=8`, at median fits of 1.3, 5.1, and 10.4 s, while at mean degree 2 one start was enough.
Each search builds fresh caches and drops its predecessor's, so more starts take more time but
little more memory. `rpcmci` draws every start's regime weights from `seed` and the start's index
and returns the start with the lowest objective, 50 by default, as in its paper's experiments. `1`,
the default for the others, runs one search.

% concept: n_perturbations
`hc` and `tabu` take `n_perturbations`, the number of random edge additions, removals, or
reversals made to the best DAG so far before each search after the first. Each change keeps the
knowledge, `max_parents`, the rule of the mixed-data scores, and acyclicity. `None`, the default,
uses the number of variables; with one start it changes nothing. With `n_starts` above 1,
`metadata["n_perturbations"]` records the number used.

% concept: n_jobs
No method takes the number of workers or the device as an argument. Set them for every call in a
block with `andrey.config(n_jobs=...)`, or with the `ANDREY_*` variables of
[Configuration](configuration.md); `bootstrap` follows them too.

% concept: target
`iamb`, `inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`,
`cmb`, `mmb_by_mmb`, `icp`, and `local_isa_ling` take `target`, the variable they answer for, as a
column label or a 0-based position. A list of them returns a list of results, one per target in the
list's order, each the result a call for that target alone returns, `metadata["n_tests"]` included.
The first twelve answer every target with one search, so a step two targets share, such as the
parents and children of a common neighbor, is made once and counts in the `n_tests` of each result
that reads it. With `andrey.config(n_jobs=...)` above 1 and a partial-correlation `indep_test`
(`"fisherz"`, `"student_t"`, `"normal_scores"`), they split the targets over that many worker
processes, with the same results for any number of workers; `iamb`, `inter_iamb`, and `mmpc` without
a target send the search of every variable to the workers when the data hold at least
`ANDREY_BLANKET_PARALLEL_MIN_WORK` target and candidate pairs. With missing values, `iamb`,
`inter_iamb`, and `mmpc` answer every target with one search in the calling process, and each of the
others has a search of its own for each target. `icp` and `local_isa_ling` answer each target in
turn. On the command line, `'target=[a,b]'` names the columns by header or position, and the JSON
result holds `multi: true` and `results`, one entry per target in the list's order, in place of
`structure` and `metadata`.

% concept: penalty_discount
`ges`, `fges`, `gies`, `gnies`, `xges`, `lges`, `ages`, `hc`, `tabu`, `boss`, `grasp`,
`exact_search`, `gfci`, `boss_fci`, `grasp_fci`, `mmhc`, and `rsmax2` take `penalty_discount`, the
multiplier on the BIC penalty per parameter, as in Ramsey et al. (2017): larger values give sparser
graphs, and `1.0`, the default, with `ebic_gamma=0.0` is the standard BIC. Every score but `"bdeu"`
has this penalty, and `metadata["penalty_discount"]` records the value the score used. `ages` reads
it as the lowest penalty of its solution path.

% concept: ebic_gamma
`ges`, `fges`, `gies`, `gnies`, `xges`, `lges`, `hc`, `tabu`, `boss`, `grasp`, `exact_search`,
`gfci`, `boss_fci`, `grasp_fci`, `mmhc`, and `rsmax2` take `ebic_gamma`, the weight of the extended
BIC, from 0 to 1 (Chen and Chen 2008): their linear-Gaussian BIC adds `2 * ebic_gamma * log
C(n_variables - 1, n_parents)` to each variable's score, a penalty that grows with the number of
variables. `gfci`, `boss_fci`, `grasp_fci`, and `lges` default to `ebic_gamma=0.0`, the standard
BIC, and the others to `1.0`; {py:func}`~andrey.ges` describes the choice, and
{py:func}`~andrey.gfci` and {py:func}`~andrey.lges` say why their defaults differ. Only
`score_func="bic"` and `"normal_scores"` add the term, so passing `ebic_gamma` with another score,
named or picked by `None`, raises a `ValueError`; `metadata["ebic_gamma"]` records the value a
`"bic"` or `"normal_scores"` fit used. `gnies`, which has one score, always adds it.

% concept: equivalent_sample_size
`ges`, `fges`, `gies`, `xges`, `lges`, `hc`, `tabu`, `boss`, `grasp`, `exact_search`, `gfci`,
`boss_fci`, `grasp_fci`, `mmhc`, and `rsmax2` take `equivalent_sample_size`, the equivalent sample
size of the BDeu score (Heckerman, Geiger and Chickering 1995; Buntine 1991): the number of rows its
uniform prior over each variable's conditional distributions is worth, a positive number. The
default is `1.0`. A larger value weighs the prior more against the data, and the learned graph can
change with it (Silander, Kontkanen and Myllymaki 2007), so compare fits at one value. Only
`score_func="bdeu"` reads it, so passing `equivalent_sample_size` with another score, named or
picked by `None`, raises a `ValueError`; `metadata["equivalent_sample_size"]` records the value a
`"bdeu"` fit used.

```{eval-rst}
.. currentmodule:: andrey

.. autosummary::
   :toctree: api

   Knowledge
```

### Supported methods

The supported methods are benchmarked compared with other packages, and a quality gate checks
them against known graphs before each release. Supported means measured, not accurate on every
workload: the limits on every [release card](benchmarks.md), and each method's **Limitations.**
paragraph, show where a method scores worse than the empty graph or about as well. On the cards
before 0.11.0, which score with the standard BIC (`ebic_gamma=0.0`), hill climbing and tabu search
do so from 50 variables with ten rows per variable, and GES at 200 variables with ten rows per
variable.

```{eval-rst}
.. currentmodule:: andrey

.. autosummary::
   :toctree: api
   :nosignatures:

   pc
   fci
   gfci
   cdnod
   fci_jci
   iamb
   inter_iamb
   gs
   fast_iamb
   mmpc
   hiton_pc
   hiton_mb
   mmmb
   pcmb
   mb_by_mb
   y_structures
   cmb
   ldecc
   local_optimal_adjustment
   locpc_cde
   mmb_by_mmb
   icp
   ges
   gies
   gnies
   xges
   lges
   ages
   hc
   tabu
   exact_search
   calm
   notears
   dagma
   mmhc
   rsmax2
   boss
   grasp
   boss_fci
   grasp_fci
   igsp
   ut_igsp
   direct_lingam
   ica_lingam
   local_isa_ling
   multi_group_direct_lingam
   cam
   resit
   score_matching
   nogam
   das
   camuv
   anm
   pnl
   loci
   cpcm
   cpcm_graph
   skewd
   skewd_mv
   rcd
   bottom_up_parce_lingam
   gin
   varma_lingam
   longitudinal_lingam
   pcmci
   pcmciplus
   lpcmci
   jpcmciplus
   rpcmci
   granger
   dynotears
```

CALM is a continuous-optimization method in the line of NOTEARS ({py:func}`~andrey.notears`,
{py:func}`~andrey.dagma`): it minimizes a Gaussian likelihood with L0 gates under a smooth
acyclicity constraint, within an estimated moral graph.

NOTEARS (Zheng et al. 2018), {py:func}`~andrey.notears`, and DAGMA (Bello et al. 2022),
{py:func}`~andrey.dagma`, fit a weighted DAG by minimizing the least-squares loss of a linear model
with an `l1` penalty under a smooth acyclicity constraint, with NumPy and SciPy only. They return a
DAG with the coefficient of each edge. Their fits read the columns' units, so their results depend
on the data's scale (Reisach, Seiler, and Weichwald 2021). `robust=True` follows the first fit with
a refit under the Gaussian likelihood (Deng et al. 2024). It favors fewer missed edges where the
noise variances differ across variables; it gives up extra edges, time, and, where the variances are
equal, accuracy, and the graph still depends on the columns' units. The
[0.17.0](benchmarks/0.17.0.md#notears) release card measures NOTEARS from 10 to 100 variables
against the authors' code, and the [0.18.0](benchmarks/0.18.0.md#dagma) release card measures both
on measured data.

AGES, aggregative greedy equivalence search (Eigenmann, Nandy, and Maathuis 2017),
{py:func}`~andrey.ages`, is for linear-Gaussian data with weak edges. A weak edge that closes a
triangle or shields a collider can leave edges of the true CPDAG undirected that the graph without
it directs. AGES computes the CPDAGs GES returns for every penalty from `penalty_discount` up, its
solution path, from one forward phase and a backward phase per distinct forward result, and overlays
their orientations on the CPDAG of the minimum penalty, so the graph keeps that CPDAG's skeleton
and can direct more of its edges. It scores with the standard BIC only, as one penalty per edge
defines the path, and takes no `knowledge`, `max_parents`, `missing`, or `env`. It returns a
partially directed graph tagged `cpdag`, and `metadata["path_penalties"]` lists the path. The
[0.17.0](benchmarks/0.17.0.md#ages) release card measures it on the paper's 10-variable
simulation against pcalg.

LGES, less greedy equivalence search (Ejaz and Bareinboim 2025), {py:func}`~andrey.lges`, is GES
with fewer edge additions: it adds no edge between two variables when one graph of the current class
scores better without it (SafeInsert) and, by default (`insertion="conservative"`), also when any
valid addition of the edge worsens the score (ConservativeInsert); `insertion="safe"` skips that
second check, and the paper proves that the search recovers the true class as the rows grow only
under it. It also deletes and reverses edges as GES and GIES do, and returns a CPDAG. `schedule`
picks the order of these moves: `"lges"`, the default, is the paper's main method, LGES (its
Algorithm 1), which deletes and reverses edges before each single addition; `"lges0_released"` is
its LGES-0 variant (Algorithm 8) with the phases in the order of the authors' code: additions,
deletions, then reversals, once. The
[0.20.0 release card](benchmarks/0.20.0.md#lges) compares it with
GES, BOSS, and PC. Choosing an option:

| Option | Favors | Gives up |
|---|---|---|
| `schedule="lges"` (default) | Accuracy on denser graphs | Time |
| `schedule="lges0_released"` | Time | Accuracy on denser graphs |
| `insertion="conservative"` (default) | Fewer errors | The proof of recovery |
| `insertion="safe"` | The paper's proof that the search recovers the true class as the rows grow | Accuracy, and against GES at its default score, speed and accuracy in most of the settings measured |

PCMB, parents-and-children based Markov boundary (Pena et al. 2007), {py:func}`~andrey.pcmb`, learns
a variable's Markov blanket from the parents and children of the target and of each of them, found
by GetPCD and a symmetry check, and then admits each child's other parent with one
conditional-independence test. Without a `target` it joins the blankets into a CPDAG, a skeleton, or
a moral graph, as `iamb` does. On categorical data it counts degrees of freedom as Spirtes, Glymour,
and Scheines (1993) do (`degrees_of_freedom="nonempty"`). No reference implementation exists, so the
[local discovery](benchmarks/local-discovery.md#pcmb) release card sets its results on two published
networks beside those of its paper.

MB-by-MB (Wang et al. 2014), {py:func}`~andrey.mb_by_mb`, answers for one `target`: it learns the
target's Markov blanket and the local structure over it, then a neighbor's, one blanket at a time,
until no further blanket can direct an edge at the target, and returns the edges the target has in
the CPDAG with their directions. `metadata["parents"]`, `metadata["children"]`, and
`metadata["undirected"]` list the columns joined to the target, and `metadata["blankets_learned"]`
the variables whose blanket it learned, in order. No reference implementation exists, so the [local
discovery](benchmarks/local-discovery.md#mb-by-mb) release card compares its accuracy and its tests
per target with global PC read at the target, on its paper's Alarm, Hailfinder, and chessboard
settings.

CMB, causal Markov blanket (Gao and Ji 2015), {py:func}`~andrey.cmb`, learns the edges at one
variable and their directions without the whole graph: from the target's Markov blanket, learned
with HITON-MB by default, it labels each neighbor a parent or a child by how its dependence on the
others changes once the target is conditioned on, then visits the undecided neighbors in turn and
directs the target's edges from what their blankets show. No reference implementation exists, so the
[local discovery](benchmarks/local-discovery.md#cmb) release card compares it with global PC read at
the target, on its paper's Alarm setting.

MMB-by-MMB (Xie et al. 2024), {py:func}`~andrey.mmb_by_mmb`, learns the edges at one variable and
their marks when unmeasured common causes may exist, without the whole graph: it learns the target's
Markov blanket, then a neighbor's, one blanket at a time, until the FCI rules decide the marks at
the target, and returns the edges the target has in the PAG. The authors' code is its reference: the
[local discovery](benchmarks/local-discovery.md#mmb-by-mmb) release card compares them on its
paper's four networks with hidden variables.

LDECC, local discovery using eager collider checks (Gupta et al. 2023), {py:func}`~andrey.ldecc`,
answers for one `treatment` and `outcome`: it learns the treatment's Markov blanket with `blanket`,
`"iamb"` by default, and its neighbors among it, then reads the tests of the PC algorithm over the
other pairs as they come, directing the treatment's parents, and stops once every neighbor is
directed. Its graph is a CPDAG that holds only the edges at the treatment, and `metadata["effects"]`
holds the locally valid parent sets, one for each effect the local structure allows. The [local
discovery](benchmarks/local-discovery.md#ldecc) release card measures it against the authors' code.

LOAD, local optimal adjustments discovery (Schubert, Claassen and Magliacane 2026),
{py:func}`~andrey.local_optimal_adjustment`, answers for two `variables` given in any order, without
knowing which one causes the other: it learns the edges at each one Markov blanket at a time, as
MB-by-MB does, and tests from them whether one is an ancestor of the other. `metadata["effects"]`
holds one record per direction: the optimal adjustment set for the total effect when it is
identifiable, and the parent sets of the treatment that its edges allow, one estimate each, when it
is not. The graph holds only the edges at the two variables, and `metadata["blankets_learned"]`
lists the variables whose blanket it learned, in order. The [local
discovery](benchmarks/local-discovery.md#load) release card measures it against the authors' code.

LocPC-CDE (Loranchet and Assaad 2026), {py:func}`~andrey.locpc_cde`, answers for one `treatment` and
`outcome`: it learns the graph around the outcome one hop at a time with PC's tests, run only near
the outcome, until every edge at the outcome is oriented, so that the outcome's parents are a valid
adjustment set for the controlled direct effect, or until a larger hop adds no variable. It stops at
once when the treatment is not adjacent to the outcome or is its child. `metadata["effects"]` holds
the answer with the paper's reason, the graph is the local essential graph it learned, and
`metadata["hop"]`, `metadata["visited"]`, and `metadata["double_bar"]` describe the search. The
[local discovery](benchmarks/local-discovery.md#locpc-cde) release card measures it against the
authors' code.

CAM, the causal additive model (Buhlmann, Peters, and Ernest 2014), fits each variable as a sum of
smooth functions of its parents plus noise, with the paper's settings: boosting preselects each
variable's possible parents, a greedy search adds the edge whose additive spline fit most lowers a
variable's log residual variance, and smooth-term tests at `alpha=0.001` prune the edges. It
returns a DAG. The [0.13.0](benchmarks/0.13.0.md#cam) release card measures it from 10 to 100
variables against CAM 1.0.

RESIT, regression with subsequent independence test (Peters, Mooij, Janzing, and Scholkopf 2014),
fits the same kind of model with the noise of any distribution, with the paper's settings: it finds
a causal order from the sink up, each sink the variable whose additive-model residual an HSIC test
finds most independent of the remaining variables, then removes each parent whose removal leaves
the residual independent of the variable's predecessors at `alpha=0.05`. It returns a DAG and a
causal order. With `andrey.config(n_jobs=...)` above 1, its regressions and tests run on that many
worker processes once the fit holds `ANDREY_RESIT_PARALLEL_MIN_WORK` regressions of the causal
order times rows, with the same result bit for bit. The [0.13.0](benchmarks/0.13.0.md#resit)
release card measures it from 5 to 20 variables against the authors' code and lingam; its accuracy
claim holds up to 10 variables.

SCORE (Rolland et al. 2022), {py:func}`~andrey.score_matching`, fits the model of CAM, nonlinear
effects with additive Gaussian noise, without a regression in its order search: under that model a
variable is a leaf exactly when the second derivative of the log density in that variable is the
same at every point. It estimates those derivatives at the rows with a Stein kernel estimator on the
standardized columns, takes the variable whose derivative varies least as the next leaf, and prunes
the complete DAG of the order with CAM's smooth-term tests at `alpha=0.001`. It returns a DAG and a
causal order. The [0.17.0](benchmarks/0.17.0.md#score-and-nogam) release card measures it from 10 to
50 variables against the authors' code.

NoGAM (Montagna et al. 2023), {py:func}`~andrey.nogam`, drops SCORE's Gaussian noise: with additive
noise of any distribution, a leaf's entry of the score is a function of the leaf's noise alone. It
estimates the score with the same Stein estimator and each variable's residual by kernel ridge
regression on all the others, takes as the next leaf the variable whose score entry its residual
predicts best, and prunes the complete DAG of the order as SCORE does. It returns a DAG and a causal
order. The [0.17.0](benchmarks/0.17.0.md#score-and-nogam) release card measures it at 10 and 20
variables against dodiscover.

DAS (Montagna et al. 2023), {py:func}`~andrey.das`, uses SCORE's Stein estimator and causal order to
find edges: for a leaf, the second derivative of the log density in the leaf and another variable is
zero at every point unless that variable is a parent. Each leaf keeps the variables before it whose
derivatives are clearly above zero, at most `max_parents=20` of them by Welch tests at 0.01, and
CAM's smooth-term tests at `alpha=0.001` prune only those, so pruning does not grow with every
preceding variable. It returns a DAG and SCORE's causal order. The
[0.19.0](benchmarks/0.19.0.md#das) release card measures it from 10 to 200 variables against the
authors' code, and up to 1,000 against the empty graph.

LOCI decides the direction of a variable pair whose noise scale changes with the cause, the
location-scale noise model of Immer et al. (2023), which the additive noise of `anm` does not
allow. It fits a Gaussian in each direction, its mean and variance smooth functions of the
proposed cause, and decides either by an HSIC test of the scaled residual against the cause
(`criterion="independence"`, the default) or by the larger likelihood (`criterion="likelihood"`),
which suits Gaussian noise. The [0.16.0](benchmarks/0.16.0.md#loci) release card measures both
against the authors' code.

CPCM, conditionally parametric causal models (Bodik and Chavez-Demoulin 2025), models each variable
given its parents by a parametric family whose parameters are smooth functions of the parents:
Gaussian with mean and scale (the default), Gaussian with the mean alone, exponential, Pareto,
Poisson, gamma, Gumbel, or negative binomial, one family for all columns or one per column. Each
variable's values mapped through its fitted distribution function are independent of its causes only
in the causal direction. {py:func}`~andrey.cpcm` decides a pair by an HSIC test of that residual in
each direction; {py:func}`~andrey.cpcm_graph` returns the DAG whose residuals a dHSIC test finds
most jointly independent, with a penalty of 2 per edge, by exact search up to 4 variables and
RESIT's order with greedy edge removal above. With `n_jobs` above 1 the exact search over 3 or 4
variables fits the residuals of the columns under the Gaussian, gamma, or Gumbel family on worker
processes once it holds `ANDREY_CPCM_PARALLEL_MIN_WORK` such fits times rows, with the same result
bit for bit. A column outside its family's support raises
`ValueError`: a non-integer under `"poisson"`, a value of 0 or less under `"exponential"`, or a
value of 1 or less under `"pareto"`. The [0.19.0](benchmarks/0.19.0.md#cpcm) release card measures
both against the authors' code on the paper's pairs and on graphs of 4 to 8 variables.

SkewD (Klippert and Marx 2026), {py:func}`~andrey.skewd`, decides the direction of a variable pair
whose noise is skewed, in the location-scale model of LOCI with a skew-normal noise. It fits the
model in each direction, the location and the log scale smooth functions of the proposed cause and
the shape one number, with penalties chosen by Bayesian optimization of a cross-validated
likelihood, then decides by the larger likelihood (`criterion="likelihood"`, the default) or by an
HSIC test of the scaled residual against the cause (`criterion="independence"`). SkewD-MV,
{py:func}`~andrey.skewd_mv`, is the graph version: it learns the Markov equivalence class with PC
and returns the DAG of the class whose skew-normal location-scale models, one per variable given its
parents, have the largest likelihood. It suits a few variables: it fits one model per distinct
parent set the class allows, and `max_fits` (100 by default, the order up to which the paper expects
it to apply) makes it refuse a class that needs more, before it fits any. Both favor accuracy on
skewed location-scale data and give up time: at the defaults a pair took a median of 15 to 22 CPU
minutes per set and a graph of 6 or 10 variables 18 to 49, by the size, the CPU, and the seeds,
where LOCI and CAM take a median under a second. `andrey.config(n_jobs)` runs their searches on that
many threads with the same result bit for bit, which cuts the wall time.
`andrey.config(backend="cuda")` runs their CMA-ES searches together on a GPU, in float64: it favors
time, with one worker, as more workers only compete for the GPU, and gives up bit identity with
NumPy, as the log-likelihoods differ in their last digits or more, while the decisions were the
same in every case we measured. `optimizer="lbfgs"` runs
each search with L-BFGS-B and the analytic gradient instead of the paper's CMA-ES: on the paper's
simulations it decided worse in no setting by a paired bootstrap, at a median of 5.8 to 14.9 times
less time per pair and 2.4 times less per graph, and its penalized likelihood was lower in 306 of
738 fitted models and higher in 233. The [0.19.0](benchmarks/0.19.0.md#skewd) release card measures
both against the authors' recorded outputs on the paper's pairs and on graphs of 6 and 10 variables.

IAMB, Inter-IAMB, GS, and Fast-IAMB learn a variable's Markov blanket, and MMPC and HITON-PC its
parents and children, given as `target`; without one, they join a pair when each is in the other's
set and return the graph `structure` names: the CPDAG of the Grow-Shrink structure learner, the
undirected skeleton, or, for the blanket learners, the moral graph. MMHC learns a skeleton with
MMPC's conditional-independence tests, then runs hill climbing that joins only the skeleton's pairs.
RSMAX2 generalizes it: its restrict phase keeps the pairs of the skeleton of IAMB, the default,
MMPC, or Inter-IAMB, or of PC's skeleton, and its maximize phase runs tabu search, the default, or
hill climbing among them. MMHC is the MMPC skeleton with hill climbing, which `rsmax2` ran by
default before 0.20. On linear-Gaussian data, IAMB makes fewer errors than MMPC and takes longer on
many variables, and tabu search makes fewer errors than hill climbing with every restrict phase.

GS, Grow-Shrink (Margaritis and Thrun 2000), learns a variable's Markov blanket as `iamb` does, by
growing the blanket with conditional-independence tests and then shrinking it, and takes the same
arguments. It visits the other variables in one fixed order, the most dependent first, and adds each
at once when a test finds it dependent given the blanket so far, in passes until none joins, where
`iamb` adds the most dependent variable at each step. It then removes each member a test finds
independent given the others, starting again from the first member after each removal. Without a
`target` it joins the blankets into the same CPDAG, skeleton, or moral graph. The
[local discovery](benchmarks/local-discovery.md#gs) release card measures it against bnlearn's `gs`.

Fast-IAMB (Yaramakala and Margaritis 2005) learns the same blanket with fewer tests: each round
tests every variable outside the blanket, adds all those that test dependent at once, the most
dependent first, while the data hold more than five rows per cell of the next test's table on
categorical data, and then shrinks the blanket. It takes the arguments of `iamb`. The [local
discovery](benchmarks/local-discovery.md#fast-iamb) release card measures it against bnlearn's
`fast.iamb`.

HITON-PC (Aliferis et al. 2010) learns a variable's parents and children as `mmpc` does and takes
the same arguments, with `max_depth` 3 by default. It orders the candidates once by their
unconditional association with the target and lets them join one at a time, testing only the
newcomer against the subsets of the members before it; once all have joined, it tests every member
again, and a symmetry check keeps a member only when the target is in that member's own set. Without
a `target` it joins the sets into the same skeleton or CPDAG. The [local
discovery](benchmarks/local-discovery.md#hiton-pc) release card measures it against bnlearn's
`si.hiton.pc`.

FCI, GFCI, BOSS-FCI, GRaSP-FCI, and FCI-JCI use uncovered paths for their R5, R9, and R10 tail
orientations: nodes two steps apart on each path must be non-adjacent. R5 considers every circle
path, up to a fixed search bound. R8 checks each pair of endpoints in both orders, and the rules run
in rounds, each setting together the marks every rule implies on the graph as it stands and leaving
a circle where two of them disagree, so neither depends on the node labels. The same rules determine
the oracle PAG returned by `andrey.data.latent.marginal(..., "pag")`. The possible-d-separation
step of FCI, GFCI, and FCI-JCI visits the pairs and nodes by a rank computed from the data, so with
`possible_dsep="order_free"`, the default, their result does not depend on the column order unless
two columns are identical; `"fast"` visits them in column order and is the default under
`andrey.config(tie_break="position")`.

FCI-JCI (Mooij, Magliacane, and Claassen 2020) runs FCI on data from several environments,
with the environment index as one more variable that no data variable causes, so hidden common
causes are allowed and the index removes the edges that pooling adds. It returns a PAG over the
data variables and lists the index's edges in `metadata["index_edges"]`; `confounded_index=False`
assumes no hidden variable causes both the index and a data variable, as when the environment is
set from outside. The [0.15.0](benchmarks/0.15.0.md#fci-jci) release card measures it against its
authors' implementation.

BOSS-FCI and GRaSP-FCI ({py:func}`~andrey.boss_fci`, {py:func}`~andrey.grasp_fci`) are GFCI with a
BOSS or GRaSP search in place of GES (Ramsey, Andrews, and Spirtes 2025): the search gives a CPDAG,
conditional-independence tests remove the adjacencies whose endpoints are independent given some set
of other variables, and FCI's rules orient the rest into a PAG. They follow the paper's Algorithm 5,
which leaves out GFCI's possible-d-separation step: the authors conjecture that the step is not
needed. The [0.15.0](benchmarks/0.15.0.md#boss-fci) release card measures them against their
authors' implementation. With `env`, the index leads every order of their search, and their tests
and rules treat it as FCI-JCI, above, does. `boss` and `grasp` take `env` as well, and so do `ges`,
`hc`, `tabu`, and `gfci`: the index joins the search as a variable that no data variable causes, as
in `cdnod`.

GnIES (Gamella et al. 2022) learns from linear-Gaussian data collected in two or more environments
that share one set of weights and differ in the noise variances of some variables, its targets,
without being told which. It returns the interventional essential graph of the targets it learns,
which directs every edge at a target, and lists the targets in `metadata["changing_variables"]`: the
variables whose noise variance differs between some two environments. With `env`,
`metadata["environments"]` holds its labels, and
`targets=dict.fromkeys(out.metadata["environments"], out.metadata["changing_variables"])` refits the
graph under the learned targets. For each set of targets it tries, it runs the search of `gies` from
the empty graph, with the paper's likelihood: one noise variance per environment for a target and
one in all for the others. Known targets in `targets` stay in the set; with every environment's
targets known, one search runs. The [0.14.0](benchmarks/0.14.0.md#gnies) release card measures it
against gnies, the authors' package.

IGSP (Wang et al. 2017; Yang, Katcoff, and Uhler 2018) learns from an observational environment and
interventional settings whose intervention targets are all known, as GIES does, where a setting is
the rows of one environment of `env`: it searches variable orders for the DAG with the fewest edges,
then the fewest I-contradicting edges, the edges whose direction the settings' invariance tests
contradict. Its invariance test, `invariance_test=None`, is `"gaussian"` under `"fisherz"` and
`"student_t"`, which finds an intervention that changes a variable's mechanism whether or not it
moves the mean, and `"indicator"` under the other tests; `"indicator"` with `"fisherz"` or
`"student_t"` raises a `ValueError`, as it sees only a shift of the mean. Its default level for both
tests, `alpha=None`, is one over the number of observational rows, as for UT-IGSP, `0.001` at 1,000
rows. Of the levels its authors swept, from `1e-4` to `0.05`,
`1e-3` had the fewest errors on one set of datasets simulated as in its papers; on fresh datasets,
against the authors' reference implementation at `1e-3`, it and one over the observational rows were
each worse in none of 114 comparisons and had fewer errors in 17, with interval ends that are
floating-point residue of 0 read as 0. It returns the interventional essential graph and the level
used in `metadata["alpha"]`. The [0.14.0](benchmarks/0.14.0.md#igsp) release card measures it
against graphical-model-learning, the authors' library.

UT-IGSP (Squires, Wang, and Uhler 2020) learns from an observational environment and settings whose
intervention targets are known in part or not at all: it searches variable orders for the DAG with
the fewest edges plus targets, where a setting's targets are its known ones and every variable whose
distribution given its parents differs from the observational one. Its default level for the
conditional-independence and invariance tests, `alpha=None`, is one over the number of observational
rows, `0.001` at 1,000 rows: on simulated data in the paper's setting, against the paper's reference
implementation at the paper's `1e-5`, it was worse in none of 112 comparisons and better in 1 on
fresh datasets, and lower in 17 more on the datasets that chose it. It returns the interventional
essential graph with each setting's targets in `metadata["targets"]`, keyed by the labels of `env`,
and the level used in `metadata["alpha"]`. The targets pass back as `targets`, where they are known:
`ut_igsp` may learn more, and `gies` refits the graph under exactly these. A setting where it found
no target maps to `[]`, which `targets` reads as observational. The
[0.14.0](benchmarks/0.14.0.md#ut-igsp) release card measures it against graphical-model-learning,
the authors' library.

ICP, invariant causal prediction (Peters, Buhlmann and Meinshausen 2016), finds the causal parents
of one `target` from continuous data collected in several environments, such as observation and
experiments, that leave the target's mechanism alone. It tests every set of the other variables, or
every set of at most `max_parents`, for a regression on the target that is the same in every
environment, by the paper's approximate or exact test, and returns the variables in every accepted
set: in a linear model, they are causal parents with probability at least `1 - alpha`. Its
`metadata` holds each variable's p-value and confidence interval and the accepted sets. The
[0.14.0](benchmarks/0.14.0.md#icp) release card measures it against R's InvariantCausalPrediction.

CAM-UV, causal additive models with unobserved variables (Maeda and Shimizu 2021), fits CAM's
additive model where some causes are hidden, with the paper's settings: HSIC tests at `alpha=0.01`
on the residuals of additive spline fits find each variable's candidate parents over sets of up to 3
variables and then its parents, and mark `o-o` each pair that a hidden common cause or a causal path
through a hidden variable joins, whose relation no regression can identify. The
[0.14.0](benchmarks/0.14.0.md#cam-uv) release card measures it from 4 to 50 observed variables
against lingam and causal-learn.

DYNOTEARS (Pamfil et al. 2020) learns a linear structural vector autoregression from one time series
the way NOTEARS learns a DAG: the least-squares loss of each step on the same step and the `tau_max`
steps before it, with an l1 penalty, under the acyclicity constraint on the same-step weights alone,
since a lagged edge points forward in time. It keeps the paper's settings for 500 time steps:
`lambda1=0.05` on both blocks, and thresholds of 0.3 on the same-step weights and 0.1 on the lagged
ones; for 50 steps the paper used `lambda1=0.2` and `lag_threshold=0.2`. It returns a temporal
structure whose `lag_weights` are the coefficients in the data's units, with a `dag` at lag 0. The
[0.14.0](benchmarks/0.14.0.md#dynotears) release card measures it against CausalNex.

J-PCMCI+ (Gunther, Ninad, and Runge 2023) runs PCMCI+ on several datasets of the same variables,
such as sites or subjects. Pass the datasets as a list; `time_contexts` names the columns that
change over time and are the same in every dataset, and `space_contexts` those fixed within a
dataset. One-hot dummies of the dataset and of the time step stand in for the contexts you did not
measure. It returns the temporal structure of PCMCI+ over the other columns, and lists the context
links in `metadata["context_links"]` and the dummies' links in `metadata["index_edges"]` and
`metadata["time_index_edges"]`. The [0.15.0](benchmarks/0.15.0.md#j-pcmci) release card
measures it against tigramite, the package of its authors.

Y-structures (Mani et al. 2006; Mooij and Cremers 2015) claim that one variable is a causal ancestor
of another from a pattern of four variables, and the claims hold when the rows were selected by a
mechanism the variables affect, with hidden common causes allowed (Versteeg et al. 2022).
`y_structures` returns a graph with no edges: each claim is a record in `metadata["effects"]` with
its score and the patterns behind it, and `variables` limits the claims to pairs of the columns it
names. `extended=True` tests the extended Y-structure, which finds more patterns. The [local
discovery](benchmarks/local-discovery.md#y-structures) release card measures both against the
authors' code.

Local ISA-LiNG (Dai et al. 2024) answers for one `target` in a linear model with non-Gaussian noise
whose graph may hold cycles: from the target and its Markov blanket alone, it returns the weighted
edges into the target and into each of its children as a `digraph`. A cycle through the target or a
child leaves several models the data cannot tell apart; `metadata["equivalent_models"]` lists them,
stable ones first, and the graph holds the first. `acyclic=True` reads the edges more cheaply when
neither the target nor a child lies on a cycle. Its use is graphs with cycles: data without cycles,
small samples among them, are outside its claim, and `direct_lingam` read at the target is more
accurate and faster from 300 rows up. The [local
discovery](benchmarks/local-discovery.md#local-isa-ling) release card measures it against the
authors' code on its paper's simulations.

Regime-PCMCI (Saggioro et al. 2020), {py:func}`~andrey.rpcmci`, takes one time series whose lagged
links switch between a few persistent regimes. Each start draws random regime weights, then
alternates PCMCI on each regime's time steps with a linear program that reassigns the steps to the
regime whose linear model predicts them best, with at most `max_transitions` switches per regime;
the lowest-objective start returns each step's regime and one lagged graph per regime in a
{py:class}`~andrey.RegimeOutput`. SciPy's HiGHS solver solves the linear program exactly, so it
needs no further package. With `andrey.config(n_jobs=...)` above 1, the starts run on that many
worker processes once `n_starts * n_regimes * T` for a series of `T` steps reaches
`ANDREY_RPCMCI_PARALLEL_MIN_WORK`, with the same result at any number of workers. The
[0.20.0 release card](benchmarks/0.20.0.md#regime-pcmci) compares it
with PCMCI on the whole series.

### Experimental methods

A new method ships as experimental: it passes recovery tests but is not supported, because it has
no published benchmark yet or did not pass one (its **Limitations** say which), its API may change
without deprecation, and it warns with {py:class}`~andrey.ExperimentalWarning` on its first call
in a process.

```{eval-rst}
.. currentmodule:: andrey

.. autosummary::
   :toctree: api
   :nosignatures:

   fges
   ldp
   ld3
```

LDP, local discovery by partitioning (Maasch et al. 2024), answers for one `treatment` and
`outcome`: it labels each other column by its causal relation to the pair, from tests whose
conditioning sets are the labels found before, and it returns the confounders as a valid adjustment
set for the total effect when its Z5 criterion passes, and no set otherwise. `metadata["effects"]`
holds the answer, `metadata["partition"]` the labels, and the graph has no edges. It is experimental
until its comparison with the authors' code is published.

LD3 (Maasch et al. 2025) answers for one `treatment` and `outcome` that has no descendants among the
columns: it finds the parents of the outcome and whether the treatment is one of them (the
structural direct criterion), with the other parents as the adjustment set for the direct effect, in
`metadata["effects"]`. Its graph holds the edges into the outcome, and `metadata["partition"]` the
labels. It is experimental until its comparison with the authors' code is published.

FGES, fast greedy equivalence search (Ramsey et al. 2017), {py:func}`~andrey.fges`, is GES for large
sparse graphs: its first forward phase adds an edge only between variables whose one-edge graph
scores better than the empty graph, a second pass covers the unshielded noncolliders, and a third
pass scans every pair, which drops the one-edge assumption. `one_edge_faithfulness=True` keeps the
assumption and skips the third pass: it favors time and memory on large sparse graphs and gives up
the edges the one-edge screen skips. It is experimental until its large-graph benchmark is
published.

A method becomes supported once it has:

- a benchmark campaign compared with another package, in a published summary and with a section
  in its release's [release card](benchmarks.md);
- recovery baselines in `tests/recovery/baselines/`;
- a place in the release quality gate, `qa/quality_gate.py`;
- an example notebook.

`tests/unit/test_spec_registry.py` checks each criterion for every supported method.

### Conditional-independence tests

{{ indep_test_methods }} take their conditional-independence test as `indep_test`:

| `indep_test` | Test | Status |
|---|---|---|
| `"fisherz"` | Partial correlation with Fisher's z-transform: linear effects, Gaussian noise | Supported |
| `"student_t"` | Partial correlation with a Student-t p-value, exact for Gaussian data at any size | Supported |
| `"normal_scores"` | Fisher's z-transform of the partial correlation of each column's normal scores: monotone effects, any marginals | Supported; experimental in `lpcmci` |
| `"chisq"`, `"gsq"` | Pearson's chi-square and G-square on category codes | Supported |
| `"degen_gauss"` | Degenerate Gaussian likelihood ratio on mixed data: each categorical column as indicators of latent Gaussian variables | Supported in `pc` and `fci`; experimental in the other methods |
| `"cond_gauss"` | Conditional Gaussian likelihood ratio on mixed data: each joint category its own Gaussian | Supported in `pc` and `fci`, with one gap; experimental in the other methods |
| `"kci"` | Kernel conditional-independence test, with a gamma approximation of its null | Supported |
| `"rcot"` | Random-feature approximation of the kernel test; time linear in the rows | Supported |
| `"cmiknn"` | Nearest-neighbor conditional mutual information, with a local permutation null | Supported |
| `"gpdc"` | Gaussian-process regression, then a distance-correlation test of the residuals | Supported |
| `"gcm"` | Generalized covariance measure: the normalized covariance of the residuals of boosted-tree regressions | Experimental |
| `"wgcm"` | Weighted generalized covariance measure: the GCM with weights on the conditioning set, for a covariance that changes sign | Supported |
| `"pcm"` | Projected covariance measure: whether one variable improves an additive-model prediction of the other | Supported |

`"student_t"` favors exact p-values when the rows barely exceed the conditioning set; otherwise it
gives the graphs of `"fisherz"`. `"normal_scores"` favors columns that are monotone transformations
of Gaussian variables and data with heavy-tailed noise; it gives up some adjacencies on Gaussian
data with few rows. In `lpcmci` it is experimental: its graph did not always equal the graph of
`"fisherz"` on the normal scores of the data.

On mixed data, `"degen_gauss"` favors data whose categorical variables stand for latent Gaussian
variables, where it finds more of the true edges and orients more of them than `"cond_gauss"`; it
gives up more false edges and false arrowheads, and accuracy on conditional Gaussian data and on
data whose categorical variables have only categorical parents. `"cond_gauss"` favors data from the
conditional Gaussian model and data whose categorical variables have only categorical parents, and
on every kind of mixed data measured it is more accurate than reading the category codes as numbers
with `"fisherz"`; it gives up some true edges and orientations to `"degen_gauss"` on data whose
categorical variables stand for latent Gaussian variables. The one gap of `"cond_gauss"`: no
reference implementation of its test could be run on data like its paper's, so there it was compared
with the empty graph and with `"fisherz"` on the category codes, not with a reference. The [0.20.0
release card](https://andrey.abel.ai/docs/benchmarks/0.20.0.html) has the comparisons.

`normal_scores` ranks each column over every row its test reads, and its model is one distribution.
Ranked over the rows of several environments, a column mixes their distributions, and its scores
are no longer Gaussian. So `cdnod`, `fci_jci`, `igsp`, `ut_igsp`, and `jpcmciplus`, whose tests
always read several environments, do not offer it, and `gfci`, `boss_fci`, and `grasp_fci` raise a
`ValueError` for it with an `env`, as they do for `score_func="normal_scores"`. Scores ranked within
each environment would not help: they center and scale every column in each environment, so no
variable would depend on the environment.

The nonlinear tests, the last seven, detect nonlinear dependence that partial correlation misses, at
a far higher cost per test. They are benchmarked, and all but `"gcm"` are checked in the release
quality gate. `"gcm"` is experimental: it tests a covariance, and PC with it made as many errors as
the empty graph on data where each child depends on its parents through a cosine, which can leave
their covariance zero ([0.20.0 release card](benchmarks/0.20.0.md#the-gcm-wgcm-and-pcm-tests)).
Inside the search, KCI uses every BLAS thread from 2,000 rows and the other tests use one. On every
thread, a p-value repeats for a fixed thread count and can differ in the last digits between thread
counts. By name, a test runs with its default settings.

Of the four nonlinear tests, `"kci"` favors finding the true edges, with more correct orientations,
a lower distance than `"gpdc"` on non-monotone dependence, and time over `"cmiknn"` and `"gpdc"`; it
gives up some extra edges and false arrowheads to `"rcot"` and `"cmiknn"` there. `"rcot"` favors
fewer extra edges and false arrowheads than `"kci"` on non-monotone dependence; it gives up missed
edges there, and to `"gpdc"` on additive dependence. `"cmiknn"` favors fewer extra edges and false
arrowheads on larger non-monotone graphs; it gives up missed edges and correct orientations on every
kind measured, and the most time. `"gpdc"` favors finding more of the true edges than `"cmiknn"`
and, on larger graphs, than `"rcot"` on additive dependence; it gives up accuracy on non-monotone
dependence, where its graphs have more extra and missed edges than `"kci"`'s, and time to `"kci"`.
{py:func}`~andrey.core.ci.make_indep_test` passes keyword settings to the test it builds; to run
other settings in a search, register a variant with {py:func}`~andrey.core.ci.register_indep_test`
and select it by its new name:

```python
from functools import partial

import andrey
from andrey.core.ci import make_indep_test, register_indep_test

test = make_indep_test("cmiknn", data, k_cmi=5)  # five neighbors
p = test(0, 1, [2])
cmi = test.statistic(0, 1, [2])  # the estimate itself, in nats

register_indep_test("cmiknn_k5", partial(make_indep_test, "cmiknn", k_cmi=5))
andrey.pc(data, indep_test="cmiknn_k5")
```

Choosing a setting of `"gcm"` and `"wgcm"`, passed through `make_indep_test`, measured with boosted
trees at 200 and 400 rows: the level over 12 null designs of the wGCM paper and of Shah and Peters
and the time per query, both under the shipped tuning, and power on the same 200 draws of each of
the wGCM paper's 7 alternative cells, under the GCM's tuning only:

| Setting | Favors | Gives up | Measured |
|---|---|---|---|
| `"wgcm"`, `variant="est"` (default) | One weight learned from the data, however many conditioning variables | 30% of the rows, time, and, where measured, power | Rejected a true independence at 0.05 in 4 to 13% of draws by design; 21 to 26 s per query; rejected 10.5 to 60.5% of the alternatives' draws |
| `"wgcm"`, `variant="fix"` | Every row, half the time, power, and a steadier level | A learned weight: 7 fixed weights per conditioning variable | 4 to 8.6% by design; 11 to 15 s per query; rejected 21 to 96.5% of the alternatives' draws, more than `"est"` in all 7 cells, 10 conditioning variables included, and in all 7 at critical values from each variant's own null draws; power not measured as a pair under the shipped tuning |
| `regression="boosting"` (default) | Nonlinear conditional means of several variables | Time: 51 boosted fits per regression in `"gcm"`, 281 in `"wgcm"` | Not measured against the other two |
| `regression="linear"` | Time: one fit | The level, where a nonlinear conditional mean leaves a covariance in the residuals | Not measured against the other two |
| `regression="forest"` | Nonlinear conditional means without tuning | Time: 500 trees per regression | Not measured against the other two |

Choosing an option of `"pcm"`. The
[0.20.0 release card](benchmarks/0.20.0.md#the-gcm-wgcm-and-pcm-tests)
has the settings and numbers:

| Setting | Favors | Gives up |
|---|---|---|
| `regression="additive"` (default) | The level where the conditional means are additive | Time as the rows grow |
| `regression="forest"` | The level where the conditional means have interactions and there are many rows | The level where the means are additive, and time at a few hundred rows |
| `regression="boosting"` | The regression of `"gcm"` | The level: it rejects true independence too often in the measured designs |
| `regression="linear"` | Time | The level wherever the conditional means are not linear |
| `n_splits=6` (default) | The level | Time, and power on a pure interaction at a few hundred rows |
| `n_splits=1` | Time, and power on a pure interaction at a few hundred rows | The level |

{py:meth}`CMIknn.statistic <andrey.core.ci_cmiknn.CMIknn.statistic>` returns the conditional
mutual information estimate the test's p-value is built on, a dependence measure of its own.

Every index a registered test is queried with is a column position of the matrix its factory
received, and a search can ask the factory again for the same columns in another order: by default
the possible-d-separation step of FCI, FCI-JCI, and GFCI builds its test over the columns sorted by
their ranks (`possible_dsep="order_free"`). A test computed from its matrix, as every shipped test
is, needs nothing more. A test that does not read its matrix, such as an oracle that answers by
d-separation in a known graph (`andrey.data.latent.DSepOracle`), must find which variable each
column of the matrix it receives holds:

```python
import numpy as np

import andrey
from andrey.core.ci import register_indep_test
from andrey.data.latent import DSepOracle

# `dag` is a networkx DiGraph over the column numbers of `data`, plus any hidden nodes.
def factory(columns):
    nodes = [
        next(j for j in range(data.shape[1]) if np.array_equal(c, data[:, j])) for c in columns.T
    ]
    return DSepOracle(dag, nodes=nodes)

register_indep_test("dsep", factory)
andrey.fci(data, indep_test="dsep")  # the PAG of the observed columns
```

With `possible_dsep="fast"` the step keeps the columns in data order.

On data with a `NaN`, {py:func}`~andrey.core.ci.make_indep_test` returns a
{py:class}`~andrey.core.ci_missing.TestwiseDeletion` of the test: each query reads the rows observed
in all of its columns. `fisherz` and `student_t` compute the query's correlations directly from
those rows, many queries at once, so the p-value is the one the test gives on that block up to
rounding in its last digits; a query gives the same bits alone or with others, in any order. Every
other test is built on that block, its columns in data order, and gives that test's p-value exactly;
`normal_scores` therefore ranks each column within the rows its query reads; a registered test is
likewise rebuilt for each query.

`iamb`, `inter_iamb`, `gs`, `fast_iamb`, `mmpc`, `hiton_pc`, `hiton_mb`, `mmmb`, `pcmb`, `mb_by_mb`,
`cmb`, `mmb_by_mmb`, and `local_optimal_adjustment` record in `metadata["n_tests"]` how many tests
the fit evaluated: one for each query whose p-value a test computed, so a query answered again from
a kept answer, as the chi-square tests keep their marginal answers, is not a new test, and a query
not tested, for too few rows or zero degrees of freedom, counts only in `metadata["not_tested"]`. A
query a test computes together with others counts as well, even when the search reads only some of
the answers. To count the tests in your own code, run it inside
{py:func}`~andrey.core.ci.counting_tests`; a test you register counts the queries it reports through
{py:func}`~andrey.core.ci.count_tests`.

```{eval-rst}
.. currentmodule:: andrey.core

.. autosummary::
   :toctree: api
   :nosignatures:

   ci.FisherZ
   ci.StudentT
   ci.NormalScores
   ci_kernel.KCI
   ci_kernel.RCoT
   ci_cmiknn.CMIknn
   ci_gpdc.GPDC
   ci_regression.GCM
   ci_regression.WGCM
   ci_regression.PCM
   ci.CITest
   ci_missing.TestwiseDeletion
   ci.register_indep_test
   ci.available_indep_tests
   ci.make_indep_test
   ci.counting_tests
   ci.count_tests

.. currentmodule:: andrey
```

### Rank-based score

`score_func="normal_scores"` is supported; {{ rank_score_names }} take it, `lges` with its own
status. It replaces each
column by its normal scores, the transformation of `indep_test="normal_scores"`, and scores them
with the linear-Gaussian BIC, `penalty_discount` and `ebic_gamma` included. Its model is the
nonparanormal, or Gaussian copula, model of Liu, Lafferty, and Wasserman: each column is an unknown
strictly increasing function of a latent variable, and the latent variables follow a linear-Gaussian
model of the graph. Use it for continuous data that are Gaussian only after such a transformation of
each column. A column's normal scores depend on it only through its ranks, so a strictly increasing
transformation of any column leaves the score, and so the graph, unchanged; on data that are
Gaussian already, it ranks graphs almost as `"bic"` does. Neither option sets the other:
`indep_test="normal_scores"` alone keeps the default score, `"bic"`. In a method that takes both,
pass both, and the test and the score read one model; then a strictly increasing transformation of
any column leaves the graph unchanged. The score favors such data, where `"bic"` does no better
than the empty graph; it gives up accuracy on linear data with heavy-tailed noise, where it adds
false edges, and on Gaussian data with few rows, where it misses some edges.

We estimate the latent correlations by the correlations of the normal scores. Nandy, Hauser and
Maathuis estimate them from Spearman's or Kendall's rank correlation, transformed, which estimates
the same latent correlation under the model, and prove GES and its restricted hybrid ARGES
consistent in high dimensions with that score; Harris and Drton prove the same for PC with a
rank-based test. With `ges`, the score is a published variant, with our estimate in place of
theirs. With the other searches and hybrids, it is the analogous construction, not a result those
papers prove. Its accuracy was measured against ground truth and against `"bic"` on the data before
the transformation, not against another package.

Ties lose information: a column with few distinct values has few distinct scores, and a column
whose ranks repeat another's, such as `x` and `exp(x)`, is a copy and raises a `ValueError`, as
copies do. Ranks see a dependence only through its monotone part. The model is one distribution of
continuous columns, so the score takes no `env`, which is why `gies` does not offer it, no
`missing="em"`, and no column declared categorical; each raises a `ValueError` that says so.

- Liu, Lafferty, and Wasserman (2009), The Nonparanormal: Semiparametric Estimation of High
  Dimensional Undirected Graphs, Journal of Machine Learning Research 10: the model.
- Harris and Drton (2013), PC Algorithm for Nonparanormal Graphical Models, Journal of Machine
  Learning Research 14: the rank-based test in PC.
- Nandy, Hauser, and Maathuis (2018), High-Dimensional Consistency in Score-Based and Hybrid
  Structure Learning, The Annals of Statistics 46(6A), Section 7: the rank-based score in GES and
  ARGES.

## Graph structures

`GraphStructure` reads and writes pcalg's `amat`, with `from_pcalg` and `to_pcalg`, and
writes Graphviz DOT text with `to_dot`, which needs no other package. It converts between graph
kinds: `to_dag` returns a DAG of a CPDAG's equivalence class, and when the class holds more than
one DAG, it asks you to choose how to pick one, with `tie_break="label"` or `seed`; `to_mag`
projects a DAG with hidden and selection variables onto its other nodes as a maximal ancestral
graph, of kind `mag`; and `to_pag` returns the PAG of a DAG or of a MAG, which `fci` would return
with an exact test. `andrey.metrics.to_cpdag` returns a DAG's CPDAG. A result reaches them through
its graph, as in `out.structure.to_dag(tie_break="label")`. It also answers graph queries:
`parents`, `children`, `ancestors`, `descendants`, `markov_blanket`, `d_separated` (a DAG or a
CPDAG), and `m_separated` (a MAG or a PAG, and a DAG, where the two agree); a CPDAG or PAG answers
as every member of its class does ([Query a graph](guides/graph-representation.md#query-a-graph)).
For the total effect of a treatment on an outcome, `is_adjustment_set` says whether adjusting for a
set of variables identifies it, in a DAG, a CPDAG, or a MAG or PAG without selection bias, and
`optimal_adjustment_set` returns the adjustment set that gives the least-squares estimate its
smallest asymptotic variance in a linear model, in a DAG or a CPDAG.
[Graph representation](guides/graph-representation.md) gives the conventions, and
[Hand a graph to DoWhy](guides/graph-representation.md#hand-a-graph-to-dowhy) passes a result to
DoWhy for effect estimation.

```{eval-rst}
.. autosummary::
   :toctree: api

   GraphStructure
   RegimeOutput
   Structure
   StructureOutput
   SummaryGraph
   TemporalStructure
```

## Bootstrap

`andrey.bootstrap` refits a method on resamples of the rows and reports how often each edge appears,
and the averaged graph, a valid graph of the method's kind. It takes a method's name, such as
`"pc"`, or the method itself, and the method's own arguments. Each resample is a subsample by
default: `sample_fraction` (0.5) of the rows, drawn without replacement. `resampling="bootstrap"`
draws as many rows as `data` has, with replacement, instead. The generator depends on `seed` and the
resample's number alone, so a seed gives the same result at any `n_jobs`, and a longer run begins
with the shorter run's fits. A method that takes a row-aligned input (`env`, or `targets` as a 0/1
matrix) resamples it with the rows, and a column that `env` or `targets` names travels with its
rows. When `env` holds text labels, or for the methods that take `targets` ({{ targets_names }}),
each resample takes the same share of every environment's rows, at least one, so no resample drops
an environment; a numeric `env` of a method without `targets`, such as a time step, resamples the
rows as a whole. For the methods that take `targets` and return a CPDAG ({{ cpdag_targets_names }}),
the averaged graph is made a CPDAG without the targets, so an edge that only the interventions
orient is undirected there; the edge frequencies keep its direction. `multi_group_direct_lingam`
resamples each dataset on its own and returns one result per dataset; `longitudinal_lingam`
resamples the units, the same rows of every dataset. A time-series method on one series subsamples
one stretch of consecutive rows; with `resampling="bootstrap"` it resamples blocks of `block_length`
consecutive rows, by default at least ten times its `tau_max`. `jpcmciplus` does the same with the
same rows of every dataset, so a time context stays the same in all of them, and needs datasets of
one length. `gin` is the one method it does not take, since its number of latent nodes differs from
fit to fit.

{py:class}`~andrey.BootstrapOutput` holds the counts. `frequency("->")` is an `(n, n)` array whose
cell `[i, j]` is the share of fits with the edge `i -> j`, and the same for `"<-"`, `"--"`,
`"<->"`, `"o->"`, `"<-o"`, `"o-o"`, `"-o"`, `"o-"`, and `"absent"`; `table()` lists every edge that
appeared; `structure` is the averaged graph, and `average(threshold)` builds it at another
threshold without refitting. The averaged graph starts from a vote: each pair takes its most
frequent state, no edge counted as one, so it keeps its most frequent edge when more fits have that
edge than have no edge; `threshold` (0.5 to 1) asks the pair to be adjacent in more than that share
of the fits, or in all of them, and two edges that tie give `--` (`o-o` for a PAG). The vote is
then made a valid graph of the method's kind: a DAG with its edges and no cycle, the CPDAG of such
a DAG, or the PAG of a MAG built from it. A tie between the two directions of a DAG method's edge
points by the columns' `tie_break` ranks, so the graph relabels with the columns. When no such
graph exists, the averaged graph is the resample graph nearest the others among the resamples that
are valid graphs of the kind, with a warning, and `metadata["averaged_graph"]` says
`"nearest_resample"` instead of `"vote"`; when no resample is valid either, it says
`"nearest_resample_invalid"`. `strict=True` raises instead of both. A bootstrap resample repeats
rows, so a conditional-independence test sees more evidence than the resample holds; a subsample
does not, which is why we make it the default (the `bootstrap` docstring gives the measurements).
Either way, read a frequency as a ranking of the edges, not as a probability. `andrey bootstrap`
runs the same from the shell ([Command-line interface](#command-line-interface)).

```{eval-rst}
.. autosummary::
   :toctree: api

   bootstrap
   BootstrapOutput
```

## Markov check

`andrey.markov_check` asks whether data are consistent with a graph. A DAG implies independences:
in a topological order, each variable is independent of every earlier variable that is not its
parent, given its parents (the ordered local Markov property of Ramsey, Andrews, and Spirtes 2024).
A CPDAG is checked through a DAG of its class, which implies the same independences. The check runs
one conditional-independence test for each implied independence, `indep_test` as `pc` takes it, and
asks whether the p-values are uniform on (0, 1), as they are when every tested independence holds.
The graph is rejected when the Anderson-Darling test of uniformity gives a p-value of at most
`alpha`.

{py:class}`~andrey.MarkovCheckOutput` holds the verdict (`passed`, `verdict`), the test
(`uniformity_statistic`, `uniformity_p_value`), the `share_dependent` of p-values below `alpha`
(about `alpha` when the graph is right), and every tested independence with its p-value in
`table()`. A graph that implies no independence, a complete DAG, cannot be rejected. A PAG, a MAG,
an undirected graph, and a time-series result raise `ValueError`.

Check on rows the graph was not learned from: a graph fitted to the same rows can pass because the
fit made its independences true there. Split the rows, learn on one half, and check on the other.
Each test reads `sample_fraction` (0.5) of the rows, drawn at random for that test alone, so that
the tests do not all read the same rows; `seed` fixes the draws. In 1,000 simulated linear datasets
per cell, the check rejected the true graph at `alpha=0.05` in 6% to 9% of the datasets with the
default, and in 9% to 21% with `sample_fraction=1.0`, where the tests share every row. A graph with
one edge missing was rejected in 96% to 99% of the datasets at 1,000 rows and 72% to 82% at 200 rows
(98% to 100% and 89% to 93% on all rows). The `markov_check` docstring gives the measurements.

A pass does not show that the edges are right: a graph with extra edges also passes, because an
added edge removes an implied independence without making another false. Read the check with the
number of edges. To choose among graphs of the same data, take the one with the fewest edges among
those that pass, for example across a method's `alpha` values (the
[example notebook](examples/markov_check)). `andrey markov-check` runs the same from the shell
([Command-line interface](#command-line-interface)).

```{eval-rst}
.. autosummary::
   :toctree: api

   markov_check
   MarkovCheckOutput
```

## Utilities

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   describe
   seed_all
```

`andrey.config` holds the process-wide backend preference, worker count, and tie-break rule. Assign
`andrey.config.backend`, `andrey.config.n_jobs`, or `andrey.config.tie_break` to change the
default for every later call, or use `with andrey.config(backend=..., n_jobs=...,
tie_break=...):` for one block. [Configuration](configuration.md) lists the `ANDREY_*`
environment variables and the order in which the settings apply, and
[Column order and machines](guides/column-order.md) describes `tie_break`.

## Warnings

Every warning Andrey raises is an {py:class}`~andrey.AndreyWarning`, a `UserWarning`, and each
situation has one category, the one the table names, in every method. A warning never changes a
result. Each distinct message warns once per process, at the line in your code that
made the call; a `BoundaryWarning` warns once per method, and a `KnowledgeWarning` once per fit. A
warning from a dependency keeps its own category, except scikit-learn's `ConvergenceWarning` from
FastICA and LARS, raised again as a `SearchLimitWarning`.

| Category | When |
|---|---|
| {py:class}`~andrey.ExperimentalWarning` | The first call of an experimental method. |
| {py:class}`~andrey.PerformanceWarning` | A call that will run correctly but slowly: a PC conditioning pass of at least ten million CI tests, PNL on fewer worker threads than asked to stay within its memory, worker processes that start without the forkserver's local socket, or a search's worker-pool cutoff left at its default. |
| {py:class}`~andrey.BackendFallbackWarning` | A requested backend is unavailable, so the call runs on another one. |
| {py:class}`~andrey.SearchLimitWarning` | A fit stopped at its iteration cap, such as `max_iter`, rather than on its own stopping rule, or FastICA or LARS did not converge. |
| {py:class}`~andrey.SampleSizeWarning` | A test runs below its minimum rows, so it may reject a true independence more often than `alpha`: RCoT conditions on fewer than 500 rows. |
| {py:class}`~andrey.BoundaryWarning` | A fit larger than the largest size its method finished within the caps of the newest boundary lane, at the nearest measured setting. |
| {py:class}`~andrey.DeprecatedArgumentWarning` | A call uses a deprecated argument name, argument value, function, or class, which is still accepted and is removed in a later release. |
| {py:class}`~andrey.KnowledgeWarning` | A fit dropped `required_paths`, `forbidden_paths`, or `confounded` claims the graph it found does not meet, and lists them in `metadata["unmet_knowledge"]`. |
| {py:class}`~andrey.DataTypeWarning` | A method that reads columns as numbers met columns that look like category codes, or a mixed-data setting inferred categorical columns from their values or found none. |

A `BoundaryWarning` takes the setting whose rows, or rows per variable, are nearest the data's, and
the largest number of variables any measured mean degree finished there, since the data's density
is unknown; `anm` and `pnl` count rows instead. It warns when the data have more and that ladder
ended on the time or memory cap. Past a ladder that ended on accuracy, an error, or its last
planned size, the method was not measured, so it does not warn, and a method with no ladder never
does. The sizes are a reference, not a hard limit: they change with the data, the density, the
settings, and the machine. The release card gives them, and
`warnings.filterwarnings("ignore", category=andrey.BoundaryWarning)` silences the warning.

Filter the base class for all of them, or one category. A later filter takes precedence, so
the broad one goes first:

```python
import warnings
import andrey

warnings.filterwarnings("ignore", category=andrey.AndreyWarning)
warnings.filterwarnings("error", category=andrey.BackendFallbackWarning)
```

In a test suite, `pytest -W error::andrey.ExperimentalWarning` fails every test that triggers the
warning: a warning raised as an error does not count as the message's one warning. A warning that an
earlier filter ignored or recorded does count, so a later test that triggers the same message
passes. Python's own `-W` option and `PYTHONWARNINGS` cannot name Andrey's categories: Python reads
them before it can import `andrey`, and ignores the option as an invalid module name. A module field
such as `error::UserWarning:andrey` does not match, because a warning is attributed to the calling
module. From the command line, `-W error::UserWarning` escalates Andrey's warnings along with every
other `UserWarning`; for one category, use `warnings.filterwarnings` or pytest's flag. `andrey run`
returns a fit's warnings in the `run.warnings` field of its JSON output, each with its category
name; logged notices, such as the default missing-value handling, have category `LogWarning`.

```{eval-rst}
.. autosummary::
   :toctree: api
   :nosignatures:

   AndreyWarning
   ExperimentalWarning
   PerformanceWarning
   BackendFallbackWarning
   SearchLimitWarning
   SampleSizeWarning
   DataTypeWarning
   KnowledgeWarning
   BoundaryWarning
   DeprecatedArgumentWarning
```

## Datasets

`andrey.data.load_dataset` loads a dataset with its reference graph:

| Name | Variables | Edges | Data |
|---|---|---|---|
| `sachs` | 11 | 17 | Measured: 853 observational cells, or 7,466 in nine conditions (Sachs et al., 2005) |
| `tuebingen` | 2 per pair | 1 per pair | Measured: 108 cause-effect pairs, each with its direction and weight (Mooij et al., 2016) |
| `asia` | 8 | 8 | Simulated on the published network (bnlearn) |
| `child` | 20 | 25 | Simulated on the published network (bnlearn) |
| `insurance` | 27 | 52 | Simulated on the published network (bnlearn) |
| `alarm` | 37 | 46 | Simulated on the published network (bnlearn) |
| `hepar2` | 70 | 123 | Simulated on the published network (bnlearn) |
| `andes` | 223 | 338 | Simulated on the published network (bnlearn) |
| `diabetes` | 413 | 602 | Simulated on the published network (bnlearn) |

A published network's data come from a linear-Gaussian model on its graph, standardized, or, with
`discrete=True`, from its own conditional probability tables, each column a pandas `category` of the
network's category names; `n` (default 1000) and `seed` (default 0) set the rows. The columns come
in an order drawn from the seed, since a network file often lists its variables in causal order, and
`feature_names` and the graph's labels follow it; `shuffle=False` keeps the file's order. Sachs
keeps its file's order, which does not follow its network. The first load downloads the file, checks
its SHA-256, and caches it; later loads need no network. The cache directory is the `data_home`
argument, else `ANDREY_DATA_DIR`, else `$XDG_CACHE_HOME/andrey` (`~/.cache/andrey` when
`XDG_CACHE_HOME` is unset). Without network access, the error names the path to put the file at.
[Getting started](guides/getting-started.md) learns and scores the Sachs data end to end.

`load_dataset("sachs", conditions=True)` loads all nine of Sachs's conditions instead, 7,466 cells:
the 853 observational cells and eight conditions in which a reagent stimulated or inhibited the
network. `env` gives each cell's condition as a code and `conditions` their names, and `targets` the
measured variables each reagent acts on, `None` for PMA and b2cAMP, whose targets are unknown. They
are the inputs of the methods that take `env`: `cdnod`, `fci_jci`, `ges`, `hc`, `tabu`, `boss`,
`grasp`, `gfci`, `boss_fci`, `grasp_fci`, `gies`, `gnies`, `icp`, `igsp`, and `ut_igsp`. `gies` and
`igsp` need every condition's targets, so you pass them the rows of the seven conditions whose
targets are known; `ut_igsp` takes all nine and learns each condition's targets beyond the declared
ones:

```python
pooled = load_dataset("sachs", conditions=True)
andrey.cdnod(pooled.data, env=pooled.env)
andrey.ut_igsp(pooled.data, pooled.env, targets=pooled.targets)

known = {k: cols for k, cols in pooled.targets.items() if cols is not None}
rows = np.isin(pooled.env, list(known))
andrey.gies(pooled.data[rows], pooled.env[rows], targets=known)
```

`load_dataset("tuebingen")` loads the Tübingen cause-effect pairs (Mooij et al., 2016) as a
collection: iterating it gives 108 pairs, each a dataset with the two columns `x` and `y` in the
file's order, the two-node `graph` of its reference direction (the cause is `x` in some pairs and
`y` in others), and its `name`, `weight`, `cause`, and `effect`. The collection gives the pairs of
one source weights that sum to 1, so weigh each pair's outcome by its `weight` when you average
over pairs. Six pairs (52 to 55, 71, and 105) have a block of several columns, marked
`multivariate`; five of them have weight 0. The other 102 are the two-column pairs the pairwise
methods (`anm`, `pnl`, `loci`) read. The collection states no license, and its pairs come from
other collections with their own terms, so Andrey does not redistribute it: the first load downloads
the archive from its original server and checks its SHA-256, and a changed archive is refused:

```python
pairs = load_dataset("tuebingen")
usable = [p for p in pairs if not p.multivariate and p.weight > 0]
correct = [
    andrey.anm(p.data, alpha=None).structure.oriented_edges() == p.graph.oriented_edges()
    for p in usable
]
accuracy = np.average(correct, weights=[p.weight for p in usable])
```

```{eval-rst}
.. currentmodule:: andrey.data

.. autosummary::
   :toctree: api
   :nosignatures:

   load_dataset
   list_datasets
   RealDataset
   CausePairs
   CausePair
```

### Simulators

`andrey.data` draws data from a model you choose and returns it with the truth to score a method
against. Every supported method has a simulator that draws the kind of data it takes:

- `andrey.data.sample_scm` samples a structural causal model named by its graph, functional form,
  and noise, for a linear, nonlinear, or time-series model, and `andrey.data.SCM` builds one from
  those parts ([Structural causal models](#structural-causal-models)).
- `andrey.data.sample_discrete` samples a discrete network, the data for the categorical tests and
  scores.
- `andrey.data.sample_mixed` samples a network of categorical and continuous variables, the data
  for the mixed-data tests and scores.
- `andrey.data.sample_cpcm` samples a conditionally parametric causal model (Bodik and
  Chavez-Demoulin, 2025), the model that `cpcm` and `cpcm_graph` fit, as a pair or a graph
  ([Conditionally parametric models](#conditionally-parametric-models)).
- `andrey.data.sample_measurement_model` draws hidden variables that cause one another, each
  observed through indicators of its own and no other, using the weights and noise from the
  simulations of Xie et al. (2020), and its true graph is the one `gin` can identify: the
  indicators of each hidden variable and the causal order of the hidden variables.
- `andrey.data.sample_groups` draws groups of samples that share one causal graph, each with its
  own weights and non-Gaussian noise as in the simulation of Shimizu (2012), and returns each
  group's weights with the graph, the data for `multi_group_direct_lingam`.
- `andrey.data.sample_panel` draws the same units at several time points, with same-time and lagged
  effects that change from one time point to the next as in the simulation of Kadowaki et al.
  (2013), and returns the weights of every time point as a temporal structure with a time axis, the
  data for `longitudinal_lingam`.
- `andrey.data.sample_context_series` draws linear time series from several datasets with time and
  space contexts, following the model of Gunther, Ninad, and Runge (2023), and its `graph` holds
  the links between the system variables as the `TemporalStructure` that `jpcmciplus` returns.
- `andrey.data.sample_regime_series` draws one linear time series whose lagged links switch between
  regimes, following the model of Saggioro et al. (2020), from the links you give for each regime,
  and returns the regime at each time step and one graph per regime, the truth that
  `andrey.rpcmci` estimates.
- `andrey.data.interventions` takes a dataset drawn with environments and computes the graph that
  `gies`, `gnies`, `igsp`, `ut_igsp`, `cdnod`, or `fci_jci` can identify
  ([Interventions](#interventions)).
- `andrey.data.latent.window_links` and `window_pag` turn the true graph of a time series with
  hidden variables into the graph that `lpcmci` can identify
  ([Hidden variables](#hidden-variables)).

`sample_discrete` and `sample_mixed` return the data with the true graph. They shuffle the column
order using the seed and relabel the graph to match, so the column order reveals nothing about the
causal order. Set `shuffle=False` to keep the order in which the simulator drew the graph. In a draw
from `sample_context_series`, each context drives exactly one variable, so no hidden context is a
common cause of two variables, and the graph contains the true DAG at lag 0.

```{eval-rst}
.. currentmodule:: andrey.data

.. autosummary::
   :toctree: api
   :nosignatures:

   sample_scm
   SCM
   sample_discrete
   sample_mixed
   sample_cpcm
   sample_context_series
   ContextSeries
   sample_regime_series
   RegimeSeries
   sample_groups
   GroupedDataset
   sample_panel
   Panel
   latent.window_links
   latent.window_pag
   latent.marginal
   latent.DSepOracle
   interventions.hard
   interventions.soft
   interventions.HardIntervention
   interventions.SoftIntervention
   interventions.essential_graph
   interventions.domain_cpdag
   interventions.domain_pag
   missingness.mcar
   missingness.mar
   missingness.mnar
   missingness.self_masking
   missingness.draw
   missingness.Mechanism
   missingness.Missingness
   measurement.sample_measurement_model
   measurement.noisy_children
   measurement.NoisyChildren
   measurement.Measurements
```

#### Structural causal models

`andrey.data.sample_scm` samples a structural causal model named by its graph, functional form, and
noise, and `andrey.data.SCM` builds one from those parts; both take a linear, nonlinear, or
time-series model. `functional="location_scale"` gives each variable noise whose scale depends on
its parents, the location-scale noise model of Immer et al. (2023); with `scale="rescale"` that
scale stays a smooth function of the parents at every depth of the graph.
`andrey.data.functional.linear(positive=True)` makes every weight positive, and
`variance_range=(lo, hi)` on a noise family draws each variable's noise variance from `U[lo, hi]`,
as the simulations of GnIES (Gamella et al. 2022) do.

`functional` names how a variable depends on its parents, by name in `sample_scm` or as a spec from
`andrey.data.functional` in `SCM`, which also sets a family's parameters:

| `functional` | Model of a variable given its parents | Parameters |
|---|---|---|
| `"linear"` (default) | a weighted sum of the parents plus noise | `weight_range`, `positive` |
| `"additive_noise"` | a weighted sum of `z + sin(z)` of each parent, plus noise | `weight_range` |
| `"nonmonotone"` | a weighted sum of `cos(z)` of each parent, plus noise | `weight_range` |
| `"random_features"` | a sum of one function per parent plus noise, each function an approximate draw of a Gaussian process by random Fourier features (Rahimi and Recht, 2007), the additive model of the CAM simulations (Buhlmann, Peters, and Ernest, 2014) | `n_features` (100), `length_scale` (1.0) |
| `"post_nonlinear"` | an invertible transform of a weighted sum of the parents plus noise | `weight_range`, `outer` |
| `"location_scale"` | `additive_noise` with a noise scale that depends on the parents | `weight_range`, `scale_range` |
| `"var"`, `"varma"` | a linear time series | `n_lags`, `lag_density`, `autocorrelation`, `weight_range`, `ma_lags` |

`outer` on `andrey.data.functional.post_nonlinear` names the transform, each strictly increasing on
the real line. It draws nothing, so the weights and the noise are the same for every one:

| `outer` | Transform | Note |
|---|---|---|
| `"tanh"` (default) | `z + 0.5 tanh(z)` | grows as its argument does |
| `"cube"` | `z**3` (Montagna et al., 2023) | use `scale="rescale"` on paths of more than a few edges, where raw values overflow |
| `"cube_root"` | `z**(1/3)`, the inverse of `"cube"` | compresses large values |
| `"sigmoid"` | `1 / (1 + exp(-z))` (Lachapelle et al., 2020) | values in (0, 1) |

`noise` names the family of each variable's noise, by name or as a spec from `andrey.data.noise`.
Every family has mean 0 and variance 1 before its scale, so the family changes the shape of the
noise and never its size; `heteroscedastic` and `variance_range` set the scales for every family:

| `noise` | Shape | Parameters |
|---|---|---|
| `"gaussian"` (default) | normal | |
| `"uniform"` | flat, bounded | |
| `"laplace"` | symmetric, heavier tails | |
| `"exponential"`, `"gumbel"` | skewed | |
| `"student_t"` | symmetric, tails heavier the smaller `df` is | `df` (5.0), greater than 2 |
| `"gaussian_mixture"` | two Gaussian components: two modes by default (Marron and Wand, 1992, density 6), skewed with unequal components | `weight` (0.5), `means` ((-1, 1)), `sds` ((2/3, 2/3)) |
| `"skew_normal"` | skewed, with the side and the amount set by `shape`: the noise of the location-scale models `skewd` and `skewd_mv` fit. The default is the strongly skewed setting of Klippert and Marx (2026), of skewness 0.985 | `shape` (20.0); `0` is the Gaussian |

`root_noise` names the family of the variables without parents, which equal their noise; without
it they take `noise`. `sample_scm(functional="location_scale", noise="skew_normal",
root_noise="gaussian", d=2, density=1.0, ...)` draws a cause-effect pair with a Gaussian cause and
skew-normal noise on the effect, the model of the SkewD pairs (Klippert and Marx, 2026), and
`root_noise="uniform"` gives uniform source nodes, as its graphs have. The location and scale
functions are those of `"location_scale"`, not the paper's, so a sample is in the paper's model
class and is not a copy of its simulations.

A sample records its family parameters in `provenance["config"]`, under `functional_params` and
`noise_params`, and its `root_noise` when one is set.

#### Conditionally parametric models

`andrey.data.sample_cpcm` samples a conditionally parametric causal model (Bodik and
Chavez-Demoulin, 2025), the model `cpcm` and `cpcm_graph` fit: a pair by default, or a graph with
`d`. A root is standard Gaussian, and every variable with parents follows `family` given them, with
the values left raw so that positive and count variables keep their support. The parameter `theta`
is a smooth function of the parents with values from 0.5 to 5, the parameter function of the
paper's pairs, and `s` is 1 plus the sum of the parents' absolute values. `constant` sets
the parameter a family holds constant: it defaults to 1 for `"gaussian_fixed_scale"`, the two
other fixed families need it, and under `"negative_binomial"` it replaces the size `s` of the
paper's simulations by one size for all rows, the law `cpcm` fits. With
`parameter="inverse_sum"`, under `"exponential"` only, `theta` is the rate of the paper's graphs:
one over the sum of the parents' absolute values, and at least 0.1.
`andrey.data.cpcm.parameters` returns the parameters each value was drawn with.

| `family` | Law of a variable given its parents |
|---|---|
| `"gaussian"` | Gaussian, mean `theta`, standard deviation `s` |
| `"gaussian_fixed_scale"` | Gaussian, mean `theta`, standard deviation `constant` (1) |
| `"exponential"` | exponential, rate `theta` |
| `"pareto"` | Pareto, scale 1, shape `theta` |
| `"poisson"` | Poisson, mean `theta` |
| `"gamma"` | Gamma, shape `theta`, rate `s` |
| `"gamma_fixed_shape"` | Gamma, shape `constant`, rate `theta` |
| `"gumbel"` | Gumbel, location `theta`, scale `s` |
| `"gumbel_fixed_scale"` | Gumbel, location `theta`, scale `constant` |
| `"negative_binomial"` | negative binomial, mean `theta`, size `s` or `constant` |

#### Hidden variables

`latents=` on `sample_scm` and `SCM` hides that many variables. With `functional="var"` it hides
series of a time series, each one a cause of at least two other series: the data keep the observed
series, and the true graph covers every series, the hidden ones last. What `andrey.lpcmci` can
identify from such data depends on the fit's `tau_max`, so `andrey.data.latent.window_links` turns
the true graph into the links of the partial ancestral graph that Gerhardus and Runge (2020) set as
the aim of LPCMCI, in the form of `metadata["links"]`, and `andrey.data.latent.window_pag` gives
the same graph as the structure `lpcmci` returns:

```python
import andrey
import andrey.data as data

ds = data.sample_scm(functional="var", d=7, n=500, seed=2, density=2.0, latents=2)
out = andrey.lpcmci(ds.data, tau_max=2)
truth = data.latent.window_links(ds.graph, n_observed=ds.data.shape[1], tau_max=2)
```

By default a `"var"` model has links at every lag with probability `lag_density`, scaled down to a
spectral radius of at most 0.6, and `latents=` hides common causes. Two options draw the strongly
autocorrelated series LPCMCI is made for. `autocorrelation=(low, high)` on
`andrey.data.functional.var` gives every series one dependence on its own last value, drawn from
that range, puts each lagged link between two series at one lag from 1 to `n_lags`, and keeps
every coefficient as drawn: a model that is not stationary is drawn again. `latent_choice="random"`
on `sample_scm` and `SCM` hides any series with equal probability, so a hidden series can also sit
on a path between two observed ones. This is the linear simulation of Gerhardus and Runge (2020,
Sect. 4) with five of seven series observed:

```python
scm = data.SCM(
    graph=data.graphs.erdos_renyi(d=7, avg_degree=6 / 7),  # 3 links within a time step
    functional=data.functional.var(
        n_lags=3, lag_density=4 / 42, weight_range=(0.2, 0.8), autocorrelation=(0.65, 0.95)
    ),  # 4 lagged links at lags 1 to 3
    noise=data.noise.gaussian(heteroscedastic=True),
    latents=2,
    latent_choice="random",
)
ds = scm.sample(n=500, seed=0)
out = andrey.lpcmci(ds.data, tau_max=5, alpha=0.01, n_preliminary_iterations=4)
truth = data.latent.window_links(ds.graph, n_observed=5, tau_max=5)
```

#### Scale

In linear data drawn with the usual weights, a variable's variance grows down the causal order, so
sorting the columns by variance recovers much of that order (var-sortability, Reisach et al., 2021).
The share of a variable's variance that the others explain, its $R^2$, grows down the order too, and
no rescaling of the columns changes it ($R^2$-sortability, Reisach et al., 2023). The `scale`
argument of `sample_scm` and `SCM.sample` sets how the values are scaled; the graph is the same in
every mode. Its default, `"standardize"`, z-scores every column, which works for every model at any
size, so no method can win by the variances. Pass `scale="raw"` for the values as generated.

| `scale` | Values | Var-sortability | $R^2$-sortability |
|---|---|---|---|
| `"standardize"` (default) | each column z-scored after generation | 0.5 | as in the raw data |
| `"unitless"` | weights and noise drawn so every variable has variance 1 (Herman et al., 2025) | about 0.5 | about 0.5 |
| `"rescale"` | each variable divided by its standard deviation as it is generated | 0.5 | about 0.5 on sparse graphs |
| `"raw"` | as generated | high | high |

`"unitless"` follows Algorithm 1 of Herman et al. (2025): a variable's weights and noise depend only
on its number of parents, and the ratio of a parent's share of its variance to the noise's has no
bound. It takes the linear functional, up to 1,000 variables, since it keeps their correlation
matrix. A sample's `report` holds its var-sortability and, up to 100 variables, its
$R^2$-sortability, and `andrey.data.sortability.varsortability` and `r2sortability` compute them
for any data and graph. On 30 random graphs of 20 variables at mean degree 2, with 1,000 rows,
$R^2$-sortability averages 0.74 raw or standardized, 0.52 with `"rescale"`, and 0.51 with
`"unitless"`.

#### Interventions

`SCM.do` returns the model under interventions, and its `sample` draws from it.
`andrey.data.interventions.hard` cuts a variable from its parents and sets it to a value, or draws
it from a Gaussian; `soft` keeps the parents and changes the mechanism: it shifts or rescales the
variable's noise, or rescales its parents' weights. `soft(noise_scale=(low, high))` multiplies the
noise of each row by its own draw from `U[low, high]`, the noise interventions of the ICP
simulations (Peters, Buhlmann and Meinshausen 2016, Appendix G). `soft(weights="redraw")` draws each
parent's weight anew, on its own, from the functional's own `weight_range`; the new weights of
Appendix G come from a range of their own, which `soft` does not take. A variable without parents
has no weights to rescale or draw anew. You name a variable by its column in the data `sample`
returns, after the column shuffle, and give values and shifts in the units of those data, whatever
the `scale`. The sample under `do` draws the noise the sample without interventions draws, so every
column the interventions do not reach is the same in the two.

`envs=` on `SCM.sample`, `sample_discrete`, and `sample_mixed` draws several environments into one
dataset: one mapping of interventions per environment, `{}` for none. Each environment draws its own
noise, and the rows are stacked, environment 0 first, with `env`, each row's environment, and
`targets`, each environment's intervened columns:

```python
import andrey.data as data
from andrey.data.interventions import hard, soft

scm = data.SCM(graph=data.graphs.erdos_renyi(d=20, avg_degree=2),
               functional=data.functional.linear(), noise=data.noise.gaussian())
ds = scm.sample(n=[2000, 400, 400], seed=0,
                envs=[{}, {3: hard(2.0, sd=0.2)}, {5: soft(shift=1.0), 8: soft(shift=1.0)}])
ds.env      # 2,000 zeros, then 400 ones and 400 twos
ds.targets  # {0: [], 1: [3], 2: [5, 8]}
```

`"standardize"` and `"rescale"` take their means, standard deviations, and divisors from the model
without interventions on the same noise and apply them to every environment, so a shift in one
environment stays a shift in the data. On discrete data, and on the categorical columns of mixed
data, `hard(category)` or `hard(probs=...)` gives a variable one distribution whatever its parents,
and `soft()` draws its table anew. The true graph is the graph without interventions.

A method that reads the environments cannot tell the true DAG from every other DAG, so score it
against the graph it can identify, which `andrey.data.interventions` computes from the dataset:

| Function | The truth of | What it returns |
|---|---|---|
| `essential_graph(ds)` | `gies`, `igsp`, `ut_igsp` | the interventional essential graph of the environments' target sets: an edge with exactly one end among an environment's targets is directed, and Meek's rules follow |
| `essential_graph(ds, family="singletons")` | `gnies` | the essential graph of the set of all targets: every edge at a target is directed, also one between two targets of the same environment |
| `domain_cpdag(ds)` | `cdnod` | the partially directed graph the environment index identifies: every edge between a changed variable and an unchanged one is directed |
| `domain_pag(ds)` | `fci_jci` | the PAG the environment index identifies, with or without hidden variables; `confounded_index` is the option of the fit, and `index=True` keeps the index as the last node |

```python
from andrey import gies
from andrey.data.interventions import essential_graph
from andrey.metrics import shd

out = gies(ds.data, ds.env, targets=ds.targets)
shd(out.structure, essential_graph(ds))
```

Each takes a dataset drawn with `envs`, in which every column has an environment that leaves it
alone, and assumes that every intervention changes the distribution of its target. Only
`domain_pag` takes hidden variables.

`model_seed=` on `SCM.sample`, `sample_discrete`, and `sample_mixed` keeps one model across
datasets. The model comes from `model_seed`: the graph, the weights or tables, the noise scales, the
column order, and the weights or tables a `soft` intervention draws anew. Each environment draws its
own, and `params` holds those of the model without interventions. `seed` draws only the rows, so
samples with one `model_seed` and different seeds are datasets of one model, with the same true
graph and `params`:

```python
datasets = [scm.sample(n=[500, 500], seed=s, model_seed=0, envs=[{}, {3: soft(weights="redraw")}])
            for s in range(10)]
```

#### Missing values

`missing=` on `SCM.sample` and `sample_scm` draws missing values whose missingness graph you know.
The missingness indicator of a column is 1 where its value is missing, and the m-graph adds each
indicator to the causal graph with its parents (Mohan, Pearl, and Tian, 2013). Four mechanisms in
`andrey.data.missingness` set what an indicator may depend on: `mcar` on nothing, `mar` on columns
that are always observed, `mnar` on other columns that can go missing, and `self_masking` on its
own column. `observed` is the share of columns that are always observed, and the others lose about
`rate` of their values. With `form="logistic"`, the default, an indicator is a logistic function of
its parents, as in the masks of Muzellec et al. (2020); with `form="quantile"`, a value goes missing
with probability 0.9 when its one parent is below a quantile and 0.01 otherwise, as in the
simulations of Tu et al. (2019). `parents=` places the indicators yourself, for example at a common
effect of two variables:

```python
import andrey.data as data
from andrey.data import missingness

ds = data.sample_scm(d=20, n=2000, seed=0, density=2, missing=missingness.mar(0.2))
ds.data                # NaN where a value is missing
ds.missing.mask        # True where a value is missing
ds.missing.parents     # each column that can go missing: the parents of its indicator
ds.missing.mechanism   # "mar"
```

The mask is drawn after the scaling and the column shuffle, from the seed's own stream, so the same
seed without `missing` gives the complete data, and, for a sample drawn without `screen`,
`missingness.draw(ds.data, mechanism, seed=)` draws its mask again. Every column keeps at least 2
observed values.

#### Measurement columns

`measurements=` on `SCM.sample` and `sample_scm` adds measurement columns: for each variable you
select, a new column that is the variable plus independent noise, the random measurement error
model (Scheines and Ramsey, 2016). `andrey.data.measurement.noisy_children` selects the variables,
by `columns` or by a `share` drawn from the seed, and sets the noise: `noise_scale` is its standard
deviation as a multiple of the measured column's, so a measurement keeps `1 / (1 + noise_scale**2)`
of its variance from the variable in any units, 0.8 at the default 0.5, and `noise` is its family,
Gaussian by default. In the true graph a measurement column is a child of the column it measures:

```python
import andrey.data as data
from andrey.data import measurement

ds = data.sample_scm(d=20, n=2000, seed=0, density=2,
                     measurements=measurement.noisy_children([3, 7], noise_scale=0.5))
ds.data.shape            # (2000, 22): the 20 variables and 2 measurement columns
ds.measurements.parents  # each measurement column: the column it measures
ds.graph                 # the true graph, with an edge from each measured column to its measurement
```

The measurement columns are drawn over the values of the same seed without `measurements`, from the
seed's own streams, and each is scaled as `scale` scales a variable. The columns are then shuffled
once more, the measurement columns with all the others, so no position marks a measurement:
`measurements.parents`, `targets`, and the graph name the columns of the returned data. The other
columns hold the values of the sample without `measurements`, and `provenance["column_order"]`
matches them: a column has the same entry there in the two samples, and a measurement column an
entry of 20 or more here. With `shuffle=False` the measurement columns follow the others. To give a
method a variable only through its measurement, drop the variable's column and its node; the
variable is then a hidden parent of the measurement. `missing=` draws its mask over the measurement
columns too.

## Metrics

`andrey.metrics` scores a result against a known graph. `score(output, truth)` chooses the metrics
from what the two structures carry (their kind, latent nodes, lags, an ordering, weights) and
returns them in one dictionary, with the choice under `family`. The other functions compute one
metric each. Both arguments can be a `StructureOutput`, a structure, or a directed adjacency
matrix, where a nonzero `A[i, j]` means `i -> j`, over the same variables in the same order. A
matrix whose directed edges form a cycle reads as a `digraph`. Wrap a matrix of endpoint marks with
`GraphStructure.from_numpy(M, kind=...)` first.

Two functions score a local answer. `target_edge_scores(output, truth, target)` scores only the
edges at the target: its adjacencies, the edges with both marks right, and the missing, extra, and
wrongly marked edges there, against the truth in the kind the answer identifies. `claim_scores`
scores the claims in `metadata["effects"]`, each that a treatment's effect on an outcome is or is
not zero, against the true DAG's ancestry.

A local method may also leave a question open, so its answers are scored query by query against
the oracle answer, the method's own definition applied to the true graph. `target_oracle(truth,
target, answer)` gives that answer at a target: its Markov blanket, its parents and children, or
its edges in the true DAG, CPDAG, or PAG, with hidden and selection variables when you name them.
`effect_oracle(truth, treatment, outcome)` gives the `effects` record for a pair: whether the effect
is nonzero and identifiable, and the optimal or a valid adjustment set, or the possible parent sets
of the treatment. `answer_scores(answers, oracle)` sorts each query into correct, wrong, incomplete
(a "cannot tell" where the oracle decides, such as an undirected edge where the truth is
directed, never counted as wrong), or abstained, and returns the coverage, the risk, and the net
score, correct minus wrong. It compares the net score with its floor, the better of always
abstaining and always giving the most common oracle answer. `target_answer_scores` and
`effect_scores` apply it to a target's adjacencies and marks and to a pair's fields;
`claim_scores(output, truth, pairs=...)` applies it to claims, and `pooled_answer_scores` adds up
the scores of several targets or datasets. `adjustment_scores(adjustment_set, truth, treatment,
outcome)` scores one adjustment set: whether it is valid in the true graph, and its precision and
recall against the true graph's optimal adjustment set.

| `family` | When | `score` returns |
|---|---|---|
| `undirected` | either graph is `undirected` | the skeleton scores and `shd`, the skeleton SHD: the pairs adjacent in one graph and not in the other |
| `dag` | both graphs are DAGs | skeleton and arrowhead precision, recall, and F1; `shd`; `mec_shd` and `mec_arrowhead_f1`, scored through the CPDAGs; the causal-order scores when the result has an ordering; `coefficient_mae` when both carry weights |
| `cpdag` | either graph is a CPDAG | the skeleton and arrowhead scores and `shd`, with a DAG converted to its CPDAG first |
| `pag` | either graph is a PAG or a MAG | the skeleton and arrowhead scores and `shd`, plus `shd_endpoint` and the scores for bidirected pairs |
| `digraph` | either graph is a `digraph` | the skeleton and arrowhead scores and `shd`, self-loops included |
| `latent` | either graph has latent nodes | `latent_cluster_ari` and the two latent counts |
| `temporal` | both are a `TemporalStructure` | scores per lag, for the lagged and contemporaneous edges, and for the summary graph |

```{eval-rst}
.. currentmodule:: andrey.metrics

.. autosummary::
   :toctree: api
   :nosignatures:

   score
   shd
   skeleton_scores
   orientation_scores
   confounder_pair_scores
   markov_equivalent
   to_cpdag
   causal_order_accuracy
   causal_order_kendall_tau
   causal_order_scores
   coefficient_mae
   direction_accuracy
   decision_rate
   temporal_scores
   latent_cluster_ari
   adjusted_rand_index
   number_of_latents
   target_edge_scores
   claim_scores
   target_oracle
   effect_oracle
   answer_scores
   target_answer_scores
   effect_scores
   pooled_answer_scores
   adjustment_scores
```

## Visualization

`andrey.viz` renders a `GraphStructure` to a self-contained SVG on the package palette; for a
temporal result, draw one lag's graph or its `summary_graph()`. Graphviz places
the nodes when pygraphviz, the `viz` extra, is installed, and a built-in layout otherwise. Latent
variables are hollow, dashed circles. `draw(structure, targets=["x"])` marks the variables an
experiment set: each is a square, and a cross marks the middle of each edge into it. A hard
intervention cuts those edges, and a soft one keeps them; the marks are the same.
`to_graphviz(structure, targets=["x"])` draws the squares. [How to read a causal
graph](guides/graph-types.md#how-to-read-a-causal-graph) lists every mark.

```{eval-rst}
.. currentmodule:: andrey.viz

.. autosummary::
   :toctree: api
   :nosignatures:

   draw
   layout
   to_graphviz
   classify_edge
   SVG
   Palette
```

`andrey.viz.LIGHT` and `andrey.viz.DARK` are the built-in {py:class}`~andrey.viz.Palette`
instances; pass either as `palette=` to override the `dark` flag.

### Chart styling

`andrey.viz.mpl` applies the same palette to matplotlib, so charts and structure diagrams speak one
visual language. matplotlib is the optional `viz` extra (`uv add 'andrey-core[viz]'`); `cycle`
and `rc_params` return plain data and need no import.

```{eval-rst}
.. currentmodule:: andrey.viz.mpl

.. autosummary::
   :toctree: api
   :nosignatures:

   cycle
   rc_params
   use
   context
   cmap
```

## Command-line interface

`andrey run <method>` exposes the same methods from the shell.

| Command | Output |
|---|---|
| `andrey list` | Available methods and their status |
| `andrey run hc --help` | Each input and parameter with its default, type, and one-line summary, and an example |
| `andrey run hc --doc` | The method's full reference: its signature and docstring, as this page shows it |
| `andrey run hc --help --json` | One versioned method contract, without execution |
| `andrey bootstrap hc --data data.csv` | Edge frequencies over refits on resamples, and the averaged graph |
| `andrey markov-check pc.json data.csv` | The p-values of the independences a DAG or CPDAG implies, and whether they pass |
| `andrey --help --json` | Every method contract and the shared CLI contract |
| `andrey config` | Current settings, backend availability, the platform, and the optional extras |
| `andrey config --help` | Environment variables, defaults, effects, and precedence |
| `andrey calibrate` | Measured worker-pool cutoffs (GES, skeleton, RCoT, possible-d-separation, full-graph IAMB, Inter-IAMB, and MMPC, Regime-PCMCI, RESIT, and the CPCM exact search) for this machine, as settings to export |
| `andrey --skill` | The agent guide (`SKILL.md`): methods, settings, how to run and read results |

Each argument's text comes from its entry in the method's docstring, the text this page shows:
`--help` prints the entry's first sentence, and in `--help --json` each parameter carries it as
`title`, the whole entry as `description`, and a `key=value` `example`. The output's `description`
is the docstring's `Returns` section, and a method's `references` list its References section, each
entry as `Surname Year`, `Surname and Surname Year`, or `Surname et al. Year`. Each parameter also
carries its bounds as JSON Schema's `minimum` and `maximum`, or `exclusiveMinimum` and
`exclusiveMaximum`, and the package-wide `concept` it implements. The keys `aliases`,
`choice_aliases`, and `dropped_args` are always empty. `andrey --help --json` and
`andrey config --help --json` list each concept, such as `alpha` or `max_depth`, with the name each
method gives it. `andrey run` rejects a value out of range before the fit. A `target` is a string
or a list of strings, such as `'target=[a,b]'`, and a list returns `multi: true` and `results`, one
per target, in place of `structure` and `metadata`. Each method's contract and `andrey list` row give
`data_kinds`, the data it reads, as listed in the [methods catalog](methods.md).

`--help` selects introspection and `--json` selects the representation: help reads no data or
configuration file and never executes the method, while `andrey run hc --data data.csv --json` runs
hill climbing. `--doc` prints the docstring of the command's function: `andrey run <method> --doc`
the method's, and `andrey bootstrap --doc` and `andrey markov-check --doc` their own. A method's
help, the help of `bootstrap` and `markov-check`, `--help --json`, and `--doc` read the docstrings,
so under `python -OO`, which strips them, they exit with the error code `missing_docstrings`.
Configuration reports list detected backends, not the backend an operation will use.

`andrey bootstrap <method>` takes the inputs, parameters, and options of `andrey run`, and
`--n-resamples`, `--seed`, `--threshold`, `--strict`, `--resampling`, `--sample-fraction`, and
`--block-length`.
Its result is a run's, with the averaged graph as `structure`, plus `bootstrap` (the settings) and
`frequencies` (each edge that appeared in a fit, most frequent first); see
[Bootstrap](#bootstrap).

`andrey markov-check <graph> <data>` takes a DAG or CPDAG from `andrey run <method> -o <file>` or
from a saved result, the data to check it against, and `--indep-test`, `--alpha`, `--categorical`,
`--sample-fraction`, and `--seed`. Its result has `markov_check` (`passed`, `verdict`, the
uniformity test, and `tests`, each independence with its p-value, capped at the 1,000 smallest) and
`run`; `status` is the run's, and the verdict is `markov_check.passed`. See
[Markov check](#markov-check).

Structured help, configuration and calibration reports, and run results carry
`schema_version: "2"`, which versions the command line's JSON separately from the `format_version`
of a saved result. Help and configuration print readable text unless `--json` is given; runs,
listings, and calibration print JSON when piped and accept `--json` on a terminal.

The command reference below is generated from the Typer app.

```{eval-rst}
.. highlight:: text

.. typer:: andrey.cli:app
   :prog: andrey
   :show-nested:
   :preferred: text
```
