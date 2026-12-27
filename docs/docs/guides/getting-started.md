---
name: getting-started
description: Learn a causal graph from real protein measurements and check how far to trust it.
meta:
  type: guide
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# Getting started

This guide learns a causal graph from real measurements, checks it against what biologists already
know, and then tests how far to trust it. Every output on this page is computed when the site is
built. [Concepts](concepts.md) states the problem formally and what each kind of graph claims.

## Install

Andrey installs from PyPI as `andrey-core` (the import root is `andrey`), on Python 3.11 or later.
With [uv](https://docs.astral.sh/uv/), add it to your project (`uv init` creates one):

```shell
uv add andrey-core            # base (pure NumPy)
uv add "andrey-core[torch]"   # torch backend: GPU primitives and CALM
uv add "andrey-core[viz]"     # Graphviz layouts and matplotlib styling
uv add "andrey-core[all]"     # every extra
```

With pip:

```shell
pip install andrey-core            # base (pure NumPy)
pip install "andrey-core[torch]"   # torch backend: GPU primitives and CALM
pip install "andrey-core[viz]"     # Graphviz layouts and matplotlib styling
pip install "andrey-core[all]"     # every extra
```

### PyTorch for a GPU

The `torch` extra needs the PyTorch build that matches your GPU, which an install cannot detect on
its own. uv can: it reads the installed driver and fetches the matching build. With pip, install
PyTorch from its own index first, choosing the build for your CUDA version or `/cpu`:

```shell
UV_TORCH_BACKEND=auto uv pip install "andrey-core[torch]"

pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "andrey-core[torch]"
```

For ROCm, install the matching PyTorch build yourself, then `andrey-core`. Andrey has no backend
for Intel GPUs.

### From GitHub

The `main` branch on GitHub holds the latest release:

```shell
uv add "andrey-core @ git+https://github.com/Abel-ai-lab/Andrey@main"
pip install "andrey-core @ git+https://github.com/Abel-ai-lab/Andrey@main"
```

The distribution is `andrey-core`. After the `@`, name any branch, tag, or commit to install that
one.

### From source

Build the wheel and the source distribution yourself, then install the wheel:

```shell
git clone https://github.com/Abel-ai-lab/Andrey
cd andrey
uv build                                  # writes both to dist/
uv pip install dist/andrey_core-*.whl     # into the active environment
```

To work on Andrey itself, `uv sync` in the clone sets up a development environment instead; see
[CONTRIBUTING](https://github.com/Abel-ai-lab/Andrey/blob/main/CONTRIBUTING.md).

## The data

Sachs and colleagues (2005) measured 11 proteins and phospholipids in 853 single human immune
cells. Biologists had already mapped how these molecules signal to one another, so a graph learned
from the measurements can be checked against a known network of 17 links. `load_dataset` downloads
the measurements on first use and caches them; `dataset_info("sachs")` returns their source, license,
and citation without downloading.

```{code-cell} ipython3
import numpy as np
import pandas as pd

import andrey
from andrey.data import load_dataset

sachs = load_dataset("sachs")
sachs.data.head()
```

Each row is one cell and each column one molecule.

## Learn a graph

```{code-cell} ipython3
out = andrey.pc(sachs.data)
print(out)
```

PC starts with every pair of molecules linked. It removes a link when a statistical test finds the
two independent, either alone or given some of their other neighbors. The links that survive form
the graph's skeleton.

Directions are harder to learn. To an independence test, `raf -> mek` and `mek -> raf` usually
look the same, so PC leaves such a link undirected (`--`). The result is a CPDAG: it stands for
every causal graph that independence tests cannot tell apart.

PC orients a link only when a pattern forces it. Here p38 and jnk are not linked, and pkc was not
needed to make them independent. Of the graphs that fit, only one explains that: p38 -> pkc <- jnk,
a collider.

## Use the result

`out.structure` holds the graph. `oriented_edges()` lists each link as (source, target, type), with
the column names:

```{code-cell} ipython3
out.structure.oriented_edges()
```

`to_networkx()` hands the graph to NetworkX, and `to_numpy()` returns its endpoint marks; see
{doc}`graph-representation`.

## Check it against the known network

`andrey.metrics.score` compares a learned graph with a reference graph:

```{code-cell} ipython3
from andrey.metrics import score

scores = score(out.structure, sachs.graph)
shown = ("shd", "skeleton_precision", "skeleton_recall")
{k: round(scores[k], 2) for k in shown}
```

- **Skeleton precision** is the share of learned links that are in the known network.
- **Skeleton recall** is the share of the known network's links that were learned.
- **SHD**, the structural Hamming distance, counts the links to add, remove, or reorient to reach
  the known network. Lower is better.

PC finds 8 of the 17 links in the known signaling network, and none outside it.

A score means little on its own. The graph with no links is the baseline: a graph whose SHD is no
lower has not improved on it by this measure, even if some of its links are right.

```{code-cell} ipython3
empty = andrey.GraphStructure.from_numpy(
    np.zeros((11, 11), dtype=np.int8),
    kind="cpdag",
    labels=sachs.feature_names,
)
score(empty, sachs.graph)["shd"]
```

The directions need more care. These cells saw no intervention, and independence tests on
observational data cannot orient any of the known network's 17 links. Its CPDAG, the most PC or GES
could recover from these cells, leaves every link undirected:

```{code-cell} ipython3
from andrey.metrics import to_cpdag

{kind for _, _, kind in to_cpdag(sachs.graph).oriented_edges()}
```

So PC's collider at pkc disagrees with the known network. If the known network is right, at least
one of PC's independence decisions was wrong. A direction learned from observational data can rest
on a single test. Methods that assume more, such as LiNGAM's non-Gaussian noise, can orient links
that independence tests leave open; {doc}`graph-types` lists the methods that return a fully
directed graph.

## How far to trust it

### The threshold

`alpha` is the significance level of each independence test. PC removes a link when the test
cannot reject independence at that level, so a larger `alpha` removes fewer links:

```{code-cell} ipython3
def summary(graph):
    """Links, precision, recall, and SHD against the known network."""
    s = score(graph, sachs.graph)
    return {
        "links": len(graph.oriented_edges()),
        "precision": s["skeleton_precision"],
        "recall": s["skeleton_recall"],
        "shd": s["shd"],
    }


sweep = {}
for alpha in (0.01, 0.05, 0.1, 0.2):
    sweep[alpha] = summary(andrey.pc(sachs.data, alpha=alpha).structure)
pd.DataFrame.from_dict(sweep, orient="index").rename_axis("alpha").round(2)
```

```{code-cell} ipython3
:tags: [remove-cell]

# The prose below holds only while these do.
assert sweep[0.2]["links"] > sweep[0.05]["links"]
assert sweep[0.2]["recall"] > sweep[0.05]["recall"]
assert sweep[0.2]["precision"] < sweep[0.05]["precision"] == 1.0
```

The extra links a larger `alpha` keeps are partly right and partly wrong: recall rises and precision
falls. No setting is correct in general. Pick `alpha` for the cost of a missed link against the cost
of a false one, and report how the graph changes with it.

### The test's assumptions

PC's default test, Fisher's z, assumes each variable is a linear function of its causes plus
Gaussian noise. (For effects that are not linear, `indep_test` also takes nonlinear tests; the
[API reference](../api.md#conditional-independence-tests) lists them.) These measurements are far
from Gaussian: most are strongly skewed to the right.

```{code-cell} ipython3
sachs.data.skew().round(1)
```

A log transform makes them closer to Gaussian. Learn the graph again from the logged values:

```{code-cell} ipython3
logged = andrey.pc(np.log(sachs.data))
print(logged)
```

```{code-cell} ipython3
:tags: [remove-cell]

# The prose below holds only while these do.
def links(graph):
    return {frozenset(e[:2]) for e in graph.oriented_edges()}


def directed(graph):
    return {e[:2] for e in graph.oriented_edges() if e[2] == "directed"}


assert links(logged.structure) < links(out.structure) <= links(sachs.graph)
assert len(links(out.structure) - links(logged.structure)) == 1
assert directed(out.structure) == {("p38", "pkc"), ("jnk", "pkc")}
assert not directed(logged.structure)
columns = list(sachs.data.columns)
ambiguous = {tuple(columns[i] for i in t) for t in logged.metadata["ambiguous_triples"]}
assert ambiguous == {("plc", "pip3", "pip2")}
```

PC keeps 7 of the 8 links it found before and adds none. It directs none of them: the collider at
pkc is gone, and the one at pip3 is ambiguous, so PC orients neither of its links and lists the
triple in `metadata["ambiguous_triples"]`. The skeleton is the more stable part of the answer. Treat
directions learned from observational data as hypotheses to test.

### A second method

GES reaches a graph a different way: it searches for the graph with the best score, instead of
testing independence.

```{code-cell} ipython3
ges = andrey.ges(sachs.data)
ges.structure.oriented_edges() == out.structure.oriented_edges()
```

On these data GES returns the same graph as PC. Agreement between methods is reassuring but not
proof: GES's score assumes linear-Gaussian data too. The {doc}`../examples/index` compare more
methods, and plot the learned graph beside the known one.

### Resampling

One run gives one graph, and a different sample of cells could give another. `andrey.bootstrap`
refits PC on subsamples, each a random half of the cells, and counts how often each link appears.
`seed` fixes the subsamples, so a rerun gives the same counts:

```{code-cell} ipython3
boot = andrey.bootstrap("pc", sachs.data, n_resamples=100, seed=0)
pd.DataFrame(boot.table()[:8]).round(2)
```

`table()` lists every link that appeared in some resample, with the direction it had there, most
frequent first. Five undirected links appear in 93 to 100 of the 100 resamples, and each arrow of
the collider at pkc in 95. The link between plc and pip3 is the least stable: it appears in 54
resamples, undirected in 48 of them.

`boot.structure` is the averaged graph. Each pair takes the state it has most often, with no edge
counted as one of the states, and the result is then made a valid CPDAG. It holds all eight of
`out`'s links, plc and pip3's among them: the undirected edge between them, in 48 of the 100
resamples, is a little more frequent than no edge, in 46. A stricter threshold asks a link to be
adjacent in more of the resamples, without refitting:

```{code-cell} ipython3
print(boot.average(0.95))
```

```{code-cell} ipython3
:tags: [remove-cell]

# The prose below holds only while these do.
table = pd.DataFrame(boot.table())
undirected = table[table["type"].eq("undirected")].head(5)
assert len(undirected) == 5 and undirected["count"].between(93, 100).all()
arrows = table[table["target"].eq("pkc") & table["type"].eq("directed")]
assert set(arrows["source"]) == {"p38", "jnk"} and arrows["count"].between(90, 100).all()
plc_pip3 = table[table[["source", "target"]].isin(["plc", "pip3"]).all(axis=1)]
assert 50 <= plc_pip3["count"].sum() < 60
assert plc_pip3["count"].max() > 100 - plc_pip3["count"].sum() and plc_pip3["count"].max() < 50
assert links(boot.structure) == links(out.structure)
assert links(out.structure) - links(boot.average(0.95)) == {
    frozenset({"plc", "pip3"}),
    frozenset({"erk", "pka"}),
}
adjacent = 1 - boot.frequency("absent")
columns = list(sachs.data.columns)
assert 0.9 < adjacent[columns.index("erk"), columns.index("pka")] <= 0.95
```

That drops the link between plc and pip3, in 54 of the 100 resamples, and the one between erk and
pka, in 93. Treat the counts as a ranking of the links, not as probabilities.
`resampling="bootstrap"` samples as many cells as the dataset contains, with replacement; a resample
then repeats some cells, so PC's tests see more evidence than it holds and keep weak links more
often than they do on the data.

### Checking a result against the data

A graph implies independences: PC's graph has no link between p38 and jnk, so given the right
variables the two must look independent in the data. `andrey.markov_check` tests the ordered local
Markov independences, each variable and each earlier non-parent given its parents, and asks whether
the p-values are uniform, as they are when all of them hold. The cells that learned the graph would
flatter it, so learn on a random half of the cells and check on the other half:

```{code-cell} ipython3
cells = np.random.default_rng(0).permutation(len(sachs.data))
learn, held = sachs.data.iloc[cells[: len(cells) // 2]], sachs.data.iloc[cells[len(cells) // 2 :]]
check = andrey.markov_check(andrey.pc(learn), held, seed=0)
print(check)
```

```{code-cell} ipython3
:tags: [remove-cell]

# The prose below holds only while these do.
assert check.passed and check.n_tests == 47
```

The data do not reject the 47 independences of PC's graph. That does not show the graph is right:
a graph with extra links implies fewer independences and passes too, so read a pass with the number
of links. A rejection is the informative result, because it means a link is missing or an arrow is
wrong. `check.table()` lists each independence with its p-value, `check.dag` is the DAG whose
independences were tested, and `andrey markov-check` runs the same from the shell. The
[Markov check](../api.md#markov-check) section gives the measured error rates.

## Your own data

Pass a pandas DataFrame, whose column names become the node names, or a NumPy array with one row per
sample and one column per variable. Most methods take that one argument and return the same kind of
result; `multi_group_direct_lingam`, `longitudinal_lingam`, and `jpcmciplus` take a list of
datasets, and the methods under [Environments and interventions](#environments-and-interventions)
also take each row's environment. `andrey list` names the methods, and {doc}`graph-types` explains
which graph each one returns.

### Answers for a few variables

When you need the neighborhood of a few variables rather than the whole graph, `mmpc` returns a
`target`'s parents and children and `iamb` and `inter_iamb` its Markov blanket, testing far fewer
pairs than a whole-graph fit. Pass a list for several targets: each result equals a call for that
target alone, and shared work is done once.

```python
outs = andrey.mmpc(data, target=["pkc", "raf"])
outs[0].metadata["parents_and_children"]
```

Set `andrey.config(n_jobs=...)` to spread the targets over worker processes; the results do not
change with the number of workers.

### Environments and interventions

% concept: env
`boss`, `boss_fci`, `cdnod`, `fci_jci`, `ges`, `gfci`, `gies`, `gnies`, `grasp`, `grasp_fci`, `hc`,
`icp`, `igsp`, `tabu`, and `ut_igsp` take `env`, each row's environment, with one meaning: one label
per row, text or finite numbers, or the name of a column of a DataFrame `data`, which is then not a
variable, or, with `env` left out, the data given as one table per environment (see below).
`andrey run` reads it from `--env`, a column of `--data` or a file. A label that is missing or
infinite raises a `ValueError`. The methods read `env` in one of two ways. `gies`, `gnies`, `igsp`,
and `ut_igsp` read it as interventions: each distinct label is one environment, which changes the
mechanisms of its targets, known or learned, and leaves the others as they are. `icp` reads it as
interventions on any variables, as long as they leave the mechanism of its `target` alone. `cdnod`,
`fci_jci`, `boss`, `grasp`, `ges`, `hc`, `tabu`, `boss_fci`, `grasp_fci`, and `gfci` read it as a
context variable that no data variable causes, the environment index, which joins the search as one
more variable; a numeric label, such as a time step, stays a number. `ges`, `hc`, `tabu`, `boss`,
`grasp`, `gfci`, `boss_fci`, and `grasp_fci` also fit without `env`, and `icp` also takes `target`,
the variable whose parents it finds.

With the environment index, `ges`, `hc`, `tabu`, `boss`, and `grasp` make fewer errors and orient
more edges correctly than the same search on the pooled rows, when each environment shifts a few
variables. `gfci`, `boss_fci`, and `grasp_fci` do so over the data variables, also when a hidden
variable drives the environment, and add a few false arrowheads on small graphs. When the
environments together shift every variable, the index identifies no direction beyond the pooled
graph's.

`gies`, `igsp`, and `ut_igsp` take `targets` as a mapping from each label of `env` to a list of its
variables, by name or position, with `[]` for an observational environment; as the name of a column
whose cells give each row's variables, from whose distinct values `env` follows when you leave it
out; or as a 0/1 matrix shaped like `data`. A key that is not a label of `env` raises a
`ValueError`. `gies` and `igsp` need every environment's targets, so `env` without `targets`, and an
environment the mapping leaves out or gives `None`, raise one too; `ut_igsp` reads an environment
the mapping leaves out or gives `None` as one whose targets it learns, and still needs an
observational one. `gnies` takes the same forms of `targets`, but for the targets it knows: an
environment the mapping leaves out or gives `None` has unknown targets, which it learns, and
`targets=None`, the default, learns them all. When the labels of `env` are numbers, a text key
names the label it spells, so `"0"` names the label `0` and a mapping read back from JSON passes as
it is. `icp` takes `targets` in the same forms but reads only whether an environment intervened on
its `target`: it leaves such an environment's rows out, and keeps an environment whose targets are
unknown. `andrey run` takes a mapping as `targets=`, a JSON object inline or in a file, or as
`targets` in `--config`, and reads an `--env` of whole numbers as integers.

```python
out = andrey.gies(data, env, targets={"observed": [], "knockout": ["x"]})
out = andrey.gies(data, targets="target")  # a column naming each row's targets, "" if none
out = andrey.cdnod(data, "site")  # a column of labels; numbers such as a time step stay numbers
out.metadata["changing_variables"]  # the variables whose mechanism changes across the sites
out = andrey.boss(data, "site")  # BOSS with the same index; boss(data) fits without env
out = andrey.gnies(data, "site")  # targets unknown: learned, in metadata["changing_variables"]
out = andrey.icp(data, env, target="y")  # the parents of y; its p-values in out.metadata
```

`ut_igsp` calls the rows of one environment a setting. Map an observational environment to `[]`, a
setting to the targets you know, and a setting whose targets you do not know to `None`:

```python
from andrey import ut_igsp

result = ut_igsp(data, "condition", targets={"control": [], "drug": ["dose"], "knockout": None})
result.metadata["targets"]  # each environment's targets, known and learned, by its label
```

In Python, every method that takes `env` also takes each environment's rows apart as `data`, in
place of one table and `env`: a list of DataFrames or 2-D arrays, each labeled by its position
`0, 1, ...`, or a dict from each label to its table. `env` is then left out, and `targets` is a
mapping from those labels, or `None`. DataFrames need the same columns, in any order, which take
the first one's order, and a column of the `category` type in each keeps it, with every
DataFrame's categories; arrays need the same number of columns. The rows are stacked in the order
of the list or dict, so the fit is the one on the stacked table with `env` naming each row's
label.

```python
out = andrey.gies([observed, knockout], targets={0: [], 1: ["x"]})
out = andrey.ut_igsp({"control": control, "drug": drug}, targets={"control": [], "drug": None})
```

#### Three or more environments

With two environments, it does not matter what the labels are. With three or more, the test and the
score decide how the methods with an environment index read them, and no choice is best for all
data:

| Reading | Fits | Gives up |
| --- | --- | --- |
| Numbers, the default | Labels whose order matters, such as time steps or doses, and a label of its own for every row | Changes that do not follow the order: a shift in a middle environment alone usually goes unnoticed, and the search can add edges to explain it |
| Categories, `"degen_gauss"` | Sites, batches, or experiments, in no order, with many rows each | Some steady drifts across many environments, mostly in the methods that take a `score_func`; changes in a variance or in the size of an effect |
| Categories, `"cond_gauss"` | The same, when variances or effects change too | Accuracy when only the means shift, except in `cdnod`; it needs more rows per environment |

Text labels are read as numbers too, by their alphabetical order, and so are the positions in a list
of tables. When you declare categorical columns, the default test and score already read the
environments as categories. To choose, name the test in `cdnod` and `fci_jci`, the score in `ges`,
`hc`, `tabu`, `boss`, and `grasp`, and both in `gfci`, `boss_fci`, and `grasp_fci`:

```python
out = andrey.cdnod(data, "site", indep_test="degen_gauss")
out = andrey.ges(data, "site", score_func="degen_gauss")
out = andrey.gfci(data, "site", indep_test="degen_gauss", score_func="degen_gauss")
```

If you are not sure which reading fits, fit two and compare `metadata["changing_variables"]`, or
`metadata["index_edges"]` for the methods that allow hidden variables: a variable that only one of
them lists depends on the choice.

## Background knowledge

What you already know about the system narrows the search. Pass it as an `andrey.Knowledge`,
naming each column by its label, a string, or by its 0-based position, an integer. The
[background knowledge notebook](../examples/knowledge) shows tiers orienting a graph that the data
alone leave undirected.

```python
from andrey import Knowledge, pc

knowledge = Knowledge(
    required=[("smoking", "tar")],          # edges the graph must have
    forbidden=[("cancer", "smoking")],      # edges it must not have
    tiers=[["age", "sex"], ["smoking"], ["tar", "cancer"]],  # no edge into an earlier tier
)
result = pc(data, knowledge=knowledge)
```

`allowed` lists the only pairs that may be adjacent; listing a pair permits an edge but does not
require one. A short list narrows the search, which can make it faster. PC, FCI, and CD-NOD start
their adjacency search from the allowed pairs, so you can screen first and then search inside the
pairs that survived: `Knowledge.from_skeleton(pc(data, max_depth=1))`. `max_depth` is the maximum
conditioning-set size of those three methods' tests and of GFCI's, the cap pcalg names `m.max` and
causal-learn's FCI names `depth`. Do not screen for GES or GFCI: limited to a list of pairs, they
can direct edges the wrong way even when the list is right ({py:class}`~andrey.Knowledge` explains
why).

The result honors every part: a required edge is there and directed, a forbidden one is not, and a
pair outside `allowed` is not adjacent. In a CPDAG, the edges the knowledge decides are directed and
Meek's rules direct the edges that follow, which gives the maximally oriented PDAG (MPDAG): the DAGs
of the equivalence class that satisfy the knowledge. IAMB, Inter-IAMB, and MMPC return undirected
graphs with a `target`, with `structure="skeleton"`, the default of `mmpc`, and with
`structure="moral"`, a choice of `iamb` and `inter_iamb`: a required edge is there without a
direction, and tiers and edges forbidden one way, which constrain orientation, do not change them.
With `structure="cpdag"`, the default of `iamb` and `inter_iamb`, they direct the edges the
knowledge decides, as in any CPDAG. In a PAG, a forbidden `a -> b` puts an arrowhead at `a`
and can leave a circle at `b`. Knowledge that contradicts itself, such as a required edge into an
earlier tier, raises a `ValueError` before the search runs. In PC, CD-NOD, and FCI, knowledge whose
directions close a cycle over the edges the search kept raises one after the adjacency search.
Labels stay attached to their columns, so the same knowledge fits the table in any column order. A
label is the column name as text: name a column called `1` with `"1"`, as the integer `1` is the
second column. On the command line, give a JSON object inline or as a file:
`andrey run pc --data data.csv knowledge=knowledge.json`.

Knowledge can also state causal paths rather than edges. `required_paths` lists the pairs `(a, b)`
in which `a` causes `b`, directly or through other variables, and `forbidden_paths` the pairs in
which it does not:

```python
knowledge = Knowledge(
    required_paths=[("smoking", "cancer")],  # smoking causes cancer, directly or not
    forbidden_paths=[("tar", "age")],        # tar causes age by no path
)
result = pc(data, knowledge=knowledge)
result.metadata["ancestor_clauses"]
```

The methods whose result is a CPDAG (PC, CD-NOD, GES, XGES, HC, Tabu, MMHC, RSMAX2, BOSS, GRaSP,
exact search, and IAMB, Inter-IAMB, and MMPC with `structure="cpdag"` and no `target`) honor them:
of the DAGs the graph they found stands for, they keep those that meet every claim and return their
MPDAG (Fang, Zhao, Liu, and He, 2025), so an edge is directed when all of those DAGs direct it
alike. With an undirected result, which the claims cannot restrict, IAMB, Inter-IAMB, and MMPC raise
`NotImplementedError`. Some claims cannot be shown by directing edges. If `smoking` causes `cancer`
exactly when it is a direct cause of `tar` or of `gene`, and the data leave both edges undirected,
`metadata["ancestor_clauses"]` lists the claim as `["smoking", ["gene", "tar"]]`. The result is the
class the search found, restricted, not a new search for the best class that meets the claims. A
claim directs edges of the graph the search found, and where that graph is wrong, a true claim can
direct an edge the wrong way: in our measurements, 1 to 11% of the edges true claims directed.

When hidden common causes are possible, `confounded` lists the pairs that share one, a variable
that is not in the data; a common cause that is in the data does not make the pair adjacent. The
PAG methods (FCI, FCI-JCI, GFCI, BOSS-FCI, GRaSP-FCI, and LPCMCI over lagged links) honor all three
parts:

```python
from andrey import fci

knowledge = Knowledge(
    required_paths=[("smoking", "cancer")],
    confounded=[("diet", "exercise")],  # a hidden common cause
    forbidden_paths=[("diet", "exercise"), ("exercise", "diet")],  # neither causes the other
)
result = fci(data, knowledge=knowledge)  # diet <-> exercise
```

On a pair the tests keep, a required path makes the edge `smoking -> cancer` and a forbidden path
puts an arrowhead at its cause; no test removes a `confounded` pair. These marks and checks assume
no selection bias: the samples were not kept or dropped by the value of a variable the measured ones
cause. DirectLiNGAM and multi-group DirectLiNGAM read `required_paths` and `forbidden_paths` to
narrow the causal order, as their paper describes (Shimizu et al., 2011). Every other method raises
`NotImplementedError` for a part it does not honor, naming the methods that do. The parts are
supported wherever true claims [measured no
worse](https://github.com/Abel-ai-lab/Andrey/blob/main/benchmarks/comparisons/knowledge-paths.md)
than the same fit without them and than a reference package given the same knowledge, which is every
method that honors them. Tabu search supports required paths, and IAMB, Inter-IAMB, and MMPC
forbidden paths, each with a difference: with the plain BIC (`ebic_gamma=0`), Tabu search can end at
a lower-scoring graph with more errors where ties between equally scoring moves break another way,
and over many datasets the default order-free ties are as accurate; the blanket methods return a
graph with no consistent extension more often than PC on larger graphs, and a claim there acts only
on an edge, so the class the claims define can move farther than the graph does, though the graph
itself moves toward it. MMHC and RSMAX2 support both parts with one difference: with the plain BIC
(`ebic_gamma=0`) and most true edges given as required, a few more false edges can stay than in a
reference package's fit. The [0.20.0 release
card](https://andrey.abel.ai/docs/benchmarks/0.20.0.html) has the comparisons. A path claim says
less than an edge and so directs less: a required path cannot restore an edge the search left out.
When you know the edge itself, state it as `required`.

Knowledge that no graph meets, such as `required_paths` that lead in a cycle, raises a `ValueError`
before the search. A true claim can still be one the graph a fit finds does not meet: on finite
data the tests can remove an edge on the only path from `smoking` to `cancer`. The fit then keeps
its graph, drops the claim, warns with `KnowledgeWarning`, and lists it:

```python
result.metadata["unmet_knowledge"]  # [] when every claim is met
# [["required_paths", "smoking", "cancer"]]
```

When only some claims hold together, a CPDAG method keeps them in order, `required_paths` and then
`forbidden_paths`, each by column position.

On finite data the tests of PC, CD-NOD, IAMB, Inter-IAMB, and MMPC can contradict each other and
leave a graph with no consistent extension, one that stands for no DAG. A claim then acts on one
edge: between two variables joined by an edge, `smoking` causes `tar` exactly when the edge is
`smoking -> tar` (Fang and He, 2020). A claim on a pair joined by an undirected edge directs it,
Meek's rules follow, and `metadata["edge_claims"]` lists the claims applied this way. A claim on a
pair that is not adjacent, a claim against an edge the data directed, and claims that conflict with
each other are dropped and listed in `metadata["unmet_knowledge"]`. The result is not guaranteed to
stand for a DAG, as the graph found did not.

The time-series methods read the knowledge as links between lagged variables. A third entry gives an
edge its lag: `("x", "y", 1)` is the link from `x` at time `t - 1` to `y` at time `t`, and lag `0`
is the same step, except in PCMCI and Granger, which learn no same-step links. A forbidden pair
without a lag holds at every lag, and a required link names its lag. Tiers and `allowed` hold at
every lag, and a variable's links to its own past stay allowed:

```python
from andrey import Knowledge, pcmciplus

knowledge = Knowledge(
    forbidden=[("y", "x", 1)],     # no link from y at t - 1 to x at t
    required=[("x", "y", 0)],      # x drives y within a step
    tiers=[["temperature"], ["x", "y"]],
)
result = pcmciplus(series, tau_max=2, knowledge=knowledge)
```

## Data types

Each test and score reads the columns as one kind of data:

| Data | `indep_test` | `score_func` |
|---|---|---|
| Continuous | `fisherz` (the default when no column is categorical), `student_t`, `normal_scores` (monotone effects, any marginals); for nonlinear effects, `kci`, `rcot`, `cmiknn`, `gpdc`, `gcm` (experimental), `wgcm`, and `pcm` | `bic` (the default when no column is categorical), `normal_scores` (monotone transformations of Gaussian columns) |
| Categorical | `chisq`, `gsq` (the default when every column is categorical) | `bdeu` (the default when every column is categorical), `discrete_bic` |
| Mixed | `cond_gauss` (the default when some columns are categorical, except in the methods below), `degen_gauss` | `cond_gauss` (the default when some columns are categorical, except in `mmhc` and `rsmax2`), `degen_gauss` |

{{ indep_test_names }} take the tests, except `normal_scores` in `cdnod`, `fci_jci`, `igsp`,
`ut_igsp`, and `jpcmciplus`, whose tests read several environments at once; {{ score_func_names }}
take every score, except `normal_scores` in `gies`, which scores each variable on the rows without
an intervention on it. The ranks of `normal_scores` model one distribution, so neither option takes
an `env`.
`gfci`, `boss_fci`, `grasp_fci`, `mmhc`, and `rsmax2` take a score and a test that read the same
kind of data, such as `andrey.gfci(data, score_func="bdeu", indep_test="chisq")`; with
`score_func="normal_scores"` and `indep_test="normal_scores"`, both read each column's normal
scores, so a strictly increasing transformation of any column leaves the graph unchanged.

### Categorical data

Each distinct value of a column is one category. A column may hold whole numbers, which need not
start at 0, or, in a DataFrame, text, booleans, or a pandas `category`.

### Default test and score

`indep_test=None` and `score_func=None`, the defaults, pick from the column types you declare: a
column is categorical when `categorical=[...]` names it, by label or 0-based position, or when it is
a DataFrame's `category`, `bool`, or text column. A pandas `object` column counts as text even when
it holds numbers; convert it with `astype(float)` to read it as numbers. When every column is
categorical, the tests default to `gsq` and the scores to `bdeu`; when some are, both default to
`cond_gauss`, the conditional Gaussian, except in `iamb`, `inter_iamb`, `mmhc`, `rsmax2`, `igsp`,
`ut_igsp`, `pcmci`, `pcmciplus`, and `lpcmci`, where they default to `degen_gauss`, the degenerate
Gaussian; otherwise to `fisherz` and `bic`. Values never decide: a column of counts or ratings stays
numbers until you declare it. An `indep_test` or `score_func` you pass is always the one used. The
result's `metadata["indep_test"]` and `metadata["score_func"]` name the test and the score the fit
used, the one picked for `None` included.

### Mixed data

With continuous and categorical columns, choose a mixed-data test or score, such as `andrey.pc(data,
indep_test="cond_gauss")` or `andrey.ges(data, score_func="cond_gauss")`. The degenerate Gaussian
(`degen_gauss`) turns each categorical column into indicator columns and treats every column as
Gaussian, so it suits effects that are linear and add up across categories. The conditional Gaussian
(`cond_gauss`) gives each combination of categories its own Gaussian, so a category can change a
variable's spread as well as its mean. [Tests and scores for mixed
data](../api.md#tests-and-scores-for-mixed-data) says which one suits which data, where each is
weak, and in which methods it is supported. With either score, `hc` and `tabu`, and so the score
phase of `mmhc` and `rsmax2`, give no categorical column a continuous parent: where your categorical
variables have continuous causes, use `ges`.

### Marking the categorical columns

Name them with `categorical`, by label (the column name as text) or 0-based position:
`andrey.pc(data, indep_test="cond_gauss", categorical=["smoker", "region"])`. Without `categorical`,
a mixed-data setting reads a DataFrame's `category`, `bool`, and text columns as categorical, since
their type declares them. Values never declare a column: a column of whole numbers that you have not
declared is continuous, so `andrey.pc(df, indep_test="cond_gauss")` reads the same columns as
`andrey.pc(df)` does when it picks `cond_gauss`. Pass `categorical=[]` for no categorical column.
The result's `metadata["categorical"]` lists the categorical columns it read.

A declared column needs a test or score that reads categories. A test or score for continuous
data, such as `fisherz` or `bic`, raises `ValueError` on a column you declare categorical, whether
`categorical` names it or its type does, since it would read the categories as numbers. Leave the
setting as `None` to pick a categorical or mixed-data one, or pass `categorical=[]` to read every
column as numbers. A categorical test or score, such as `chisq` or `bdeu`, reads every column as
categorical, declared or not.

A mixed-data setting that finds no categorical column, or gets `categorical=[]`, warns and runs as
its linear-Gaussian form: both tests become the likelihood-ratio form of the partial-correlation
test, close to `fisherz`, and the degenerate Gaussian score becomes the BIC.

### Integer-coded columns

Every method that reads columns as numbers, the default test and the linear-Gaussian BIC included,
reads a column of codes such as 0, 1, 2 as numbers, which assumes the categories are ordered and
evenly spaced. When columns of at most 10 distinct whole numbers reach such a method, or the
continuous part of a mixed-data setting, a one-time `DataTypeWarning` names those columns; if they
are categories, declare them with `categorical=[...]` or a pandas `category`, and the default test
or score switches to a categorical or mixed-data one.

### From the command line

The same settings are `key=value` arguments, such as
`andrey run pc --data data.csv indep_test=cond_gauss 'categorical=[smoker,region]'`. The data file
holds numbers only, so code each category as a whole number and name those columns in `categorical`.
The JSON result lists the categorical columns under `metadata.categorical` and the warnings under
`run.warnings`.

## Missing values

Mark a missing value with `NaN` or pandas' `NA`, or, for `andrey run`, leave its field empty or
write `NA` or `N/A` in the data file. {{ missing_methods }} accept missing values: each
conditional-independence test reads only the rows where all of its variables are observed (test-wise
deletion), which is valid when values are missing completely at random. The argument `missing` names
the handling: `pc` also takes `missing="mvpc"`, a correction for values that are missing for a
reason, and {{ em_methods }} take `missing="em"`, structural EM. Every other method refuses missing
values with a message that says what to do instead. A pair that no test with enough rows could
decide, as two columns never observed together, is left out of the graph and listed in
`metadata["undecided_pairs"]`, and an edge that a conditioning set no row could test might have
removed is listed in `metadata["possibly_separable"]`. The [Missing values](missing-values.md) guide
maps your data and the reason for its gaps to a handling and its assumptions.

## Backends and parallelism

Andrey reads its numeric backend and its worker count from `andrey.config`, or from the
`ANDREY_BACKEND` and `ANDREY_N_JOBS` environment variables;
[Configuration](../configuration.md) lists every setting. With more than one
worker, GES, GFCI, the skeleton search of PC and the methods built on it, the
possible-d-separation step of FCI, FCI-JCI, and GFCI, the full-graph search of IAMB, Inter-IAMB, and
MMPC, the variables of PCMCI, the starts of Regime-PCMCI, RESIT, and the exact search of CPCM run
their larger passes in worker processes and return the same result as with one worker;
[Parallel search](../configuration.md#parallel-search) lists the methods and tests that use them.

Starting the worker processes re-imports the script that started them. A script that runs with
more than one worker (`ANDREY_N_JOBS` above 1, or `-1` for every core) must put its entry
point under the `__main__` guard:

```python
import andrey
from andrey.data import load_dataset


def main():
    X = load_dataset("sachs").data
    andrey.ges(X)


if __name__ == "__main__":
    main()
```

Without the guard the re-imported script starts the fit again, the workers fail to start, and the
fit stops with `RuntimeError: parallel-search workers failed to start`. A fit starts workers only
when a pass reaches its work cutoff, so an unguarded script runs on small inputs and fails on
larger ones. `andrey.bootstrap` starts its workers on any input.

## Known limits

On the large sparse benchmark graphs, GES with the standard BIC (`ebic_gamma=0.0`) kept many false
edges. The default extended BIC, `ebic_gamma=1.0`, adds a penalty that grows with the number of
variables, as the {py:func}`~andrey.ges` page describes. On linear-Gaussian data from Erdos-Renyi
graphs with mean degree 2, PC's median errors stayed below the empty graph's through 400 variables
with 2,000 rows, and its fits finished within 1 h on 4 cores through 1,600; with 10 rows per
variable, FCI's stayed below the empty graph's through 200 variables. Each method's API page states
the data and sizes it was measured on, the largest sizes where its errors stayed below the empty
graph's, and what ended each measurement. See [Known limits](../benchmarks/0.1.0.md#known-limits).

## References

- [Sachs et al. (2005), Causal Protein-Signaling Networks Derived from Multiparameter Single-Cell
  Data][sachs].
- [Spirtes, Glymour, and Scheines (2000), Causation, Prediction, and Search][pc]: the PC algorithm.
- [Chickering (2002), Optimal Structure Identification With Greedy Search][ges]: GES.
- [Shimizu et al. (2006), A Linear Non-Gaussian Acyclic Model for Causal Discovery][lingam].
- [Meek (1995), Causal Inference and Causal Explanation with Background Knowledge][meek]: Meek's
  rules with background knowledge.
- [Perkovic, Kalisch, and Maathuis (2017), Interpreting and Using CPDAGs with Background
  Knowledge][mpdag]: the MPDAG.
- Shimizu et al. (2011), DirectLiNGAM: A Direct Method for Learning a Linear Non-Gaussian
  Structural Equation Model, Journal of Machine Learning Research 12: DirectLiNGAM with prior
  knowledge.
- Fang, Zhao, Liu, and He (2025), On the Representation of Pairwise Causal Background Knowledge
  and Its Applications in Causal Inference, Journal of Machine Learning Research 26(229): path
  claims in a CPDAG.
- Fang and He (2020), IDA with Background Knowledge, Proceedings of the 36th Conference on
  Uncertainty in Artificial Intelligence, PMLR 124: a path claim on an adjacent pair.

[sachs]: https://doi.org/10.1126/science.1105809
[pc]: https://doi.org/10.7551/mitpress/1754.001.0001
[ges]: https://jmlr.org/papers/v3/chickering02b.html
[lingam]: https://www.jmlr.org/papers/v7/shimizu06a.html
[meek]: https://arxiv.org/abs/1302.4972
[mpdag]: https://arxiv.org/abs/1707.02171
