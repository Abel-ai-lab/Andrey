# Development

How the code fits together, the common changes, how a method is tested, how a release is put
together, and how AI tools are used. [`CONTRIBUTING.md`](CONTRIBUTING.md) walks a contributor from
a fork to a pull request, [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) the website, and
[`AGENTS.md`](AGENTS.md) the repository's conventions.

## Repository layout

- `src/andrey/`: the library and its public API.
- `tests/`: correctness checks; the release pull request runs all of them, and other pull
  requests all but the `release`-marked ones. `tests/tools/` holds the tests of the repository's
  own tools: the check of changes to tests, the identity check, the release gates' workflows, and the
  notebook check; they run on Linux.
- `qa/`: the pre-release quality gate, the identity check, baseline capture, and calibration.
- `benchmarks/`: comparisons with other packages and older Andrey builds.
- `examples/`: the notebooks.
- `apps/`: the generators of the documentation's interactive examples and the README's blocks.
- `docs/` and `site/`: the website, one Sphinx project in `docs/` (the documentation in
  `docs/docs/`), with the homepage's template and content generators in `site/`.

## One source of truth

Each public method (`andrey.pc`, `andrey.ges`, ...) is a facade in `src/andrey/api/` with one
typed [`MethodSpec`](src/andrey/spec/registry.py) per name in `andrey.api.__all__`.
`src/andrey/spec/generate.py` builds every agent interface from the registry: the JSON tool schema
(`--help --json`), the agent skill (`andrey --skill`), and the flags of `andrey run`, `list`,
`config`, and `calibrate`. The text of each argument is its entry in the facade's docstring, which
`andrey run <method> --help`, `--help --json`, `--doc`, and the API reference all read; the registry
holds none. The `references` of `--help --json` are the docstring's References section, each entry
as `Surname Year`. Every `ANDREY_*` variable is described once, in
[`src/andrey/spec/environment.py`](src/andrey/spec/environment.py), and reaches the same surfaces.
Edit the spec and the docstring, not the surfaces.

| File | Role |
|---|---|
| `src/andrey/spec/models.py` | The frozen Pydantic models: `MethodSpec`, `DataSpec`, `InputSpec`, `ParamSpec`, `OutputSpec`, `EnvVarSpec`. |
| `src/andrey/spec/registry.py` | One `MethodSpec` per public method; parameter defaults are the source of truth. |
| `src/andrey/spec/concepts.py` | The package-wide parameter rules: one `Concept` per shared parameter or behavior, with its template `ParamSpec`, the suitable and exempt methods, and each cell that still differs. |
| `src/andrey/spec/environment.py` | Every `ANDREY_*` variable, and the precedence rules (`PRECEDENCE`). |
| `src/andrey/core/env.py` | One parser per `ANDREY_*` variable, used by the package, `andrey config`, and `andrey run`. |
| `src/andrey/spec/generate.py` | `to_json_schema` / `help_schema` / `render_skill`; `SCHEMA_VERSION`, the exit codes, and each command's invocation. |
| `src/andrey/spec/docstrings.py` | Reads each argument's docstring entry and the `Returns` section, takes an entry's first sentence, and renders reST as plain text for the CLI and the schema. |
| `src/andrey/cli.py` | The `andrey` console script (Typer): `list`, `config`, `calibrate`, `run`, `bootstrap`, and `markov-check`; `run` and `bootstrap` validate `<method>` and its `key=value` overrides (and `--config`) against the registry. |
| `src/andrey/resample.py` | `andrey.bootstrap` and `BootstrapOutput`: the refits on resamples, the counts of each edge by endpoint marks, and the averaged graph, a valid graph of the method's kind. |
| `src/andrey/markov.py` | `andrey.markov_check` and `MarkovCheckOutput`: the independences a DAG or CPDAG implies, tested against the data. |

### Counts and lists on the pages

A page that states a fact about the methods, such as how many there are, how many are supported,
or which ones a family holds, computes it from the registry when it is built; no page types it in.
A typed count goes stale without failing anything when a method is added or promoted.

- `docs/conf.py` gives the documentation pages substitutions from `_methods_text`:
  `{{ method_count }}`, `{{ n_supported }}`, `{{ supported_methods }}`, and the methods each
  predicate of `METHOD_LISTS` selects, such as those that take `indep_test`, as
  `{{ indep_test_methods }}` in prose names and `{{ indep_test_names }}` in code names. A page
  that lists such methods uses the substitution; a method without a prose name in `PROSE_NAMES`
  stops the build.
- `site/build.py` computes the homepage's counts (the supported methods and the families) and its
  featured method per family (`featured_methods()`, which the methods catalog shares), and the
  comparison page's distinct methods: the supported ones, where `COUNTED_WITH` names the methods
  that count with the one they extend.
- `site/build.py` also writes the methods catalog (`docs/methods.md`): every method by family, and
  the kinds of data each reads, `MethodSpec.data_kinds`, which the registry derives from the
  method's inputs, tests and scores, `missing` argument, and result, so no kind is set by hand.
- `apps/build_launch.py` writes the README's and `ROADMAP.md`'s generated blocks between their
  markers; `--check-readme` and `tests/unit/test_launch_material.py` fail when a block drifts.

A number that cannot come from the registry, such as another package's method count or a planned
method, sits in one named constant beside the code that prints it, with a comment saying where it
was read.

### The agent skill

`andrey --skill` prints a `SKILL.md`, with the front matter an agent needs to install it, covering
the command-line loop, reading a result (every edge type and its symbol), choosing a method (one
line per method), the `ANDREY_*` variables, and the exit codes. `render_skill` builds it from the
specs, so a new method or variable reaches it without an edit. To install it for an agent:
`mkdir -p ~/.claude/skills/andrey && andrey --skill > ~/.claude/skills/andrey/SKILL.md`.

An agent that has only run `pip install andrey-core` finds it from `help(andrey)`, whose docstring
(`src/andrey/__init__.py`) holds a quick start and names `andrey --skill` and
`andrey --help --json`, and from the PyPI summary (`pip show andrey-core`), which gives the import
name. `tests/unit/test_cli.py` runs the quick start and every `andrey ...` command the docstring
names.

`tests/unit/test_spec_generate.py` checks that it lists every method and variable, opens with the
front matter, and explains exactly the edge types a result can carry; `tests/unit/test_cli.py`
checks that `andrey --skill` prints it. Before a release that changes it, give a coding agent a
dataset and a question (Gaussian data, a hidden-confounder worry, non-Gaussian data, a time
series) with and without the skill, and check that it picks a fitting method, runs it through
`andrey run`, and reads the result correctly. The prompts and datasets stay outside the
repository.

## Drift guards

`tests/unit/test_spec_registry.py` keeps the registry and the live API in agreement:

- The registry and `andrey.api.__all__` name the same methods.
- Each spec's data inputs, keyword parameters, and **defaults** match `inspect.signature`
  (positional-or-keyword -> a `DataSpec` input, keyword-only -> a `ParamSpec`; no facade takes
  `**params`).
- Shared concepts stay consistent: `alpha` is a float; seeds are nullable ints.
- `tests/unit/test_concepts.py` checks every concept in `src/andrey/spec/concepts.py` against
  every method: a suitable method has the template's name, type, default, and bounds, or the
  deviation recorded for it, and its docstring entry states the concept; an exempt method lacks
  it; each recorded deviation still holds; and every paragraph of `docs/docs/api.md` marked
  `% concept: <key>` names exactly the methods that take the concept.
- Every `ANDREY_*` variable the source reads has an `EnvVarSpec` and one parser in
  `andrey.core.env`.
- Every method has a status, a **When to use.** paragraph, and a **Limitations.** paragraph; the
  status checks are listed under [Test a method](#test-a-method).

`tests/unit/test_spec_generate.py` keeps the generated surfaces consistent with the specs.

## Docstring standard

Public `andrey.api` facades carry a NumPy-style docstring (`ruff.toml` pins `convention = "numpy"`
and enforces the `D` rules on `src/andrey/api/**` and the other public modules: `data`, `viz`,
`resample.py`, and `markov.py`). Autodoc renders it; machine-readable metadata lives in the
registry. Every facade docstring has, in order:

- **Summary**: one imperative line naming what it learns and the graph kind ("Learn a CPDAG ...").
- **Extended summary**: a sentence or two on the method, where it helps.
- **Parameters**: every argument with its type or shape and, for enums, the `{"a", "b"}` choices,
  named as in the signature (the drift guard checks them). An entry's first sentence says what the
  argument is in at most 96 characters once rendered as plain text, with no citation and no
  abbreviation that ends in a period; `andrey run <method> --help` prints it as the argument's
  summary. `src/andrey/spec/docstrings.py` reads the entries and renders them, and
  `tests/unit/test_docstrings.py` checks the rule on every method, `bootstrap`, and
  `markov_check`.
- **Returns**: `StructureOutput` (`multi_group_direct_lingam`, one per group; `rpcmci`, a
  `RegimeOutput` with one per regime), naming the wrapped kind (`cpdag`, `dag`, `pag`, temporal)
  and the contents of `.metadata`, and of `.ordering` and `.weighted_adjacency` when the method
  sets them.
- **Raises**: the error taxonomy, noting which `ValueError`s enumerate valid options.
- **Warns**: the warnings the method raises itself, `ExperimentalWarning` when it is experimental,
  the data check's `DataTypeWarning`, and `BoundaryWarning` when a ladder of the method's measured
  boundary ended on a cap. A warning from a layer many methods share, such as a CI test's
  `SampleSizeWarning`, a worker pool's `PerformanceWarning`, `BackendFallbackWarning`, or a
  dependency's convergence warning raised again as `SearchLimitWarning`, is listed in the warnings
  table of `docs/docs/api.md`.
- **Notes**: opens with a **When to use.** paragraph, 2 to 5 sentences giving the method's
  claim from its paper: the data it expects (continuous, discrete, or mixed; i.i.d. or time
  series; observational, interventional, or multi-domain), the model assumptions that matter
  to a user, the scale it is designed for, what it returns, and the method to use outside that
  setting. A **Missing values.** paragraph says whether a `NaN` is read or raises, why, and what
  to do instead. A **Limitations.** paragraph follows, from the measurements
  ([Add a method](#add-a-method), [Mark it supported](#6-mark-it-supported)), in about 80 words:
  one sentence on the kind of data where the method does well and compared with which methods or
  the empty graph, one or two on where it does worse or fails and compared with whom, at most one
  caveat a user needs to avoid a wrong result, and one link to the release card or comparison
  page that holds the numbers. It and **When to use.** do not repeat each other, and it says
  nothing of options that are not benchmarked; an option's assumptions go in that parameter's
  entry. Each
  behavior-selecting parameter says in its entry what each value favors and what it gives up,
  one sentence per value. These paragraphs and entries give no measured numbers and no
  description of a paper's or a benchmark's setup; a value a user sets, such as a default, may
  appear. Limitations is the last paragraph of Notes.
- **References**: the papers the docstring cites.
- **Examples**: a runnable doctest on tiny synthetic data that asserts a stable property (`kind`, a
  shape, `ordering`), never a repr. An example whose result depends on the seed at its settings
  passes `seed=0`; `[torch]`-only ones carry `# doctest: +SKIP`.

A facade has no `See Also`: its **When to use.** paragraph names the methods to use instead.

The sentences that state one rule for many methods come from one table, `SHARED` in
`scripts/docstring_text.py`: the openers of the Raises entries, the `seed`, `knowledge`, and `env`
entries, the closing sentence of **Missing values.**, the `tie_break` record in Returns, and the
shared Warns entries. To change one, edit the table and run
`uv run python scripts/docstring_text.py`, which rewrites every copy and names a method that should
hold one and does not; `tests/unit/test_facade_docstrings.py` fails while a copy differs.

`andrey.pc` is the model. The public core classes autodoc renders (`GraphStructure`,
`TemporalStructure`, `SummaryGraph`, `StructureOutput`, `RegimeOutput`) take the same sections on
their argument-taking methods; `ruff`'s `D` rules are off there, so
`test_public_core_methods_document_their_parameters` pins their `Parameters` to the signatures.

## Common changes

### Add a method

Start from the method's spec (`CONTRIBUTING.md`, "Propose a method"): the peer-reviewed paper that
defines it, the existing implementations, and the setting the paper claims.

1. Implement the facade in `src/andrey/api/<family>.py`, decorated with `@method_spec("<name>")`,
   add its name to `andrey.api.__all__`, and re-export it as `andrey.<name>` in
   `src/andrey/__init__.py`, in its imports and its `__all__`. The wrapper
   (`src/andrey/api/_method.py`) checks every argument against the method's `ParamSpec`, resolves
   a seeded method's seed, gives the experimental warning, picks the `indep_test` or `score_func` a
   call leaves `None` from the declared column types, and sets `metadata["algorithm"]` and
   `metadata["seed"]`, so the facade holds only the method's own logic. A facade with a test or a
   score reads its data, column labels, and knowledge with `fit_inputs` in
   `src/andrey/api/_adapt.py`, and PCMCI, PCMCI+, and LPCMCI with `series_inputs`; one that checks
   another setting between those steps, as `igsp` checks its environments, calls the steps itself
   in that order. A score search that takes an optional `env`, the environment index as a variable
   no data variable causes, runs through `cpdag_search` there, and a score search followed by FCI's
   tests and rules through `fci_hybrid` in `src/andrey/api/constraint.py`.
   Open the docstring's Notes with a **When to use.** paragraph, as the
   [docstring standard](#docstring-standard) describes, and end them with a **Limitations.**
   paragraph: "Not benchmarked yet." and any known structural limit, such as an assumption on the
   data or a cost that grows fast with the size.
2. Add one `MethodSpec` to `src/andrey/spec/registry.py` (copy the nearest sibling; keep defaults
   identical to the signature), with `status="experimental"` until the method is supported. A
   method whose tests delete rows per test sets `DataSpec(missing=True)` and passes `missing=True`
   to its data check. Every data check passes the method's name as `method=`, so a refusal of
   `NaN` names it and data past the measured boundary warn.
   `tests/unit/test_missing_values.py` checks both against the spec. Its
   `column_order`, `tie_break`, and `order_note` fields fill the method's row in the
   [column-order guide](docs/docs/guides/column-order.md): break ties with
   `andrey.core.ties.tie_ranks`, which follows `andrey.config.tie_break`, and set `tie_break=True`;
   `tests/unit/test_column_labels.py` checks both fields on every method.
   List the method in `src/andrey/spec/concepts.py` under each concept, as suitable (taking the
   template with `concept_param`, or a recorded deviation) or exempt with the reason;
   `tests/unit/test_concepts.py` names each concept that does not list it.
3. Run `uv run pytest tests/unit/test_spec_registry.py`, which names whatever is missing. The CLI,
   the schema, and the skill pick up the method on their own.
4. Test it as [Test a method](#test-a-method) describes.

### Change an existing method

`qa/method_change.py` fits the method on the release branch and on the change, on the same datasets,
and gives a verdict on the results; [`qa/README.md`](qa/README.md#changes-to-a-method) has the rule
and what it can miss. The command runs on the author's machine, after the last edit to the code, on
a committed tree that has the release branch merged in:

```shell
git fetch
uv run python -m qa.method_change <NAME> --old origin/release/<x.y.z> -o qa/method_changes/<NAME>.json
```

A name with a space goes in quotes, and `CALM` needs the `torch` extra. A change to code that
several methods share runs once for each of them. The verdict decides what follows:

- **`equal`** (a speed change, a refactor): no record and no accuracy comparison are needed. The
  compare of `qa/identity.py` adds the column orders, the worker counts, and the larger dataset
  ([Speed up a method](#speed-up-a-method)).
- **`fewer errors`** (a fix, another search step): the pull request commits the record and states
  the verdict. A test in `tests/recovery/` fails on the old build and passes on the new one, and a
  recorded output that changed is recaptured ([Recorded outputs](#2-recorded-outputs)).
- **`graphs equal`, `no fewer errors`, or `worse`**: the pull request commits the record, whose
  check fails, and gives the reason for the change, such as a fix that follows the method's paper.
  A maintainer decides.
- **`incomplete`**: the report names the errors to look into first.

When a change is revised, a run with its previous commit as `--old` and another output file shows
whether the revision gives back part of the gain.

A new option also needs a benchmark campaign, which compares it with the default in the setting it
is for ([Benchmark campaign](#5-benchmark-campaign)). So does a new default of an argument that the
command sets itself, such as `alpha`, because the verdict is then `equal` whatever the default does.
[Change a parameter or default](#change-a-parameter-or-default) lists the files either one touches.

### Speed up a method

Dispatch numeric kernels through `andrey.core.backend` (`docs/docs/configuration.md` gives the
selection rules) and, for the greedy score-based searches, use the shared worker pool in
`src/andrey/search/_parallel.py`. Keep the recovery tests passing and the outputs equal across
Andrey's execution paths, and measure the speedup with a benchmark campaign. `qa/identity.py`
shows the change returns the same bits and makes no more queries: write its manifest on the base
commit and on the change, and compare the two ([`qa/README.md`](qa/README.md#identity)). Tests a
speed change computes ahead and discards do not count: the count is the algorithm's. When the
compare names a fit that differs, record both manifests again with `--checkpoints`: the compare then
names the first stage and piece where the two builds part. A stage of a search is one guarded call
of the private sink `andrey.core._checkpoint.TAKE` in the function every route of the stage passes
through, and a change that moves a stage boundary moves its call with it.

### Change a parameter or default

Change the facade **and** its `ParamSpec` in the same commit; the signature-agreement test fails
when they differ. The parameter's text is its docstring entry alone: `andrey run <method> --help`
prints its first sentence, and `--help --json` gives it whole. A new enumerated value goes in
`ParamSpec.choices`, so the schema, the CLI's `key=value` coercion, and
`andrey run <method> --help` all learn it at once. A parameter that
implements a concept changes in `src/andrey/spec/concepts.py`: bringing a method to the template
deletes its deviation, and `tests/unit/test_concepts.py` fails until it does. A parameter, a
choice, or a data input renamed or removed after a release gets a row in `REMOVED`
(`src/andrey/core/removed.py`): a call that passes the former name fails as an unknown argument or
value does, and the error gives the current name and the release that changed it. The upgrade
guide's tables and the CHANGELOG table of that release list the same row, which
`tests/unit/test_concepts.py` checks. Bounds go in the `ParamSpec`, which the wrapper checks; a
facade checks only what depends on the data or on another parameter.

A method that uses random numbers takes `seed` (`concept_param("seed")`), which makes its spec
`seeded` and `stochastic`, and the wrapper resolves it and records `metadata["seed"]`. A search
that tests independence passes the seed to `make_indep_test`, which gives it to the tests in
`STOCHASTIC_INDEP_TESTS` and only to them, at every place the search builds a test. A method takes
no execution setting such as `n_jobs`; it reads them from `andrey.config`.

### Publish a boundary lane

A release summary with `boundary.ladders` sets where each method's `BoundaryWarning` starts:
regenerate its table with `uv run python scripts/boundary_table.py`, which writes
`src/andrey/api/_boundary_table.py` from the newest such summary. `tests/unit/test_boundary.py`
fails until the table matches it. Every method's data check applies the table, after the input
checks and before the fit.

### Add an environment variable

Read it in the code, then add an `EnvVarSpec` to `environment.py` (and to `PRECEDENCE` if it takes
part in layered selection) and a line to `docs/docs/configuration.md`. The coverage test fails until
the spec exists.

## Test a method

A new method ships as experimental and becomes supported once it passes every step below.
Every step judges the method in the setting it claims: the model, data regime, and scale its paper
states and its **When to use.** paragraph gives (a search built for very large sparse graphs is
measured on those, not on small dense ones).
Its recovery tests, quality-gate cells, and benchmark campaign use that setting, and it is compared
with its reference implementation and the methods that target the same setting, with the empty graph
as a floor. Settings outside the claim are measured for its **Limitations.** paragraph (where it
stops working and what to use instead), not as a pass or a fail.
`tests/unit/test_spec_registry.py` checks most of them and names what is missing: a recovery test
for an experimental method; a **When to use.** and a **Limitations.** paragraph for every
method; and for a supported one, a recorded output, a place in the quality gate, a section in a
release card, rows in a published summary, an example notebook, and an entry under "Supported
methods" in the API reference. Review checks device parity and the card's "Reproduce" table.
[Standards](docs/docs/standards.md) lists, for readers, the requirements every method meets and
the check behind each; a change to a requirement or its check updates that page.

| Step | Where | When it runs | Required for |
|---|---|---|---|
| 1. Recovery tests | `tests/recovery/` | every pull request | experimental |
| 2. Recorded outputs | `tests/recovery/baselines/` | every pull request | supported |
| 3. Device parity | `tests/gpu/` | on a GPU machine | a method with a torch path |
| 4. Quality gate | `qa/quality_gate.py` | before a release | supported |
| 5. Benchmark campaign | `benchmarks/` | on the benchmark machine | supported |
| 6. Mark it supported | registry, docs, published summary | once, in one pull request | supported |

`tests/` checks on every pull request that the API does what it documents: output contracts, input
validation, determinism, fast paths equal to a reference path, and recorded outputs. How well a
method recovers a graph is measured in `qa/` (against itself or known graphs, before a release) and
`benchmarks/` (against other packages and older builds). A pull-request test earns its place by
reaching a code path no other test reaches, on the smallest input that reaches it:

- Parametrize over cases that take different branches (both sides of a size cutoff, each failure
  mode, the degenerate input); another size or seed on the same branches adds time, not coverage.
- Two entry points that share a code path need one test: GES and GFCI both call `ges()`.
- A fixed input with one certain answer is an integrity check; a threshold on a median over random
  datasets is a quality measurement.
- A fit made once per module is shared by the tests that inspect it.
- The suite runs on every core, a file at a time (`pytest -n logical --dist loadfile`), so a test
  leaves no process-wide setting, environment variable, or file outside `tmp_path` for the tests
  of another file.
- Nothing runs on a schedule: with dependencies locked, an unchanged commit gives the same result.
- Pull-request CI stays fast. A test that is release evidence rather than a correctness check (a
  large-input repeat, a campaign-style recovery cell, anything over about 30 seconds on a CI
  runner) carries `@pytest.mark.release`, on the test or, through `release_cases`
  (`tests/release.py`), on single cases of a parametrized test. No CI run takes it
  (`-m "not release"`); the release gates run the whole suite, marked tests included, on a compute
  node before each release. Every method keeps an unmarked recovery test, so a broken
  method still fails on its pull request: a method's only recovery test stays unmarked however long
  it takes.

### 1. Recovery tests

A test module in `tests/recovery/` calls the method and shows it returns the right graph:

- **Fixed cases:** small graphs whose answer can be checked by hand, including the degenerate one,
  such as independent columns returning no edges.
- **Ground truth:** seeded data from `andrey.data` that meets the method's assumptions, scored with
  `andrey.metrics` against the true graph, with a margin a correct build clears every time.
- **What the method promises:** the same result on every run, and with more worker processes where
  it runs them.

```shell
uv run pytest tests/recovery -q
```

A failure means a wrong answer: fix the method, not the test.

### 2. Recorded outputs

Declare in `SPEC` in `tests/recovery/helpers/tolerances.py` which output fields must match exactly
and which within a tolerance, add the method to `ALGORITHMS` in `qa/capture_baselines.py`, record
its output on the fixed inputs, and review the diff before committing it:

```shell
uv run python -m qa.capture_baselines --algorithms <NAME>
```

`tests/recovery/test_regression_baselines.py` then fails whenever the output changes: a change to
review, not necessarily a wrong one; recapture when it is intended. A pull request that recaptures
a baseline needs the label `test-change-approved` ([AI tools](#ai-tools)).
[`tests/recovery/README.md`](tests/recovery/README.md) describes the format and tolerances.

### 3. Device parity

For a method with a torch path, add a case to `tests/gpu/test_device_parity.py` and run the suite
on a machine with CUDA or MPS and a device torch build
([PyTorch for a GPU](docs/docs/guides/getting-started.md#pytorch-for-a-gpu)):

```shell
ANDREY_REQUIRE_GPU=1 uv run --no-sync pytest tests/gpu -ra
```

It compares each device with the NumPy result within per-device tolerances;
`ANDREY_REQUIRE_GPU=1` fails, rather than skips, without an accelerator. No hosted runner has a
GPU, so CI does not run it.

### 4. Quality gate

Add the method to `SUPPORTED` in `qa/quality_gate.py` with the ids of the datasets whose
assumptions it needs, then record its baselines. Add any new dataset to `DATASETS` in
`qa/datasets.py` with its info and builder function (see `qa/README.md`).

```shell
uv run python -m qa.quality_gate --capture
uv run python -m qa.quality_gate <NAME>
```

On each dataset the method passes when its median SHD is below the empty graph's and within its
tolerance of the recorded baseline in either direction. The gate runs once per release, on the
release pull request into `main`, which `main` requires to pass; a push that changes only `docs/`,
`site/`, or top-level Markdown files reuses an earlier passing run, and the publish reuses that run
when the tagged commit has the same tree and runs the gate itself otherwise. The `quality-gate`
workflow also runs by hand: `gh workflow run quality-gate.yml --ref <branch>`. `--jobs N` fits N
cells at a time. A pull request into a release branch that changes a method's gate check runs only
the gate's consistency tests, `tests/recovery/test_quality_gate.py`, which read the ledger without
fitting the methods; run the method's cells with `qa.quality_gate <NAME>` before asking for review.
[`qa/README.md`](qa/README.md#quality-gate) lists the datasets and tolerances. Reference parity is a
soft gate: the quality gate also flags any published benchmark row where Andrey makes more errors
than the reference package (from 0.8.0, when the paired bootstrap 95% interval of the difference
over at least 10 datasets lies above 0), unless `benchmarks/published/parity-allowlist.json` cites
the cause, but does not fail on it. `uv run python -m qa.reference_parity` runs the same check
offline and exits 1 on a flag; the release checklist reviews every flag
([reference parity](qa/README.md#reference-parity)).

### 5. Benchmark campaign

Measure speed and accuracy against every package that implements the method: copy
`benchmarks/benchmark.py`, set its `SOLUTIONS` and `SLICE`, add an adapter for a new package under
`benchmarks/andrey_bench/adapters/`, add the comparison's row to
[`benchmarks/CATALOG.md`](benchmarks/CATALOG.md), and run the campaign on the benchmark machine
([`benchmarks/README.md`](benchmarks/README.md)). A reference package's answer is measured, not a
target, but every difference needs a cause. Both packages are deterministic on the same data, so
each differing series has a first step where they diverge: fix an Andrey defect, with a test that
fails before the fix; make an arbitrary tie-break independent of column order, or, until it is, add
a `tie-break` entry to the allowlist with the row's result on the reversed column order; and where
Andrey is correct by the method's paper or the reference has a defect, add a cited entry to the
allowlist. The fit records stay outside the repository.

A method or option with no reference implementation is supported when it is worth having: it does
something no supported method does, or it makes fewer errors than the method it refines in at least
one setting its docs name, and clearly more in none of them. On data that fits its assumptions it
also (1) makes fewer errors than the empty graph, than a simpler method, and, on mixed data, than
reading categories as numbers; (2) reproduces its paper's results, if any; (3) counts failed fits
and uses Andrey's fast code. Fewer and clearly more mean beyond the uncertainty, on fresh data, with
data and comparisons fixed before the fits. Its docs say it has no reference implementation.

### 6. Mark it supported

One pull request switches the method to supported, since the checks tie these changes together
(the quality gate covers exactly the supported methods, and the published summaries list exactly
them):

- `status="supported"` in its `MethodSpec`, with the docstring's `ExperimentalWarning` entry
  removed;
- a **Limitations.** paragraph from the campaign: the kind of data where it beats the empty graph
  and where it falls behind or stops being practical, without numbers, and a link to the card
  section below, which holds the sizes, fit times, and core counts;
- the method under "Supported methods" in `docs/docs/api.md`;
- its rows in `benchmarks/published/<label>/summary.json` for the release that publishes it,
  generated from the campaign's records and passing `uv run python -m qa.reference_parity`;
- a section in that release's card, `docs/docs/benchmarks/<release>.md`, with its driver in the
  "Reproduce" table ("The release cards" in [`docs/DEVELOPMENT.md`](docs/DEVELOPMENT.md) adds a
  card);
- an example notebook in `examples/` that calls it;
- a row in `SIMULATIONS` in `tests/unit/test_data_covers_methods.py`: the `andrey.data` call that
  simulates the method's input at a small size and the arguments the facade takes from it. The test
  fails for any supported method without a row, so `andrey.data` simulates the input for every
  supported method. A method whose input no simulator produces requires a simulator first, in the
  setting of its paper, with the truth the method can identify;
- the entries from steps 2 and 4.

## Releases, labels, and the changelog

A pull request targets the branch of the release it ships in, `release/<x.y.z>`, not `main`. The
release pull request, from that branch to `main`, is the only one that merges to `main`; the
release's tag follows it. A required check, `release-branch`, fails a pull request into `main` from
any other branch, or from a release branch whose `pyproject.toml` version is not the branch's
`<x.y.z>`, since the tag and the site take the package's version. A post release,
`release/<x.y.z>.post<n>`, fixes the site or the docs of the release on `main`: the check also
fails one that changes anything under `src/` or whose `main` is not at `<x.y.z>`. The release pull
request runs the quality gate (`qa/README.md`), also required, once for the whole release.

Pull-request CI (`.github/workflows/ci.yml`, [Testing](docs/docs/ci.md)) runs lint, types, the check
of changes to tests ([AI tools](#ai-tools)), the unit and tool tests, the cheap recovery checks, and
the fast consistency tests. `.github/workflows/method-change.yml` checks the record of a
[changed method](#change-an-existing-method) without fitting the method. No CI run takes the heavy
accuracy checks marked `release` (`-m "not release"`), on any trigger; they run with the whole suite
at each release's freeze, in the release gates.

The release gates ([Testing](docs/docs/ci.md) lists them) run at each release's freeze on the gate
machine, whose results are the release's record, and beside it on GitHub's runners. There they are
two runs, one on Linux and one on macOS and Windows, and the result of each counts:

```shell
gh workflow run release-gates.yml --ref release/<x.y.z> -f base=v<previous release>
gh workflow run cross-platform.yml --ref release/<x.y.z> -f suite=full
```

- The `verdict` job is the result of the first run. It fails when another job did not pass; when a
  test did not run exactly once, or was skipped for a reason `qa/suite_outcomes.py` does not list;
  and when an identity fit is missing or differs on a dataset without an entry in
  `qa/identity_base.py`.
- `qa/identity_base.py` is written for one previous release. The first pull request of a new release
  sets `BASE` and empties its stand-ins and its expected differences; a pull request that changes a
  method's result on purpose adds the difference, dataset by dataset, with its CHANGELOG entry,
  before any fit shows it.
- `scripts/public_names.py` compares the public names, parameters, and defaults of both releases, in
  the modules `docs/docs/api.md` documents and the modules those export: the names in a module's
  `__all__`, or every name it defines when it has none. A change fails unless one bullet of the
  CHANGELOG names it and what it belongs to, in backticks. Changes to other names are listed.
- `base=control` compares the head with itself, and every comparison must be equal. It shows that
  the workflow works and is no release's record. Any other base at the head's commit fails.
- The GPU checks and the benchmark harness's tests run on the gate machine only: no hosted runner
  has a GPU, or the disk for the harness environments.
- A pull request that changes `release-gates.yml` runs its first job alone.

The run's summary names the commit it checked and that commit's tree. Before the tag, the release
commit on `main` must have the same tree; otherwise the gates checked other files:

```shell
git fetch origin main && git rev-parse 'origin/main^{tree}'
```

The `outcomes` artifact holds each test's outcome. The gate machine writes the same file, and the
two compare test by test:

```shell
uv run --no-sync python -m pytest tests -p qa.suite_outcomes --outcomes gate.tsv -n logical --dist loadfile
uv run --no-sync python -m qa.suite_outcomes --compare gate.tsv suite.tsv
```

The gates also run the test suite on the oldest versions `pyproject.toml` allows: Python 3.11 with
every direct dependency at its declared floor. It must pass; a failure raises that floor to the
oldest version that passes. The pytest tools and what the docs site's tests import install apart,
since `--resolution lowest-direct` would give them their oldest releases too:

```shell
uv venv --python 3.11 .venv-lowest
uv pip install -p .venv-lowest --resolution lowest-direct -e ".[torch,viz]"
uv pip install -p .venv-lowest pytest pytest-xdist ablog ipykernel nbclient resvg-py
.venv-lowest/bin/python -m pytest -m "not release" -n auto --dist loadfile
```

At each release's freeze the benchmark harness's own tests run too, outside CI: CI runs only the two
endpoint-conversion files of `benchmarks/tests`, and the rest, which need the harness environments,
drift when nothing runs them. `benchmarks/run_tests.sh` builds every environment (the
`benchmarks/start*.sh` scripts), runs `benchmarks/tests` in them with R required, and exits 1 on a
failed build or test; it takes the Tetrad jars and a JDK from `ANDREY_BENCH_TETRAD_JAR`,
`ANDREY_BENCH_TETRAD_GIN_JAR`, and `ANDREY_BENCH_JAVA`. The freeze report states the result and
lists every skipped test with its reason; a failure fixes the lane's test or its harness, and a
failed build is named as an environment failure.
Dependabot's version updates target the active release branch (`target-branch` in
`.github/dependabot.yml`), which each release moves to the next one.

Every pull request has exactly one type label, which also gives its section in the release notes:

| Label | For | Release-notes section |
|---|---|---|
| `feature` | a new method, option, or speed-up | Added |
| `bug` | a fix | Fixed |
| `docs` | docs, the website, and the blog | Documentation |
| `chore` | CI, tests, build, and refactors | Chores |
| `dependencies` | dependency updates; Dependabot sets it | Dependencies |

Two optional flags put a change first: `highlight` lists it under Highlights and `breaking` under
Breaking. A third, `release`, marks a release's pull request and the issue that tracks its
checklist; the release notes leave the release pull request out. A fourth, `test-change-approved`,
records a maintainer's approval of the pull request's changes to tests ([AI tools](#ai-tools)); it
is not a type label. Every pull request also has a milestone, the release it ships in. A maintainer
sets the labels and the milestone when the pull request is opened or reviewed, and a `feature` or
`bug` pull request adds a bullet under `## [Unreleased]` in `CHANGELOG.md` that ends with a link to
it, `([#<number>])`, defined at the end of the file.

`CHANGELOG.md` is the record of each release. Before the release pull request merges, the
maintainer (or an agent) lists the milestone's pull requests with
`gh pr list --search "milestone:<version>" --state all`, fixes missing type labels, milestones, and
CHANGELOG links, and drafts the GitHub release notes from the CHANGELOG section, checked against
the notes GitHub generates by label (`.github/release.yml`). The same pass refreshes the stored
intersphinx inventories that the docs build falls back on (`docs/DEVELOPMENT.md`) and commits any
that changed:

```shell
uv run --group docs python scripts/refresh_intersphinx.py
```

## AI tools

Using AI tools to write code, tests, and docs is fully acceptable, and much of Andrey is written
that way under its maintainers' direction and review. One policy covers maintainers and
contributors:

- **Same rules, same gates.** A change written with a tool follows [`AGENTS.md`](AGENTS.md) and
  this file, passes every check CI runs and, for a method, each step of
  [Test a method](#test-a-method) that its status requires, and goes through the same issue, pull
  request, and review as any other change
  ([`CONTRIBUTING.md`](CONTRIBUTING.md#make-a-change-step-by-step)), into its release's branch
  ([Releases, labels, and the changelog](#releases-labels-and-the-changelog)). No rule is relaxed
  for it.
- **A person answers for it.** Whoever opens the pull request, or directs the agent that opens it,
  is its author: that person has reviewed the change, can explain it in review, and has the right
  to contribute it under the Apache License 2.0. A tool may draft the description; in review the
  author answers, in their own words or with replies they have read and stand behind. Code a tool
  reproduces from another project is copied code and keeps that project's license notice.
- **Use is recorded.** The pull request names each tool, under "How it was checked" or in the
  tool's own "Generated with" line. A maintainer's commit that a tool wrote also ends with a
  `Co-Authored-By` trailer that names the tool or its model; in a contribution the trailer is
  welcome and not required. The record helps the reviewer and is not a request for permission: a
  pull request without one is asked for it in review and is not closed for that alone. Completion
  and spelling or grammar checks need no record.
- **Numbers and references are never generated.** A benchmark number comes from a recorded run, and
  a reference is cited only after it has been opened and found to support the claim; the author
  answers for it.
- **A change that skips, loosens, or removes a test needs a maintainer's approval.** A test or a
  baseline is never changed to make a check pass. The `check-test-changes` job of a pull request
  into a release or topic branch runs `scripts/check_test_changes.py`, which compares the base and
  the head of `tests/` and `qa/` by their syntax trees, function by function, and flags a removed
  `assert`, `assert_*` call, or `pytest.raises`; a `pytest.raises` widened to `Exception` or
  `BaseException`; a looser tolerance or bound (a larger `rtol`, `atol`, `abs`, or `rel`, a smaller
  `decimal` or `places`, a looser number in a comparison, an exact comparison turned into
  `pytest.approx`); a `skip`, `skipif`, `xfail`, or `release` marker or call added to a test that
  existed; a `skipif` or `xfail` condition made always true (a string condition made `True`
  included); an `xfail` that gains `run=False`; a deleted test, a test file renamed out of the names
  pytest collects, or a removed `parametrize` case; a test that stops running without a marker (a
  `conftest.py` that sets `collect_ignore` or `collect_ignore_glob`, a `__test__ = False`, a
  `test_*` function that becomes a fixture, a `parametrize` with no case added, a new
  `setup_module`, `setup_class`, `setup_method`, or `setup_function` that skips); a warning filter
  that lets a warning pass; a new or changed `pytest_*` hook; a function of `qa/` that is deleted or
  emptied; and a re-recorded baseline file. It prints each flagged change with its reason and fails
  until the pull request carries the label `test-change-approved`, which a maintainer sets after
  reading the flags; the job reads the label when it runs, so re-run it after the label is set. The
  label approves the head it was set after: a push withdraws it, and a maintainer removes it and
  sets it again after reading the new flags. The job runs the copy of the script that the base
  branch has, not the pull request's, and a change to the script or to the workflow job that runs it
  is flagged too, so a pull request cannot loosen the check it is judged by. The job is a required
  status check, and `.github/` and the script have code owners (`.github/CODEOWNERS`); a workflow
  change elsewhere that stops the job from running is for the code owner asked to read it. A change
  to the pytest options of `pyproject.toml` that choose the tests or judge them (`addopts`,
  `testpaths`, `filterwarnings`, and the like) is flagged too. An added test, a tightened tolerance,
  and a test that only moved or was renamed are not flagged, and the release pull request into
  `main` is not read, since each of its changes passed the check in its own pull request. A person's
  approval is what the label records, so an agent never sets it. Run `uv run python
  scripts/check_test_changes.py --base origin/release/<x.y.z>` before opening the pull request to
  see the flags. A pass is necessary and not sufficient: the check cannot see an assertion rewritten
  to a weaker one, a tolerance passed through a variable, a check that moved into a helper, a call
  of a function of `qa/` that was removed, a nested function of `qa/` that was deleted, or an
  existing test pointed at a new baseline file, so review still reads every change to a test.
- **Blog posts and release cards end with an AI statement.** It says how AI tools were used to
  write the page, as a conference asks of a paper's authors. The author sets `ai` (`none`,
  `edited`, or `drafted`) and `ai_tools` in the front matter, and the site writes the sentence
  ([The blog](docs/DEVELOPMENT.md#the-blog)). Every post and every release card has one.

Not acceptable: a change nobody reviewed, a number or a reference an AI tool made up, a test or a
gate skipped, loosened, or removed so that a change passes, and a post or a card whose statement is
missing or untrue. A maintainer may close a pull request that shows one of these without a full
review.

These rules follow published ones. The
[LLVM AI tool policy](https://llvm.org/docs/AIToolPolicy.html) and the
[Python developer's guide](https://devguide.python.org/getting-started/ai-tools/) hold the person
who submits a change responsible for it, and the guide rules out altering a test to make it pass.
[statsmodels](https://www.statsmodels.org/devel/dev/ai-policy.html) holds every contribution to the
same bar,
[pandas](https://pandas.pydata.org/docs/dev/development/contributing.html#automated-contributions-policy)
asks for the tool and its model, and the
[Apache Software Foundation](https://www.apache.org/legal/generative-tooling.html) suggests the
commit trailer. The AI statement follows the
[ICLR 2027 policy for authors](https://iclr.cc/Conferences/2027/AIPolicyForAuthors) and
[Elsevier's declaration](https://www.elsevier.com/about/policies-and-standards/generative-ai-policies-for-journals):
what the tools did, that the authors reviewed it, and who is responsible. Some projects, such as
[NumPy](https://numpy.org/devdocs/dev/ai_policy.html), do not accept a pull request that an agent
writes and opens; Andrey accepts one when a person directs the agent and answers for the result.

## Command-line interface

The [API reference](docs/docs/api.md#command-line-interface) lists the commands, generated
from the Typer app. A change keeps this contract:

- `--help` selects introspection and `--json` the representation: method help reads no data or
  configuration file and never runs the method, while `andrey run hc --json` still runs HC and needs
  data. `andrey --help --json` returns every method contract.
- `--doc` on `run`, `bootstrap`, and `markov-check` prints the docstring of the command's function:
  `andrey run <method> --doc` the method's, and `andrey bootstrap [<method>] --doc` that of
  `andrey.bootstrap`. A method's help, the help of `bootstrap` and `markov-check`, `--help --json`,
  and `--doc` read the docstrings; under `python -OO` they exit 2 with `missing_docstrings`.
- Structured help, configuration reports, and run results carry `schema_version: "2"`
  (`SCHEMA_VERSION`), versioned apart from a saved graph's `format_version`; changes within a
  version are additive, and consumers check it first. Help and configuration reports carry
  `andrey_version`; results carry it under `run.versions.andrey`.
- `run`, `list`, `bootstrap`, `markov-check`, and `calibrate` give a non-interactive stdout (a pipe,
  an agent, CI) JSON on success and a terminal a human summary; `--json` forces JSON, also from
  `config`. Diagnostics and the error envelope go to stderr.
- A large graph's inline `edges` are capped (`edges_truncated`); `n_edges` and the `edge_types`
  breakdown stay complete, and `--full` or `-o <file>` keep every edge.
- Result envelope: `{schema_version, method, status, structure|results, metadata, run}`, where `run`
  carries the resolved params, seed, versions, and sizes.
- `andrey bootstrap` returns that envelope with `structure` the averaged graph, plus `bootstrap`
  (the resample settings) and `frequencies` (one row per edge that appeared in a fit); the fields
  are additive, so `schema_version` stays the same.
- `andrey markov-check` returns `{schema_version, status, markov_check, run}`, where `status` is
  the run's and `markov_check` holds the verdict (`passed`), the uniformity test, and `tests`
  (one row per tested independence, capped at the 1,000 smallest p-values with
  `tests_truncated`); the fields are additive, so `schema_version` stays the same.
- `andrey calibrate` returns `{schema_version, andrey_version, workers, methods, settings, note}`.
  Each method has `variable`, `cutoff`, `serial_faster_at`, `pool_faster_at`, `pool_start_s`, and
  `timings`. When a method keeps its default, `cutoff` is `null` and `settings` omits its variable.
  GES does so when the pool is not faster at any measured size.
- Error envelope: `{error: {code, message, valid_options?, next?}}`, where `next` lists runnable
  follow-up commands when the fix is obvious.
- Exit codes (`EXIT_CODES`): `0` success, `2` usage or validation, `3` data, `4` algorithm failure,
  `1` internal.
