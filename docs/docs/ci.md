---
orphan: true
name: ci
description: What each Andrey release is tested on - Linux, macOS, Windows, and GPUs - and how to
  run the GPU checks yourself.
meta:
  type: spec
---

# Testing

Every pull request, from a fork too, runs the test suite on Linux with every extra on Python 3.11
and 3.14, plus the recovery tests without the extras. The suite holds the unit tests, the tests of
the repository's own tools, at least one cheap recovery check per method, and the fast consistency
tests. The heavy accuracy checks, such as large-input repeats and campaign-style recovery cells, are
marked `release`: pull requests never run them, and we run them with the whole suite before each
release. Each Python version's suite is split into ten jobs and the recovery tests without the
extras into two; each split runs every one of its tests once, and the jobs start beside the lint and
type checks. Each job uses all of the runner's cores with pytest-xdist and gives the same results as
one core. A pull request that changes the code also builds and installs the wheel, and one that
changes the code, the documentation, or the notebooks builds this website and reruns every notebook,
which must reproduce the outputs the website shows. NumPy in float64 is the reference: the PyTorch
paths must match its results and repeat exactly.

A pull request into a release or topic branch also has its changes to `tests/` and `qa/` read for
tests that it skips, loosens, or removes. The `check-test-changes` job compares the head with the
base by syntax trees and flags:

- a removed assertion or `pytest.raises` check, a `pytest.raises` widened to `Exception` or
  `BaseException`, a larger tolerance, and a looser bound;
- a `skip`, `skipif`, `xfail`, or `release` marker added to a test that existed, a `skipif` or
  `xfail` condition made always true (a string condition made `True` included), and an `xfail` that
  gains `run=False`;
- a test that stops running without a marker: a `conftest.py` that sets `collect_ignore` or
  `collect_ignore_glob`, a `__test__ = False`, a `test_*` function that becomes a fixture, a
  `parametrize` with no case added, a new `setup_module`, `setup_class`, `setup_method`, or
  `setup_function` that skips, an autouse fixture that skips, and a new or changed `pytest_*` hook;
- a deleted test (or a test file renamed so that pytest no longer collects it), a removed
  `parametrize` case, a warning filter that lets a warning pass, and a function of `qa/` that is
  deleted or emptied;
- a re-recorded baseline file, and a change to the pytest options of `pyproject.toml` that choose
  the tests or judge them (`addopts`, `testpaths`, `filterwarnings`, and the like).

It prints each flagged change with its reason and fails until a maintainer, who has read the flags,
sets the label `test-change-approved`; re-run the job after the label is set. A push withdraws the
approval: the maintainer removes the label and sets it again after reading the new flags. The job
runs the copy of the script that the base branch has, never the pull request's own, and flags a
change to the script or to the workflow job that runs it (its condition and runner included), so a
pull request cannot loosen the check it is judged by. The job is a required status check, and
`.github/` and the script have code owners (`.github/CODEOWNERS`); a change to the workflow
elsewhere that stops the job from running is for the code owner who is asked to read it. An added
test, a tighter tolerance, and a test that only moved or was renamed are not flagged. The check
cannot see an assertion rewritten to a weaker one, a tolerance passed through a variable, a check
that moved into a helper, a call of a function of `qa/` that was removed, a nested function of `qa/`
that was deleted, or an existing test pointed at a new baseline file. A pass is necessary and not
sufficient, so it does not replace review. To see the flags before you push, run `uv run python
scripts/check_test_changes.py --base origin/<release branch>`.

A pull request that changes the results of an existing method holds a record of what the change does
to the errors, which its author makes on their own machine with `qa/method_change.py`. The
`method-change` workflow checks each record that the pull request adds or changes: the recorded
errors give the verdict the record states, that verdict passes, the settings are the current ones,
and the code is the code that was compared. It fits nothing and is not a required check: a
maintainer decides about a record that does not pass. A pull request that re-records outputs and has
no record gets a notice, not a failure.

Each release's pull request into `main` also runs a quality gate that fits every supported method
({{ n_supported }}) and the supported nonlinear tests to data with known graphs, and many of them to
the Sachs data too, and the release merges only when every method passes. A push that changes only
the documentation, the website's files, or a top-level Markdown file such as the CHANGELOG reuses
the last passing run instead of fitting the methods again. The publish reuses a run when the tagged
commit has the same files as the commit the gate checked, and runs the gate again when it does not.

The quality gate also reads the published benchmarks and flags any row where the reference package
makes significantly fewer errors: the paired 95% interval of the difference in errors, over at
least 10 datasets, lies above 0. A row is exempt when a cited source shows that Andrey follows the
method's paper or that the reference has a defect. Unlike a method that does not pass, a flag does
not fail the gate; the release checklist reviews every flag.

Before each release we also run its release gates, on our own machine and, by hand, as the
`release-gates` workflow on GitHub's runners:

- the whole test suite, the `release`-marked checks included, on Python 3.14;
- the suite without those checks on Python 3.11, with every dependency at the lowest version we
  support;
- the identity check: every supported method, and options such as missing values, fitted to the same
  data by this release and by the previous one, again under five column orders and with worker
  processes. Every result is equal bit for bit, except on the datasets where a change that the
  CHANGELOG announces shows. One job fits both releases, since the same code gives other last bits
  on another CPU;
- the datasets `andrey.data` generates, compared with the previous release's;
- the public names, parameters, and defaults of the documented modules: the CHANGELOG must name each
  one that was added, removed, or changed;
- a scan of the release's commits, merges included, for secrets.

The workflow's last job fails if one test or one fit is missing. It also fails on a skipped test,
unless the test needs a GPU or an option its method does not offer.

| Platform | What is tested |
|---|---|
| Linux x86_64 | everything above |
| macOS arm64 | on demand: install, import, the command line, PC and GES fits, worker processes, scripts with and without the `__main__` guard, and the unit tests with PyTorch on the CPU, without the `release`-marked checks unless a manual run asks for them; in a full run, the suite without those checks on Python 3.11 and 3.14 and every fit of the identity check |
| Windows x86_64 | on demand: install, import, the command line, PC and GES fits, worker processes, and scripts with and without the `__main__` guard, on the CPU; in a full run, the same suite and fits as on macOS |

We start a full run on macOS and Windows for each release, beside the release gates.

## GPUs

No hosted runner has a GPU, so the CUDA paths are checked on our own machines: a parity suite
compares the GPU with NumPy, in float64 to about `1e-9`. SkewD's searches carry the GPU's rounding
through many generations, so for SkewD it checks instead that a fit repeats bit for bit with one
worker or four and makes NumPy's decision. To run it on a machine with a CUDA GPU and a
[GPU build of PyTorch](guides/getting-started.md#pytorch-for-a-gpu):

```shell
ANDREY_DEVICE=cuda ANDREY_REQUIRE_GPU=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 uv run --no-sync pytest tests/gpu -ra
```

`ANDREY_REQUIRE_GPU=1` makes the suite fail, instead of skip, when no GPU is present. Apple GPUs are
not supported in the alpha; with `ANDREY_DEVICE=mps` the suite runs on one, in float32 to `1e-3`.
