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

It prints each flagged change with its reason, a hash of the changes it read, and the line that
approves them, and it fails until a code owner of `scripts/check_test_changes.py`
(`.github/CODEOWNERS` on the base branch), who has read the flags, submits a review of the pull
request with that line in its body:

```text
test-changes-approved: <hash>
```

A review that only comments is enough, and it runs the job again. If the earlier failed run still
blocks the merge, re-run that one: the job reads the reviews when it runs. The hash covers the old
and the new content of every changed file of `tests/` and `qa/`, and of `pyproject.toml`, the
script, and its workflow when they change, and the base branch's copy of the script. A push that
leaves those files alone keeps the approval, and a change to one of them needs a new one. A review
that was dismissed or edited approves nothing.

The job runs the copy of the script that the base branch has, never the pull request's own, and
flags a change to the script or to the workflow job that runs it (its condition and runner
included). The job is a required status check. Some things it leaves to the people who review the
pull request:

- An approval shows that a code owner's account submitted the review. Anyone who holds a token of
  that account can submit one.
- A pull request runs its own version of the workflow, so one that keeps the job from running the
  script is not flagged, nor is a change to the workflow's triggers or to `.github/CODEOWNERS`.
  `.github/` and the script have code owners, who are asked to read such a change.

An added test, a tighter tolerance, and a test that only moved or was renamed are not flagged. The
check cannot see an assertion rewritten to a weaker one, a tolerance passed through a variable, a
check that moved into a helper, a call of a function of `qa/` that was removed, a nested function of
`qa/` that was deleted, or an existing test pointed at a new baseline file. A pass is necessary and
not sufficient, so it does not replace review. To see the flags and the hash before you push, run
`uv run python scripts/check_test_changes.py --base origin/<release branch>`.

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

| Platform | What is tested |
|---|---|
| Linux x86_64 | everything above |
| macOS arm64 | on demand: install, import, the command line, PC and GES fits, worker processes, scripts with and without the `__main__` guard, and the unit tests with PyTorch on the CPU, without the `release`-marked checks unless a manual run asks for them |
| Windows x86_64 | on demand: install, import, the command line, PC and GES fits, worker processes, and scripts with and without the `__main__` guard, on the CPU |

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
