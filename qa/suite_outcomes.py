"""Record the outcome of every test of a run, and check that a split run ran the whole suite.

As a pytest plugin it writes one line per test, its outcome and its id, and one per test module
skipped at collection, whose tests have no id; a skip also has its reason. With ``--collect-only``
it writes the collected ids instead:

    python -m pytest tests -p qa.suite_outcomes --outcomes all.tsv --collect-only -q
    python -m pytest tests -p qa.suite_outcomes --outcomes 1.tsv --shard 1/2 -n logical

As a command it checks the files of a split run against the collected ids, of which each job may
write its own list, all alike: every test ran once and passed, or was skipped for one of the
:data:`ALLOWED_SKIPS`. It also compares two whole runs, such as the release gates' on two machines,
test by test:

    python -m qa.suite_outcomes --collected all.tsv --ran 1.tsv 2.tsv -o suite.tsv
    python -m qa.suite_outcomes --compare one.tsv other.tsv
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

#: The outcome of a test module skipped at collection.
MODULE = "module skipped"
#: The outcomes that fail a run.
FAILING = ("failed", "error")
#: The reasons a test or module may be skipped for: the machine has no accelerator, or a method does
#: not offer the option under test. Any other skip, such as for a package that is not installed,
#: fails a split run.
ALLOWED_SKIPS = re.compile(
    r"Skipped: (no CUDA/MPS accelerator on this machine|\w+ does not offer \w+)"
)


class Recorder:
    """Collects the outcomes of one run; under pytest-xdist, in the process that starts it."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.outcomes: dict[str, tuple[str, str]] = {}  # id -> (outcome, reason)

    def pytest_collectreport(self, report: pytest.CollectReport) -> None:
        if report.skipped:
            self.outcomes[report.nodeid] = (MODULE, _reason(report))
        elif report.failed:
            self.outcomes[report.nodeid] = ("error", "")

    def pytest_collection_finish(self, session: pytest.Session) -> None:
        if session.config.option.collectonly:
            self.outcomes |= {item.nodeid: ("collected", "") for item in session.items}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        expected_to_fail = hasattr(report, "wasxfail")
        if report.failed:
            found = "failed" if report.when == "call" else "error"
        elif report.skipped:
            found = "xfailed" if expected_to_fail else "skipped"
        elif report.when == "call":
            found = "xpassed" if expected_to_fail else "passed"
        else:
            return
        if self.outcomes.get(report.nodeid, ("", ""))[0] not in FAILING:
            self.outcomes[report.nodeid] = (found, _reason(report) if found == "skipped" else "")

    def pytest_sessionfinish(self) -> None:
        write(self.path, self.outcomes)


def _reason(report: pytest.CollectReport | pytest.TestReport) -> str:
    """The reason of a skip, in one line."""
    where = report.longrepr
    return " ".join(str(where[2] if isinstance(where, tuple) else where).split())


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--outcomes", type=Path, metavar="FILE", help="write each test's outcome here")


def pytest_configure(config: pytest.Config) -> None:
    path = config.getoption("--outcomes")
    if path is not None and not hasattr(config, "workerinput"):
        config.pluginmanager.register(Recorder(path))


def write(path: Path, outcomes: dict[str, tuple[str, str]]) -> None:
    """Write ``outcomes`` in the order of their ids."""
    rows = ((found, name, why) for name, (found, why) in sorted(outcomes.items()))
    path.write_text("".join("\t".join(row).rstrip() + "\n" for row in rows), encoding="utf-8")


def read(path: Path) -> dict[str, tuple[str, str]]:
    """Return the outcomes :func:`write` wrote."""
    lines = path.read_text(encoding="utf-8").splitlines()
    fields = [(*line.split("\t"), "")[:3] for line in lines]
    return {name: (found, why) for found, name, why in fields}


def split_problems(
    collected: dict[str, tuple[str, str]], jobs: list[dict[str, tuple[str, str]]]
) -> list[str]:
    """Return why ``jobs`` are not one passing run of every ``collected`` test: a test that no job
    ran, that two jobs ran, or that is not collected; a test that failed; and a test or module
    skipped for a reason :data:`ALLOWED_SKIPS` does not list."""
    tests = {name for name, (found, _) in collected.items() if found != MODULE}
    results = [(name, *result) for job in jobs for name, result in job.items()]
    ran = Counter(name for name, found, _ in results if found != MODULE)
    failed = {name for name, found, _ in results if found in FAILING}
    skipped = {
        name
        for name, found, why in results
        if found in (MODULE, "skipped") and not ALLOWED_SKIPS.fullmatch(why)
    }
    return [
        f"{len(names)} {what}, the first {sorted(names)[0]}"
        for what, names in (
            ("collected tests did not run", tests - ran.keys()),
            ("tests ran that were not collected", ran.keys() - tests),
            ("tests ran in two jobs", [name for name, n in ran.items() if n > 1]),
            ("tests failed", failed),
            ("tests or modules were skipped for a reason that is not allowed", skipped),
        )
        if names
    ]


def differences(
    one: dict[str, tuple[str, str]], other: dict[str, tuple[str, str]]
) -> list[tuple[str, str, str]]:
    """Return each test or skipped module whose outcome differs, as ``(id, outcome, outcome)``."""
    absent = ("absent", "")
    pairs = ((n, one.get(n, absent), other.get(n, absent)) for n in sorted(one.keys() | other))
    return [(name, a[0], b[0]) for name, a, b in pairs if a[0] != b[0]]


def summary(outcomes: dict[str, tuple[str, str]]) -> str:
    """Return the number of tests, and of each outcome."""
    counts = Counter(found for found, _ in outcomes.values())
    named = ", ".join(f"{n} {found}" for found, n in sorted(counts.items()))
    return f"{len(outcomes) - counts[MODULE]} tests: {named}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument(
        "--collected", nargs="+", type=Path, metavar="FILE", help="the ids of the whole suite"
    )
    ap.add_argument("--ran", nargs="+", type=Path, metavar="FILE", help="the split run's outcomes")
    ap.add_argument("-o", "--out", type=Path, help="with --ran, write the whole run's outcomes")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("ONE", "OTHER"))
    args = ap.parse_args(argv)
    if (args.compare is None) == (args.collected is None) or (args.collected and not args.ran):
        ap.error("give --compare, or --collected with --ran")
    if args.compare:
        one, other = map(read, args.compare)
        found = differences(one, other)
        for name, a, b in found:
            print(f"{name}: {a} -> {b}")
        print(f"{summary(one)}\n{summary(other)}\n{len(found)} differ")
        return 1 if found else 0
    jobs = [read(path) for path in args.ran]
    collected, *others = map(read, args.collected)
    problems = split_problems(collected, jobs)
    problems += [
        f"{path} collected other tests than {args.collected[0]}"
        for path, other in zip(args.collected[1:], others, strict=True)
        if other.keys() != collected.keys()
    ]
    whole = {name: found for job in jobs for name, found in job.items()}
    if args.out:
        write(args.out, whole)
    for name, (found, why) in sorted(whole.items()):
        if found in (MODULE, "skipped", "xfailed", "xpassed"):
            print(f"{found}: {name} {why}".rstrip())
    print(f"{len(jobs)} jobs, {summary(whole)}")
    for line in problems:
        print(f"FAILED: {line}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
