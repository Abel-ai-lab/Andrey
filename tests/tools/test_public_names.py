"""The public names check: a change the CHANGELOG does not name fails."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("public_names", ROOT / "scripts/public_names.py")
assert _spec is not None and _spec.loader is not None
pn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pn)


def _names(**api) -> dict:
    return {"andrey": api, "andrey.data.noise": {}, "andrey.core.x": {}}


PC = {"": {"data": "required", "alpha": "0.05"}}
SCM = {"": {"n": "required"}, "sample": {"self": "required", "n": "1"}, "edges": {}}


@pytest.mark.parametrize(
    ("head", "line", "word"),
    [
        ({"pc": PC}, "andrey.SCM removed", "SCM"),
        ({"pc": PC, "SCM": SCM, "fci": PC}, "andrey.fci added", "fci"),
        (
            {"pc": {"": {**PC[""], "alpha": "0.01"}}, "SCM": SCM},
            "andrey.pc(alpha): 0.05 -> 0.01",
            "alpha",
        ),
        (
            {"pc": {"": {**PC[""], "stable": "True"}}, "SCM": SCM},
            "andrey.pc(stable): no parameter -> True",
            "stable",
        ),
        (
            {"pc": PC, "SCM": {k: v for k, v in SCM.items() if k != "edges"}},
            "andrey.SCM.edges removed",
            "edges",
        ),
        (
            {"pc": PC, "SCM": {**SCM, "sample": {"self": "required"}}},
            "andrey.SCM.sample(n): 1 -> no parameter",
            "n",
        ),
    ],
    ids=["removed", "added", "default", "parameter", "attribute", "method parameter"],
)
def test_a_public_change_must_be_named(head: dict, line: str, word: str) -> None:
    base = _names(pc=PC, SCM=SCM)
    assert pn.judge(base, _names(**head), "")[0] == [line]
    assert pn.judge(base, _names(**head), f"`{word}s` and x{word}")[0] == [line], "a whole word"
    assert pn.judge(base, _names(**head), f"Now `{word}` is new.") == (
        [],
        [f"{line} (named in the CHANGELOG)"],
    )


def test_which_modules_are_judged() -> None:
    base, head = _names(), _names()
    base["andrey.data.noise"] = {"old": PC}
    head["andrey.data.noise"] = {"new": PC}
    head["andrey.core.x"] = {"internal": PC}
    missing, other = pn.judge(base, head, "")
    assert missing == ["andrey.data.noise.old removed"]
    assert len(other) == 2


def test_the_notes_end_at_the_previous_release() -> None:
    text = (
        "# Changelog\nintro\n## [Unreleased]\nfirst\n## [0.2.0] - 2026\nsecond\n## [0.1.0]\nold\n"
    )
    assert pn.released_since(text, "0.2.0") == "## [Unreleased]\nfirst\n"
    assert pn.released_since(text, "0.1.0").endswith("second\n")
    with pytest.raises(ValueError, match="no section for 0.3.0"):
        pn.released_since(text, "0.3.0")


def test_the_names_of_this_tree_are_read_without_addresses() -> None:
    names = pn.read_names(ROOT)
    assert pn.judge(names, pn.read_names(ROOT), "") == ([], [])
    assert names["andrey"]["pc"][""]["alpha"]
    assert "sample_scales" in names["andrey.data.noise"]["Noise"]
    assert " at 0x" not in str(names)
