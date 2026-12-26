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


PC = {"": (["pc"], {"data": "required", "alpha": "0.05"})}
SCM = {
    "": (["SCM"], {"n": "required"}),
    "sample": (["SCM", "Model"], {"self": "required", "n": "1"}),
    "edges": (["SCM"], {}),
}


def _names(module: str = "andrey", **api) -> dict:
    return {"public": {module: api}, "other": {}}


def _judge(base: dict, head: dict, notes: str) -> tuple[list[str], list[str]]:
    return pn.judge(base, head, notes, {"andrey", "andrey.data.noise"})


@pytest.mark.parametrize(
    ("head", "line", "bullet", "unnamed"),
    [
        ({"pc": PC}, "SCM removed", "`SCM` is gone.", "`SCMs` are gone."),
        ({"pc": PC, "SCM": SCM, "fci": PC}, "fci added", "`fci` is new.", "fci is new."),
        (
            {"pc": {"": (["pc"], {**PC[""][1], "alpha": "0.01"})}, "SCM": SCM},
            "pc(alpha): 0.05 -> 0.01",
            "`pc` has another\n  default for `alpha`.",
            "`fci` has another default for `alpha`.\n- `pc` is faster.",
        ),
        (
            {"pc": {"": (["pc"], {**PC[""][1], "data": "None"})}, "SCM": SCM},
            "pc(data): required -> None",
            "`pc(data=None)` reads the standard input.",
            "`pc` is faster on large data, as `andrey.data.sample_scm` generates.",
        ),
        (
            {"pc": PC, "SCM": {k: v for k, v in SCM.items() if k != "edges"}},
            "SCM.edges removed",
            "`SCM.edges` is gone.",
            "`edges` is gone.",
        ),
        (
            {"pc": PC, "SCM": {**SCM, "sample": (["SCM", "Model"], {"self": "required"})}},
            "SCM.sample(n): 1 -> no parameter",
            "`Model.sample` takes no `n`.",
            "`SCM` takes no `n`.",
        ),
    ],
    ids=["removed", "added", "default", "a common word", "attribute", "a base class's method"],
)
def test_one_bullet_names_a_change_and_its_owner(head, line, bullet, unnamed) -> None:
    base = _names(pc=PC, SCM=SCM)
    assert _judge(base, _names(**head), "") == ([f"andrey.{line}"], [])
    assert _judge(base, _names(**head), f"### Added\n\n- {unnamed}\n")[0] == [f"andrey.{line}"]
    assert _judge(base, _names(**head), f"`pc`, `SCM`, `fci`, `alpha`\n{bullet}")[0], "no bullet"
    assert _judge(base, _names(**head), f"- Other.\n- {bullet}\n") == ([], [f"andrey.{line}"])


def test_a_name_outside_andrey_itself_stands_with_its_module() -> None:
    base, head = _names("andrey.data.noise"), _names("andrey.data.noise", generate=PC)
    assert _judge(base, head, "- `generate` is new.")[0] == ["andrey.data.noise.generate added"]
    assert _judge(base, head, "- `andrey.data.noise.generate` is new.")[0] == []


def test_a_name_that_is_not_public_is_listed_and_not_judged() -> None:
    base, head = _names("andrey.core.x"), _names("andrey.core.x", f=PC)
    assert _judge(base, head, "") == ([], ["andrey.core.x.f added (not judged)"])
    helper = {"public": {}, "other": {"andrey.data.noise": {"helper": PC}}}
    line = "andrey.data.noise.helper added (not judged)"
    assert _judge({"public": {}, "other": {}}, helper, "") == ([], [line])


def test_which_modules_the_reference_documents() -> None:
    reference = """The tests of `andrey.core`; `andrey.data.latent.DSepOracle` answers from a graph.

.. currentmodule:: andrey.core

.. autosummary::
   :toctree: generated

   ci_kernel.KCI
"""
    modules = ("andrey", "andrey.core", "andrey.core.ci", "andrey.core.ci_kernel", "andrey.data")
    modules += ("andrey.data.latent", "andrey.data.graphs", "andrey.data.real", "andrey.pc")
    public = {**dict.fromkeys(modules, []), "andrey.data": ["graphs", "load"]}
    assert public.keys() - pn.documented(reference, public) == {
        *("andrey.core.ci", "andrey.data.real", "andrey.pc")
    }


def test_the_notes_end_at_the_previous_release() -> None:
    text = (
        "# Changelog\nintro\n## [Unreleased]\nfirst\n## [0.2.0] - 2026\nsecond\n## [0.1.0]\nold\n"
    )
    assert pn.released_since(text, "0.2.0") == "## [Unreleased]\nfirst\n"
    assert pn.released_since(text, "0.1.0").endswith("second\n")
    with pytest.raises(ValueError, match="no section for 0.3.0"):
        pn.released_since(text, "0.3.0")


def test_the_names_of_this_tree() -> None:
    names = pn.read_names(ROOT)
    public, other = names["public"], names["other"]
    assert pn.judge(names, pn.read_names(ROOT), "", set(public)) == ([], [])
    assert public["andrey"]["pc"][""][1]["alpha"]
    assert public["andrey.data.noise"]["Gaussian"]["sample_scales"][0] == ["Gaussian", "Noise"]
    assert "continuous_hard_values" in other["andrey.data.interventions"]
    assert " at 0x" not in str(names)
    reference = (ROOT / "docs" / "docs" / "api.md").read_text(encoding="utf-8")
    assert pn.documented(reference, public) >= {
        *("andrey", "andrey.core.ci_kernel", "andrey.data.noise", "andrey.data.temporal"),
        *("andrey.metrics", "andrey.viz", "andrey.viz.mpl"),
    }
