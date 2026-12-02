"""The docstring reader of ``andrey.spec.docstrings`` and the rule on an entry's first sentence.

The reader parses each ``Parameters`` entry, takes its first sentence, and renders reST as plain
text; fixed strings pin the rendering. Every entry of every method, ``bootstrap``, and
``markov_check`` follows the docstring standard's rule: its first sentence says what the argument
is in at most ``SUMMARY_WIDTH`` characters once rendered, with no citation and no abbreviation that
ends in a period.
"""

from __future__ import annotations

import inspect
import re

import pytest

import andrey
from andrey.spec import REGISTRY
from andrey.spec.docstrings import (
    SUMMARY_WIDTH,
    MissingDocstringError,
    author_year,
    entries,
    first_sentence,
    getdoc,
    parameters,
    plain,
    references,
)

#: Every function whose arguments the command line describes.
FUNCTIONS = [*REGISTRY, "bootstrap", "markov_check"]
#: An abbreviation that ends in a period: ``e.g.``, ``i.i.d.``, ``et al.``, or an initial.
ABBREVIATION = re.compile(
    r"(?<![\w.])(?:[A-Za-z]\.){2,}|\b(?:e\.g|i\.e|et al|vs|cf|etc)\.|(?<![\w.])[A-Z]\.(?=\s)"
)
#: Markup a plain rendering must not keep.
MARKUP = re.compile(r"`|\]_|:\w+:|\*\*")

DOC = """Learn a graph.

Parameters
----------
data : array_like
    Observed data, one row per sample.
alpha : float, default=0.05
    Significance level of the test, in ``(0, 1)``. Smaller values give
    sparser graphs [1]_.
**method_kwargs
    Ignored.

Returns
-------
StructureOutput
    The graph.

References
----------
.. [1] Meek, C. (1995). Causal inference and causal explanation with background knowledge.
   UAI, 403-410.
.. [2] Kingma, D. P., and Ba, J. (2015). Adam: a method for stochastic optimization. ICLR.
.. [3] Zheng, X., Aragam, B., Ravikumar, P., and Xing, E. P. (2018). DAGs with NO TEARS.
   NeurIPS.
.. [4] A report with no year.
"""
REFS = {"1": "Meek 1995", "2": "Kingma and Ba 2015", "3": "Zheng et al. 2018"}


def test_an_entry_is_read_with_its_lines_joined():
    assert parameters(DOC) == {
        "data": "Observed data, one row per sample.",
        "alpha": "Significance level of the test, in ``(0, 1)``. Smaller values give sparser "
        "graphs [1]_.",
        "method_kwargs": "Ignored.",
    }


def test_a_reference_reads_as_its_surnames_and_year():
    assert references(DOC) == REFS
    assert author_year("Hansen, N. (2016). The CMA evolution strategy.") == "Hansen 2016"
    assert author_year("A report with no year.") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Keeps ``2**degree(x)`` and ``prune=True``.", "Keeps 2**degree(x) and prune=True."),
        ('A quoted choice: ``"mean"`` is the mean.', 'A quoted choice: "mean" is the mean.'),
        ("``None`` picks the default.", "null picks the default."),
        ("``True`` or ``False``.", "true or false."),
        ('``metadata["seed"]`` is ``None`` when unset.', 'metadata["seed"] is null when unset.'),
        ("A literal ``x=None`` stays.", "A literal x=None stays."),
        ("The likelihood path of [2]_.", "The likelihood path of (Kingma and Ba 2015)."),
        ("The step [1]_ [3]_, which.", "The step (Meek 1995; Zheng et al. 2018), which."),
        ("Rules [1]_, [2]_.", "Rules (Meek 1995; Kingma and Ba 2015)."),
        ("As in [9]_.", "As in ([9])."),
        ("A :class:`~andrey.Knowledge` and :func:`andrey.pc`.", "A Knowledge and andrey.pc."),
        ("See :ref:`the guide <missing-values>`.", "See the guide."),
        ("A :meth:`~andrey.GraphStructure.to_dot` call.", "A to_dot call."),
        ("**Missing values.** in *Notes*, `x`.", "Missing values. in Notes, x."),
        ("Spread   over\n   lines.", "Spread over lines."),
        (
            "The `0.20.0 release card\n<https://andrey.abel.ai/x.html#k>`__ measures both.",
            "The 0.20.0 release card measures both.",
        ),
        ("A `named link <https://example.org>`_ here.", "A named link here."),
    ],
)
def test_plain_rendering(text, expected):
    assert plain(text, REFS) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One sentence. Two sentences.", "One sentence."),
        ("Only one.", "Only one."),
        ("No period", "No period"),
        ("A literal ``a. b`` inside. Then more.", "A literal ``a. b`` inside."),
        ("Ends at the role :func:`~andrey.pc`. Then more.", "Ends at the role :func:`~andrey.pc`."),
    ],
)
def test_first_sentence(text, expected):
    assert first_sentence(text) == expected


@pytest.mark.parametrize("first", ["A value, etc.", "As in Smith vs. Jones.", "Data are i.i.d."])
def test_the_rule_catches_an_abbreviation_that_ends_the_first_sentence(first):
    assert ABBREVIATION.search(re.sub(r"``.*?``", "", first))


def test_a_function_without_a_docstring_raises_a_clear_error():
    def bare(x):
        return x

    with pytest.raises(MissingDocstringError, match="PYTHONOPTIMIZE"):
        getdoc(bare)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_entry_is_read_and_names_the_arguments(name):
    function = getattr(andrey, name)
    assert list(parameters(getdoc(function))) == list(inspect.signature(function).parameters)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_citation_names_a_reference_of_its_docstring(name):
    doc = getdoc(getattr(andrey, name))
    cited = {n for text in parameters(doc).values() for n in re.findall(r"\[(\d+)\]_", text)}
    refs = references(doc)
    assert cited <= set(refs)
    assert not [refs[n] for n in cited if re.search(r"\b[A-Z]\.", refs[n])], "initials left"


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_first_sentence_is_a_one_line_summary(name):
    """The docstring standard's rule (DEVELOPMENT.md): at most ``SUMMARY_WIDTH`` characters once
    rendered, no citation, and no abbreviation that ends in a period, so the first period followed
    by a space ends it; the text after it opens a sentence."""
    doc = getdoc(getattr(andrey, name))
    rendered = entries(getattr(andrey, name))
    for argument, text in parameters(doc).items():
        first = first_sentence(text)
        summary = rendered[argument].summary
        assert 0 < len(summary) <= SUMMARY_WIDTH, f"{name}.{argument}: {len(summary)}: {summary}"
        assert not re.search(r"\[\d+\]_", first), f"{name}.{argument} cites in its first sentence"
        prose = re.sub(r"``.*?``", "", first)
        assert not ABBREVIATION.search(prose), f"{name}.{argument}: abbreviation in {first!r}"
        rest = text[len(first) :].strip()
        assert not rest or re.match(r"[A-Z`\"(:*]", rest), f"{name}.{argument}: {rest[:40]!r}"


@pytest.mark.parametrize("name", FUNCTIONS)
def test_every_entry_renders_without_markup(name):
    """No markup is left outside the literals, whose contents stay as written."""
    doc = getdoc(getattr(andrey, name))
    refs = references(doc)
    for argument, text in parameters(doc).items():
        prose = plain(re.sub(r"``.*?``", "x", text), refs)
        assert not MARKUP.search(prose), f"{name}.{argument}: {prose[:80]!r}"
