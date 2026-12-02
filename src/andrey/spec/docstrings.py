"""Each argument's text, read from its function's docstring.

A facade's NumPy-style docstring holds the one hand-written description of each argument: the
``Parameters`` entry ``name : type`` and its indented body. This module reads the entries, takes an
entry's first sentence, its summary, and renders reST as plain text. It imports nothing beyond the
standard library.
"""

from __future__ import annotations

import inspect
import re
from typing import NamedTuple

#: The longest summary, rendered: the 100-column help line minus the 4-space indent of the line
#: that prints it.
SUMMARY_INDENT = 4
SUMMARY_WIDTH = 100 - SUMMARY_INDENT

#: A numpydoc section heading and its underline.
SECTION = re.compile(r"^(\w[\w ]*)\n-{3,}\n", re.MULTILINE)
#: The first line of a ``Parameters`` entry, ``name : type`` or ``**name``, at the left margin.
ENTRY = re.compile(r"^(\*{0,2}[A-Za-z_]\w*)(?: : .*)?$")
#: A ``.. [n] Surname, I., and Surname, I. (Year). Title.`` reference.
REFERENCE = re.compile(r"^\.\. \[(\d+)\] (.*?)(?=^\.\. \[|\Z)", re.MULTILINE | re.DOTALL)
#: A run of adjacent numbered citations, ``[1]_`` or ``[1]_ [2]_``.
CITATIONS = re.compile(r"\[\d+\]_(?:,?\s*\[\d+\]_)*")
#: A Sphinx role: ``:func:`~a.b```, ``:class:`a.b```, or ``:ref:`text <target>```.
ROLE = re.compile(r":(?:py:)?\w+:`(~?)([^`<]*?)(?:\s*<[^>]*>)?`")
#: The words a literal of the Python API reads as on the command line.
CLI_WORDS = {"None": "null", "True": "true", "False": "false"}


class MissingDocstringError(RuntimeError):
    """A function has no docstring, as under ``python -OO``, so its arguments have no text."""


class Entry(NamedTuple):
    """One argument's text, rendered plain: its first sentence and its whole description."""

    summary: str
    description: str


def getdoc(obj: object) -> str:
    """Return ``inspect.getdoc(obj)``.

    Raises
    ------
    MissingDocstringError
        If ``obj`` has no docstring, as when Python strips them (``-OO``, ``PYTHONOPTIMIZE=2``).
    """
    doc = inspect.getdoc(obj)
    if not doc:
        name = getattr(obj, "__name__", repr(obj))
        raise MissingDocstringError(
            f"{name} has no docstring, so its arguments have no text: Python strips docstrings "
            "under -OO (PYTHONOPTIMIZE=2); run without it."
        )
    return doc


def sections(doc: str) -> dict[str, str]:
    """Return the body of each numpydoc section of ``doc`` by its heading."""
    parts = SECTION.split(doc)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts) - 1, 2)}


def parameters(doc: str) -> dict[str, str]:
    """Return each ``Parameters`` entry's description by name, as reST on one line.

    A ``**kwargs`` entry is named without its stars.
    """
    entries: dict[str, list[str]] = {}
    name = None
    for line in sections(doc).get("Parameters", "").splitlines():
        match = ENTRY.match(line)
        if match:
            name = match.group(1).lstrip("*")
            entries[name] = []
        elif name is not None:
            entries[name].append(line)
    return {key: " ".join(" ".join(lines).split()) for key, lines in entries.items()}


def author_year(reference: str) -> str | None:
    """Return ``"Surname Year"`` for a reference ``Surname, I., ... (Year). Title.``.

    Two authors read ``"Kingma and Ba 2015"``, three or more ``"Zheng et al. 2018"``. Returns
    ``None`` when the reference gives no year in parentheses.
    """
    match = re.match(r"(.*?)\((\d{4}[a-z]?)\)", " ".join(reference.split()))
    if match is None:
        return None
    names = [
        part.strip().removeprefix("and ").strip() for part in re.split(r",|\band\b", match.group(1))
    ]
    surnames = [
        name
        for name in names
        if name and name != "et al." and not re.fullmatch(r"(?:[A-Z][a-z]?\.[\s-]*)+", name)
    ]
    if not surnames:
        return None
    if len(surnames) > 2 or "et al." in names:
        who = f"{surnames[0]} et al."
    elif len(surnames) == 2:
        who = f"{surnames[0]} and {surnames[1]}"
    else:
        who = surnames[0]
    return f"{who} {match.group(2)}"


def references(doc: str) -> dict[str, str]:
    """Return each numbered ``References`` entry of ``doc`` as ``"Surname Year"``, by number.

    A reference with no year in parentheses is left out.
    """
    found = {}
    for number, body in REFERENCE.findall(sections(doc).get("References", "")):
        cited = author_year(body)
        if cited is not None:
            found[number] = cited
    return found


def first_sentence(text: str) -> str:
    """Return ``text`` up to its first period followed by a space outside a ````literal````.

    The docstring standard keeps abbreviations that end in a period out of an entry's first
    sentence, so the first such period ends it.
    """
    for match in re.finditer(r"\.(?=\s)", text):
        head = text[: match.end()]
        if head.count("``") % 2 == 0:
            return head
    return text


def plain(text: str, refs: dict[str, str] | None = None) -> str:
    """Render the reST of a docstring entry as plain text.

    A ````literal```` keeps its contents as written, quotes included, except that ``None``,
    ``True``, and ``False`` alone read ``null``, ``true``, and ``false``, as on the command line.
    Between literals, a citation ``[n]_`` becomes ``(Surname Year)`` from ``refs`` (adjacent ones
    joined by ``"; "``), a role becomes its text (the last dotted part after ``~``), and
    ``**bold**``, ``*italic*``, and ```text``` lose their marks. Whitespace collapses to single
    spaces.
    """
    known = refs or {}

    def cite(match: re.Match) -> str:
        numbers = re.findall(r"\[(\d+)\]_", match.group())
        return "(" + "; ".join(known.get(n, f"[{n}]") for n in numbers) + ")"

    def role(match: re.Match) -> str:
        return match.group(2).split(".")[-1] if match.group(1) else match.group(2)

    out = []
    for i, part in enumerate(re.split(r"(``.*?``)", text)):
        if i % 2:
            inner = part[2:-2]
            out.append(CLI_WORDS.get(inner, inner))
            continue
        part = CITATIONS.sub(cite, part)
        part = ROLE.sub(role, part)
        part = re.sub(r"(?<![\w*])\*\*(\S[^*]*?)\*\*", r"\1", part)
        part = re.sub(r"(?<![\w*])\*(\S[^*]*?)\*(?!\*)", r"\1", part)
        # An explicit link, `label <target>`_ or `label <target>`__, keeps its label alone.
        part = re.sub(r"`([^`<]*?)\s*<[^`>]*>`_{1,2}", r"\1", part)
        part = re.sub(r"`([^`]*)`", r"\1", part)
        out.append(part)
    return " ".join("".join(out).split())


def entries(obj: object) -> dict[str, Entry]:
    """Return each argument's text from ``obj``'s ``Parameters`` section, rendered plain, by name.

    Raises
    ------
    MissingDocstringError
        If ``obj`` has no docstring (``python -OO``).
    """
    doc = getdoc(obj)
    refs = references(doc)
    return {
        name: Entry(plain(first_sentence(text), refs), plain(text, refs))
        for name, text in parameters(doc).items()
    }


def returns(obj: object) -> str:
    """Return the ``Returns`` section of ``obj``'s docstring as plain text.

    Each entry reads ``Type: description``; entries are joined by a space.

    Raises
    ------
    MissingDocstringError
        If ``obj`` has no docstring (``python -OO``).
    """
    doc = getdoc(obj)
    refs = references(doc)
    found: list[list[str]] = []
    for line in sections(doc).get("Returns", "").splitlines():
        if line and not line.startswith(" "):
            found.append([line.strip() + ":"])
        elif found:
            found[-1].append(line)
    return " ".join(plain(" ".join(lines), refs) for lines in found)
