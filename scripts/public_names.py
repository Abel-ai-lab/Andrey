"""Release gate: every change to Andrey's public names since the previous release is in the CHANGELOG.

The script reads the names of two source trees, the checked-out one and the previous release's: the
functions and classes of every module, with their parameters, defaults, methods, and attributes. A
name is public when ``docs/docs/api.md`` documents its module and the module's ``__all__`` lists it,
or, for a module without ``__all__``, when the module defines it.

Each public name that was added, removed, or changed, down to one parameter or its default, must
stand in a bullet of the CHANGELOG above the previous release's heading. The same bullet must name
what it belongs to: the function of a parameter, the class of a method or a base class that defines
it, the module of a function or class outside ``andrey`` itself. Only text in backticks counts, and
for a parameter no part of a dotted name. A change that no bullet names fails the check; a change to
any other name is printed.

    uv run python scripts/public_names.py --base-tree base
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import pkgutil
import re
import subprocess
import sys
import tomllib
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def parameters(obj: Any) -> dict[str, str]:
    """Return the parameters of ``obj`` with their defaults as text, less memory addresses."""
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        return {}
    return {
        p.name: "required" if p.default is p.empty else re.sub(r" at 0x\w+", "", repr(p.default))
        for p in signature.parameters.values()
    }


def describe(name: str, obj: Any) -> dict[str, tuple[list[str], dict[str, str]]]:
    """Return the members of ``name``: ``""`` for itself and, for a class, each public attribute.
    Each has the names of its owners, which are ``name`` and the base classes that define the
    attribute, and its parameters."""
    if not inspect.isclass(obj):
        return {"": ([name], parameters(obj) if callable(obj) else {})}
    members = dict.fromkeys(getattr(obj, "__dataclass_fields__", {}))
    members |= {n: getattr(obj, n, None) for n in dir(obj) if not n.startswith("_")}
    return {
        "": ([name], parameters(obj)),
        **{
            n: (
                [name, *(c.__name__ for c in obj.__mro__[1:] if n in vars(c))],
                parameters(member) if inspect.isroutine(member) else {},
            )
            for n, member in members.items()
        },
    }


def names() -> dict[str, dict[str, dict[str, Any]]]:
    """Return the names of each module of the imported Andrey: ``"public"``, those in ``__all__``,
    or, in a module without it, those the module defines; and ``"other"``, the rest it defines."""
    andrey = importlib.import_module("andrey")
    found: dict[str, dict[str, dict[str, Any]]] = {"public": {}, "other": {}}
    walked = [m.name for m in pkgutil.walk_packages(andrey.__path__, "andrey.")]
    for module_name in ("andrey", *walked):
        module = importlib.import_module(module_name)
        defined = {
            name
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and not inspect.ismodule(obj)
            and getattr(obj, "__module__", module_name) == module_name
        }
        public = set(getattr(module, "__all__", defined))
        for kind, held in (("public", public), ("other", defined - public)):
            found[kind][module_name] = {n: describe(n, getattr(module, n)) for n in held}
    return found


def documented(reference: str, public: Mapping[str, Iterable[str]]) -> set[str]:
    """Return the modules of ``public``, the public names per module, that ``reference``, the text of
    ``docs/docs/api.md``, documents: the module or a member is named in full or is an entry under a
    ``currentmodule``, or the module is itself a public name of such a module."""
    named, current = set(), "andrey"
    for line in reference.splitlines():
        if directive := re.match(r"\.\. currentmodule:: (\S+)", line):
            current = directive[1]
        elif entry := re.fullmatch(r"\s+(\w[\w.]*)", line):
            named.add(f"{current}.{entry[1]}")
        named.update(re.findall(r"\bandrey(?:\.\w+)*", line))
    direct = {m for m in public if any(f"{name}.".startswith(f"{m}.") for name in named)}
    return direct | ({f"{m}.{name}" for m in direct for name in public[m]} & public.keys())


def _word(*names: str) -> str:
    """The pattern of one of ``names`` as a whole word."""
    return rf"(?<!\w)(?:{'|'.join(map(re.escape, names))})(?!\w)"


def changes(base: dict, head: dict) -> Iterator[tuple[str, str, list[str]]]:
    """Yield each difference as ``(module, what, patterns)``: a bullet names it when it matches each
    of the ``patterns``."""
    for module in sorted(base.keys() | head.keys()):
        old, now = base.get(module, {}), head.get(module, {})
        owner = [_word(module.rpartition(".")[2])] if "." in module else []
        for name in sorted(old.keys() | now.keys()):
            if name in old and name in now:
                for what, patterns in _member_changes(old[name], now[name]):
                    yield module, f"{name}{what}", patterns
            else:
                yield module, f"{name} {_moved(name, old)}", [*owner, _word(name)]


def _moved(name: str, old: dict) -> str:
    return "removed" if name in old else "added"


def _member_changes(old: dict, now: dict) -> Iterator[tuple[str, list[str]]]:
    for member in sorted(old.keys() | now.keys()):
        dotted = f".{member}" if member else ""
        owners, a = old.get(member) or now[member]
        patterns = [_word(*owners), *([_word(member)] if member else [])]
        if member not in now or member not in old:
            yield f"{dotted} {_moved(member, old)}", patterns
            continue
        b = now[member][1]
        for parameter in sorted(a.keys() | b.keys()):
            was, now_is = a.get(parameter, "no parameter"), b.get(parameter, "no parameter")
            if was != now_is:  # `data` stands in every `andrey.data.name`, which names no parameter
                alone = rf"(?<![\w.]){re.escape(parameter)}(?![\w.])"
                yield f"{dotted}({parameter}): {was} -> {now_is}", [*patterns, alone]


def released_since(changelog: str, version: str) -> str:
    """Return the CHANGELOG's text above the heading of ``version``, from its first release heading.

    Raises
    ------
    ValueError
        If the CHANGELOG has no heading for ``version``.
    """
    headings = list(re.finditer(r"^## \[(.+?)\]", changelog, re.MULTILINE))
    for heading in headings:
        if heading[1] == version:
            return changelog[headings[0].start() : heading.start()]
    raise ValueError(f"the CHANGELOG has no section for {version}")


def judge(base: dict, head: dict, notes: str, public: set[str]) -> tuple[list[str], list[str]]:
    """Return the changes to public names of the modules in ``public`` that no bullet of ``notes``
    names, and every other change."""
    blocks = re.split(r"^(?=\S)", notes, flags=re.MULTILINE)
    bullets = [" ".join(re.findall(r"`([^`]+)`", b)) for b in blocks if b.startswith("- ")]

    def named(patterns: list[str]) -> bool:
        return any(all(re.search(p, bullet) for p in patterns) for bullet in bullets)

    missing, other = [], []
    for module, what, patterns in changes(base["public"], head["public"]):
        if module in public and not named(patterns):
            missing.append(f"{module}.{what}")
        else:
            other.append(f"{module}.{what}{'' if module in public else ' (not judged)'}")
    for module, what, _ in changes(base["other"], head["other"]):
        other.append(f"{module}.{what} (not judged)")
    return missing, other


def read_names(tree: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Return :func:`names` of the Andrey in ``tree``, read in a process of its own.

    Raises
    ------
    ValueError
        If the process imported another Andrey.
    """
    source = tree.resolve() / "src"
    # A set's text follows the hash seed.
    env = {**os.environ, "PYTHONPATH": str(source), "PYTHONHASHSEED": "0"}
    command = [sys.executable, str(Path(__file__).resolve()), "--dump"]
    run = subprocess.run(command, env=env, check=True, stdout=subprocess.PIPE, text=True)
    read = json.loads(run.stdout)
    if Path(read["file"]).parents[1] != source:
        raise ValueError(f"read the names of {read['file']}, not of {source}")
    return read["names"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--base-tree", type=Path, help="the previous release's source tree")
    what.add_argument("--dump", action="store_true", help="print the imported Andrey's names")
    args = ap.parse_args(argv)
    if args.dump:
        found = {"file": importlib.import_module("andrey").__file__, "names": names()}
        json.dump(found, sys.stdout)
        return 0
    version = tomllib.loads((args.base_tree / "pyproject.toml").read_text())["project"]["version"]
    notes = released_since((ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), version)
    base, head = read_names(args.base_tree), read_names(ROOT)
    public = {
        module
        for tree, found in ((args.base_tree, base), (ROOT, head))
        for module in documented(
            (tree / "docs" / "docs" / "api.md").read_text(encoding="utf-8"), found["public"]
        )
    }
    missing, other = judge(base, head, notes, public)
    for line in other:
        print(line)
    counts = [sum(len(found["public"].get(m, {})) for m in public) for found in (base, head)]
    print(f"{counts[0]} public names in {version}, {counts[1]} here, in {len(public)} modules:")
    print(", ".join(sorted(public)))
    for line in missing:
        print(f"FAILED: not in the CHANGELOG: {line}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
