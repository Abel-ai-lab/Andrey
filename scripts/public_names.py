"""Release gate: every change to Andrey's public names since the previous release is in the CHANGELOG.

The script reads the public names of two source trees, the checked-out one and the previous
release's: the functions and classes of every module, with their parameters, defaults, methods, and
attributes. Three modules hold the public API: ``andrey``, ``andrey.data``, and the modules in
``andrey.data`` for what already existed. There, each name that was added, removed, or changed, down
to one parameter or its default, must stand as a whole word in the CHANGELOG above the previous
release's heading; one that does not fails the check. A name in another module, and a new name that
only a module of ``andrey.data`` holds, is printed and does not fail.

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
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
#: The modules whose every name is public.
PUBLIC = ("andrey", "andrey.data")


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


def describe(obj: Any) -> dict[str, dict[str, str]]:
    """Return the members of a name: ``""`` for its own parameters, and, for a class, each public
    attribute, with the parameters of a method."""
    if not inspect.isclass(obj):
        return {"": parameters(obj) if callable(obj) else {}}
    members = {n: getattr(obj, n, None) for n in dir(obj) if not n.startswith("_")}
    fields = dict.fromkeys(getattr(obj, "__dataclass_fields__", {}))
    return {
        "": parameters(obj),
        **{n: parameters(m) if inspect.isroutine(m) else {} for n, m in (fields | members).items()},
    }


def names() -> dict[str, dict[str, Any]]:
    """Return the public names of each module of the imported Andrey: of :data:`PUBLIC`, every name;
    of another module, the ones it defines."""
    andrey = importlib.import_module("andrey")
    found = {}
    walked = [m.name for m in pkgutil.walk_packages(andrey.__path__, "andrey.")]
    for module_name in ("andrey", *walked):
        module = importlib.import_module(module_name)
        found[module_name] = {
            name: describe(obj)
            for name, obj in vars(module).items()
            if not name.startswith("_")
            and not inspect.ismodule(obj)
            and (module_name in PUBLIC or getattr(obj, "__module__", module_name) == module_name)
        }
    return found


def changes(base: dict, head: dict) -> Iterator[tuple[str, str, str, bool]]:
    """Yield each difference as ``(module, what, word, new)``: ``word`` is the name the CHANGELOG
    must hold, and ``new`` marks a name the module did not have."""
    for module in sorted(base.keys() | head.keys()):
        old, now = base.get(module, {}), head.get(module, {})
        for name in sorted(old.keys() | now.keys()):
            if name not in now:
                yield module, f"{name} removed", name, False
            elif name not in old:
                yield module, f"{name} added", name, True
            elif old[name] != now[name]:
                for what, word in _member_changes(old[name], now[name]):
                    yield module, f"{name}{what}", word or name, False


def _member_changes(old: dict, now: dict) -> Iterator[tuple[str, str]]:
    for member in sorted(old.keys() | now.keys()):
        dotted = f".{member}" if member else ""
        if member not in now or member not in old:
            yield f"{dotted} {'removed' if member in old else 'added'}", member
            continue
        a, b = old[member], now[member]
        for parameter in sorted(a.keys() | b.keys()):
            if a.get(parameter) != b.get(parameter):
                was, now_is = a.get(parameter, "no parameter"), b.get(parameter, "no parameter")
                yield f"{dotted}({parameter}): {was} -> {now_is}", parameter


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


def judge(base: dict, head: dict, notes: str) -> tuple[list[str], list[str]]:
    """Return the public changes that ``notes`` do not name, and every other change."""
    missing, other = [], []
    for module, what, word, new in changes(base, head):
        judged = module in PUBLIC or (module.startswith("andrey.data.") and not new)
        named = re.search(rf"(?<!\w){re.escape(word)}(?!\w)", notes) is not None
        line = f"{module}.{what}"
        if judged and not named:
            missing.append(line)
        else:
            other.append(f"{line} ({'named' if named else 'not named'} in the CHANGELOG)")
    return missing, other


def read_names(tree: Path) -> dict[str, dict[str, Any]]:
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
    missing, other = judge(base, head, notes)
    for line in other:
        print(line)
    print(f"{sum(map(len, base.values()))} names in {version}, {sum(map(len, head.values()))} here")
    for line in missing:
        print(f"FAILED: not in the CHANGELOG: {line}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
