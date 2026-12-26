"""The previous release's side of the identity check: the head's harness on that release's package.

Both manifests of a compare must come from one version of :mod:`qa.identity`, which counts the same
queries and builds the same datasets on both sides, so the head's harness also fits the previous
release (:data:`BASE`), imported from its own source tree:

    PYTHONPATH=<base tree>/src python -m qa.identity_base PC --shuffle 5 --workers 4 -o base.json

The harness can read a name that release does not have yet. :data:`STAND_INS` supplies each one from
the release's own code, so the fits and the data stay the release's, and a manifest's dataset
digests show that the data did. This module also holds the differences from that release that the
CHANGELOG announces (:data:`EXPECTED`), which :mod:`qa.release_identity` accepts. All of it is
written for one release: the release that follows :data:`BASE` replaces it, before it compares any
fit.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import andrey

#: The release the head is compared with.
BASE = "0.21.0"


@dataclass(frozen=True)
class Expected:
    """The kinds of difference (:data:`qa.identity.KINDS`) one fit may show, and the CHANGELOG's
    reason."""

    kinds: frozenset[str]
    reason: str


_R4 = Expected(
    frozenset({"graph", "metadata", "fell"}),
    "#1508: rule R4 reads the recorded separating set and runs no test",
)
#: The fits whose rows may differ from :data:`BASE`; every other row, count, and dataset is equal.
EXPECTED: dict[str, Expected] = {
    "FCI-JCI": _R4,
    "FCI-JCI-ambiguous": _R4,
    "GIES": Expected(
        frozenset({"bits", "metadata"}),
        "#1507: its 100-variable data change in their last bits; the graphs stay",
    ),
}
#: The datasets, ``"<id> <position>"``, whose data or truth may differ from :data:`BASE`.
EXPECTED_DATA: dict[str, str] = dict.fromkeys(
    ("interventional_gauss_er_d100 0", "interventional_gauss_er_d100 1"),
    "#1507: each environment's rows are generated separately",
)
#: The fits of methods :data:`BASE` does not have, which have no base side, with the reason.
HEAD_ONLY: dict[str, str] = {}


def _base_benchmark(name: str) -> ModuleType:
    """Import a module of the benchmark harness from the imported package's own source tree."""
    path = Path(andrey.__file__).resolve().parents[2] / "benchmarks" / "andrey_bench" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"andrey_bench.base_{name}", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # a dataclass looks its module up while it is built
    spec.loader.exec_module(module)
    return module


def _contexts() -> None:
    """The FCI-JCI simulation, which the harness reads from ``andrey.data`` since #1538: the base
    side calls the release's own benchmark simulation."""
    models = importlib.import_module("andrey_bench.regime_models")
    setattr(models, "jci_diagonal", _base_benchmark("regime_models").jci_diagonal)


def _dataset_info() -> None:
    """The record of a dataset's description and terms (#1527), which no fit and no digest reads."""
    text = [(name, str, "") for name in ("description", "kind", "input")]
    info = dataclasses.make_dataclass(
        "DatasetInfo",
        [
            ("name", str),
            *text,
            ("truth_kind", Any, None),
            ("source", tuple, ()),
            ("license", Any, None),
            ("citation", Any, None),
            ("configs", dict, dataclasses.field(default_factory=dict, hash=False)),
        ],
        frozen=True,
    )
    for name in ("DatasetInfo", "dataset_info"):
        setattr(importlib.import_module("andrey.data"), name, info)


def _tree(cls: type) -> Iterator[type]:
    yield cls
    for sub in cls.__subclasses__():
        yield from _tree(sub)


def _renamed(base: type, names: dict[str, str]) -> None:
    """Give ``base`` and its subclasses, those the harness defines later too, each method under its
    former and its present name (#1531): the release calls and overrides the former one, the harness
    the present one."""

    def both(cls: type) -> None:
        for former, now in names.items():
            for have, lacks in ((former, now), (now, former)):
                if have in vars(cls) and lacks not in vars(cls):
                    setattr(cls, lacks, vars(cls)[have])

    for cls in list(_tree(base)):
        both(cls)
    base.__init_subclass__ = classmethod(lambda cls, **_: both(cls))  # ty: ignore[invalid-assignment]


def _noise() -> None:
    noise = importlib.import_module("andrey.data.noise")
    _renamed(noise.Noise, {"draw": "sample", "draw_scales": "sample_scales"})


def _functional() -> None:
    functional = importlib.import_module("andrey.data.functional")
    names = {"draw_weights": "sample_weights", "draw_scale_weights": "sample_scale_weights"}
    _renamed(functional.Functional, names)


def _missingness() -> None:
    """The generator of missing values, which the release has under its former name (#1531)."""
    missingness = importlib.import_module("andrey.data.missingness")
    setattr(missingness, "generate", missingness.draw)


#: Each name the harness reads that :data:`BASE` lacks, ``"module:attribute"``, and its supplier.
STAND_INS: dict[str, Callable[[], None]] = {
    "andrey.data:DatasetInfo": _dataset_info,
    "andrey.data:sample_contexts": _contexts,
    "andrey.data.missingness:generate": _missingness,
    "andrey.data.noise:Noise.sample": _noise,
    "andrey.data.functional:Functional.sample_weights": _functional,
}


def has(target: str) -> bool:
    """Return whether the imported Andrey has ``target``, ``"module:attribute"``."""
    module, names = target.split(":")
    owner: Any = importlib.import_module(module)
    for name in names.split("."):
        if not hasattr(owner, name):
            return False
        owner = getattr(owner, name)
    return True


def install() -> None:
    """Supply every stand-in to the imported Andrey, which is :data:`BASE`.

    Raises
    ------
    RuntimeError
        If the imported Andrey has a name a stand-in would supply: it is another version, or the
        stand-in would replace the release's own.
    """
    present = [target for target in STAND_INS if has(target)]
    if present:
        raise RuntimeError(
            f"{andrey.__file__} has {present}: it is not Andrey {BASE}, or a stand-in is stale"
        )
    benchmarks = str(Path(__file__).resolve().parents[1] / "benchmarks")
    if benchmarks not in sys.path:
        sys.path.insert(0, benchmarks)
    for supply in STAND_INS.values():
        supply()


def main() -> int:
    """Run the harness on :data:`BASE`, with the arguments of ``python -m qa.identity``."""
    install()
    from qa import identity  # reads the names the stand-ins supply

    return identity.main()


if __name__ == "__main__":
    sys.exit(main())
