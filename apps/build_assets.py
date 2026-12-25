"""The interactive examples' pages and thumbnails, for the docs' Examples gallery.

Every page is a standalone document that takes its theme from the page that embeds it.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

import andrey.viz
from andrey import GraphStructure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "apps"))

from learn import (  # noqa: E402
    HOST_SCRIPT,
    MEEK_INPUTS,
    dsep_document,
    meek_frames,
    meek_replay,
    pc_replay,
    preset_dag,
    sprinkler_data,
)

__all__ = ["HOST_SCRIPT", "dsep_document", "meek_replay"]


def site_builder():
    """Load the same chart functions used by the homepage."""
    spec = importlib.util.spec_from_file_location("andrey_site", ROOT / "site" / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pc_page(heading=True):
    """PC replayed on rain, sprinkler, wet, and slippery."""
    return pc_replay(*sprinkler_data(), heading=heading)


# ---- thumbnails ------------------------------------------------------------------------------
# A gallery card shows its thumbnail as an image, where the page's color tokens do not reach, so
# each is plotted in the light palette on its own paper.
def graph_thumbnail(structure, **options):
    """A structure plotted in the light palette, on its paper."""
    return str(andrey.viz.plot(structure, palette=andrey.viz.LIGHT, **options))


def meek_thumbnail():
    """The replay's last frame, with the arrowhead its rule added lit."""
    *_, before, last = meek_frames()
    ((head, tail),) = np.argwhere(last["marks"] != before["marks"]).tolist()
    return graph_thumbnail(
        GraphStructure.from_numpy(last["marks"], kind="cpdag"),
        positions=MEEK_INPUTS[last["replay"]][3],
        highlight=[(head, tail)],
    )


def pc_thumbnail():
    """The graph PC recovers from the replay's data, the replay's last frame."""
    X, labels = sprinkler_data()
    marks = andrey.pc(X).structure.to_numpy()
    return graph_thumbnail(GraphStructure.from_numpy(marks, kind="cpdag", labels=labels))


def dsep_thumbnail():
    """The explorer's graph: a fork, a collider, and the collider's descendant."""
    return graph_thumbnail(GraphStructure.from_networkx(preset_dag()))
