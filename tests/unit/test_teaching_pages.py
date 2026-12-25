"""Test the documentation's interactive examples: path explanations and engine replays."""

from __future__ import annotations

import importlib.util
import itertools
import xml.dom.minidom as minidom
from pathlib import Path

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


learn = load("teaching_learn", ROOT / "apps" / "learn.py")


def test_path_classifier_agrees_with_oracle_on_all_four_node_dags():
    edges = list(itertools.combinations(range(4), 2))
    for mask in range(2 ** len(edges)):
        dag = nx.DiGraph()
        dag.add_nodes_from(range(4))
        dag.add_edges_from(edge for i, edge in enumerate(edges) if mask & (1 << i))
        for x, y in itertools.combinations(range(4), 2):
            others = set(dag) - {x, y}
            for size in range(len(others) + 1):
                for z in itertools.combinations(others, size):
                    answer = learn.classify_paths(dag, x, y, z)
                    assert not answer["truncated"]
                    assert any(p["active"] for p in answer["paths"]) != answer["separated"]


def test_descendant_opens_collider_and_path_listing_is_capped():
    dag = nx.DiGraph([(0, 2), (1, 2), (2, 3)])
    assert learn.classify_paths(dag, 0, 1, [])["separated"]
    assert not learn.classify_paths(dag, 0, 1, [3])["separated"]
    dense = nx.DiGraph(itertools.combinations(range(7), 2))
    result = learn.classify_paths(dense, 0, 6, [], limit=3)
    assert result["truncated"] and len(result["paths"]) == 3
    assert not result["separated"]


def test_all_meek_examples_have_real_firings():
    from andrey.core.orient import meek

    for rule, initial in learn.meek_inputs().items():
        trace = []
        meek(initial, _trace=trace)
        assert any(s["rule"] == rule for s in trace)


def test_meek_frames_keep_one_layout_and_light_each_changed_endpoint():
    frames = learn.meek_frames()
    assert {f["replay"] for f in frames} == set(learn.MEEK_INPUTS)
    layouts, previous = {}, {}
    for frame in frames:
        document = minidom.parseString(frame["svg"])
        circles = document.getElementsByTagName("circle")
        nodes = np.array(
            [
                (float(c.getAttribute("cx")), float(c.getAttribute("cy")))
                for c in circles
                if not c.getAttribute("class") and float(c.getAttribute("r")) == 13
            ]
        )
        np.testing.assert_array_equal(layouts.setdefault(frame["replay"], nodes), nodes)
        # No edge runs through a node it does not join.
        for line in document.getElementsByTagName("line"):
            a = np.array([float(line.getAttribute(k)) for k in ("x1", "y1")])
            b = np.array([float(line.getAttribute(k)) for k in ("x2", "y2")])
            ends = {int(np.argmin(np.hypot(*(nodes - e).T))) for e in (a, b)}
            for k, node in enumerate(nodes):
                t = np.clip(np.dot(node - a, b - a) / np.dot(b - a, b - a), 0, 1)
                assert k in ends or np.hypot(*(a + t * (b - a) - node)) > 13
        assert "<path" not in frame["svg"]
        lines = document.getElementsByTagName("line")
        glows = [e for e in lines if e.getAttribute("class") == "highlight"]
        before = previous.get(frame["replay"])
        previous[frame["replay"]] = frame["marks"]
        if before is None:
            assert not glows
            continue
        ((head, tail),) = np.argwhere(frame["marks"] != before)
        assert frame["marks"][head, tail] == 2  # the arrowhead sits at ``head``
        (glow,) = glows
        end = np.array([float(glow.getAttribute(k)) for k in ("x1", "y1")])
        assert int(np.argmin(np.hypot(*(nodes - end).T))) == head


def final_marks(payload):
    n = payload["n"]
    marks = payload["layers"][payload["frames"][-1]["now"]]["marks"]
    return np.array([int(m) for m in marks]).reshape(n, n)


def test_pc_replays_end_on_the_graph_andrey_pc_returns():
    import andrey

    X, labels = learn.sprinkler_data()
    small = learn.pc_walkthrough(X, labels)
    np.testing.assert_array_equal(final_marks(small), andrey.pc(X).structure.to_numpy())
    _, trace = learn.trace_pc(X, 0.05)
    tests = [r for r in trace if r["step"] == "test"]
    assert sum(f["lines"] in ([6], [7]) for f in small["frames"]) == len(tests)
    assert all("svg" in layer for layer in small["layers"])

    large_X = learn.matrix_example()
    large = learn.pc_by_depth(large_X)
    assert 30 <= large["n"] <= 50 and large["labels"] is None
    assert not any("svg" in layer for layer in large["layers"])
    np.testing.assert_array_equal(final_marks(large), andrey.pc(large_X).structure.to_numpy())
    depths = {r["depth"] for r in learn.trace_pc(large_X, 0.05)[1] if r["step"] == "test"}
    assert sum(f["lines"] == [8] for f in large["frames"]) == len(depths) >= 3


def test_pc_replay_page_is_identical_across_builds():
    X, labels = learn.sprinkler_data()
    assert learn.pc_replay(X, labels) == learn.pc_replay(X.copy(), labels)


def test_embedded_pages_follow_the_host_theme_and_report_their_height(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "apps"))
    build_assets = load("teaching_build_assets", ROOT / "apps" / "build_assets.py")
    # The docs give each example its own title, so the embedded page leaves its heading out.
    for page in (build_assets.pc_page, learn.meek_replay, learn.dsep_document):
        assert "<h1>" in page()
        embedded = page(heading=False)
        assert "<h1>" not in embedded and learn.FRAME_SCRIPT in embedded
        assert ':root[data-theme="dark"]' in embedded or ":root[data-theme=dark]" in embedded


def test_signed_endpoints_preserve_edge_direction(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "apps"))
    compare = load("teaching_compare", ROOT / "apps" / "compare.py")
    # 0 -> 1, 1 o-> 2: row i stores the mark at i, not at the opposite end.
    signed = np.array([[0, -1, 0], [1, 0, 2], [0, 1, 0]])
    np.testing.assert_array_equal(compare.signed_marks(signed), [[0, 1, 0], [2, 0, 3], [0, 2, 0]])
