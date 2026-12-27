"""``andrey.data.load_dataset`` downloads once, checks the SHA-256, caches, and falls back in order.

The ``offline_datasets`` fixture replaces the network: it serves Sachs's 853 observational rows,
the published experimental Sachs file, the published ASIA, CHILD, and INSURANCE networks, and a
synthetic archive of six Tuebingen pairs.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import io
import os
import subprocess
import sys
import threading
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
from pathlib import Path

import numpy as np
import pytest

import andrey
from andrey.data import DatasetInfo, dataset_info, list_datasets, load_dataset, real
from andrey.data.sortability import index_correlation

FIXTURES = Path(__file__).parent / "fixtures"


def test_sachs_is_the_observational_rows_and_the_consensus_network(offline_datasets):
    sachs = load_dataset("sachs")
    assert sachs.data.shape == (853, 11)
    assert list(sachs.data.columns) == list(real.SACHS_NODES) == list(sachs.feature_names)
    assert sachs.graph.kind == "dag" and tuple(sachs.graph.labels) == real.SACHS_NODES
    arcs = {(s, t) for s, t, kind in sachs.graph.oriented_edges() if kind == "directed"}
    assert arcs == set(real.SACHS_ARCS) and len(sachs.graph.oriented_edges()) == 17
    assert "Science 308" in sachs.description
    assert list_datasets() == (
        "sachs",
        "tuebingen",
        "asia",
        "child",
        "insurance",
        "alarm",
        "hepar2",
        "andes",
        "diabetes",
    )


def test_sachs_conditions_are_the_nine_published_conditions(offline_datasets):
    pooled = load_dataset("sachs", conditions=True)
    observational = load_dataset("sachs")
    assert pooled.data.shape == (7466, 11)
    assert list(pooled.data.columns) == list(real.SACHS_NODES)
    assert pooled.conditions == tuple(name for name, _, _ in real.SACHS_CONDITIONS)
    # Sachs et al. (2005): the cells of each condition, which the file lists in this order.
    cells = [853, 902, 911, 723, 810, 799, 848, 913, 707]
    assert pooled.env is not None and pooled.env.dtype == np.int64
    assert np.array_equal(pooled.env, np.repeat(np.arange(9), cells))
    np.testing.assert_array_equal(pooled.data.iloc[:853].to_numpy(), observational.data.to_numpy())
    assert pooled.graph == observational.graph
    assert "7,466 cells" in pooled.description and "Science 308" in pooled.description
    assert observational.env is None and observational.targets is None
    assert observational.conditions is None
    assert offline_datasets == [
        real.SACHS_CONDITIONS_FILE.sources[0],
        "https://example.invalid/sachs.txt",
    ]


def test_sachs_conditions_declare_each_reagents_targets(offline_datasets):
    pooled = load_dataset("sachs", conditions=True, as_frame=False)
    named = {
        pooled.conditions[k]: None if cols is None else [pooled.feature_names[j] for j in cols]
        for k, cols in pooled.targets.items()
    }
    assert named == {
        "cd3_cd28": [],
        "icam2": [],
        "aktinhib": ["akt"],
        "g0076": ["pkc"],
        "psitect": ["pip2"],
        "u0126": ["mek"],
        "ly": ["pip2", "pip3"],
        "pma": None,
        "b2camp": None,
    }


def test_sachs_conditions_run_the_methods_that_take_env(offline_datasets):
    pooled = load_dataset("sachs", conditions=True)
    known = {k: cols for k, cols in pooled.targets.items() if cols is not None}
    rows = np.isin(pooled.env, list(known))
    for method in (andrey.gies, andrey.igsp):
        with pytest.raises(ValueError, match=r"no variables for environments \[7, 8\]"):
            method(pooled.data, pooled.env, targets=pooled.targets)
    outs = [
        andrey.gies(pooled.data[rows], pooled.env[rows], targets=known),
        andrey.igsp(pooled.data[rows], pooled.env[rows], targets=known),
        andrey.cdnod(pooled.data, env=pooled.env),
        andrey.gnies(pooled.data, pooled.env, targets=pooled.targets),
    ]
    assert all(tuple(out.structure.labels) == real.SACHS_NODES for out in outs)
    learned = andrey.ut_igsp(pooled.data, pooled.env, targets=pooled.targets).metadata["targets"]
    for k, cols in known.items():
        assert {pooled.feature_names[j] for j in cols} <= set(learned[k])


def test_sachs_conditions_cache_under_their_own_file(offline_datasets, tmp_path):
    load_dataset("sachs", conditions=True, as_frame=False)
    load_dataset("sachs", conditions=True, as_frame=False)
    assert offline_datasets == [real.SACHS_CONDITIONS_FILE.sources[0]]
    folder = tmp_path / "cache" / "sachs"
    assert (folder / "sachs.2005.with.jittered.experimental.continuous.txt").is_file()


def test_conditions_apply_to_sachs_only_and_nothing_is_fetched(offline_datasets):
    with pytest.raises(ValueError, match="conditions applies to 'sachs' only"):
        load_dataset("asia", conditions=True)
    with pytest.raises(ValueError, match="measured"):
        load_dataset("sachs", conditions=True, n=100)
    assert offline_datasets == []


def test_an_unknown_indicator_pattern_is_refused():
    header = "\t".join(real.SACHS_NODES + tuple(n for n, _, _ in real.SACHS_CONDITIONS))
    row = "\t".join(["1"] * 11 + ["1", "1", "1", "0", "0", "0", "0", "0", "0"])
    with pytest.raises(ValueError, match="row 1 name no known condition"):
        real._read_sachs_conditions(f"{header}\n{row}\n".encode())


def test_the_array_holds_the_frames_values(offline_datasets):
    frame, array = load_dataset("sachs"), load_dataset("sachs", as_frame=False)
    assert isinstance(array.data, np.ndarray) and array.data.dtype == np.float64
    np.testing.assert_array_equal(array.data, frame.data.to_numpy())
    # The first row of the pinned source file.
    np.testing.assert_array_equal(
        array.data[0], [26.4, 13.2, 8.82, 18.3, 58.8, 6.61, 17, 414, 17, 44.9, 40]
    )


def test_a_second_load_reads_the_cache(offline_datasets, tmp_path):
    load_dataset("sachs")
    load_dataset("sachs")
    assert offline_datasets == ["https://example.invalid/sachs.txt"]
    assert (tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt").is_file()


def test_data_home_overrides_the_environment(offline_datasets, tmp_path):
    load_dataset("sachs", data_home=tmp_path / "elsewhere")
    assert (tmp_path / "elsewhere" / "sachs" / "sachs.2005.continuous.txt").is_file()
    assert not (tmp_path / "cache").exists()


def test_the_default_cache_follows_xdg(monkeypatch, tmp_path):
    monkeypatch.delenv("ANDREY_DATA_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert real.cache_dir() == tmp_path / "andrey"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))  # Path.home() reads it on Windows
    assert real.cache_dir() == tmp_path / "home" / ".cache" / "andrey"


def test_a_changed_cached_file_is_downloaded_again(offline_datasets, tmp_path):
    target = tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt"
    target.parent.mkdir(parents=True)
    target.write_text("raf\tmek\n1\t2\n")
    assert load_dataset("sachs").data.shape == (853, 11)
    assert len(offline_datasets) == 1 and target.read_bytes() != b"raf\tmek\n1\t2\n"


def test_two_first_loads_at_once_both_get_the_dataset(offline_datasets, monkeypatch, tmp_path):
    serve = real.fetch
    both = threading.Barrier(2, timeout=60)

    def fetch(url):
        raw = serve(url)
        both.wait()  # each load holds the bytes before either writes them
        return raw

    monkeypatch.setattr(real, "fetch", fetch)
    for attempt in range(5):  # the two writes collide on most attempts when they share a file
        home = tmp_path / f"attempt-{attempt}"
        with ThreadPoolExecutor(2) as pool:
            shapes = list(
                pool.map(lambda _: load_dataset("sachs", data_home=home).data.shape, "ab")
            )
        assert shapes == [(853, 11), (853, 11)]
        assert [p.name for p in (home / "sachs").iterdir()] == ["sachs.2005.continuous.txt"]


_LOAD_AT_ONCE = """
import sys
import time
from pathlib import Path

from andrey.data import load_dataset, real

served, ready, me, other, *homes = sys.argv[1:]
raw = Path(served).read_bytes()


def fetch(url):
    Path(ready, me + home.name).touch()  # each load holds the bytes before either writes them
    deadline = time.monotonic() + 60
    while not Path(ready, other + home.name).exists():
        assert time.monotonic() < deadline, "the other process never fetched"
        time.sleep(0.001)
    return raw


real.fetch = fetch
for home in map(Path, homes):
    load_dataset("asia", data_home=home)
"""


def test_two_processes_loading_at_once_both_get_the_file(tmp_path):
    """Two processes download ASIA into five empty caches concurrently."""
    script, ready = tmp_path / "load.py", tmp_path / "ready"
    script.write_text(_LOAD_AT_ONCE)
    ready.mkdir()
    homes = [tmp_path / f"attempt-{k}" for k in range(5)]
    src = str(Path(andrey.__file__).parents[1])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])),
    }
    args = [sys.executable, str(script), str(FIXTURES / "asia.bif.gz"), str(ready)]
    loads = [
        subprocess.Popen(
            [*args, me, other, *map(str, homes)], env=env, stderr=subprocess.PIPE, text=True
        )
        for me, other in ("ab", "ba")
    ]
    errors = [load.communicate(timeout=300)[1] for load in loads]
    assert [load.returncode for load in loads] == [0, 0], errors
    remote = real.DATASETS["asia"]
    for home in homes:
        assert [p.name for p in (home / "asia").iterdir()] == [remote.filename]
        assert (
            hashlib.sha256((home / "asia" / remote.filename).read_bytes()).hexdigest()
            == remote.sha256
        )


def test_a_refused_move_keeps_the_same_file_another_load_moved_there(
    offline_datasets, monkeypatch, tmp_path
):
    """Windows refuses the move while another load moves its copy there."""
    target = tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt"

    def refused(self, to):
        Path(to).write_bytes(self.read_bytes())  # the other load's copy, the same bytes
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "replace", refused)
    assert load_dataset("sachs").data.shape == (853, 11)
    assert [p.name for p in target.parent.iterdir()] == [target.name]
    assert hashlib.sha256(target.read_bytes()).hexdigest() == real.DATASETS["sachs"].sha256


def test_a_move_refused_over_a_changed_file_is_tried_again(offline_datasets, monkeypatch, tmp_path):
    """Windows refuses the move while another load reads the changed file being replaced."""
    target = tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt"
    target.parent.mkdir(parents=True)
    target.write_text("raf\tmek\n1\t2\n")
    move, refusals = Path.replace, [PermissionError(13, "Access is denied")] * 2

    def refused(self, to):
        if refusals:
            raise refusals.pop()
        return move(self, to)

    monkeypatch.setattr(Path, "replace", refused)
    assert load_dataset("sachs").data.shape == (853, 11)
    assert not refusals
    assert [p.name for p in target.parent.iterdir()] == [target.name]
    assert hashlib.sha256(target.read_bytes()).hexdigest() == real.DATASETS["sachs"].sha256


def test_a_move_refused_every_time_is_raised_and_leaves_no_partial_file(
    offline_datasets, monkeypatch, tmp_path
):
    def refused(self, to):
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "replace", refused)
    with pytest.raises(PermissionError, match="Access is denied"):
        load_dataset("sachs")
    assert list((tmp_path / "cache" / "sachs").iterdir()) == []


def test_wrong_bytes_are_refused_with_every_url_tried(offline_datasets, monkeypatch, tmp_path):
    monkeypatch.setattr(real, "fetch", lambda url: b"not the data")
    with pytest.raises(OSError, match="SHA-256") as caught:
        load_dataset("sachs")
    assert "https://example.invalid/sachs.txt" in str(caught.value)
    assert not (tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt").exists()


def test_offline_names_the_url_and_where_to_put_the_file(offline_datasets, monkeypatch, tmp_path):
    def offline(url):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(real, "fetch", offline)
    with pytest.raises(OSError, match="no route to host") as caught:
        load_dataset("sachs")
    message = str(caught.value)
    assert "https://example.invalid/sachs.txt" in message
    assert str(tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt") in message


def test_sources_are_tried_in_order_until_the_checksum_matches(offline_datasets, monkeypatch):
    good = real.fetch("https://example.invalid/sachs.txt")
    served = {
        "https://a.invalid/x": None,
        "https://b.invalid/x": b"wrong",
        "https://c.invalid/x": good,
    }
    tried = []

    def fetch(url):
        tried.append(url)
        if served[url] is None:
            raise urllib.error.URLError("unreachable")
        return served[url]

    remote = dataclasses.replace(
        real.DATASETS["sachs"], sources=tuple(served), sha256=hashlib.sha256(good).hexdigest()
    )
    monkeypatch.setitem(real.DATASETS, "sachs", remote)
    monkeypatch.setattr(real, "fetch", fetch)
    assert load_dataset("sachs").data.shape == (853, 11)
    assert tried == list(served)


def test_a_changed_cache_that_cannot_be_replaced_is_named(offline_datasets, monkeypatch, tmp_path):
    target = tmp_path / "cache" / "sachs" / "sachs.2005.continuous.txt"
    target.parent.mkdir(parents=True)
    target.write_text("raf\tmek\n1\t2\n")
    monkeypatch.setattr(real, "fetch", lambda url: b"not the data")
    with pytest.raises(OSError, match="left in place") as caught:
        load_dataset("sachs")
    assert f"cached file at {target}" in str(caught.value)
    assert target.read_text() == "raf\tmek\n1\t2\n"


@pytest.mark.parametrize("url", ["http://example.invalid/x", "file:///etc/passwd"])
def test_a_source_must_be_https(url):
    with pytest.raises(ValueError, match="https://"):
        real.fetch(url)


def _answers(monkeypatch, codes: list[int]) -> tuple[list[str], list[float]]:
    """Serve one status of ``codes`` per request; return the requests made and the waits taken."""
    requests, waits = [], []

    def urlopen(url, timeout):
        requests.append(url)
        code = codes[len(requests) - 1]
        if code != 200:
            raise urllib.error.HTTPError(url, code, "refused", Message(), None)
        return io.BytesIO(b"data")

    monkeypatch.setattr(real.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(real.time, "sleep", waits.append)
    return requests, waits


def test_a_busy_server_is_asked_again(monkeypatch):
    requests, waits = _answers(monkeypatch, [503, 429, 200])
    assert real.fetch("https://example.org/a.txt") == b"data"
    assert len(requests) == 3 and waits == [1.0, 3.0]


@pytest.mark.parametrize(("codes", "tries"), [([404], 1), ([503, 503, 503], 3)])
def test_a_missing_file_or_a_server_that_stays_busy_is_an_error(monkeypatch, codes, tries):
    requests, _ = _answers(monkeypatch, codes)
    with pytest.raises(urllib.error.HTTPError):
        real.fetch("https://example.org/a.txt")
    assert len(requests) == tries


def test_an_unknown_name_lists_the_datasets():
    with pytest.raises(ValueError, match="sachs"):
        load_dataset("iris")


ASIA_ARCS = {
    ("asia", "tub"),
    ("smoke", "lung"),
    ("smoke", "bronc"),
    ("lung", "either"),
    ("tub", "either"),
    ("either", "xray"),
    ("bronc", "dysp"),
    ("either", "dysp"),
}


ASIA_NODES = ["asia", "tub", "smoke", "lung", "bronc", "either", "xray", "dysp"]


def test_a_published_network_is_its_graph_with_data_simulated_on_it(offline_datasets):
    asia = load_dataset("asia")
    assert asia.data.shape == (1000, 8)
    assert sorted(asia.data.columns) == sorted(ASIA_NODES)
    assert list(asia.data.columns) == list(asia.feature_names) == list(asia.graph.labels)
    assert list(load_dataset("asia", shuffle=False).data.columns) == ASIA_NODES
    edges = asia.graph.oriented_edges()
    assert {(s, t) for s, t, _ in edges} == ASIA_ARCS and {k for *_, k in edges} == {"directed"}
    # Standardized columns, and the simulation recorded in the description.
    np.testing.assert_allclose(asia.data.std(ddof=0), 1.0)
    assert "simulated" in asia.description and "n=1000, seed=0" in asia.description
    assert "Lauritzen" in asia.description


#: Each network's variables, arcs, and conditional probabilities as the bnlearn repository gives
#: them, with the license and the paper to cite.
PUBLISHED = [
    ("child", 20, 25, 230, "Spiegelhalter"),
    ("insurance", 27, 52, 1008, "Binder"),
]


@pytest.mark.parametrize(("name", "nodes", "arcs", "parameters", "cite"), PUBLISHED)
def test_child_and_insurance_are_the_published_networks(
    offline_datasets, name, nodes, arcs, parameters, cite
):
    network = load_dataset(name)
    assert network.data.shape == (1000, nodes)
    assert list(network.data.columns) == list(network.feature_names) == list(network.graph.labels)
    edges = network.graph.oriented_edges()
    assert len(edges) == arcs and {kind for *_, kind in edges} == {"directed"}
    assert network.graph.kind == "dag"
    assert cite in network.description and "CC BY-SA" in network.description
    # The file's tables hold the published number of free parameters, not only its structure.
    text = gzip.decompress((FIXTURES / f"{name}.bif.gz").read_bytes()).decode("utf-8")
    tables = real.read_bif_tables(text)
    assert sum(t.shape[0] * (t.shape[1] - 1) for t in tables.tables) == parameters
    categorical = load_dataset(name, n=300, discrete=True)
    assert categorical.data.shape == (300, nodes)
    states = dict(zip(tables.nodes, tables.states, strict=True))
    assert all(
        categorical.data[c].cat.categories.tolist() == list(states[c]) for c in categorical.data
    )


@pytest.mark.parametrize(("name", "other"), [("child", "insurance"), ("insurance", "child")])
def test_a_network_file_must_match_its_pinned_checksum(offline_datasets, monkeypatch, name, other):
    """Another network's file is a valid BIF but not this one's: it is refused and not cached."""
    served = (FIXTURES / f"{other}.bif.gz").read_bytes()
    monkeypatch.setattr(real, "fetch", lambda url: served)
    with pytest.raises(OSError, match="SHA-256"):
        load_dataset(name)
    assert not (real.cache_dir() / name).exists()


def test_each_simulated_column_is_the_variable_it_is_named_for(offline_datasets):
    """The two ends of every arc are correlated; two variables with no path or common cause are
    not."""
    corr = load_dataset("asia").data.corr().abs()
    assert all(corr.loc[s, t] > 0.3 for s, t in ASIA_ARCS)
    unrelated = [(a, b) for a in ("asia", "tub") for b in ("smoke", "lung", "bronc")]
    assert all(corr.loc[s, t] < 0.15 for s, t in unrelated)


def test_n_and_seed_fix_the_simulated_rows(offline_datasets):
    first = load_dataset("asia", n=200, seed=3, as_frame=False).data
    np.testing.assert_array_equal(first, load_dataset("asia", n=200, seed=3, as_frame=False).data)
    assert first.shape == (200, 8)
    np.testing.assert_array_equal(
        first, load_dataset("asia", n=np.int64(200), seed=np.int64(3), as_frame=False).data
    )
    assert not np.array_equal(first, load_dataset("asia", n=200, seed=4, as_frame=False).data)
    assert "n=200, seed=4" in load_dataset("asia", n=200, seed=4).description


def test_measured_data_take_no_n_or_seed_and_nothing_is_fetched(offline_datasets):
    for options in ({"n": 100}, {"seed": 1}, {"discrete": True}):
        with pytest.raises(ValueError, match="measured"):
            load_dataset("sachs", **options)
    assert offline_datasets == []


@pytest.mark.parametrize(
    ("options", "named"),
    [
        ({"n": 1}, "n"),
        ({"n": 2.5}, "n"),
        ({"n": True}, "n"),
        ({"seed": -1}, "seed"),
        ({"seed": "0"}, "seed"),
    ],
)
def test_bad_n_or_seed_is_refused_before_any_fetch(offline_datasets, options, named):
    with pytest.raises(ValueError, match=f"^{named} must be"):
        load_dataset("asia", **options)
    assert offline_datasets == []


def test_the_bif_reader_takes_every_parent_and_checks_the_variables():
    text = """
network x { }
variable a { type discrete [ 2 ] { y, n }; }
variable b_1 { type discrete [ 2 ] { y, n }; }
variable c { type discrete [ 2 ] { y, n }; }
probability ( a ) { table 0.5, 0.5; }
probability ( b_1 ) { table 0.5, 0.5; }
probability(c|a,  b_1) { (y, y) 1.0, 0.0; }
"""
    assert real.read_bif(text) == (("a", "b_1", "c"), (("a", "c"), ("b_1", "c")))
    with pytest.raises(ValueError, match="undeclared"):
        real.read_bif(text.replace("c|a,", "c|z,"))
    with pytest.raises(ValueError, match="exactly one"):
        real.read_bif(text.replace("probability ( a ) { table 0.5, 0.5; }", ""))


def test_a_published_network_is_sampled_from_its_own_tables(offline_datasets):
    """ASIA's tables fix each variable's chance of "yes": 0.5 for smoke, 0.055 for lung (0.1 for a
    smoker, 0.01 otherwise), 0.45 for bronc. 20,000 rows put each within 0.015 of it."""
    asia = load_dataset("asia", n=20_000, seed=0, discrete=True)
    assert asia.data.shape == (20_000, 8)
    assert all(asia.data[c].cat.categories.tolist() == ["yes", "no"] for c in asia.data.columns)
    share = {c: float((asia.data[c] == "yes").mean()) for c in ("smoke", "lung", "bronc")}
    assert share == pytest.approx({"smoke": 0.5, "lung": 0.055, "bronc": 0.45}, abs=0.015)
    # either is lung OR tub in every row: its table is deterministic.
    either = (asia.data["lung"] == "yes") | (asia.data["tub"] == "yes")
    assert ((asia.data["either"] == "yes") == either).all()
    assert "own conditional probability tables (n=20000, seed=0)" in asia.description


def test_the_array_holds_the_category_codes_and_the_seed_fixes_them(offline_datasets):
    frame = load_dataset("asia", n=300, seed=2, discrete=True).data
    array = load_dataset("asia", n=300, seed=2, discrete=True, as_frame=False).data
    assert array.dtype == np.float64
    np.testing.assert_array_equal(array, np.column_stack([frame[c].cat.codes for c in frame]))
    again = load_dataset("asia", n=300, seed=2, discrete=True, as_frame=False).data
    np.testing.assert_array_equal(array, again)
    other = load_dataset("asia", n=300, seed=3, discrete=True, as_frame=False).data
    assert not np.array_equal(array, other)


_TABLES = """
network x { }
variable a { type discrete [ 2 ] { lo, hi }; }
variable b { type discrete [ 3 ] { r, g, b }; }
variable c { type discrete [ 2 ] { no, yes }; }
probability ( a ) { table 0.4, 0.6; }
probability ( c | b, a ) {
  (r, lo) 1.0, 0.0; (r, hi) 0.0, 1.0;
  (g, lo) 1.0, 0.0; (g, hi) 0.0, 1.0;
  (b, lo) 0.0, 1.0; (b, hi) 1.0, 0.0;
}
probability ( b ) { table 0.2, 0.3, 0.5; }
"""


def test_the_table_reader_numbers_rows_by_the_parents_in_their_listed_order():
    tables = real.read_bif_tables(_TABLES)
    assert tables.nodes == ("a", "b", "c")
    assert tables.states == (("lo", "hi"), ("r", "g", "b"), ("no", "yes"))
    assert tables.parents == ((), (), (1, 0))
    # Row (b, a) = 2 * b + a: the first listed parent is the most significant digit.
    np.testing.assert_array_equal(tables.tables[2][:, 1], [0, 1, 0, 1, 1, 0])
    codes = tables.sample(2000, np.random.default_rng(0)).astype(int)
    a, b, c = codes.T
    np.testing.assert_array_equal(c, np.where(b == 2, 1 - a, a))  # c's deterministic table
    assert set(np.unique(b)) == {0, 1, 2}


@pytest.mark.parametrize(
    ("change", "named"),
    [
        (("(b, lo) 0.0, 1.0;", ""), "misses a parent configuration"),
        (("(b, lo) 0.0, 1.0;", "(b, lo) 0.5, 0.6;"), "must be a distribution"),
        (("(b, lo) 0.0, 1.0;", "(b, mid) 0.0, 1.0;"), "category 'mid' of 'a'"),
        (("(b, lo) 0.0, 1.0;", "(b, lo) 1.0;"), "malformed"),
        (("(r, lo) 1.0, 0.0;", "table 1.0, 0.0;"), "malformed"),
        (("type discrete [ 3 ] { r, g, b };", "type continuous;"), "not discrete"),
        (("probability ( b ) { table 0.2, 0.3, 0.5; }", ""), "no probability block"),
        (("c | b, a", "c | b, z"), "undeclared"),
    ],
)
def test_the_table_reader_refuses_an_incomplete_table(change, named):
    with pytest.raises(ValueError, match=named):
        real.read_bif_tables(_TABLES.replace(*change))


@pytest.mark.parametrize("discrete", [False, True])
def test_the_shuffle_relabels_a_published_network(offline_datasets, discrete):
    """The shuffled rows are the unshuffled ones under the same names, with the same graph."""
    shuffled = load_dataset("asia", n=300, seed=5, discrete=discrete)
    plain = load_dataset("asia", n=300, seed=5, discrete=discrete, shuffle=False)
    assert list(shuffled.feature_names) != ASIA_NODES
    assert shuffled.data[list(plain.feature_names)].equals(plain.data)
    assert set(shuffled.graph.oriented_edges()) == set(plain.graph.oriented_edges())


def test_measured_data_keep_the_file_column_order(offline_datasets):
    sachs = load_dataset("sachs")
    assert sachs.feature_names == real.SACHS_NODES
    assert load_dataset("sachs", shuffle=False).data.equals(sachs.data)


def _asia_correlation(seed: int, shuffle: bool) -> float:
    asia = load_dataset("asia", n=2, seed=seed, as_frame=False, shuffle=shuffle)
    column = {name: j for j, name in enumerate(asia.feature_names)}
    edges = np.array([(column[a], column[b]) for a, b, _ in asia.graph.oriented_edges()])
    return index_correlation(edges, len(column))


def test_a_published_network_column_order_says_nothing_of_the_causal_order(offline_datasets):
    """ASIA's file lists its variables in causal order (a correlation of 0.90 with their depth).

    Under a uniform column order the rank correlation of column index and causal depth has mean 0
    and variance ``1 / 7`` on ASIA's eight columns, so its mean over 200 runs stays within four
    standard deviations, ``4 / sqrt(200 * 7)``, of 0. The file's order, the positive control, does
    not.
    """
    seeds = range(200)
    bound = 4 / np.sqrt(len(seeds) * 7)
    assert abs(np.mean([_asia_correlation(s, True) for s in seeds])) < bound
    assert _asia_correlation(0, False) > bound


def test_the_tuebingen_pairs_carry_direction_weight_and_blocks(offline_datasets):
    pairs = load_dataset("tuebingen")
    assert len(pairs) == 6 and [p.name for p in pairs] == [f"pair{k:04d}" for k in range(1, 7)]
    np.testing.assert_array_equal(pairs.weights, [0.5, 0.5, 1, 0.3333, 0, 0.5])
    # A block of several columns marks a pair multivariate whatever its weight.
    assert [p.multivariate for p in pairs] == [False] * 4 + [True] * 2
    for pair in pairs:
        assert list(pair.data.columns) == list(pair.feature_names) == list(pair.graph.labels)
        arcs = {(a, b) for a, b, kind in pair.graph.oriented_edges() if kind == "directed"}
        assert arcs == {(c, e) for c in pair.cause for e in pair.effect}
        assert pair.env is None and pair.targets is None and pair.conditions is None
    assert (pairs[0].cause, pairs[0].effect) == (("x",), ("y",))
    assert (pairs[2].cause, pairs[2].effect) == (("y",), ("x",))
    # The metadata's columns decide the pair: the third column of pair 4 is not read.
    assert pairs["pair0004"].data.shape == (40, 2)
    assert pairs[4].feature_names == ("x1", "x2", "y1", "y2")
    assert (pairs[4].cause, pairs[4].effect) == (("y1", "y2"), ("x1", "x2"))
    assert (pairs[5].cause, pairs[5].effect) == (("x1", "x2", "x3"), ("y",))
    assert pairs[5].graph.kind == "dag" and len(pairs[5].graph.oriented_edges()) == 3
    assert "\u00b0C" in pairs[0].description and "pair0001" in pairs[0].description
    assert "Mooij" in pairs.description
    with pytest.raises(KeyError, match="pair0099"):
        pairs["pair0099"]


def test_a_description_is_read_as_utf8_or_as_latin1(offline_datasets):
    pairs = load_dataset("tuebingen")
    for pair in pairs:  # the odd pairs' files are UTF-8, the even pairs' Latin-1
        assert "10\u00b0C" in pair.description and "\u00c2" not in pair.description


def test_pairs_and_datasets_compare_and_hash_by_identity(offline_datasets):
    for as_frame in (True, False):
        pairs = load_dataset("tuebingen", as_frame=as_frame)
        assert all(pair in pairs for pair in pairs)
        assert [pairs.pairs.index(pair) for pair in pairs] == list(range(6))
        assert pairs[1] != pairs[2] and pairs[1] == pairs["pair0002"]
        assert len({*pairs}) == 6 and [p for p in pairs if p not in (pairs[0],)] == [*pairs][1:]
    sachs = load_dataset("sachs")
    assert sachs in [sachs] and sachs != load_dataset("sachs") and len({sachs}) == 1


def test_tuebingen_data_follow_the_files_and_the_array_matches_the_frame(offline_datasets):
    frames, arrays = load_dataset("tuebingen"), load_dataset("tuebingen", as_frame=False)
    assert all(isinstance(a.data, np.ndarray) and a.data.dtype == np.float64 for a in arrays)
    for frame, array in zip(frames, arrays, strict=True):
        np.testing.assert_array_equal(frame.data.to_numpy(), array.data)
        assert frame.graph == array.graph and frame.weight == array.weight
    # Tabs, spaces, and trailing blanks all read as the same numbers, in the files' column order.
    cause = np.random.default_rng(0).uniform(-2, 2, 40)
    for k in (0, 1, 3):
        np.testing.assert_allclose(arrays[k].data[:, 0], cause, rtol=1e-5)
    np.testing.assert_allclose(arrays[2].data[:, 1], cause, rtol=1e-5)


def test_tuebingen_downloads_once_and_validates_before_it_fetches(offline_datasets, tmp_path):
    load_dataset("tuebingen")
    load_dataset("tuebingen")
    assert offline_datasets == list(real.DATASETS["tuebingen"].sources)
    assert (tmp_path / "cache" / "tuebingen" / "pairs.zip").is_file()
    for bad in ({"n": 100}, {"seed": 1}, {"discrete": True}):
        with pytest.raises(ValueError, match="measured"):
            load_dataset("tuebingen", data_home=tmp_path / "other", **bad)
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize(
    "meta",
    [
        "0001 1 1 2 2 0.5\n0002 1 2 2 2 0.5\n",  # the blocks overlap
        "0001 1 1 3 3 0.5\n",  # a column between them belongs to neither
        "0001 2 2 3 3 0.5\n",  # neither starts at the first column
        "0001 1 1 2 2 1.5\n",  # a weight above 1
        "0001 1 1 2\n",  # a missing field
    ],
)
def test_a_tuebingen_layout_that_is_not_a_pair_is_refused(make_tuebingen_archive, meta):
    with pytest.raises(ValueError, match="Tuebingen metadata line"):
        real._read_pairs(make_tuebingen_archive(meta))


def test_a_pair_with_a_missing_value_is_refused(make_tuebingen_archive):
    meta = "0004 1 2 3 3 0.5\n"  # pair 4's third column holds NaN
    with pytest.raises(ValueError, match="missing value"):
        real._read_pairs(make_tuebingen_archive(meta))


def test_dataset_info_reads_no_file(monkeypatch, tmp_path):
    def refuse(*args):
        raise AssertionError("dataset_info downloaded or read a file")

    monkeypatch.setattr(real, "fetch", refuse)
    monkeypatch.setattr(real, "_download", refuse)
    monkeypatch.setenv("ANDREY_DATA_DIR", str(tmp_path))
    for name in list_datasets():
        info = dataset_info(name)
        assert isinstance(info, DatasetInfo) and info.name == name
        assert info.source == real.DATASETS[name].sources and info.configs == {}
        assert info.description and info.citation and info.truth_kind == "dag"
    assert not any(tmp_path.iterdir())


def test_dataset_info_states_each_kind_and_license():
    kinds = {name: dataset_info(name).kind for name in list_datasets()}
    assert kinds == {
        "sachs": "measured",
        "tuebingen": "measured",
        **{name: "published_network" for name in list_datasets()[2:]},
    }
    assert dataset_info("sachs").license == "CC0-1.0"
    assert dataset_info("tuebingen").license is None  # the collection states none
    assert {dataset_info(name).license for name in list_datasets()[2:]} == {"CC BY-SA 3.0"}
    assert dataset_info("tuebingen").input == "two_variables"
    assert len({dataset_info(name) for name in list_datasets()}) == len(list_datasets())
    with pytest.raises(ValueError, match="unknown dataset 'nope'"):
        dataset_info("nope")


def test_a_loaded_dataset_carries_the_info_of_the_file_it_read(offline_datasets):
    assert load_dataset("asia").info == dataset_info("asia")
    assert load_dataset("sachs").info == dataset_info("sachs")
    # The nine conditions are another file: their own input and source, Sachs's terms.
    conditions = load_dataset("sachs", conditions=True).info
    assert conditions == real.SACHS_CONDITIONS_FILE.info
    assert (conditions.name, conditions.input) == ("sachs", "environments")
    assert conditions.source == real.SACHS_CONDITIONS_FILE.sources != dataset_info("sachs").source
    assert (conditions.license, conditions.citation) == (
        dataset_info("sachs").license,
        dataset_info("sachs").citation,
    )
    pairs = load_dataset("tuebingen")
    assert pairs.info == dataset_info("tuebingen")
    assert all(pair.info == pairs.info for pair in pairs)


@pytest.mark.parametrize(
    "remote",
    [*real.DATASETS.values(), real.SACHS_CONDITIONS_FILE],
    ids=[*real.DATASETS, "conditions"],
)
def test_a_description_states_its_infos_summary_license_and_citation(remote):
    info, text = remote.info, remote.description
    assert " ".join(text.split("\n\n", 1)[0].split()) == info.description
    assert info.citation in text
    # A collection that states no license has no place for one in its text.
    assert (info.license in text) if info.license else ("{license}" not in remote.text)
