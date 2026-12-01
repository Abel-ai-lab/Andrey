"""Shared adapter tests for adjacency, metadata coercion, and result envelopes."""

from __future__ import annotations

import re

import numpy as np
import pytest

import andrey
from andrey.api import _adapt
from andrey.core import ARROW, CIRCLE, TAIL, GraphStructure, StructureOutput, ci
from andrey.core.orient import to_structure

# --- json_safe -----------------------------------------------------------------


def test_json_safe_coerces_numpy_scalars_and_arrays():
    assert isinstance(_adapt.json_safe(np.int64(3)), int)
    assert _adapt.json_safe(np.int64(3)) == 3
    assert isinstance(_adapt.json_safe(np.float64(1.5)), float)
    assert _adapt.json_safe(np.bool_(True)) is True
    assert _adapt.json_safe(np.array([1, 2])) == [1, 2]
    assert _adapt.json_safe({"a": np.float32(2.0), "b": [np.int8(1)]}) == {"a": 2.0, "b": [1]}


def test_json_safe_rejects_unserializable():
    with pytest.raises(TypeError):
        _adapt.json_safe(object())
    with pytest.raises(TypeError):
        _adapt.json_safe({"s": {1, 2}})  # a set has no JSON-safe form


# --- edge_structure ------------------------------------------------------------


def _same_store(a: GraphStructure, b: GraphStructure) -> bool:
    return (
        a == b
        and a._layout == b._layout
        and np.array_equal(a._indptr, b._indptr)
        and np.array_equal(a._indices, b._indices)
        and np.array_equal(a._marks, b._marks)
    )


@pytest.mark.parametrize("kind", ["cpdag", "pag", "dag", "undirected"])
def test_edge_structure_equals_the_structure_of_the_matrix_it_fills(kind):
    rng = np.random.default_rng(3)
    marks = {
        "cpdag": [(TAIL, ARROW), (ARROW, TAIL), (TAIL, TAIL)],
        "pag": [(TAIL, ARROW), (ARROW, ARROW), (CIRCLE, ARROW), (CIRCLE, CIRCLE), (TAIL, TAIL)],
        "dag": [(TAIL, ARROW), (ARROW, TAIL)],
        "undirected": [(TAIL, TAIL)],
    }[kind]
    for d, k in [(1, 0), (2, 1), (9, 0), (9, 5), (40, 12), (40, 40)]:
        pairs = rng.permutation([(i, j) for i in range(d) for j in range(i + 1, d)])[:k]
        edges = []
        for i, j in pairs.tolist():
            at_i, at_j = marks[rng.integers(len(marks))]
            edges.append((i, j, at_i, at_j) if rng.random() < 0.5 else (j, i, at_j, at_i))
        dense = np.zeros((d, d), dtype=np.int8)
        for i, j, at_i, at_j in edges:
            dense[i, j], dense[j, i] = at_i, at_j
        built = _adapt.edge_structure(d, edges, kind=kind)
        assert _same_store(built, GraphStructure.from_numpy(dense, kind=kind))
        if kind != "pag":
            assert _same_store(built, to_structure(dense, kind=kind))


def test_edge_structure_builds_no_matrix_over_all_nodes():
    import tracemalloc

    d = 50_000  # a (d, d) int8 matrix is 2.5 GB
    tracemalloc.start()
    try:
        built = _adapt.edge_structure(
            d, [(7, v, TAIL, ARROW) for v in (3, 9, 49_999)], kind="cpdag"
        )
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert built.n_nodes == d and len(built.to_edges()) == 3
    assert peak < 50_000_000


@pytest.mark.parametrize(
    ("edges", "kind", "error"),
    [
        ([(1, 1, TAIL, TAIL)], "cpdag", ValueError),
        ([(0, 1, TAIL, ARROW), (1, 0, ARROW, TAIL)], "cpdag", ValueError),
        ([(0, 1, CIRCLE, ARROW)], "cpdag", ValueError),
        ([(0, 1, 0, ARROW)], "pag", ValueError),
        ([(0, 4, TAIL, ARROW)], "cpdag", IndexError),
        ([(-1, 2, TAIL, ARROW)], "cpdag", IndexError),
    ],
)
def test_edge_structure_refuses_what_the_matrix_refuses(edges, kind, error):
    with pytest.raises(error):
        _adapt.edge_structure(4, edges, kind=kind)


# --- structure_output ----------------------------------------------------------


def test_structure_output_graph_only():
    out = _adapt.structure_output(
        GraphStructure.from_numpy(np.array([[0, TAIL], [ARROW, 0]]), kind="cpdag")
    )
    assert isinstance(out, StructureOutput)
    assert out.ordering is None and out.weighted_adjacency is None


def test_structure_output_lingam_shape():
    # DAG + causal order + weighted B (j->i), the LiNGAM adapter's envelope.
    g = GraphStructure.from_numpy(np.array([[0, TAIL], [ARROW, 0]]), kind="dag")  # 0 -> 1
    B = np.array([[0.0, 0.0], [0.7, 0.0]])  # x1 = 0.7 x0  -> weight of edge 0->1 at B[1, 0]
    out = _adapt.structure_output(
        g, ordering=np.array([0, 1]), weighted_adjacency=B, metadata={"score": np.float64(1.5)}
    )
    assert out.ordering == (0, 1)
    assert np.allclose(out.weighted_adjacency, B)
    assert isinstance(out.metadata["score"], float)
    assert out.metadata["score"] == 1.5


def test_structure_output_metadata_coerced_json_safe():
    g = GraphStructure.from_numpy(np.array([[0, TAIL], [ARROW, 0]]), kind="dag")
    out = _adapt.structure_output(g, metadata={"score": np.float64(2.0), "p": np.array([0.1, 0.2])})
    # numpy leaking into metadata would raise on save; coercion makes the envelope round-trip.
    assert out.metadata == {"score": 2.0, "p": [0.1, 0.2]}


def test_structure_output_rejects_inconsistent_kind():
    # Circle marks tagged dag: envelope validation (StructureOutput.new) rejects it.
    S = np.array([[0, CIRCLE], [ARROW, 0]])  # 0 o-> 1 (circle at 0), requires pag
    with pytest.raises(ValueError):
        _adapt.structure_output(GraphStructure.from_numpy(S, kind="dag"))


def test_canonical_weights_transposes_coefficients():
    """``_canonical_weights`` maps coefficient ``B[i,j]=j->i`` to Andrey ``W[i,j]=i->j`` (W = B.T).

    A standalone pin (W = B.T) so the LiNGAM round-trips cannot be fooled by a matched-pair
    convention flip -- an adapter and the fixture decode changed together -- since this fixes the
    orientation independently of both.
    """
    from andrey.api.lingam import _canonical_weights

    B = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, -3.0, 0.0]])  # B[1,0]: 0->1; B[2,1]: 1->2
    W = _canonical_weights(B)
    assert np.array_equal(W, B.T)
    assert W[0, 1] == 2.0 and W[1, 2] == -3.0  # Andrey W[i, j] = edge i -> j


# --- total conditioning needs more rows than variables --------------------------------------

_TC = {"blanket": "total_conditioning"}
_FITS = {
    "mmb_by_mmb": lambda x, **k: andrey.mmb_by_mmb(x, target=0, **k),
    "mb_by_mb": lambda x, **k: andrey.mb_by_mb(x, target=0, **_TC, **k),
    "ldecc": lambda x, **k: andrey.ldecc(x, treatment=0, outcome=1, **_TC, **k),
    "local_optimal_adjustment": lambda x, **k: andrey.local_optimal_adjustment(
        x, variables=[0, 1], **_TC, **k
    ),
}


def _noise(n: int, d: int) -> np.ndarray:
    return np.random.default_rng(0).standard_normal((n, d))


@pytest.mark.parametrize("method", list(_FITS))
def test_total_conditioning_names_the_rows_it_needs_before_any_test(method):
    message = rf"{method}: .*total_conditioning.*d \+ 2 = 14 rows.*got 13"
    with pytest.raises(ValueError, match=message):
        _FITS[method](_noise(13, 12))
    _FITS[method](_noise(14, 12))  # the fewest rows with a positive Fisher-Z degree of freedom


@pytest.mark.parametrize("indep_test", ["fisherz", "student_t", "normal_scores"])
def test_total_conditioning_asks_every_partial_correlation_test_for_the_same_rows(indep_test):
    with pytest.raises(ValueError, match=rf"indep_test='{indep_test}' it needs at least d \+ 2"):
        _FITS["mmb_by_mmb"](_noise(13, 12), indep_test=indep_test)


def test_total_conditioning_counts_the_rows_where_every_variable_is_observed():
    x = _noise(30, 12)
    x[:20, 5] = np.nan  # 10 complete rows of 30
    with pytest.raises(ValueError, match=r"got 10 \(30 rows in all\)"):
        _FITS["mmb_by_mmb"](x)


def test_total_conditioning_below_a_cap_on_the_rest_needs_no_rows():
    out = _FITS["mmb_by_mmb"](_noise(5, 12), max_depth=3)  # no test runs, every variable stays
    assert len(out.metadata["markov_blanket"]) == 11


def test_another_blanket_learner_runs_with_fewer_rows_than_variables():
    x = _noise(8, 12)
    andrey.mmb_by_mmb(x, target=0, blanket="iamb")
    andrey.mb_by_mb(x, target=0)


def test_total_conditioning_on_one_column_runs_no_test_and_needs_no_rows():
    out = andrey.mmb_by_mmb(_noise(2, 1), target=0)
    assert out.metadata["markov_blanket"] == []


def test_a_replaced_test_name_is_not_asked_for_rows(monkeypatch):
    x = _noise(5, 12)
    with pytest.raises(ValueError, match="d \\+ 2"):
        _adapt.check_total_conditioning_rows(x, "total_conditioning", "fisherz", method="m")
    monkeypatch.setitem(ci._CI_REGISTRY, "fisherz", lambda data: None)
    _adapt.check_total_conditioning_rows(x, "total_conditioning", "fisherz", method="m")


# --- data_matrix: finiteness and constant columns from the column extremes -----------------------


def _reference_outcome(X, missing):
    """Reference outcome of the checks: a full ``isfinite`` pass, then the matrix extremes."""
    finite = np.isfinite(X)
    try:
        if finite.all():
            kept, flat = X, X.max(axis=0) == X.min(axis=0)
        else:
            kept = _adapt._missing_values(
                X, X, finite, name="data", method=None, missing=missing, fix=_adapt.DROP_ROWS
            )
            flat = np.nanmax(kept, axis=0) == np.nanmin(kept, axis=0)
    except ValueError as error:
        return "error", str(error)
    return ("constant", np.flatnonzero(flat).tolist()) if flat.any() else ("ok", kept)


def _outcome(X, missing):
    try:
        return "ok", _adapt.data_matrix(X, missing=missing)
    except ValueError as error:
        message = str(error)
        if "constant" in message:
            return "constant", [int(c) for c in re.findall(r"\d+", message.split(" constant")[0])]
        return "error", message


def _matrices():
    """Matrices over the block boundary, layouts, and a non-finite or constant cell anywhere."""
    rng = np.random.default_rng(0)
    for n in (2, 3, 100, 511, 512, 513, 1000, 1543):
        for d in (1, 3, 10):
            base = rng.standard_normal((n, d))
            cells = {"none": []}
            for name, row in (("head", 0), ("mid", n // 2), ("tail", n - 1)):
                for value in (np.nan, np.inf, -np.inf):
                    cells[f"{value}-{name}"] = [(row, d - 1, value)]
            cells["nan-and-inf"] = [(0, 0, np.nan), (n - 1, d - 1, np.inf)]
            cells["const"] = [(i, 0, 2.5) for i in range(n)]
            cells["const-but-head"] = [(i, 0, 2.5) for i in range(1, n)]
            cells["const-but-tail"] = [(i, 0, 2.5) for i in range(n - 1)]
            cells["const-nan"] = [(i, 0, 2.5) for i in range(1, n)] + [(0, 0, np.nan)]
            cells["const-zeros"] = [(i, 0, 0.0 if i % 2 else -0.0) for i in range(n)]
            for name, edits in cells.items():
                for layout in ("C", "F"):
                    X = base.copy(order=layout)
                    for i, j, v in edits:
                        X[i, j] = v
                    yield f"{n}x{d}-{name}-{layout}", X


@pytest.mark.parametrize("missing", [False, True])
def test_data_matrix_matches_the_full_isfinite_reference(missing):
    for label, X in _matrices():
        want, got = _reference_outcome(X, missing), _outcome(X, missing)
        assert want[0] == got[0], label
        if want[0] == "ok":
            assert got[1].shape == want[1].shape and got[1].dtype == want[1].dtype, label
            assert np.array_equal(got[1], want[1], equal_nan=True), label
            assert got[1].flags.c_contiguous == want[1].flags.c_contiguous, label
        else:
            assert got[1] == want[1], label


def test_column_extremes_equal_numpys_in_every_layout():
    rng = np.random.default_rng(1)
    for n in (1, 2, 255, 511, 512, 513, 1000, 1543):
        for d in (1, 3, 10):
            wide = rng.standard_normal((n * 2, d))
            for X in (wide[:n], np.asfortranarray(wide[:n]), wide[::2]):
                high, low = _adapt._column_extremes(X)
                assert np.array_equal(high, X.max(axis=0)) and np.array_equal(low, X.min(axis=0))
                assert high.dtype == low.dtype == X.dtype and high.shape == low.shape == (d,)


def test_column_extremes_carry_a_nan_or_an_infinity_from_any_row():
    rng = np.random.default_rng(2)
    for n in (512, 513, 1000, 1543):
        for row in (0, 255, 256, n // 2, n - 257, n - 1):
            for value in (np.nan, np.inf, -np.inf):
                X = rng.standard_normal((n, 4))
                X[row, 2] = value
                high, low = _adapt._column_extremes(X)
                assert np.array_equal(high, X.max(axis=0), equal_nan=True)
                assert np.array_equal(low, X.min(axis=0), equal_nan=True)
                assert not (np.isfinite(high).all() and np.isfinite(low).all())


def test_column_extremes_of_a_matrix_without_columns_or_with_one_row_block():
    for shape in ((600, 0), (5, 0), (1, 3)):
        X = np.ones(shape)
        high, low = _adapt._column_extremes(X)
        assert high.shape == low.shape == (shape[1],)


# --- the category screen reads the first rows, then every row of a column that passes -----------


def _reference_category_counts(X, max_categories):
    """Reference for ``_category_counts``: every row of every column is read."""
    counts = np.zeros(X.shape[1], dtype=np.int64)
    observed = ~np.isnan(X)
    for j in np.flatnonzero(np.all((X == np.round(X)) | ~observed, axis=0)).tolist():
        k = np.unique(X[observed[:, j], j]).size
        if k <= max_categories:
            counts[j] = k
    return counts


def test_category_counts_equal_the_full_scan_around_the_screen_boundary():
    rng = np.random.default_rng(3)
    screen = _adapt._SCREEN_ROWS
    for n in (1, 2, 1023, screen, screen + 1, 3000):
        for k in (0, 1, 3, 4, 10, 11, 50):
            X = np.column_stack(
                [rng.integers(0, max(k, 1), n).astype(float) for _ in range(6)]
                + [rng.standard_normal(n)]
            )
            for row in (0, screen - 1, screen, n - 1, None):
                for value in (0.5, np.nan, np.inf):
                    Y = X.copy()
                    if row is not None and row < n:
                        Y[row, 1] = value
                    Y[:, 2] = np.where(np.arange(n) < screen, np.nan, Y[:, 2])  # an all-NaN head
                    Y[:, 3] = np.nan  # a column with no observed value
                    Y[0, 4] += 0.25  # a fraction in the first row only
                    assert np.array_equal(
                        _adapt._category_counts(Y, 10), _reference_category_counts(Y, 10)
                    ), (n, k, row, value)


def test_category_counts_of_a_matrix_without_columns_or_rows():
    for shape in ((0, 3), (5, 0)):
        X = np.zeros(shape)
        assert np.array_equal(_adapt._category_counts(X, 10), _reference_category_counts(X, 10))
