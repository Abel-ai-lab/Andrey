"""``cho_solve_placed`` is ``scipy.linalg.cho_solve`` solved at a fixed address.

Accelerate's ``potrs`` on an M2 Pro reads whether the right-hand side starts on a 256-byte boundary
from 64 rows up, so the tests reach 63 and 64 rows and place the right-hand side at offsets on both
sides of that boundary.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest
from scipy.linalg import cho_factor, cho_solve

from andrey.core._solve import PLACEMENT, cho_solve_placed

SHAPES = {"vector": lambda n: (n,), "column": lambda n: (n, 1), "matrix": lambda n: (n, 3)}


def same_bits(a, b) -> bool:
    """Equal shape, dtype, and bytes."""
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def at_offset(values: np.ndarray, offset: int, order: Literal["C", "F"] = "C") -> np.ndarray:
    """A copy of ``values`` whose data start ``offset`` bytes past a 16 KiB boundary."""
    block = np.empty(values.nbytes + 16384 + offset, dtype=np.uint8)
    start = -block.ctypes.data % 16384 + offset
    placed = block[start : start + values.nbytes].view(values.dtype)
    placed = placed.reshape(values.shape, order=order)
    placed[...] = values
    return placed


def system(n: int, c_dtype, b_dtype, shape: str):
    rng = np.random.default_rng(n)
    a = rng.standard_normal((n, n))
    factor = cho_factor((a @ a.T + n * np.eye(n)).astype(c_dtype), lower=True)
    return factor, rng.standard_normal(SHAPES[shape](n)).astype(b_dtype)


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("b_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("c_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [1, 2, 63, 64, 77, 300])
def test_the_solution_is_written_at_the_placement(n, c_dtype, b_dtype, shape):
    """LAPACK solves the placed copy itself, in the precision ``cho_solve`` solves in: a cast or a
    reordered copy would start wherever the allocator put it."""
    factor, b = system(n, c_dtype, b_dtype, shape)
    before = b.copy()
    got = cho_solve_placed(factor, b)
    expected = cho_solve(factor, b)
    assert got.ctypes.data % PLACEMENT == 0
    assert (got.shape, got.dtype) == (expected.shape, expected.dtype)
    assert same_bits(b, before)


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("b_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("c_dtype", [np.float64, np.float32])
@pytest.mark.parametrize("n", [1, 2, 63, 64, 77, 300])
def test_the_bits_do_not_depend_on_where_the_right_hand_side_is(n, c_dtype, b_dtype, shape):
    """Each is the solve of a copy on a 16 KiB boundary, wherever the input starts."""
    factor, b = system(n, c_dtype, b_dtype, shape)
    dtype = np.result_type(factor[0].dtype, b.dtype)
    placed = at_offset(b.astype(dtype), 0, order="F")
    expected = cho_solve(factor, placed, overwrite_b=True)
    assert np.shares_memory(expected, placed)
    for offset in (0, 8, 16, 64, 128, 248, 256, 4096 + 8):
        assert same_bits(cho_solve_placed(factor, at_offset(b, offset)), expected), offset


def test_an_empty_right_hand_side():
    factor = cho_factor(np.eye(3), lower=True)
    got = cho_solve_placed(factor, np.empty((3, 0)))
    assert got.shape == (3, 0)
    assert got.dtype == np.float64


@pytest.mark.parametrize("factor_shape, b_shape", [((2, 1, 1), (1,)), ((3, 3), (2, 3, 1))])
def test_a_stack_raises(factor_shape, b_shape):
    """SciPy would solve every member of a stack against the one placed copy."""
    with pytest.raises(ValueError, match="2-D factor"):
        cho_solve_placed((np.ones(factor_shape), True), np.ones(b_shape))
