"""A Cholesky solve whose bits do not depend on where the right-hand side sits in memory.

Apple's Accelerate on an M2 Pro solves a right-hand side of 64 rows or more in LAPACK ``potrs`` one
way when its data start on a 256-byte boundary and another way otherwise, and the two can differ in
the last bit. ``scipy.linalg.cho_solve`` solves a fresh copy of the right-hand side, and the
allocator starts a copy under 1 KiB on any 16-byte boundary, so the same solve can give other bits
from one run to the next. :func:`cho_solve_placed` solves a copy that starts on a
:data:`PLACEMENT`-byte boundary instead. OpenBLAS on x86-64 Linux showed no such dependence, and
there the bits are those of ``cho_solve``.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, get_lapack_funcs

#: The right-hand side is solved at an address that is a multiple of this many bytes, a memory
#: page on Apple silicon.
PLACEMENT = 16384


def cho_solve_placed(c_and_lower: tuple[np.ndarray, bool], b: np.ndarray) -> np.ndarray:
    """``scipy.linalg.cho_solve(c_and_lower, b, check_finite=False)`` at a fixed place in memory.

    ``b`` is copied, in the precision LAPACK solves in and in Fortran order, to the start of a block
    aligned to :data:`PLACEMENT` bytes, and the solution is written over the copy. ``b`` is not
    changed, and neither input is checked for non-finite values. The factor must be one matrix and
    ``b`` a vector or a matrix: a stack of either raises ``ValueError``, since SciPy would solve
    each member against the one placed copy.
    """
    b = np.asarray(b)
    if c_and_lower[0].ndim != 2 or b.ndim not in (1, 2):
        raise ValueError(
            f"cho_solve_placed takes a 2-D factor and a 1-D or 2-D right-hand side, not "
            f"{c_and_lower[0].ndim}-D and {b.ndim}-D"
        )
    (potrs,) = get_lapack_funcs(("potrs",), (c_and_lower[0], b))
    dtype = np.dtype(potrs.dtype)
    size = b.size * dtype.itemsize
    block = np.empty(size + PLACEMENT, dtype=np.uint8)
    start = -block.ctypes.data % PLACEMENT
    placed = block[start : start + size].view(dtype).reshape(b.shape, order="F")
    placed[...] = b
    return cho_solve(c_and_lower, placed, overwrite_b=True, check_finite=False)
