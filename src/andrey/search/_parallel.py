"""Workers, partitioning, and deterministic reduction for parallel greedy search.

Each pass of a greedy search needs the previous graph, so passes run in order and the candidates
within a pass are scanned in parallel. :class:`StableWorkerSet` keeps each target on the same
worker across passes, so its score caches survive. :func:`even_chunks` and
:func:`balanced_chunks` split the work, :func:`reduce_best` picks the best move by a total-order
key, :func:`collect` raises worker failures, :func:`pick_context` chooses the start method, and
:func:`min_work` reads the crossover gate. :class:`ProcessPool` is the pool every learner starts:
a failed worker start raises one error, and on Windows the initializer's arguments reach the
workers in a file. Each learner supplies a picklable module-level worker initializer and task
function. :class:`PoolMatrix` gives a pool's workers one shared read-only copy of a matrix, a
:class:`SharedMatrix` that each worker maps, and :func:`digest` names a matrix for a run token.
"""

from __future__ import annotations

import functools
import hashlib
import mmap
import multiprocessing as mp
import os
import pickle
import socket
import sys
import tempfile
import weakref
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, suppress
from multiprocessing import reduction
from typing import IO, Any, ParamSpec, Self, TypeVar

import numpy as np

from andrey.core import env
from andrey.core.warning_policy import PerformanceWarning, warn_once

_BLAS: object = None  # the held threadpoolctl controller capping this worker's BLAS to one thread

_P = ParamSpec("_P")
_T = TypeVar("_T")

#: What a worker-death error tells the caller: the ``__main__`` guard first, then memory.
WORKER_DEATH_HINT = (
    'If a script calls this, guard its entry point with `if __name__ == "__main__":` (starting '
    "workers re-imports the script). Otherwise the likely cause is running out of memory. Set "
    "ANDREY_N_JOBS=1 to run without workers."
)


def pin_blas() -> None:
    """Worker side: cap BLAS at one thread for the life of the worker.

    A large pool would otherwise oversubscribe, and the reduction order of multi-thread BLAS is not
    bit-stable. The controller is held in this module and never restored.
    """
    global _BLAS
    from threadpoolctl import threadpool_limits

    _BLAS = threadpool_limits(limits=1)


def even_chunks(n: int, n_chunks: int) -> list[list[int]]:
    """Partition the unit axis ``[0, n)`` into up to ``n_chunks`` contiguous ranges (as lists)."""
    parts = np.array_split(np.arange(n, dtype=int), max(1, min(n_chunks, n)))
    return [part.tolist() for part in parts if len(part)]


def balanced_chunks(work_per_unit: Sequence[int], n_chunks: int) -> list[list[int]]:
    """Split units into up to ``n_chunks`` contiguous ranges of roughly equal estimated work.

    Split where cumulative work first exceeds each ``k / n_chunks`` share. The ranges are disjoint
    and cover every unit. Balancing work reduces idle time without changing the global-key result.
    """
    n = len(work_per_unit)
    k = max(1, min(n_chunks, n))
    cum = np.cumsum(np.asarray(work_per_unit, dtype=np.float64))
    if n == 0 or cum[-1] <= 0:
        # No work signal (for example, an empty graph): fall back to even ranges.
        return even_chunks(n, k)
    bounds = cum[-1] * np.arange(1, k) / k
    cuts = np.searchsorted(cum, bounds, side="right")
    edges = sorted({0, n, *(int(c) for c in cuts)})
    return [list(range(a, b)) for a, b in zip(edges, edges[1:]) if a < b]


# Leading tuple entries form the total-order key; ``None`` means no move.
ChunkBest = tuple[Any, ...]


def reduce_best(
    results: Sequence[ChunkBest | None], key: Callable[[ChunkBest], Any] | None = None
) -> ChunkBest | None:
    """Reduce chunk bests to the one global best by a strict total-order ``key`` (``None`` skipped).

    The default key uses the first four entries ``r[:4]``. Strict ``<`` gives ties to the first
    chunk with that key, matching a serial scan.
    """
    if key is None:
        key = lambda r: r[:4]  # noqa: E731 -- the shared (delta, src, tgt, op-index) prefix
    best: ChunkBest | None = None
    best_key: Any = None
    for r in results:
        if r is None:
            continue
        rk = key(r)
        if best is None or rk < best_key:
            best, best_key = r, rk
    return best


def collect(futures: list, ordered: bool = False) -> list:
    """Collect every chunk result, propagating task exceptions.

    A killed worker (``BrokenProcessPool``) raises ``RuntimeError`` with :data:`WORKER_DEATH_HINT`.
    Dropping a failed chunk would change the argmin. Results come in completion order, or with
    ``ordered`` in submission order, where the first failing chunk in that order raises its
    exception.
    """
    results = []
    try:
        for fut in futures if ordered else as_completed(futures):
            results.append(fut.result())
    except BrokenProcessPool as exc:
        raise RuntimeError(f"a parallel-search worker died mid-pass. {WORKER_DEATH_HINT}") from exc
    return results


def fork_safe() -> bool:
    """True when forking the current process is safe: torch unimported, or its CUDA uninitialized.

    Never imports torch -- it only inspects ``sys.modules``. Forking a process with a live CUDA
    context corrupts the child's, so the parent is forked only when no such context exists.
    """
    t = sys.modules.get("torch")
    if t is None:
        return True
    cuda = getattr(t, "cuda", None)
    return not (cuda is not None and cuda.is_initialized())


# Modules the forkserver template preloads, so forked workers inherit them instead of re-importing
# numpy, scipy, and andrey.core on their first task (slow on a network filesystem). List every
# module that defines a worker initializer or task, and the method registry that a worker's first
# facade call reads. A bad name is skipped silently;
# test_forkserver_template_preloads_worker_modules checks each one.
_FORKSERVER_PRELOAD = (
    "andrey.search._parallel_ges",
    "andrey.constraint._parallel_skeleton",
    "andrey.constraint._parallel_targets",
    "andrey.fcm._parallel",
    "andrey.fcm.cpcm",
    "andrey.fcm.resit",
    "andrey.temporal._parallel_pcmci",
    "andrey.temporal._parallel_rpcmci",
    "andrey.temporal.rpcmci",
    "andrey.resample",
    "andrey.core.ci_kernel",
    "andrey.spec.registry",
)


# Where the forkserver's socket goes when the temporary directory cannot hold it, tried in order.
_NODE_LOCAL_DIRS = ("/dev/shm", "/tmp")


def _holds_forkserver_socket(base: str) -> bool:
    """True when ``base`` holds a Unix socket that accepts the chmod the forkserver applies.

    The forkserver binds its socket in a fresh ``pymp-*`` directory under ``base`` and sets its mode
    to ``0o600``. A parallel file system can reject that chmod (``EOPNOTSUPP``), and a long ``base``
    overruns the limit on a socket path. The probe repeats the bind and the chmod, with a socket
    name as long as the forkserver's.
    """
    try:
        with tempfile.TemporaryDirectory(prefix="pymp-", dir=base) as scratch:
            with socket.socket(socket.AF_UNIX) as probe:
                address = os.path.join(scratch, "listener-00000000")
                probe.bind(address)
                os.chmod(address, 0o600)
    except OSError:
        return False
    return True


@contextmanager
def _temporary_dir(directory: str) -> Generator[None]:
    """Point :mod:`tempfile`, and so multiprocessing's temporary directory, at ``directory``."""
    previous = tempfile.tempdir
    tempfile.tempdir = directory
    try:
        yield
    finally:
        tempfile.tempdir = previous


def _fallback_method() -> str:
    """The start method used without the forkserver: a safe ``fork``, else ``spawn``."""
    return "fork" if fork_safe() and "fork" in mp.get_all_start_methods() else "spawn"


@functools.cache
def _forkserver_starts() -> bool:
    """True when the forkserver can start; its socket moves off a directory that cannot hold it.

    Multiprocessing creates the socket under :func:`tempfile.gettempdir` (``TMPDIR``) and keeps
    that directory for the process, so a start that fails there cannot be retried elsewhere. The
    directory is therefore chosen first. The default one is used when it holds the socket, and the
    server starts on first use. Otherwise the first of :data:`_NODE_LOCAL_DIRS` that holds it takes
    the socket: the server starts now, with :mod:`tempfile` pointed there only for the start. Either
    move warns once. With no such directory the answer is ``False``, and the caller falls back to
    :func:`_fallback_method`.
    """
    from multiprocessing import forkserver

    default = tempfile.gettempdir()
    if _holds_forkserver_socket(default):
        return True
    local = next((d for d in _NODE_LOCAL_DIRS if _holds_forkserver_socket(d)), None)
    if local is not None:
        try:
            with _temporary_dir(local):
                forkserver.ensure_running()
        except OSError:
            local = None
    if local is not None:
        warn_once(
            f"The forkserver cannot create its socket in {default!r}, the temporary directory "
            f"(TMPDIR), so its socket is in {local!r} instead. Set TMPDIR to a directory on a "
            "local file system to silence this warning.",
            PerformanceWarning,
        )
        return True
    warn_once(
        f"The forkserver cannot create its socket in {default!r}, the temporary directory "
        f"(TMPDIR), or in {', '.join(map(repr, _NODE_LOCAL_DIRS))}, so workers start with "
        f"{_fallback_method()!r} instead, which starts them more slowly. Set TMPDIR to a directory "
        "on a local file system to use the forkserver.",
        PerformanceWarning,
    )
    return False


def pick_context() -> mp.context.BaseContext:
    """Prefer ``forkserver``, then a safe ``fork``, then ``spawn``.

    The forkserver starts workers from a clean, single-threaded process, avoiding inherited CUDA
    state, threads, locks, and fork warnings from pool manager threads. ``fork`` is used only when
    forkserver is unavailable, or cannot place its socket (:func:`_forkserver_starts`), and
    :func:`fork_safe` permits it.

    Preload :data:`_FORKSERVER_PRELOAD` to share imports across workers. Keep ``__main__`` in the
    list: setting a preload replaces that stdlib default, and omitting it repeats parent-module
    imports in each child. Register the list before the forkserver starts; later calls have no
    effect. All Andrey pools use this function. Registration replaces another library's preload
    because the stdlib has no append operation.
    """
    if "forkserver" in mp.get_all_start_methods():
        ctx = mp.get_context("forkserver")
        ctx.set_forkserver_preload(["__main__", *_FORKSERVER_PRELOAD])
        if _forkserver_starts():
            return ctx
    return mp.get_context(_fallback_method())


def min_work(setting: env.Setting[int], default: int) -> int:
    """The crossover gate in estimated candidate evals: ``setting`` override, else ``default``."""
    value = setting.read()
    return default if value is None else value


def digest(matrix: np.ndarray) -> str:
    """A digest of ``matrix``'s shape, type, and bytes, read in place for a C-contiguous array."""
    h = hashlib.blake2b(repr((matrix.shape, matrix.dtype.str)).encode(), digest_size=16)
    h.update(np.ascontiguousarray(matrix).data)
    return h.hexdigest()


def _shares(context: mp.context.BaseContext) -> bool:
    """Whether a pool on ``context`` reads its matrix from shared memory: Linux, with workers
    started from the forkserver."""
    return sys.platform == "linux" and context.get_start_method() == "forkserver"


def _matrix_file(matrix: np.ndarray) -> IO[bytes]:
    """An open file in ``/dev/shm`` that holds the bytes of the C-contiguous ``matrix`` and has no
    name; a failed write closes it."""
    file = tempfile.TemporaryFile(dir="/dev/shm")
    try:
        file.write(matrix.data.cast("B"))
        file.flush()
    except BaseException:
        file.close()
        raise
    return file


def _map_matrix(fd: Any, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Worker side of :class:`SharedMatrix`: a read-only array that maps the file ``fd`` hands
    over (multiprocessing's ``DupFd``), whose size must be the matrix's."""
    fd = fd.detach()
    nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
    try:
        size = os.fstat(fd).st_size
        if size != nbytes:
            raise ValueError(f"the shared matrix's file holds {size} bytes, not {nbytes}")
        mapped = mmap.mmap(fd, nbytes, access=mmap.ACCESS_READ)
    finally:
        os.close(fd)  # the mapping keeps the file
    return np.frombuffer(mapped, dtype=dtype).reshape(shape)


class SharedMatrix:
    """A matrix in one shared file that each of a pool's workers maps instead of unpickling a copy.

    The file is in ``/dev/shm`` and has no name, so the kernel frees it once no process holds it
    open or maps it, however the processes end. The handle travels in a worker's start arguments:
    pickled while the worker starts, it hands the worker a descriptor of the file, and unpickles
    there as a read-only array that maps the file. Pickling it at any other time, or once
    :meth:`close` has run, raises, so a worker never maps a descriptor number the owner has
    reused.
    """

    def __init__(self, file: IO[bytes], shape: tuple[int, ...], dtype: str) -> None:
        self._file = file
        self.shape = shape
        self.dtype = dtype

    @property
    def closed(self) -> bool:
        """Whether :meth:`close` has run."""
        return self._file.closed

    def fileno(self) -> int:
        """The owner's descriptor of the file."""
        return self._file.fileno()

    def close(self) -> None:
        """Close the owner's descriptor of the file; workers that map it keep reading it."""
        self._file.close()

    def __reduce__(self) -> tuple:
        mp.context.assert_spawning(self)
        if self.closed:
            raise ValueError("a closed shared matrix cannot start a worker")
        return _map_matrix, (reduction.DupFd(self.fileno()), self.shape, self.dtype)


class PoolMatrix:
    """The matrix a pool's workers read, made once by the pool's owner.

    On Linux with the forkserver, :attr:`payload` is a :class:`SharedMatrix`: one file holds a copy
    of the matrix, and each worker maps it. The owner writes the copy through the file's descriptor
    and does not map it, so a page of the file shows in a process's resident memory only once a
    worker has read it. Otherwise, for a matrix that is not C-contiguous, or when ``/dev/shm``
    cannot hold the copy, :attr:`payload` is the matrix itself, which each worker's start pickles,
    or on Windows the file of :class:`ProcessPool` holds. Either way the workers read the same
    bytes in the same layout.

    :meth:`close` closes the owner's descriptor; a worker that has mapped the file keeps reading
    it, and the file's memory is freed when the last such worker exits. Close the pool's workers
    first when one may still start, and the matrix after them.
    """

    def __init__(self, matrix: np.ndarray, context: mp.context.BaseContext) -> None:
        self.payload: np.ndarray | SharedMatrix = matrix
        if not (_shares(context) and matrix.flags.c_contiguous and matrix.nbytes):
            return
        try:
            file = _matrix_file(matrix)
        except OSError:
            return
        self.payload = SharedMatrix(file, matrix.shape, matrix.dtype.str)

    def close(self) -> None:
        """Close the owner's descriptor of the shared file; nothing on the pickled route."""
        if isinstance(self.payload, SharedMatrix):
            self.payload.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _boot_task() -> None:
    """The no-op each fresh pool runs at construction, forcing its worker process into existence."""


def _args_in_file(context: mp.context.BaseContext) -> bool:
    """Whether a pool on ``context`` passes ``initargs`` to its workers in a file: Windows, where
    workers start by spawn."""
    return sys.platform == "win32" and context.get_start_method() == "spawn"


def _write_initargs(initargs: tuple) -> str:
    """Pickle ``initargs`` into a new temporary file, as a worker's start does, and return its path;
    a failed write removes the file."""
    fd, path = tempfile.mkstemp(prefix="andrey-pool-", suffix=".pickle")
    try:
        with open(fd, "wb") as file:
            reduction.dump(initargs, file)
    except BaseException:
        os.remove(path)
        raise
    return path


def _remove_initargs(path: str) -> None:
    """Remove the file :func:`_write_initargs` wrote, unless it is already gone or still held."""
    with suppress(OSError):
        os.remove(path)


def _start_from_file(path: str, initializer: Callable[..., None]) -> None:
    """Worker side of :class:`ProcessPool` on Windows: run ``initializer`` on the arguments
    :func:`_write_initargs` wrote to ``path``."""
    with open(path, "rb") as file:
        initargs = pickle.load(file)
    initializer(*initargs)


@contextmanager
def _worker_start() -> Generator[None]:
    """Raise ``RuntimeError`` with :data:`WORKER_DEATH_HINT` when a worker fails to start.

    Depending on the start method, Python version, and argument size, a failed start raises
    ``BrokenProcessPool`` (worker died, as under spawn), ``EOFError`` or ``ConnectionResetError``
    (forkserver died), or ``BrokenPipeError`` (arguments written to an exited worker).
    """
    try:
        yield
    except (BrokenProcessPool, EOFError, ConnectionError) as exc:
        raise RuntimeError(f"parallel-search workers failed to start. {WORKER_DEATH_HINT}") from exc


class ProcessPool(ProcessPoolExecutor):
    """A ``ProcessPoolExecutor`` that raises ``RuntimeError`` with :data:`WORKER_DEATH_HINT` when a
    worker fails to start.

    Under forkserver and spawn, starting a worker re-imports the calling script; without the
    ``__main__`` guard, the script starts the fit again and the start fails. The constructor runs a
    no-op task (:meth:`boot`), so the first worker has started and run ``initializer`` when it
    returns; with ``boot`` false, the caller calls :meth:`boot`. A later :meth:`submit` that starts
    another worker raises the same error.

    On Windows, ``initargs`` reach the workers in a temporary file that :meth:`shutdown` removes, so
    a worker's start data stay small for any input. There, the parent writes the start data into a
    pipe whose read end it also holds: if the worker dies at start, data larger than the pipe's
    buffer block the write forever, while small data are written and the death raises the error
    above. Elsewhere, the start data keep ``initargs``: a write to a dead worker fails and raises
    the error, and an argument whose pickle serves only one process, such as a torch tensor shared
    by file descriptor, still reaches every worker.
    """

    def __init__(
        self,
        max_workers: int,
        mp_context: mp.context.BaseContext,
        initializer: Callable[..., None],
        initargs: tuple,
        boot: bool = True,
    ) -> None:
        self._cleanup: weakref.finalize | None = None
        if _args_in_file(mp_context):
            path = _write_initargs(initargs)
            # Runs at a waiting shutdown, when the pool is collected as garbage, or at exit.
            self._cleanup = weakref.finalize(self, _remove_initargs, path)
            initializer, initargs = _start_from_file, (path, initializer)
        super().__init__(
            max_workers=max_workers,
            mp_context=mp_context,
            initializer=initializer,
            initargs=initargs,
        )
        if boot:
            self.boot()

    def boot(self) -> None:
        """Start the first worker and wait for a no-op task; on failure, shut down the pool."""
        try:
            with _worker_start():
                super().submit(_boot_task).result()
        except BaseException:
            self.shutdown(wait=True, cancel_futures=True)
            raise

    def submit(self, fn: Callable[_P, _T], /, *args: _P.args, **kwargs: _P.kwargs) -> Future[_T]:
        with _worker_start():
            return super().submit(fn, *args, **kwargs)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Shut down as ``ProcessPoolExecutor`` does; on Windows, once the workers have exited,
        remove the file of ``initargs``."""
        super().shutdown(wait=wait, cancel_futures=cancel_futures)
        if wait and self._cleanup is not None:
            self._cleanup()


class StableWorkerSet:
    """Single-process pools with fixed unit partitions for the whole search.

    Worker ``i`` always owns partition ``i``, retaining its per-unit score cache across passes.
    A global total-order reduction keeps the selected move independent of partitioning. Each worker
    has its own pool so :func:`collect` can detect its death through ``BrokenProcessPool``.
    The context selects the start method; the initializer applies any BLAS pinning.

    Workers start concurrently during construction, and each has run ``initializer`` when the
    constructor returns. The first ``ProcessPoolExecutor.submit`` can block while writing pickled
    ``initargs``: a covariance of hundreds of KiB exceeds the 64 KiB pipe buffer. One boot thread
    per pool overlaps those writes and worker startup, costing roughly the slowest boot instead of
    their sum. Startup failures surface in the constructor.
    """

    def __init__(
        self,
        n_units: int,
        workers: int,
        initializer: Callable[..., None],
        initargs: tuple,
        context: mp.context.BaseContext | None = None,
    ) -> None:
        k = max(1, min(workers, n_units))
        parts = np.array_split(np.arange(n_units, dtype=int), k)
        self.parts = [part.tolist() for part in parts if len(part)]  # fixed, contiguous, disjoint
        ctx = context if context is not None else pick_context()
        self._pools = [ProcessPool(1, ctx, initializer, initargs, boot=False) for _ in self.parts]
        try:
            # Overlap the first submit's blocking initialization writes across pools.
            with ThreadPoolExecutor(max_workers=len(self._pools)) as boot:
                list(boot.map(ProcessPool.boot, self._pools))
        except BaseException:
            self.close()  # never leak live worker processes from a failed constructor
            raise

    def dispatch(self, task_fn: Callable, *snapshot) -> list:
        """Send each worker ``task_fn(its_partition, *snapshot)``; collect the bests (fail-loud)."""
        futures = [
            pool.submit(task_fn, part, *snapshot) for pool, part in zip(self._pools, self.parts)
        ]
        return collect(futures)

    def close(self) -> None:
        for pool in self._pools:
            # cancel_futures so a mid-pass failure does not wait out already-queued chunk tasks.
            pool.shutdown(wait=True, cancel_futures=True)
        self._pools = []
