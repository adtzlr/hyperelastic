import os
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import numpy as np


def evaluate_chunks(fun, x, chunksize=8192, parallel=False):
    """Evaluate a function in chunks of cells and return the list of results.

    Parameters
    ----------
    fun : callable
        A function ``fun(x)`` which takes the list of input arrays and returns a list of
        results. It must be thread-safe if ``parallel=True``.
    x : list of ndarray or None
        The list of input arrays. The first item is a second-order tensor, e.g. the
        deformation gradient, of shape ``(3, 3, ...)`` with an arbitrary number of
        trailing axes. The last axis refers to the cells.
    chunksize : int or None, optional
        The approximate number of points (the product of all trailing axes) per chunk. If
        None, all cells are evaluated at once (default is 8192).
    parallel : bool, optional
        Evaluate the chunks by threads (default is False).

    Returns
    -------
    list of ndarray or None
        The list of results.

    Notes
    -----
    The intermediate arrays of a chunk fit into the CPU caches, which is faster than the
    evaluation of all cells at once and requires less memory. The results of a cell must
    not depend on other cells.

    Inputs and results without the axis of the cells, e.g. ``None``, or results which
    are constant for all cells (an axis of length one) are not split.

    Examples
    --------
    >>> import numpy as np
    >>> from hyperelastic._chunks import evaluate_chunks

    >>> F = np.random.rand(3, 3, 8, 100)
    >>> trace, statevars = evaluate_chunks(
    ...     lambda x: [np.einsum("ii...->...", x[0])[None], x[1]], [F, None], chunksize=80
    ... )
    >>> trace.shape
    (1, 8, 100)
    """

    trax = x[0].shape[2:]
    ncells = trax[-1] if trax else 1

    if chunksize is None:
        return fun(x)

    # The number of cells per chunk. For three or more cells per chunk, each of the
    # chunks (of nearly equal size) has at least two cells. Hence, an axis of length one
    # is never confused with the axis of the cells.
    cells = max(3, chunksize // max(1, int(np.prod(trax[:-1]))))

    if ncells <= cells:
        return fun(x)

    nchunks = -(-ncells // cells)
    stops = [ncells * (i + 1) // nchunks for i in range(nchunks)]
    chunks = [slice(start, stop) for start, stop in zip([0, *stops[:-1]], stops)]

    def has_cells(array, length):
        "Check if the last axis of a tensor with trailing axes refers to the cells."
        return np.ndim(array) > len(trax) and np.shape(array)[-1] == length

    results = []
    lock = Lock()

    def evaluate(chunk):
        length = chunk.stop - chunk.start
        values = fun([a[..., chunk] if has_cells(a, ncells) else a for a in x])

        # create the arrays of the results by the first evaluated chunk
        with lock:
            if not results:
                results.extend(
                    np.empty((*value.shape[:-1], ncells), dtype=value.dtype)
                    if has_cells(value, length)
                    else value
                    for value in values
                )

        for result, value in zip(results, values):
            if has_cells(value, length):
                result[..., chunk] = value

    if parallel:
        with ThreadPoolExecutor(max_workers=min(nchunks, _cpu_count())) as executor:
            # the list raises the exceptions of the threads
            list(executor.map(evaluate, chunks))
    else:
        for chunk in chunks:
            evaluate(chunk)

    return results


def _cpu_count():
    "The number of CPUs which may be used by the current process."

    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))

    return os.cpu_count() or 1  # pragma: no cover (macOS and Windows)
