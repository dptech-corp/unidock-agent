"""Prefetch independent receptor/ligand requests while one resident scorer runs."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from operator import index
from os import PathLike
from typing import NamedTuple

from .rescore import _OutsideGrid, prepare_request, score_request


class Request(NamedTuple):
    sdf_path: str | PathLike
    ligand_dms: str | PathLike
    receptor_dms: str | PathLike
    out_path: str | PathLike


def _positive_int(name, value):
    try:
        number = index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if number < 1:
        raise ValueError(f"{name} must be positive")
    return number


def _read(request, ranking):
    try:
        return prepare_request(request.sdf_path, request.ligand_dms, request.receptor_dms, ranking), None
    except _OutsideGrid as exc:
        # This exception's constructor takes a mapping, not its formatted message.
        return None, exc.outside_grid


def _ordered(requests, readers, prefetch, ranking):
    pending = deque()
    for request in requests:
        pending.append((request, readers.submit(_read, request, ranking)))
        if len(pending) == prefetch:
            yield pending.popleft()
    yield from pending


def run_many(requests, scorer, *, workers=5, prefetch=10, ranking="raw", weight=1.5,
             batch=64, keep=None, report_outside_grid=False):
    """Yield (Request, metrics) in input order. Use distinct outputs independent of all inputs.

    Call under the multiprocessing main guard. At most prefetch requests are in
    flight, including the one being scored. Only the caller uses the scorer. Readers
    never publish files. If iterating only a prefix, close the iterator when done.

    By default a failure stops iteration. With report_outside_grid=True, an
    out-of-grid raw request returns only the outside_grid mapping in metrics,
    leaves its output untouched and allows later requests to continue.
    """
    workers = _positive_int("workers", workers)
    prefetch = _positive_int("prefetch", prefetch)
    batch = _positive_int("batch", batch)
    if keep is not None:
        keep = _positive_int("keep", keep)
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(workers, prefetch), mp_context=context) as readers:
        for request, future in _ordered(requests, readers, prefetch, ranking):
            prepared, outside = future.result()
            if outside is not None:
                if not report_outside_grid:
                    raise _OutsideGrid(outside)
                yield request, {"outside_grid": outside}
            else:
                yield request, score_request(prepared, request.out_path, scorer, weight, batch, keep)
