"""Operations shared between threads."""

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

# fewest rows of a part, threads cost more than they save under it
_CHUNK = 64


def thread_count(threads: int) -> int:
    """Number of threads of an argument where 0 means one by processor"""
    if threads < 0:
        raise ValueError("threads must not be negative")
    return threads or os.cpu_count() or 1


def in_threads(function: Callable, *values, threads: int = 0, **options):
    """Apply a vectorized function to parts of the rows in several threads.

    Same result as ``function(*values, **options)``, sooner when the function
    releases the lock of Python, as the functions of shapely and geopandas on many
    geometries do. Operations between rows, such as a sum, are not possible.

    Parameters
    ----------
    function : callable
        Function giving one row for each row of its arguments, in the same order.
    *values : pandas.Series, geopandas.GeoSeries, pandas.DataFrame, array or scalar
        Its arguments, at least one with rows, all with the same number of them.
        Scalars and single geometries are given as they are to each part.
    threads : int, default 0
        Number of threads, 0 for one by processor. Use 1 when the caller already
        runs in threads.
    **options
        Keyword arguments of function, given as they are.

    Returns
    -------
    pandas.Series, geopandas.GeoSeries, pandas.DataFrame or array
        What function returns.

    Examples
    --------
    >>> in_threads(gpd.GeoSeries.simplify, streets.geometry, 0.5)
    >>> in_threads(shapely.difference, polygons, others, threads=4)
    """
    count = thread_count(threads)
    rows = [np.ndim(value) > 0 for value in values]
    sizes = {len(value) for value, many in zip(values, rows, strict=True) if many}
    if len(sizes) != 1:
        raise ValueError("values must have rows, the same number for all of them")
    size = sizes.pop()
    # more parts than threads: a few geometries often take most of the time
    parts = min(size // _CHUNK, 4 * count)
    if count == 1 or parts < 2:
        return function(*values, **options)
    bounds = np.linspace(0, size, parts + 1).astype(int)

    def part(number):
        kept = slice(bounds[number], bounds[number + 1])
        taken = (
            (value.iloc[kept] if hasattr(value, "iloc") else value[kept])
            if many
            else value
            for value, many in zip(values, rows, strict=True)
        )
        return function(*taken, **options)

    with ThreadPoolExecutor(count) as pool:
        found = list(pool.map(part, range(parts)))
    if isinstance(found[0], (pd.Series, pd.DataFrame)):
        return pd.concat(found)
    return np.concatenate(found)
