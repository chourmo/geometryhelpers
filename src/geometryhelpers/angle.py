import math

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc


def _is_arrow(value) -> bool:
    return isinstance(value, pd.Series) and isinstance(value.dtype, pd.ArrowDtype)


def _numpy_backed(value):
    """An Arrow-backed Series as float64, NaN for nulls, other values as is"""
    return value.astype("float64") if _is_arrow(value) else value


def _like(values, *inputs):
    """values with the type of the inputs: a float for scalars, a pyarrow array for
    pyarrow arrays, else a Series with the index of the first Series input,
    Arrow-backed if one of them is"""
    series = [x for x in inputs if isinstance(x, pd.Series)]
    if not series:
        if any(isinstance(x, (pa.Array, pa.ChunkedArray)) for x in inputs):
            return values
        if all(np.ndim(x) == 0 for x in inputs):
            return values.as_py() if isinstance(values, pa.Scalar) else float(values)
    if isinstance(values, pd.Series):
        if not any(_is_arrow(x) for x in series):
            return values
        index, values = values.index, values.to_numpy()
    else:
        index = series[0].index if series else None
        if isinstance(values, (pa.Array, pa.ChunkedArray)):
            values = values.to_numpy(zero_copy_only=False)
    if any(_is_arrow(x) for x in series):
        values = pd.arrays.ArrowExtensionArray(pa.array(values, from_pandas=True))
    return pd.Series(values, index=index)


def _arrow(value):
    """A value usable by pyarrow compute: a Series or a sequence as a pyarrow array"""
    if isinstance(value, (pa.Array, pa.ChunkedArray)) or np.ndim(value) == 0:
        return value
    return pa.array(value, from_pandas=True)


def bearing(dx, dy):
    """Bearings in degrees, clockwise from north, from differences of x and y
    coordinates.

    Parameters
    ----------
    dx, dy : float, pandas.Series or array-like
        Differences of the coordinates.

    Returns
    -------
    float or pandas.Series
        Bearings in [0, 360[, a float for scalars, else a Series with the index of
        dx or dy, Arrow-backed if one of them is.
    """
    degrees = np.degrees(np.arctan2(_numpy_backed(dx), _numpy_backed(dy)))
    return _like(degrees + 360 * (degrees < 0), dx, dy)


def angle_diff(angle1, angle2, symmetric: bool = False):
    """Calculate the absolute difference between two angles in degrees.

    Parameters
    ----------
    angle1 : float, pandas.Series or array-like
        First angle(s) in degrees.
    angle2 : float, pandas.Series or array-like
        Second angle(s) in degrees.
    symmetric : bool, default False
        Compare directions whatever their sense, modulo 180 degrees.

    Returns
    -------
    float or pandas.Series
        Absolute difference in degrees, wrapped to [0, 180], or [0, 90] if
        symmetric. A scalar for scalars, else a Series with the index of the
        inputs, Arrow-backed if one of them is.
    """
    _ang = 180 if symmetric else 360
    values = [_numpy_backed(angle1), _numpy_backed(angle2)]
    if not any(isinstance(v, pd.Series) for v in values):
        values = [v if np.ndim(v) == 0 else np.asarray(v) for v in values]
    diff = np.abs(values[0] - values[1]) % _ang
    result = np.minimum(diff, _ang - diff)
    if np.ndim(result) == 0:
        return result
    return _like(result, angle1, angle2)


def degree_to_radian(angle):
    """Convert from degrees to radians with pyarrow compute.

    Parameters
    ----------
    angle : float, pandas.Series or array-like
        Angles in degrees.

    Returns
    -------
    float, pandas.Series or pyarrow.Array
        A pyarrow array for a pyarrow array, a Series with the same index for a
        Series, Arrow-backed if it is.
    """
    return _like(pc.multiply(_arrow(angle), math.pi / 180.0), angle)


def radian_to_degree(angle):
    """Convert from radians to degrees with pyarrow compute.

    Parameters
    ----------
    angle : float, pandas.Series or array-like
        Angles in radians.

    Returns
    -------
    float, pandas.Series or pyarrow.Array
        A pyarrow array for a pyarrow array, a Series with the same index for a
        Series, Arrow-backed if it is.
    """
    return _like(pc.multiply(_arrow(angle), 180.0 / math.pi), angle)
