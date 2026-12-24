import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .angle import bearing
from .geometryhelpers import points_at_interval
from .validation import is_linestring


def slope_average(df: gpd.GeoSeries, decimals=1):
    """Return the positive and negative slopes of linestrings, positive is the
    cumulative positive slope, negative is the cumulative negative slope, both a
    percentage of geometry length
    """

    if not is_linestring(df, multi=True):
        raise ValueError("Geometry must be a linestring")

    # expand to points
    coords = df.get_coordinates(include_z=True)

    # compute slope between points
    delta_z = coords["z"].diff()
    ids = pd.Series(delta_z.index, index=delta_z.index)
    delta_z.loc[ids != ids.shift(1)] = pd.NA

    delta_z_pos = delta_z.clip(lower=0)
    delta_z_neg = delta_z.clip(upper=0)

    # compute cumulative slope
    lengths = df.length
    delta_z_pos = delta_z_pos.groupby(level=0).sum().div(lengths) * 100
    delta_z_neg = delta_z_neg.groupby(level=0).sum().div(lengths) * 100

    return delta_z_pos.round(decimals), delta_z_neg.round(decimals)


def azimuth_average(df: gpd.GeoSeries, interval: int = 10, decimals: int = 0):
    """Compute the average azimuth of a dataframe with geometry column"""

    if not is_linestring(df.geometry, multi=True):
        raise ValueError("Geometry must be a LineString or MultiLineString")

    coords = df.get_coordinates()
    ids = pd.Series(coords.index, index=coords.index)
    mask = ids != ids.shift(1)

    dx = coords["x"].diff()
    dy = coords["y"].diff()

    dx.loc[mask] = pd.NA
    dy.loc[mask] = pd.NA

    angle = pd.Series(bearing(dx, dy), index=dx.index)
    angle = angle.groupby(level=0).mean()
    angle = angle.round(decimals)
    if decimals > 0:
        return angle
    return angle.astype("int64[pyarrow]")


def sinuosity(df: gpd.GeoSeries, decimals=0) -> pd.Series:
    """Calculate the sinuosity index : percentage of the straight length to the true
    length
    """
    straight = points_at_interval(df, interval=0)["point_geometry"]

    # split first and last point
    points = straight.iloc[::2]
    sinuosity = points.distance(straight.iloc[1::2]).div(df.length)
    sinuosity = sinuosity.mul(100).round(decimals)
    if decimals > 0:
        return sinuosity
    return sinuosity.astype("int64[pyarrow]")


# shapely geometry type ids
_MISSING, _LINESTRING, _MULTILINESTRING = -1, 1, 5


def _line_array(df: gpd.GeoSeries) -> np.ndarray:
    """The geometries of a GeoSeries as a numpy array, ValueError if one is not a
    LineString, a MultiLineString or missing (faster than is_linestring)"""
    if not isinstance(df, gpd.GeoSeries):
        raise TypeError("df must be a GeoSeries")
    geoms = np.asarray(df.array)
    types = shapely.get_type_id(geoms)
    if not np.isin(types, [_MISSING, _LINESTRING, _MULTILINESTRING]).all():
        raise ValueError("Geometry must be a LineString or MultiLineString")
    return geoms


def curvature(df: gpd.GeoSeries, clip: float | None = None) -> pd.Series:
    """Curvature index of lines: 2D length / distance between the ends - 1.

    The index is 0 for a straight line, and grows with the detours. Closed lines
    (both ends at the same point) get an infinite index, or ``clip``. The ends of
    a MultiLineString are the first point of its first part and the last point of
    its last part. Empty and missing geometries get NaN.

    Parameters
    ----------
    df : geopandas.GeoSeries
        LineString or MultiLineString geometries, in a projected CRS.
    clip : float, optional
        Largest value of the index, none if None.

    Returns
    -------
    pandas.Series
        float64 index of each line, with the index of `df`.
    """
    geoms = _line_array(df)
    n = len(geoms)
    coords, line = shapely.get_coordinates(geoms, return_index=True)
    air = np.full(n, np.nan)
    if len(line):
        first = np.flatnonzero(np.r_[True, line[1:] != line[:-1]])
        last = np.r_[first[1:], len(line)] - 1
        air[line[first]] = np.hypot(*(coords[last] - coords[first]).T)

    length = shapely.length(geoms)
    index = np.divide(length, air, out=np.full(n, np.inf), where=air > 0) - 1
    index[np.isnan(air)] = np.nan
    # length >= air distance: only rounding errors below 0
    index = np.maximum(index, 0)
    if clip is not None:
        index = np.minimum(index, clip)
    return pd.Series(index, index=df.index, dtype="float64")


def segment_slopes(df: gpd.GeoSeries) -> pd.DataFrame:
    """Length, height difference and slope of each segment of lines.

    A segment joins two consecutive points of a line, or of a part of a
    MultiLineString: parts are not joined. The slope is the height difference
    over the 2D length (0.05 for 5 %), NaN without Z or for a segment of null
    length. Empty and missing geometries have no segment.

    Parameters
    ----------
    df : geopandas.GeoSeries
        LineString or MultiLineString geometries, in a projected CRS.

    Returns
    -------
    pandas.DataFrame
        One row per segment, in the order of the lines and of their points, with
        the index label of its line and the columns ``length`` (2D),
        ``dz`` (height difference, from the first to the second point) and
        ``slope``.
    """
    geoms = _line_array(df)
    if (shapely.get_type_id(geoms) == _MULTILINESTRING).any():
        parts, owner = shapely.get_parts(geoms, return_index=True)
    else:
        parts, owner = geoms, np.arange(len(geoms))
    coords, part = shapely.get_coordinates(parts, include_z=True, return_index=True)
    same = part[1:] == part[:-1]
    length = np.hypot(np.diff(coords[:, 0]), np.diff(coords[:, 1]))[same]
    dz = np.diff(coords[:, 2])[same]
    slope = np.divide(dz, length, out=np.full(len(dz), np.nan), where=length > 0)
    line = owner[part[1:][same]]
    return pd.DataFrame(
        {"length": length, "dz": dz, "slope": slope}, index=df.index[line]
    )
