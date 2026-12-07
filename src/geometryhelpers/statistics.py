import geopandas as gpd
import pandas as pd

from .angle import bearing
from .geometryhelpers import points_at_interval
from .validation import is_linestring


def slope_average(df: gpd.GeoSeries, decimals=1):
    """Return the positive and negative slopes of linestrings, positive is the cumulative positive slope, negative is the cumulative negative slope, both a percentage of geometry length"""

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
    """Calculate the sinuosity index : percentage of the straight length to the true length"""
    straight = points_at_interval(df, interval=0)["point_geometry"]

    # split first and last point
    points = straight.iloc[::2]
    sinuosity = points.distance(straight.iloc[1::2]).div(df.length)
    sinuosity = sinuosity.mul(100).round(decimals)
    if decimals > 0:
        return sinuosity
    return sinuosity.astype("int64[pyarrow]")
