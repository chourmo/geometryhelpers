import geopandas as gpd
import listandstruct as ls
import numpy as np
import pandas as pd
import pyarrow as pa
import shapely as sh


def _is_list_series(df: pd.Series) -> bool:
    """Test is df is a Series of ListArrays"""
    if isinstance(df, pd.Series) and isinstance(df.dtype, pd.ArrowDtype):
        return isinstance(df.dtype.pyarrow_dtype, pa.ListType)
    else:
        return False


def Points(x: pd.Series, y: pd.Series, crs: str) -> gpd.GeoSeries:
    """create a GeoSeries from points coordinates"""
    return gpd.GeoSeries(gpd.points_from_xy(x, y), index=x.index, crs=crs)


def Linestrings(
    x: pd.Series, y: pd.Series, by: pd.Series = None, crs: str | None = None
) -> gpd.GeoSeries:
    """create a linestring from coordinates"""

    indices = None
    if _is_list_series(x):
        indices = pa.array(x).value_parent_indices()
        x = pa.array(x).flatten()
    if _is_list_series(y):
        if indices is None:
            indices = pa.array(y).value_parent_indices()
        y = pa.array(y).flatten()

    if by is None:
        geoms = sh.linestrings(coords=x, y=y, indices=indices)
        return gpd.GeoSeries(geoms, crs=crs)

    if indices is None:
        indices = pd.factorize(by)[0]

    gdf = by.drop_duplicates()
    geoms = sh.linestrings(coords=x, y=y, indices=indices)
    return gpd.GeoDataFrame(gdf, geometry=geoms, crs=crs)


def connect_points(pt1: gpd.GeoSeries, pt2: gpd.GeoSeries) -> gpd.GeoSeries:
    if not isinstance(pt1, gpd.GeoSeries):
        raise TypeError("pt1 must be a Geoseries")
    if not isinstance(pt2, gpd.GeoSeries):
        raise TypeError("pt2 must be a Geoseries")

    point1 = pt1.get_coordinates()
    point2 = pt2.get_coordinates()
    point1.index.name = "_idx"
    point2.index.name = "_idx"

    coords = pd.concat([point1, point2], keys=[0, 1]).sort_index(level=[1, 0])
    coords = coords.reset_index(level=1)

    geoms = Linestrings(x=coords["x"], y=coords["y"], by=coords["_idx"], crs=pt1.crs)[
        "geometry"
    ]
    geoms.index = pt1.index
    return geoms


# shapely geometry type ids
_POINT, _LINESTRING, _LINEARRING, _MULTILINESTRING = 0, 1, 2, 5
_MISSING = -1


def _end_geometries(geometry) -> tuple[gpd.GeoSeries, np.ndarray, np.ndarray]:
    """The GeoSeries, its geometries and their type ids; TypeError unless Points,
    LineStrings, MultiLineStrings or missing"""
    if isinstance(geometry, gpd.GeoDataFrame):
        geometry = geometry.geometry
    if not isinstance(geometry, gpd.GeoSeries):
        raise TypeError("geometry must be a GeoSeries or a GeoDataFrame")
    geoms = geometry.to_numpy()
    types = sh.get_type_id(geoms)
    allowed = (_MISSING, _POINT, _LINESTRING, _LINEARRING, _MULTILINESTRING)
    wrong = ~np.isin(types, allowed)
    if wrong.any():
        found = pd.unique(sh.get_type_id(geoms[wrong]))
        names = sorted({sh.GeometryType(t).name for t in found})
        raise TypeError(
            f"geometry must be Points, LineStrings or MultiLineStrings, found {names}"
        )
    return geometry, geoms, types


def end_coordinates(geometry: gpd.GeoSeries, include_z: bool = False) -> pd.DataFrame:
    """Coordinates of the first and last points of each geometry, by position.

    Faster than first_point and last_point when the coordinates are enough: no
    point geometry is created (creating the points is most of their time).
    LineStrings give their ends, MultiLineStrings the first point of their first
    part and the last point of their last part, Points themselves twice.

    Parameters
    ----------
    geometry : geopandas.GeoSeries or geopandas.GeoDataFrame
        Points, LineStrings or MultiLineStrings.
    include_z : bool, default False
        Also return the Z coordinates, NaN for a geometry without Z.

    Returns
    -------
    pandas.DataFrame
        float64 columns ``x0``, ``y0`` (and ``z0``) of the first point, ``x1``,
        ``y1`` (and ``z1``) of the last point, with the index of geometry (by
        position, even with duplicated labels); NaN for missing or empty
        geometries.

    Raises
    ------
    TypeError
        If geometry is not a GeoSeries or a GeoDataFrame, or has other geometry
        types.
    """
    geometry, geoms, _ = _end_geometries(geometry)
    n = len(geoms)
    coords, idx = sh.get_coordinates(geoms, include_z=include_z, return_index=True)
    count = np.bincount(idx, minlength=n)
    last = np.cumsum(count) - 1
    first = last - count + 1
    has = count > 0
    dim = coords.shape[1]
    start = np.full((n, dim), np.nan)
    end = np.full((n, dim), np.nan)
    start[has] = coords[first[has]]
    end[has] = coords[last[has]]
    axes = ["x", "y", "z"][:dim]
    return pd.DataFrame(
        np.hstack([start, end]),
        index=geometry.index,
        columns=[f"{a}0" for a in axes] + [f"{a}1" for a in axes],
    )


def _end_point(geometry: gpd.GeoSeries, position: int) -> gpd.GeoSeries:
    """First (position 0) or last (position -1) point of each geometry, by
    position: the result has the index and the length of geometry."""
    geometry, geoms, types = _end_geometries(geometry)

    # MultiLineStrings: the first point of their first part, or the last
    # point of their last part
    multi = types == _MULTILINESTRING
    if multi.any():
        geoms = geoms.copy()
        geoms[multi] = sh.get_geometry(geoms[multi], position)

    # None for points, missing and empty geometries
    points = sh.get_point(geoms, position)
    is_point = types == _POINT
    points[is_point] = geoms[is_point]
    points[sh.is_empty(points)] = None

    return gpd.GeoSeries(
        points, index=geometry.index, crs=geometry.crs, name=geometry.name
    )


def first_point(geometry: gpd.GeoSeries) -> gpd.GeoSeries:
    """First point of each geometry, by position: same index and length as
    geometry, even with duplicated index labels.

    LineStrings give their first point, MultiLineStrings the first point of
    their first part, Points themselves, missing or empty geometries None.
    Other geometry types raise a TypeError."""
    return _end_point(geometry, 0)


def last_point(geometry: gpd.GeoSeries) -> gpd.GeoSeries:
    """Last point of each geometry, by position: same index and length as
    geometry, even with duplicated index labels.

    LineStrings give their last point, MultiLineStrings the last point of
    their last part, Points themselves, missing or empty geometries None.
    Other geometry types raise a TypeError."""
    return _end_point(geometry, -1)


def _homogenize_bounds(bounds: pd.DataFrame) -> pd.DataFrame:
    """Cast all bounding-box columns to the same safe numeric dtype.

    Geometry bounds are inherently numeric and should avoid narrowing to float32,
    which can lose precision for large coordinates. A common float64 dtype keeps
    the full precision needed for min/max grouping while staying compatible with
    pandas/pyarrow-backed data.
    """
    bounds = bounds.copy()
    for column in bounds.columns:
        bounds[column] = pd.to_numeric(bounds[column], errors="raise")
    return bounds.astype("float64[pyarrow]")


def group_boundingbox(df, groupby, xmin="xmin", ymin="ymin", xmax="xmax", ymax="ymax"):
    """Group a GeoDataFrame by groupby columns, aggregating geometries into StructArrays

    Args:
        geometry : GeoDataFrame with geometries to group
        groupby : column name or list of column names to group by
        ignore_index : boolean, if True reset index in resulting dataframe"""

    if groupby not in df.columns:
        raise ValueError(f"{groupby} not in dataframe columns")

    bbox = df[[groupby, df.geometry.name]].copy()
    bbox[[xmin, ymin, xmax, ymax]] = _homogenize_bounds(df.geometry.bounds)

    bbox = bbox.groupby(groupby, sort=False).agg(
        xmin=pd.NamedAgg(column=xmin, aggfunc="min"),
        xmax=pd.NamedAgg(column=xmax, aggfunc="max"),
        ymin=pd.NamedAgg(column=ymin, aggfunc="min"),
        ymax=pd.NamedAgg(column=ymax, aggfunc="max"),
    )

    return pd.Series(
        ls.struct_array(bbox.reset_index(drop=True)).array, index=bbox.index
    )
