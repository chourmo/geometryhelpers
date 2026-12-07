import geopandas as gpd
import listandstruct as ls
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


def first_point(geometry):
    xy = geometry.get_coordinates()
    xy = xy.loc[~xy.index.duplicated(keep="first")]
    return Points(xy["x"], xy["y"], crs=geometry.crs)


def last_point(geometry):
    xy = geometry.get_coordinates()
    xy = xy.loc[~xy.index.duplicated(keep="last")]
    return Points(xy["x"], xy["y"], crs=geometry.crs)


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
