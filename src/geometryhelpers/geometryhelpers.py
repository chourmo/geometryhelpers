import math
import numbers

import geopandas as gpd
import pandas as pd
import shapely as sh

from .angle import bearing
from .validation import is_linestring, is_point


def vectors_on_lines(
    df,
    interval: int,
    angle: str = "angle",
) -> pd.DataFrame:
    """Return a dataframe points at a given interval on a Linestring. For the first and last points, an angle is calculated with the next or previous point respectively. For other points, the angle is calculated with the previous and next point.

    Attributes:
        df: a GeoDataFrame with a geometry column containing LineStrings.
        interval: the interval at which to sample points along the LineString. If None, return only the first and last points
        angle: the name of the column to store the calculated angles.
    """
    pts = points_at_interval(df, interval, keep_content=True)
    pts = pts.reset_index(names="_id")

    coords = pts.get_coordinates()

    # for points not first and last, slope between point before and point after
    dx = coords["x"].diff(2).shift(-1)
    dy = coords["y"].diff(2).shift(-1)

    # for first points, slope with next point
    mask = pts.pos == 0
    dx.loc[mask] = coords["x"].diff().shift(-1)
    dy.loc[mask] = coords["y"].diff().shift(-1)

    # for last points, slope with next point
    _shift = pts.pos.shift(-1)
    mask = (_shift == 0) | (_shift.isna())
    dx.loc[mask] = coords["x"].diff(1)
    dy.loc[mask] = coords["y"].diff(1)

    pts[angle] = bearing(dx, dy)

    return pts.set_index("_id")


def line_between_pts(pt1: gpd.GeoSeries, pt2: gpd.GeoSeries, include_z: bool = False):
    """Connect df1 to df2 Geoseries by a linestring"""

    if not is_point(pt1) or not is_point(pt2):
        raise ValueError("Pt1 and Pt2 must be Geoseries of Points")

    if pt1.crs != pt2.crs:
        raise ValueError("Pt1 and Pt2 must have the same CRS")

    # index must be range starting at zero for sh.linestring to work
    _id = pt1.index.copy()

    df = pt1.reset_index(drop=True).geometry.get_coordinates(include_z=include_z)

    # expand to 2 points
    x = df["x"].repeat(2)
    y = df["y"].repeat(2)
    if include_z:
        z = df["z"].repeat(2)

    df = pt2.reset_index(drop=True).get_coordinates(include_z=include_z)

    # copy coordinates at even rows
    x.iloc[1::2] = df["x"].values
    y.iloc[1::2] = df["y"].values
    if include_z:
        z.iloc[1::2] = df["z"].values

    if include_z:
        geoms = sh.linestrings(coords=x, y=y, z=z, indices=x.index.values)
    else:
        geoms = sh.linestrings(coords=x, y=y, indices=x.index.values)

    return gpd.GeoSeries(geoms, crs=pt1.crs, index=_id)


def pairs_by_distance(
    ref: gpd.GeoDataFrame,
    other: gpd.GeoDataFrame,
    distance: float,
    suffixes: tuple[str, str],
    geometry: bool = False,
) -> pd.DataFrame:
    """Return a dataframe of pairs of points with positional id, filter the shortest distance between each pair"""

    ref_suffix, other_suffix = suffixes
    ref_geoname = ref.geometry.name
    other_geoname = other.geometry.name + "_" + other_suffix

    _other = other.reset_index(names="other_id")
    # copy geometry to keep it after the spatial join
    _other[other_geoname] = _other.geometry.copy()
    _ref = ref.reset_index(names="ref_id")

    # find pairs within distance using spatial join
    pairs = _ref.sjoin(
        _other,
        predicate="dwithin",
        distance=distance,
        lsuffix=ref_suffix,
        rsuffix=other_suffix,
    )
    del pairs["index_" + other_suffix]

    if geometry:
        pairs["link_geometry"] = line_between_pts(
            pairs[ref_geoname], pairs[other_geoname], include_z=False
        )
        pairs = pairs.set_geometry("link_geometry", crs=ref.crs)

    return pairs.set_index(["ref_id", "other_id"], append=False)
	
def pairs(
    left,
    distance,
    right=None,
    right_distance=None,
    filter_distance="lowest",
    drop_same=None,
    prefix="to_",
    line_geometry=False,
):
    """Find pairs between origins and destinations

    Args:
        left : Points GeoDataframe of origins, use origin crs for distance calculation
        distance : int or column name in origins of distances, in origin crs units
        right : optional GeoDataFrame of destination. If None, use origin
        right_distance : optional column name in destination to use as distance
        filter_distance : optional, if max_distance and destination_distance are column name, use 'lowest' or 'highest' value
        drop_same : optional column name, drop identical values
        prefix: string added as prefix to destination column names
        line_geometry: boolean, add a linestring between pairs, with origin crs

    Returns : a GeoDataframe with from and to stops, from and to point geometries and distance columns"""

    if not isinstance(left, gpd.GeoDataFrame):
        raise TypeError("origin must be a GeoDataFrame")
    if right is not None and not isinstance(right, gpd.GeoDataFrame):
        raise TypeError("destination must be a GeoDataFrame")
    if left.crs is None:
        raise ValueError("origin must have a CRS")
    if right is not None and right.crs is None:
        raise ValueError("destination must have a CRS")

    if left.crs.is_geographic:
        raise TypeError(
            f"left crs {left.crs} can not be geographic for distance calculation"
        )

    if right is not None and right.crs.is_geographic:
        raise TypeError(
            f"destination crs {left.crs} can not be geographic for distance calculation"
        )

    geom = left.geometry.name
    to_geom = prefix + geom
    crs = left.crs

    # transfer origins
    df = left.copy()

    if right is None:
        df_dest = left.copy()
    elif right.crs == crs:
        df_dest = right.copy()
    else:
        df_dest = right.to_crs(crs)

    if df_dest.index.name is None:
        right_index = "index_right"
    else:
        right_index = df_dest.index.name + "_right"

    # transfer destinations
    df_dest = df_dest.rename({"from_stop": "stop"}).add_prefix(prefix, axis=1)

    # copy stop_geometry as sjoin does not keep it in results
    to_geom = prefix + geom
    df_dest = df_dest.set_geometry(to_geom, crs=crs)
    df_dest["temp_geometry"] = df_dest[to_geom].copy()
    df_dest = df_dest.set_geometry("temp_geometry")

    if right_distance is None:
        pairs = gpd.sjoin(df, df_dest, "inner", "dwithin", distance=distance)
    elif not isinstance(distance, str):
        raise ValueError(
            "If right_distance is set, distance must be a column name in left dataframe"
        )
    else:
        _maxdist = max(left[distance].max(), right[right_distance].max())
        pairs = gpd.sjoin(df, df_dest, "inner", "dwithin", distance=_maxdist)

    pairs = pairs.set_geometry(geom, crs=crs)
    pairs = pairs.reset_index(drop=True).drop(columns=right_index)
    pairs["distance"] = pairs[geom].distance(pairs[to_geom])

    if right_distance is not None and filter_distance == "lowest":
        pairs = pairs.loc[
            pairs["distance"] <= pairs[[distance, prefix + right_distance]].min(axis=1)
        ]
    elif right_distance is not None and filter_distance == "highest":
        pairs = pairs.loc[
            pairs["distance"] <= pairs[[distance, prefix + right_distance]].max(axis=1)
        ]

    if line_geometry:
        pairs["line_geometry"] = pairs[geom].shortest_line(pairs[to_geom])

    if drop_same is None:
        return pairs

    return pairs.loc[pairs[drop_same] != pairs[prefix + drop_same]].copy()


def points_at_interval(
    df: gpd.GeoDataFrame | gpd.GeoSeries, interval: float, keep_content: bool = False
):
    """Return a point geometry at interval distance on Linestring, always include first and last point"""

    # test if geometry type is Linestring or MultiLineString
    if not is_linestring(df, multi=True):
        raise ValueError("Geometries must be LineString or MultiLineString")
    if (
        not isinstance(interval, numbers.Real)
        or not math.isfinite(interval)
        or interval < 0
    ):
        raise ValueError("interval must be a finite non-negative number")

    if isinstance(df, gpd.GeoSeries):
        geoname = None
        res = df.copy()
    else:
        geoname = df.geometry.name
        res = df[[geoname]].copy()

    # repeat at least twice for first and last point
    _length = res.geometry.length

    if interval == 0:
        _to_repeat = pd.Series(1, index=res.index)
    else:
        _to_repeat = _length.div(interval).round(0).astype("int")
        # if interval is too low, repeat at least once
        _to_repeat.loc[_to_repeat == 0] = 1

    _cutlength = _length / _to_repeat
    _cutlength.loc[_cutlength > _length] = _length

    # add one repeat to have first and last point
    # repeat geometry, cut length and length to normalize cut points
    _to_repeat += 1
    if geoname is None:
        res = res.repeat(_to_repeat).to_frame("line_geometry")
    else:
        res = res[geoname].repeat(_to_repeat).to_frame("line_geometry")
    res["_cutlength"] = _cutlength.repeat(_to_repeat)
    res["length"] = _length.repeat(_to_repeat)

    res = res.reset_index(names="_id")
    res["pos"] = res["_id"] == res["_id"].shift(1)
    res["pos"] = res["pos"].astype("int")
    res["pos"] = res.groupby("_id")["pos"].cumsum()
    res["intervals"] = res.groupby("_id").transform("size")

    res["cut"] = res["_cutlength"] * res["pos"] / res["length"]
    res.loc[res["cut"] > 1, "cut"] = 1.0
    res["point_geometry"] = res["line_geometry"].interpolate(
        res["cut"], normalized=True
    )

    cols = ["point_geometry", "pos", "_id", "intervals"]
    res = res[cols].set_index("_id")
    res = res.set_geometry("point_geometry", crs=df.crs)

    if not keep_content:
        return res

    # merge with original df to keep content
    if geoname is None:
        _df = df.to_frame("geometry")
    else:
        _df = df.copy()
    res = res.merge(
        _df,
        left_index=True,
        right_index=True,
        how="left",
    )
    return res


def merge(geoms: gpd.GeoSeries, ids: pd.Series, simplify: int = 0):
    """Merge geometries by index"""

    # split if id is unique
    _simple = ids.value_counts()
    _simple = _simple.loc[_simple == 1]
    mask = ids.isin(_simple.index)

    res = [
        gpd.GeoSeries(
            geoms.loc[mask].values,
            index=ids.loc[mask].values,
            crs=geoms.crs,
        )
    ]

    coords = geoms.loc[~mask].get_coordinates(include_z=True)
    new_idx = ids.loc[~mask].reindex_like(coords)
    new_idx = pd.factorize(new_idx.values)[0]

    merged_geoms = sh.linestrings(coords=coords, indices=new_idx)
    index = ids.loc[~mask].drop_duplicates().values
    new_geoms = gpd.GeoSeries(merged_geoms, crs=geoms.crs, index=index)
    new_geoms = new_geoms.remove_repeated_points()

    if simplify > 0:
        new_geoms = new_geoms.simplify(simplify, preserve_topology=True)

    res.append(new_geoms)
    return pd.concat(res).sort_index()
