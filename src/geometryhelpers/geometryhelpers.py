import math
import numbers

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely as sh

from .angle import bearing
from .validation import is_linestring, is_point


def vectors_on_lines(
    df,
    interval: int,
    angle: str = "angle",
) -> pd.DataFrame:
    """Return a dataframe points at a given interval on a Linestring. For the first and
    last points, an angle is calculated with the next or previous point respectively.
    For other points, the angle is calculated with the previous and next point.

    Attributes:
        df: a GeoDataFrame with a geometry column containing LineStrings.
        interval: the interval at which to sample points along the LineString. If None,
        return only the first and last points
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
    """Return a dataframe of pairs of points with positional id, filter the shortest
    distance between each pair
    """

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


def _column(df: pd.DataFrame, name: str, side: str) -> pd.Series:
    if name not in df.columns:
        raise ValueError(f"{name} is not a column of {side}")
    return df[name]


def _same_keys(left, right, columns, li, ri) -> np.ndarray:
    """True for the pairs (li, ri) with equal values in all columns; a missing
    value is never equal"""
    columns = [columns] if isinstance(columns, str) else list(columns)
    same = np.ones(len(li), dtype=bool)
    for col in columns:
        lv = _column(left, col, "left")
        rv = _column(right, col, "right")
        # integer codes shared by both sides: comparing them is much faster
        # than comparing values
        codes, _ = pd.factorize(pd.concat([lv, rv], ignore_index=True))
        lc, rc = codes[: len(lv)][li], codes[len(lv) :][ri]
        same &= (lc == rc) & (lc >= 0)
    return same


def _index_levels(index: pd.Index, positions, prefix: str = ""):
    """Values and names of the levels of index at positions, unnamed levels
    named "index" (or "level_i" for a MultiIndex)"""
    values, names = [], []
    for i in range(index.nlevels):
        name = index.names[i]
        if name is None:
            name = "index" if index.nlevels == 1 else f"level_{i}"
        values.append(index.get_level_values(i)[positions])
        names.append(prefix + str(name))
    return values, names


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
    """Find the pairs of geometries within a distance of each other

    Args:
        left : GeoDataFrame of origins, in a projected CRS: distances are
            computed in its units
        distance : number, or column name in left of a distance per origin
        right : optional GeoDataFrame of destinations, projected to the CRS of
            left if needed. If None, pairs of left with itself, each row with
            itself included
        right_distance : optional column name in right of a distance per
            destination. distance must then be a column name, and a pair is
            kept within the lowest (filter_distance="lowest") or the highest
            ("highest") of its two distances
        filter_distance : "lowest" or "highest", used with right_distance
        drop_same : optional column name or list of column names: drop the
            pairs with equal values on both sides, in all these columns
            (missing values are never equal), before computing distances
        prefix : added to the column names of right and to the names of its
            index levels
        line_geometry : add line_geometry, the shortest line between the
            geometries of each pair

    Returns:
        GeoDataFrame of pairs, ordered by origin, indexed by the index of left
        and the index of right with prefix (unnamed levels named "index"),
        with the columns of left, the columns of right with prefix, and their
        distance. Its geometry is the one of left.
    """
    if not isinstance(left, gpd.GeoDataFrame):
        raise TypeError("left must be a GeoDataFrame")
    if right is not None and not isinstance(right, gpd.GeoDataFrame):
        raise TypeError("right must be a GeoDataFrame")
    if left.crs is None:
        raise ValueError("left must have a CRS")
    if right is not None and right.crs is None:
        raise ValueError("right must have a CRS")
    # right is projected to the CRS of left: only left needs a projected CRS
    if left.crs.is_geographic:
        raise TypeError(
            f"left CRS {left.crs} can not be geographic for distance calculation"
        )
    if filter_distance not in ("lowest", "highest"):
        raise ValueError('filter_distance must be "lowest" or "highest"')
    if right_distance is not None and not isinstance(distance, str):
        raise ValueError(
            "If right_distance is set, distance must be a column name in left"
        )

    crs = left.crs
    if right is None:
        right = left
    elif right.crs != crs:
        right = right.to_crs(crs)

    if isinstance(distance, str):
        left_d = _column(left, distance, "left").to_numpy(dtype=float)
    else:
        left_d = np.full(len(left), float(distance))

    # search radius of each origin
    right_d = None
    query = left_d
    if right_distance is not None:
        right_d = _column(right, right_distance, "right").to_numpy(dtype=float)
        if filter_distance == "highest" and len(right_d):
            query = np.fmax(left_d, np.nanmax(right_d))

    # positions of the pairs: the spatial index gives positions, whatever the
    # index names of left and right. shapely's tree, not geopandas' sindex:
    # sorting all the results there is the slowest part
    rows = np.flatnonzero(np.isfinite(query) & (query >= 0))
    left_geoms = left.geometry.to_numpy()
    right_geoms = right.geometry.to_numpy()
    tree = sh.STRtree(right_geoms)
    li, ri = tree.query(left_geoms[rows], predicate="dwithin", distance=query[rows])
    if len(li) and np.any(np.diff(li) < 0):
        order = np.argsort(li, kind="stable")
        li, ri = li[order], ri[order]
    li = rows[li]

    # same key on both sides: dropped before computing any distance
    if drop_same is not None:
        keep = ~_same_keys(left, right, drop_same, li, ri)
        li, ri = li[keep], ri[keep]

    dist = sh.distance(left_geoms[li], right_geoms[ri])
    if right_d is not None:
        bound = np.fmin if filter_distance == "lowest" else np.fmax
        keep = dist <= bound(left_d[li], right_d[ri])
        li, ri, dist = li[keep], ri[keep], dist[keep]

    _left = pd.DataFrame(left).iloc[li].reset_index(drop=True)
    _right = pd.DataFrame(right).iloc[ri].reset_index(drop=True).add_prefix(prefix)
    added = {"distance", "line_geometry"} if line_geometry else {"distance"}
    clash = (set(_left.columns) & set(_right.columns)) | (
        added & (set(_left.columns) | set(_right.columns))
    )
    if clash:
        raise ValueError(
            f"Columns {sorted(clash)} are in both sides or in the result: "
            "rename them or change prefix"
        )

    res = pd.concat([_left, _right], axis=1)
    res["distance"] = dist
    left_values, left_names = _index_levels(left.index, li)
    right_values, right_names = _index_levels(right.index, ri, prefix)
    res.index = pd.MultiIndex.from_arrays(
        left_values + right_values, names=left_names + right_names
    )
    res = gpd.GeoDataFrame(res, geometry=left.geometry.name, crs=crs)

    if line_geometry:
        to_geom = prefix + right.geometry.name
        res["line_geometry"] = res.geometry.shortest_line(
            gpd.GeoSeries(res[to_geom], crs=crs)
        )
    return res


def points_at_interval(
    df: gpd.GeoDataFrame | gpd.GeoSeries, interval: float, keep_content: bool = False
):
    """Return a point geometry at interval distance on Linestring, always include first
    and last point
    """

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
