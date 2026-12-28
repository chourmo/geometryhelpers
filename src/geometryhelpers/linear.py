from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ._labels import take_labels
from .validation import is_linestring


def _linear_positions_fast_path(res, id, relative):
    """Compute positions when IDs are sorted and groups are contiguous."""
    # with nullable dtypes (pyarrow), comparing to the shifted NA gives NA:
    # the first and last rows always start and end a group
    group_start = res[id].ne(res[id].shift()).fillna(True).astype(bool)
    cumulative = res["_to"].cumsum()
    offsets = cumulative.shift(1).where(group_start).ffill().fillna(0)
    res["_to"] = cumulative - offsets
    group_end = res[id].ne(res[id].shift(-1)).fillna(True).astype(bool)
    group_max = res["_to"].where(group_end).bfill()

    if relative:
        res["_to"] = res["_to"].div(group_max).astype("float32[pyarrow]")
    res["_from"] = res["_to"].shift(1)
    res.loc[
        group_start | res["_from"].isna(),
        "_from",
    ] = 0
    return res


def _linear_positions_groupby_path(res, id, relative):
    """Compute positions when IDs are not contiguous."""
    grp = res.groupby(id, as_index=False, sort=False)["_to"]
    group_max = grp.transform("sum")
    res["_to"] = grp.agg("cumsum")

    if relative:
        res["_to"] = res["_to"].div(group_max).astype("float32[pyarrow]")
    res["_from"] = res.groupby(id, sort=False)["_to"].shift(1).fillna(0)
    return res


def linear_positions(df: gpd.GeoDataFrame, id, length=None, relative=True):
    """Create linear positions on a dataframe with id and pos columns"""

    if not is_linestring(df, multi=True):
        raise ValueError("Dataframe must contain linestring geometries")

    res = df[[id]].copy()
    if length is None or length not in df:
        res["_to"] = df.geometry.length
    else:
        res["_to"] = df[length]

    is_grouped = res[id].is_monotonic_increasing
    if is_grouped:
        res = _linear_positions_fast_path(res, id, relative)
    else:
        res = _linear_positions_groupby_path(res, id, relative)
    return res[["_from", "_to"]]


_MISSING = -1
_LINESTRING = 1
_MULTILINESTRING = 5
# distance under which a ray touches a segment, in CRS units
_TOLERANCE = 1e-8
# wider one of a first filter, above the rounding of large coordinates
_SLACK = 1e-6


def _linestring_array(geoms, name: str) -> np.ndarray:
    """The geometries of a GeoSeries as a numpy array, ValueError if one is not a
    LineString or missing (faster than is_linestring)"""
    if not isinstance(geoms, gpd.GeoSeries):
        raise TypeError(f"{name} must be a GeoSeries")
    values = np.asarray(geoms.array)
    if not np.isin(shapely.get_type_id(values), [_MISSING, _LINESTRING]).all():
        raise ValueError(f"{name} must contain LineString geometries")
    return values


def _positions(values, geoms: gpd.GeoSeries, name: str) -> np.ndarray:
    """Positions as a float array of the length of geoms, a Series on the same
    index as geoms"""
    if isinstance(values, pd.Series) and not values.index.equals(geoms.index):
        raise ValueError(f"{name} must have the index of geoms")
    values = np.asarray(values, dtype="float64")
    if values.shape != (len(geoms),):
        raise ValueError(f"{name} must have the length of geoms")
    if np.isnan(values).any():
        raise ValueError(f"{name} must not contain NaN")
    return values


class _Vertices(NamedTuple):
    """The vertices of LineStrings, with their 2D distance along their line"""

    coords: np.ndarray  # coordinates of every vertex
    line: np.ndarray  # line of each vertex
    first: np.ndarray  # first vertex of each line
    stop: np.ndarray  # vertex after the last one of each line
    cum: np.ndarray  # distance of each vertex from the start of its line
    length: np.ndarray  # length of each line, 0 if missing or empty
    tol: float  # rounding error of cum


def _vertices(values: np.ndarray, include_z: bool) -> _Vertices:
    n = len(values)
    count = shapely.get_num_coordinates(values)
    coords, line = shapely.get_coordinates(
        values, include_z=include_z, return_index=True
    )
    stop = np.cumsum(count)
    first = stop - count
    valid = count > 0

    step = np.zeros(len(coords))
    step[1:] = np.hypot(*np.diff(coords[:, :2], axis=0).T)
    step[first[valid]] = 0.0
    cum = np.cumsum(step)
    # rounding error of the distances, from the cumulative sum over all lines
    tol = 16 * np.finfo("float64").eps * (cum[-1] if len(cum) else 0.0)
    cum -= cum[first[line]]
    length = np.zeros(n)
    length[valid] = cum[stop[valid] - 1]
    return _Vertices(coords, line, first, stop, cum, length, tol)


def _interpolate(v: _Vertices, line: np.ndarray, position: np.ndarray, vertex):
    """Points at distance position along lines, on the segment from vertex to
    vertex + 1 (clipped to the line)"""
    j = np.clip(vertex, v.first[line], v.stop[line] - 2)
    seg = v.cum[j + 1] - v.cum[j]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(seg > 0, (position - v.cum[j]) / seg, 0.0)
    t = np.clip(t, 0, 1)[:, None]
    return v.coords[j] + t * (v.coords[j + 1] - v.coords[j])


def _include_z(*values: np.ndarray) -> bool:
    """True if every non-empty geometry has Z, and there is one"""
    found = False
    for array in values:
        array = array[shapely.get_num_coordinates(array) > 0]
        if len(array) and not shapely.has_z(array).all():
            return False
        found = found or len(array) > 0
    return found


def line_substrings(
    geoms: gpd.GeoSeries, start, end, normalized: bool = True
) -> gpd.GeoSeries:
    """Parts of lines between two positions along them, vectorized.

    Each row gives a line and the start and end positions of its part, measured
    along the 2D length of the line (as shapely length). Positions are clipped to
    the line, and start must not be greater than end. The part keeps the vertices
    of the line between its ends, and Z coordinates are interpolated if every
    line has them. A part of zero length is a line of two equal points (shapely
    ``substring`` gives a point). Missing and empty lines give a missing part.

    Parameters
    ----------
    geoms : geopandas.GeoSeries
        LineString geometries, one per part: repeat a line for several parts.
    start, end : array-like or pandas.Series
        Positions of the ends of each part, of the length of ``geoms``, without
        NaN. A Series must have the index of ``geoms``.
    normalized : bool, default True
        True for positions as fractions of the line length (0 to 1), False for
        distances in the units of the CRS.

    Returns
    -------
    geopandas.GeoSeries
        LineString parts, with the index and CRS of ``geoms``.
    """
    values = _linestring_array(geoms, "geoms")
    start = _positions(start, geoms, "start")
    end = _positions(end, geoms, "end")
    if (start > end).any():
        raise ValueError("start must not be greater than end")

    n = len(values)
    v = _vertices(values, _include_z(values))
    if normalized:
        start, end = start * v.length, end * v.length
    start = np.clip(start, 0, v.length)
    end = np.clip(end, 0, v.length)

    # vertices strictly inside the part, from i0 to i1 (excluded), counted on
    # each line (cum is sorted along a line): a vertex closer than the rounding
    # error to an end is dropped, the end point takes its place
    line, cum = v.line, v.cum
    i0 = v.first + np.bincount(line[cum <= start[line] + v.tol], minlength=n)
    i1 = v.first + np.bincount(line[cum < end[line] - v.tol], minlength=n)
    i1 = np.maximum(i1, i0)

    keep = np.flatnonzero(v.stop > v.first)
    i0, i1 = i0[keep], i1[keep]
    p_start = _interpolate(v, keep, start[keep], i0 - 1)
    p_end = _interpolate(v, keep, end[keep], i1 - 1)

    # each part: its start point, its inner vertices, its end point
    m = len(keep)
    inner = i1 - i0
    size = inner + 2
    offsets = np.append(0, np.cumsum(size))
    out = np.empty((offsets[-1], v.coords.shape[1]))
    out[offsets[:-1]] = p_start
    out[offsets[1:] - 1] = p_end
    part = np.repeat(np.arange(m), inner)
    rank = np.arange(len(part)) - np.repeat(np.cumsum(inner) - inner, inner)
    out[offsets[:-1][part] + 1 + rank] = v.coords[i0[part] + rank]

    result = np.full(n, None, dtype=object)
    if m:
        result[keep] = shapely.linestrings(out, indices=np.repeat(np.arange(m), size))
    return gpd.GeoSeries(result, index=geoms.index, crs=geoms.crs)


def median_line(a: gpd.GeoSeries, b: gpd.GeoSeries) -> gpd.GeoSeries:
    """Line halfway between two lines, vectorized.

    Each row pairs two lines with the same orientation: reverse one of them
    first (``shapely.reverse``) if they run in opposite directions. A point at a
    fraction of the 2D length of one line is paired with the point at the same
    fraction of the other, and the median line joins the middles of these
    pairs. It is exact: its vertices are the middles at the fractions of the
    vertices of both lines, between which both lines are straight. Z
    coordinates are averaged if every line has them. A pair with a missing or
    empty line gives a missing line.

    Parameters
    ----------
    a, b : geopandas.GeoSeries
        LineString geometries, of the same length, in a projected CRS. ``b``
        must have the index of ``a``, and the same CRS.

    Returns
    -------
    geopandas.GeoSeries
        LineString median lines, with the index and CRS of ``a``.
    """
    va = _linestring_array(a, "a")
    vb = _linestring_array(b, "b")
    if not b.index.equals(a.index):
        raise ValueError("b must have the index of a")
    if a.crs != b.crs:
        raise ValueError("a and b must have the same CRS")

    n = len(va)
    keep = np.flatnonzero(
        (shapely.get_num_coordinates(va) > 0) & (shapely.get_num_coordinates(vb) > 0)
    )
    m = len(keep)
    result = np.full(n, None, dtype=object)
    if m == 0:
        return gpd.GeoSeries(result, index=a.index, crs=a.crs)
    include_z = _include_z(va[keep], vb[keep])
    lines = [_vertices(values[keep], include_z) for values in (va, vb)]

    # fractions of the vertices of both lines, and of both ends, sorted by pair
    pair, fraction = [np.arange(m), np.arange(m)], [np.zeros(m), np.ones(m)]
    for v in lines:
        with np.errstate(divide="ignore", invalid="ignore"):
            f = v.cum / v.length[v.line]
        pair.append(v.line)
        fraction.append(np.where(v.length[v.line] > 0, f, 0.0))
    pair, fraction = np.concatenate(pair), np.clip(np.concatenate(fraction), 0, 1)
    order = np.lexsort((fraction, pair))
    pair, fraction = pair[order], fraction[order]
    new = np.r_[True, (pair[1:] != pair[:-1]) | (np.diff(fraction) > 1e-12)]
    pair, fraction = pair[new], fraction[new]

    middle = 0
    for v in lines:
        position = fraction * v.length[pair]
        # last vertex at or before the position: count them on each line
        scale = 2 * v.length.max() + 1
        key = v.line * scale + v.cum
        vertex = np.searchsorted(key, pair * scale + position, side="right") - 1
        middle = middle + _interpolate(v, pair, position, vertex) / 2

    result[keep] = shapely.linestrings(middle, indices=pair)
    return gpd.GeoSeries(result, index=a.index, crs=a.crs)


def join_lines(lines: gpd.GeoSeries, group, reverse=None) -> gpd.GeoSeries:
    """Join lines that follow each other into one line per group, vectorized.

    The lines of a group are consecutive rows, in their order along the joined
    line: the last point of a line (after its reversal) is the first point of
    the next one, and is kept once. Z coordinates are kept if every line has
    them.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries, without missing or empty ones.
    group : array-like
        Group of each line, the lines of a group in consecutive rows.
    reverse : array-like of bool, optional
        Lines to reverse before joining them, none if None.

    Returns
    -------
    geopandas.GeoSeries
        One LineString per group, indexed by the groups in their order, with
        the CRS of lines.
    """
    values = _linestring_array(lines, "lines")
    if (shapely.get_num_coordinates(values) == 0).any():
        raise ValueError("lines must not contain missing or empty geometries")
    group = np.asarray(group)
    if group.shape != (len(values),):
        raise ValueError("group must have the length of lines")
    reverse = (
        np.zeros(len(values), dtype=bool)
        if reverse is None
        else np.asarray(reverse, dtype=bool)
    )
    if reverse.shape != (len(values),):
        raise ValueError("reverse must have the length of lines")
    starts = np.r_[True, group[1:] != group[:-1]] if len(group) else np.array([], bool)
    labels = group[starts]
    if len(pd.unique(labels)) != len(labels):
        raise ValueError("the lines of a group must be in consecutive rows")
    chain = np.cumsum(starts) - 1
    include_z = bool(shapely.has_z(values).all()) if len(values) else False
    coords, idx = shapely.get_coordinates(
        values, include_z=include_z, return_index=True
    )
    count = np.bincount(idx, minlength=len(values))
    first = np.cumsum(count) - count
    rank = np.arange(len(idx)) - first[idx]
    take = np.where(
        reverse[idx], first[idx] + count[idx] - 1 - rank, np.arange(len(idx))
    )
    coords = coords[take]
    keep = (rank > 0) | starts[idx]
    joined = shapely.linestrings(coords[keep], indices=chain[idx][keep])
    return gpd.GeoSeries(joined, index=pd.Index(labels), crs=lines.crs)


def extend_lines(lines: gpd.GeoSeries, start=None, end=None) -> gpd.GeoSeries:
    """Lines with a point added before their first point and / or after their
    last point, vectorized.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries.
    start, end : geopandas.GeoSeries or array-like of points, optional
        Point to add at the start (end) of each line, by position; missing
        points add nothing; None for no point at all. A point without Z gets
        the Z of the end of its line.

    Returns
    -------
    geopandas.GeoSeries
        The lines, with the index and CRS of lines.
    """
    values = _linestring_array(lines, "lines")
    n = len(values)
    none = np.full(n, None, dtype=object)
    start = none if start is None else np.asarray(start, dtype=object)
    end = none if end is None else np.asarray(end, dtype=object)
    if start.shape != (n,) or end.shape != (n,):
        raise ValueError("start and end must have the length of lines")
    at_start = ~shapely.is_missing(start) & (shapely.get_num_coordinates(values) > 0)
    at_end = ~shapely.is_missing(end) & (shapely.get_num_coordinates(values) > 0)
    coords, idx = shapely.get_coordinates(values, include_z=True, return_index=True)
    first = np.diff(idx, prepend=-1) != 0
    last = np.diff(idx, append=-1) != 0
    line_first = np.full((n, 3), np.nan)
    line_last = np.full((n, 3), np.nan)
    line_first[idx[first]] = coords[first]
    line_last[idx[last]] = coords[last]
    pre, post = np.flatnonzero(at_start), np.flatnonzero(at_end)
    c_pre = shapely.get_coordinates(start[pre], include_z=True)
    c_post = shapely.get_coordinates(end[post], include_z=True)
    c_pre[:, 2] = np.where(np.isnan(c_pre[:, 2]), line_first[pre, 2], c_pre[:, 2])
    c_post[:, 2] = np.where(np.isnan(c_post[:, 2]), line_last[post, 2], c_post[:, 2])
    allc = np.vstack([coords, c_pre, c_post])
    line = np.r_[idx, pre, post]
    rank = np.r_[
        np.arange(len(idx)) + 1.0, np.zeros(len(pre)), np.full(len(post), np.inf)
    ]
    order = np.lexsort((rank, line))
    allc, line = allc[order], line[order]
    if np.isnan(allc[:, 2]).all():
        allc = allc[:, :2]
    out = values.copy()
    touched = np.unique(line)
    changed = np.isin(touched, np.r_[pre, post])
    if changed.any():
        keep = np.isin(line, touched[changed])
        _, local = np.unique(line[keep], return_inverse=True)
        out[touched[changed]] = shapely.linestrings(allc[keep], indices=local)
    return gpd.GeoSeries(out, index=lines.index, crs=lines.crs)


def split_lines(lines: gpd.GeoSeries, line, positions, normalized: bool = False):
    """Parts of lines cut at positions along them, vectorized.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries.
    line : array-like
        Position (row number) in lines of the line of each cut.
    positions : array-like
        Position of each cut along the 2D length of its line, from 0 to 1 if
        normalized, else in the units of the CRS; positions are clipped to the
        line.
    normalized : bool, default False
        True for positions as fractions of the line length.

    Returns
    -------
    geopandas.GeoDataFrame
        One row for each part of each cut line, in the order of the lines and
        along them: ``line`` (position of the line in lines), ``part`` (rank
        from 0), ``start`` and ``end`` (positions of the part, in the units of
        positions), and the geometry, with the CRS of lines. Lines without cut
        are not returned.
    """
    values = _linestring_array(lines, "lines")
    line = np.asarray(line, dtype=int)
    positions = np.asarray(positions, dtype=float)
    if line.shape != positions.shape:
        raise ValueError("line and positions must have the same length")
    if len(line) and (line.min() < 0 or line.max() >= len(values)):
        raise ValueError("line must be positions in lines")
    order = np.lexsort((positions, line))
    line, positions = line[order], positions[order]
    split, n_cuts = np.unique(line, return_counts=True)
    n_parts = n_cuts + 1
    part_line = np.repeat(split, n_parts)
    rank = np.arange(len(part_line)) - np.repeat(np.cumsum(n_parts) - n_parts, n_parts)
    first = rank == 0
    last = rank == np.repeat(n_parts - 1, n_parts)
    full = 1.0 if normalized else None
    length = shapely.length(values[part_line])
    start = np.zeros(len(part_line))
    end = np.full(len(part_line), 1.0) if normalized else length.copy()
    start[~first] = positions
    end[~last] = positions
    if full is None:
        start, end = np.clip(start, 0, length), np.clip(end, 0, length)
    parts = line_substrings(
        gpd.GeoSeries(values[part_line], crs=lines.crs),
        start,
        end,
        normalized=normalized,
    )
    return gpd.GeoDataFrame(
        {"line": part_line, "part": rank, "start": start, "end": end},
        geometry=parts.to_numpy(),
        crs=lines.crs,
    )


def distance_profile(a: gpd.GeoSeries, b: gpd.GeoSeries, step: float) -> pd.DataFrame:
    """Distance from points every step along each line of a to the line of b in
    the same row, vectorized.

    Parameters
    ----------
    a, b : geopandas.GeoSeries
        LineString geometries, of the same length (rows by position), in a
        projected CRS.
    step : float
        Distance between the points along a, in the units of the CRS, greater
        than 0; points at 0, step, 2 step... up to the length of the line.

    Returns
    -------
    pandas.DataFrame
        One row per point: ``row`` (position of the pair), ``position`` (along
        a), ``distance`` (to b) and ``position_b`` (of the nearest point of b,
        along b).
    """
    va = _linestring_array(a, "a")
    vb = _linestring_array(b, "b")
    if len(va) != len(vb):
        raise ValueError("a and b must have the same length")
    if not np.isfinite(step) or step <= 0:
        raise ValueError("step must be a finite number greater than 0")
    length = shapely.length(va)
    n = np.floor(length / step).astype(int) + 1
    row = np.repeat(np.arange(len(va)), n)
    position = (np.arange(len(row)) - np.repeat(np.cumsum(n) - n, n)) * step
    points = shapely.line_interpolate_point(va[row], position)
    return pd.DataFrame(
        {
            "row": row,
            "position": position,
            "distance": shapely.distance(points, vb[row]),
            "position_b": shapely.line_locate_point(vb[row], points),
        }
    )


def locate_points(
    points: gpd.GeoSeries, lines: gpd.GeoSeries, max_distance: float | None = None
) -> pd.DataFrame:
    """Nearest line of each geometry, with the position along it and the side,
    vectorized.

    Parameters
    ----------
    points : geopandas.GeoSeries
        Points, or any other geometries (parcels, buildings), in a projected
        CRS. The nearest line of a geometry is the nearest to any of its parts;
        its position and side are those of a point inside it
        (``point_on_surface``, the point itself for a Point).
    lines : geopandas.GeoSeries
        LineString or MultiLineString geometries, in the same CRS; missing or
        empty lines are ignored.
    max_distance : float, optional
        Maximum distance, greater than 0, geometries without a line within it
        get NA; no maximum if None.

    Returns
    -------
    pandas.DataFrame
        With the index of points: ``line`` (index label of the nearest line,
        Arrow-backed),
        ``distance``, ``position`` (along the line, over all its parts) and
        ``side`` (1 left of the line, -1 right, following its direction, 0 on
        the line or in its extension). Missing or empty geometries get NA. On
        equal distances, one of the nearest lines.

    Raises
    ------
    TypeError
        If points or lines is not a GeoSeries.
    ValueError
        If lines contains other geometries than lines, the CRS differ or
        max_distance is not greater than 0.
    """
    for name, series in (("points", points), ("lines", lines)):
        if not isinstance(series, gpd.GeoSeries):
            raise TypeError(f"{name} must be a GeoSeries")
    if points.crs is not None and lines.crs is not None and points.crs != lines.crs:
        raise ValueError("points and lines must have the same CRS")
    if max_distance is None:
        max_distance = np.inf
    if not max_distance > 0:
        raise ValueError("max_distance must be greater than 0")
    values = np.asarray(lines.array)
    types = shapely.get_type_id(values)
    if not np.isin(types, [_MISSING, _LINESTRING, _MULTILINESTRING]).all():
        raise ValueError("lines must contain LineString or MultiLineString geometries")

    # one row per part, so that a side is never measured across a gap
    parts, owner = shapely.get_parts(values, return_index=True)
    length = shapely.length(parts)
    total = np.concatenate([[0.0], np.cumsum(length)])
    first = np.searchsorted(owner, owner)
    offset = total[:-1] - total[first]
    kept = np.flatnonzero(~shapely.is_empty(parts))

    geoms = np.asarray(points.array)
    valid = np.flatnonzero(~(shapely.is_missing(geoms) | shapely.is_empty(geoms)))

    line = np.full(len(geoms), -1)
    distance = np.full(len(geoms), np.nan)
    position = np.full(len(geoms), np.nan)
    side = np.zeros(len(geoms), dtype="int8")
    missing = np.ones(len(geoms), dtype=bool)

    if len(kept) and len(valid):
        tree = shapely.STRtree(parts[kept])
        (found, near), dist = tree.query_nearest(
            geoms[valid],
            max_distance=None if np.isinf(max_distance) else max_distance,
            return_distance=True,
            all_matches=False,
        )
        row, part = valid[found], kept[near]
        inside = shapely.point_on_surface(geoms[row])
        along = shapely.line_locate_point(parts[part], inside)

        # tangent from two points around the projection
        step = np.minimum(length[part] / 2, 1e-3)
        before, after, foot = (
            shapely.get_coordinates(shapely.line_interpolate_point(parts[part], at))
            for at in (
                np.maximum(along - step, 0),
                np.minimum(along + step, length[part]),
                along,
            )
        )
        tangent = after - before
        norm = np.hypot(tangent[:, 0], tangent[:, 1])
        to_point = shapely.get_coordinates(inside) - foot
        cross = tangent[:, 0] * to_point[:, 1] - tangent[:, 1] * to_point[:, 0]
        offset_side = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)

        line[row] = owner[part]
        distance[row] = dist
        position[row] = offset[part] + along
        side[row] = np.where(np.abs(offset_side) <= 1e-6, 0, np.sign(offset_side))
        missing[row] = False

    return pd.DataFrame(
        {
            "line": take_labels(lines.index, line, points.index),
            "distance": distance,
            "position": position,
            "side": pd.arrays.IntegerArray(side, missing),
        },
        index=points.index,
    )


def _tangents(parts, length, along):
    """Point at each position of each line, and unit tangent around it (zero for
    a line of zero length)"""
    step = np.minimum(length / 2, 1e-3)
    before, after, foot = (
        shapely.get_coordinates(shapely.line_interpolate_point(parts, at))
        for at in (
            np.maximum(along - step, 0),
            np.minimum(along + step, length),
            along,
        )
    )
    tangent = after - before
    norm = np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    unit = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
    return foot, unit


def perpendicular_rays(
    lines: gpd.GeoSeries, step: float, length, start_offset=0.0, end_offset=0.0
) -> gpd.GeoDataFrame:
    """Segments perpendicular to lines, on both sides, every step along them,
    vectorized.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString or MultiLineString geometries in a projected CRS; missing or
        empty lines have no ray.
    step : float
        Distance between two rays along a line, greater than 0.
    length : float or array
        Length of the rays, one value or one per line, greater than 0.
    start_offset, end_offset : float or array, default 0
        Distance without rays at the start and at the end of each line.

    Returns
    -------
    geopandas.GeoDataFrame
        Two rows per position: ``row`` (position of the line in lines),
        ``position`` (along the line, start_offset, start_offset + step...),
        ``side`` (1 left, -1 right, following the direction of the line) and
        ``geometry``, from the line outwards.
    """
    if not isinstance(lines, gpd.GeoSeries):
        raise TypeError("lines must be a GeoSeries")
    values = np.asarray(lines.array)
    types = shapely.get_type_id(values)
    if not np.isin(types, [_MISSING, _LINESTRING, _MULTILINESTRING]).all():
        raise ValueError("lines must contain LineString or MultiLineString geometries")
    size, start, end = (
        np.broadcast_to(np.asarray(v, dtype="float64"), len(values))
        for v in (length, start_offset, end_offset)
    )
    if not (np.isfinite(step) and step > 0):
        raise ValueError("step must be a finite number greater than 0")
    if not ((size > 0).all() and (start >= 0).all() and (end >= 0).all()):
        raise ValueError("length must be greater than 0 and offsets not negative")

    parts, owner = shapely.get_parts(values, return_index=True)
    kept = ~shapely.is_empty(parts)
    parts, owner = parts[kept], owner[kept]
    part_length = shapely.length(parts)
    total = np.concatenate([[0.0], np.cumsum(part_length)])
    begin = np.full(len(values), np.inf)
    np.minimum.at(begin, owner, total[:-1])
    line_length = np.bincount(owner, part_length, minlength=len(values))

    span = line_length - start - end
    used = np.isfinite(begin) & (line_length > 0) & (span >= 0)
    count = np.where(used, np.floor(np.where(used, span, 0) / step + 1e-9) + 1, 0)
    count = count.astype("int64")
    row = np.repeat(np.arange(len(values)), count)
    rank = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    position = start[row] + rank * step

    # part of each position, from the cumulated length of all parts
    at = begin[row] + position
    part = np.clip(np.searchsorted(total, at, side="right") - 1, 0, None)
    last = np.zeros(len(values), dtype="int64")
    np.maximum.at(last, owner, np.arange(len(parts)))
    part = np.minimum(part, last[row])
    along = np.clip(at - total[part], 0, part_length[part])

    if len(row):
        foot, unit = _tangents(parts[part], part_length[part], along)
    else:
        foot = unit = np.empty((0, 2))
    normal = np.column_stack([-unit[:, 1], unit[:, 0]]) * size[row][:, None]
    side = np.tile(np.array([1, -1], dtype="int8"), len(row))
    foot = np.repeat(foot, 2, axis=0)
    tip = foot + np.repeat(normal, 2, axis=0) * side[:, None]
    return gpd.GeoDataFrame(
        {
            "row": np.repeat(row, 2),
            "position": np.repeat(position, 2),
            "side": side,
        },
        geometry=shapely.linestrings(np.stack([foot, tip], axis=1)),
        crs=lines.crs,
    )


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def _crossings(rays: np.ndarray, shapes: np.ndarray):
    """(ray, shape, distance) of the two-point rays touching lines and polygon
    outlines, computed segment by segment in numpy"""
    none = np.empty(0, dtype="int64")
    polygon = np.isin(shapely.get_type_id(shapes), [3, 6])
    outlines = shapes.copy()
    outlines[polygon] = shapely.boundary(shapes[polygon])
    parts, owner = shapely.get_parts(outlines, return_index=True)
    xy, part = shapely.get_coordinates(parts, return_index=True)
    same = part[1:] == part[:-1]
    a, b, shape = xy[:-1][same], xy[1:][same], owner[part[:-1][same]]
    if not (len(rays) and len(a)):
        return none, none, np.empty(0)

    tree = shapely.STRtree(shapely.linestrings(np.stack([a, b], axis=1)))
    ray, segment = tree.query(rays)
    origin = shapely.get_coordinates(shapely.get_point(rays, 0))
    direction = shapely.get_coordinates(shapely.get_point(rays, -1)) - origin
    reach = np.hypot(*direction.T)

    # most pairs only have boxes in common: keep the segments with an end on each
    # side of the line of the ray, before the full computation
    dx, dy = (direction / reach[:, None]).T
    turn = dx * origin[:, 1] - dy * origin[:, 0]
    dx, dy, turn = dx[ray], dy[ray], turn[ray]
    left = dx * a[segment, 1] - dy * a[segment, 0] - turn
    right = dx * b[segment, 1] - dy * b[segment, 0] - turn
    near = (np.minimum(left, right) <= _SLACK) & (np.maximum(left, right) >= -_SLACK)
    ray, segment = ray[near], segment[near]

    d = direction[ray]
    e = (b - a)[segment]
    q = a[segment] - origin[ray]
    ray_size, size = reach[ray], np.hypot(*e.T)
    den = _cross(d, e)
    parallel = np.abs(den) <= 1e-12 * ray_size * size
    eps = _TOLERANCE / ray_size
    with np.errstate(divide="ignore", invalid="ignore"):
        along = _cross(q, e) / den
        on = _cross(q, d) / den
        crossed = ~parallel & (np.abs(on - 0.5) <= 0.5 + _TOLERANCE / size)
    crossed &= (along >= -eps) & (along <= 1 + eps)

    # a segment lying on the ray is touched at its first point along it
    t0 = (q * d).sum(axis=1) / ray_size**2
    t1 = t0 + (e * d).sum(axis=1) / ray_size**2
    aligned = parallel & (np.abs(_cross(q, d)) <= _TOLERANCE * ray_size)
    aligned &= (np.maximum(t0, t1) >= -eps) & (np.minimum(t0, t1) <= 1 + eps)
    along = np.where(aligned, np.minimum(t0, t1), along)

    kept = crossed | aligned
    distance = np.clip(along[kept], 0, 1) * ray_size[kept]
    return ray[kept], shape[segment[kept]], distance


def _containing(tree: shapely.STRtree, shapes: np.ndarray, points: np.ndarray):
    """(point, shape) of the points strictly inside polygons"""
    shape = tree.query(points)[1]
    used = np.unique(shape)
    used = used[np.isin(shapely.get_type_id(shapes[used]), [3, 6, 7])]
    # the tree of the points is queried with the polygons, which are prepared by
    # the query: much faster, without changing geometries that other threads read
    i, point = shapely.STRtree(points).query(shapes[used], predicate="contains")
    return point, used[i]


def ray_distances(rays: gpd.GeoSeries, obstacles: gpd.GeoSeries) -> pd.DataFrame:
    """Distance from the start of each ray to the first obstacle it touches,
    vectorized.

    Parameters
    ----------
    rays : geopandas.GeoSeries
        LineString geometries, from their origin outwards (perpendicular_rays),
        in a projected CRS.
    obstacles : geopandas.GeoSeries
        Geometries of any type, in the same CRS; missing or empty ones are
        ignored. A polygon containing the origin of a ray (a building over the
        street) is ignored for that ray, which is marked as covered.

    Returns
    -------
    pandas.DataFrame
        With the index of rays: ``distance`` (along the ray, NaN when nothing is
        touched), ``obstacle`` (index label of the touched obstacle, NA without
        one, Arrow-backed) and ``covered``.

    Raises
    ------
    TypeError
        If rays or obstacles is not a GeoSeries.
    ValueError
        If rays contains other geometries than LineStrings, or the CRS differ.
    """
    values = _linestring_array(rays, "rays")
    if not isinstance(obstacles, gpd.GeoSeries):
        raise TypeError("obstacles must be a GeoSeries")
    if rays.crs is not None and obstacles.crs is not None and rays.crs != obstacles.crs:
        raise ValueError("rays and obstacles must have the same CRS")
    shapes = np.asarray(obstacles.array)
    kept = np.flatnonzero(~(shapely.is_missing(shapes) | shapely.is_empty(shapes)))
    shapes = shapes[kept]
    invalid = ~shapely.is_valid(shapes)
    if invalid.any():
        shapes = shapes.copy()
        shapes[invalid] = shapely.make_valid(shapes[invalid])
    valid = np.flatnonzero(~(shapely.is_missing(values) | shapely.is_empty(values)))

    distance = np.full(len(values), np.nan)
    obstacle = np.full(len(values), -1)
    covered = np.zeros(len(values), dtype=bool)

    if len(shapes) and len(valid):
        tree = shapely.STRtree(shapes)
        origins = shapely.get_point(values[valid], 0)
        lines = values[valid]
        straight = shapely.get_num_coordinates(lines) == 2
        straight &= shapely.length(lines) > 0
        linear = np.isin(shapely.get_type_id(shapes), [1, 2, 3, 5, 6])

        # straight rays against lines and polygons in numpy, other cases with GEOS
        ray, hit, length = _crossings(lines[straight], shapes[linear])
        ray, hit = np.flatnonzero(straight)[ray], np.flatnonzero(linear)[hit]
        other_ray, other_hit = [], []
        if not straight.all():
            i, j = tree.query(lines[~straight], predicate="intersects")
            other_ray.append(np.flatnonzero(~straight)[i])
            other_hit.append(j)
        if not linear.all():
            others = shapely.STRtree(shapes[~linear])
            i, j = others.query(lines[straight], predicate="intersects")
            other_ray.append(np.flatnonzero(straight)[i])
            other_hit.append(np.flatnonzero(~linear)[j])
        if other_ray:
            i, j = np.concatenate(other_ray), np.concatenate(other_hit)
            touched = shapely.intersection(lines[i], shapes[j])
            ray, hit = np.r_[ray, i], np.r_[hit, j]
            length = np.r_[length, shapely.distance(origins[i], touched)]

        # polygons containing an origin
        inside_ray, inside_hit = _containing(tree, shapes, origins)
        covered[valid[inside_ray]] = True
        key = ray * len(shapes) + hit
        keep = ~np.isin(key, inside_ray * len(shapes) + inside_hit)
        ray, hit, length = ray[keep], hit[keep], length[keep]

        order = np.lexsort((hit, np.round(length, 8), ray))
        first = order[np.unique(ray[order], return_index=True)[1]]
        row = valid[ray[first]]
        distance[row] = length[first]
        obstacle[row] = kept[hit[first]]

    return pd.DataFrame(
        {
            "distance": distance,
            "obstacle": take_labels(obstacles.index, obstacle, rays.index),
            "covered": covered,
        },
        index=rays.index,
    )
