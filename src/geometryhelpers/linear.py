from typing import NamedTuple

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ._labels import take_labels
from .validation import is_linestring

# what is closer to the end of a line, or to the line, is on it
_END = 0.01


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
_POINT = 0
_LINESTRING = 1
_MULTILINESTRING = 5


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


def replace_ends(lines: gpd.GeoSeries, start=None, end=None) -> gpd.GeoSeries:
    """Lines with their first and / or last point replaced, vectorized.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries.
    start, end : geopandas.GeoSeries or array-like of points, optional
        New first (last) point of each line, by position; missing points replace
        nothing; None for no point at all. A point without Z gets the Z of the
        point it replaces.

    Returns
    -------
    geopandas.GeoSeries
        The lines, with the index and CRS of lines.
    """
    values = _linestring_array(lines, "lines")
    res = values.copy()
    filled = shapely.get_num_coordinates(values) > 0
    ends = []
    for points in (start, end):
        points = np.asarray([None] * len(values) if points is None else points, object)
        if points.shape != (len(values),):
            raise ValueError("start and end must have the length of lines")
        ends.append((points, filled & ~shapely.is_missing(points)))
    rows = np.flatnonzero(ends[0][1] | ends[1][1])
    if not len(rows):
        return gpd.GeoSeries(res, index=lines.index, crs=lines.crs)
    coords, line = shapely.get_coordinates(
        values[rows], include_z=True, return_index=True
    )
    first = np.flatnonzero(np.diff(line, prepend=-1))
    last = np.r_[first[1:], len(line)] - 1
    for (points, given), at in zip(ends, (first, last), strict=True):
        at = at[given[rows]]
        new = shapely.get_coordinates(points[given], include_z=True)
        new[:, 2] = np.where(np.isnan(new[:, 2]), coords[at, 2], new[:, 2])
        coords[at] = new
    if np.isnan(coords[:, 2]).all():
        coords = coords[:, :2]
    res[rows] = shapely.linestrings(coords, indices=line)
    return gpd.GeoSeries(res, index=lines.index, crs=lines.crs)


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


def side_distances(
    lines: gpd.GeoSeries,
    others: gpd.GeoSeries,
    step: float,
    max_distance,
    spacing: float = 1.0,
    on_line: bool = True,
) -> pd.DataFrame:
    """Distance from lines to what is on their left and on their right, by parts of
    step along them, vectorized.

    No ray is cast: each vertex of others counts in the part of the line in front of
    it. A side is then bounded by the nearest vertex of each part, whatever its
    direction. See perpendicular_rays and RayCaster for the exact distance at a
    position.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries in a projected CRS, missing or empty ones have no part.
    others : geopandas.GeoSeries
        Geometries of any type in the same CRS, such as the outlines of polygons.
    step : float
        Length of the parts, greater than 0; the last part of a line is shorter.
    max_distance : float, pandas.Series or array-like
        Largest distance measured, greater than 0: one value or one per line, by
        position.
    spacing : float, default 1
        Largest distance between two vertices of others, which get more if needed.
        Smaller than step, or a part may miss what is in front of it.
    on_line : bool, default True
        False to leave out the vertices on the line itself, when others has the
        lines too.

    Returns
    -------
    pandas.DataFrame
        One row by part, in the order of lines: ``line`` (index label), ``start`` and
        ``end`` (positions along the line), ``left`` and ``right``, NaN when nothing is
        within max_distance. What is beyond the ends of a line is left out.

    Examples
    --------
    >>> from shapely import box
    >>> street = gpd.GeoSeries.from_wkt(["LINESTRING (0 0, 4 0)"], crs=2154)
    >>> houses = gpd.GeoSeries([box(0, 3, 2, 9)], crs=2154)
    >>> side_distances(street, houses, step=2, max_distance=10)
       line  start  end  left  right
    0     0    0.0  2.0   3.0    NaN
    1     0    2.0  4.0   3.0    NaN
    """
    values = _linestring_array(lines, "lines")
    if not isinstance(others, gpd.GeoSeries):
        raise TypeError("others must be a GeoSeries")
    if lines.crs is not None and others.crs is not None and lines.crs != others.crs:
        raise ValueError("lines and others must have the same CRS")
    for name, value in (
        ("step", step),
        ("max_distance", max_distance),
        ("spacing", spacing),
    ):
        if not (np.isfinite(value).all() and (np.asarray(value) > 0).all()):
            raise ValueError(f"{name} must be a finite number greater than 0")
    reach = np.broadcast_to(np.asarray(max_distance, dtype="float64"), len(values))

    size = np.nan_to_num(shapely.length(values))
    # much faster than a distance to the lines. The buffer of a closed line may be that
    # of a ring, without what the line covers twice
    closed = shapely.is_closed(values)
    bands = np.where(closed, None, shapely.buffer(values, reach * 1.01))
    others = np.asarray(others.array)
    around = np.where(closed, shapely.buffer(shapely.envelope(values), reach), bands)
    near = np.unique(shapely.STRtree(others).query(around)[1])
    xy = shapely.get_coordinates(shapely.segmentize(others[near], spacing))
    points = shapely.points(xy)
    tree = shapely.STRtree(points)
    i, j = tree.query(bands, predicate="intersects")
    if closed.any():
        rings = np.where(closed, values, None)
        more = tree.query(rings, predicate="dwithin", distance=reach)
        i, j = np.r_[i, more[0]], np.r_[j, more[1]]
    at = shapely.line_locate_point(values[i], points[j])
    # the nearest position of what is beyond an end is this end
    front = (at > _END) & (at < size[i] - _END)
    i, j, at = i[front], j[front], at[front]
    distance = shapely.distance(values[i], points[j])
    near = distance <= reach[i]
    i, j, at, distance = i[near], j[near], at[near], distance[near]
    before, after = (
        shapely.get_coordinates(shapely.line_interpolate_point(values[i], x))
        for x in (np.maximum(at - 0.1, 0), np.minimum(at + 0.1, size[i]))
    )
    way, out = after - before, shapely.get_coordinates(points[j]) - (before + after) / 2
    side = np.where(way[:, 0] * out[:, 1] - way[:, 1] * out[:, 0] > 0, 0, 1)
    if not on_line:
        away = distance > _END
        i, at, distance, side = i[away], at[away], distance[away], side[away]

    count = np.ceil(size / step).astype(int)
    first = np.cumsum(count) - count
    row = np.repeat(np.arange(len(values)), count)
    start = (np.arange(len(row)) - first[row]) * float(step)
    nearest = np.full((len(row), 2), np.inf)
    part = first[i] + np.minimum((at // step).astype(int), count[i] - 1)
    np.minimum.at(nearest, (part, side), distance)
    nearest[np.isinf(nearest)] = np.nan
    return pd.DataFrame(
        {
            "line": lines.index.take(row),
            "start": start,
            "end": np.minimum(start + step, size[row]),
            "left": nearest[:, 0],
            "right": nearest[:, 1],
        }
    )


def _line_parts(points, lines, max_distance) -> tuple[np.ndarray, ...]:
    """Parts of the lines, so that a side is never measured across a gap, with the
    row of their line and their position along it; points, lines and max_distance
    are checked"""
    for name, series in (("points", points), ("lines", lines)):
        if not isinstance(series, gpd.GeoSeries):
            raise TypeError(f"{name} must be a GeoSeries")
    if points.crs is not None and lines.crs is not None and points.crs != lines.crs:
        raise ValueError("points and lines must have the same CRS")
    if not max_distance > 0:
        raise ValueError("max_distance must be greater than 0")
    values = np.asarray(lines.array)
    types = shapely.get_type_id(values)
    if not np.isin(types, [_MISSING, _LINESTRING, _MULTILINESTRING]).all():
        raise ValueError("lines must contain LineString or MultiLineString geometries")
    parts, owner = shapely.get_parts(values, return_index=True)
    total = np.concatenate([[0.0], np.cumsum(shapely.length(parts))])
    return parts, owner, total[:-1] - total[np.searchsorted(owner, owner)]


def _along_side(points: np.ndarray, parts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position of each point along the line of the same row, and its side: 1 left,
    -1 right, 0 on the line or in its extension"""
    along = shapely.line_locate_point(parts, points)
    # tangent from two points around the projection
    length = shapely.length(parts)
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
    norm = np.hypot(tangent[:, 0], tangent[:, 1])
    to_point = shapely.get_coordinates(points) - foot
    cross = tangent[:, 0] * to_point[:, 1] - tangent[:, 1] * to_point[:, 0]
    away = np.divide(cross, norm, out=np.zeros_like(cross), where=norm > 0)
    return along, np.where(np.abs(away) <= 1e-6, 0, np.sign(away)).astype("int8")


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

    See Also
    --------
    nearby_lines : All the lines within a distance, not the nearest one only.
    """
    if max_distance is None:
        max_distance = np.inf
    parts, owner, offset = _line_parts(points, lines, max_distance)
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
        along, side[row] = _along_side(inside, parts[part])

        line[row] = owner[part]
        distance[row] = dist
        position[row] = offset[part] + along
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


def nearby_lines(
    points: gpd.GeoSeries,
    lines: gpd.GeoSeries,
    max_distance: float,
    max_lines: int | None = None,
) -> pd.DataFrame:
    """All the lines within a distance of each point, with the position along them
    and the side, vectorized: the candidates to match the points to a network.

    Parameters
    ----------
    points : geopandas.GeoSeries
        Points, in a projected CRS; missing or empty ones have no line.
    lines : geopandas.GeoSeries
        LineString or MultiLineString geometries, in the same CRS; missing or
        empty lines are ignored.
    max_distance : float
        Maximum distance, greater than 0.
    max_lines : int, optional
        Keep this number of lines for each point, the nearest ones; all if None.

    Returns
    -------
    pandas.DataFrame
        One row per pair, in the order of points then by distance, with the index
        labels of points (repeated) and the columns of `locate_points`: ``line``
        (index label, Arrow-backed), ``distance``, ``position`` (along the line,
        over all its parts) and ``side`` (1 left of the line, -1 right, following
        its direction, 0 on the line or in its extension). A line is given once for
        each point, at its nearest part; lines at equal distances are in their
        order. For the opposite direction of a line, the position is its length
        minus ``position``, and the side is ``-side``.

    Raises
    ------
    TypeError
        If points or lines is not a GeoSeries.
    ValueError
        If points contains other geometries than points, lines other geometries
        than lines, the CRS differ, max_distance is not finite and greater than 0,
        or max_lines is lower than 1.

    See Also
    --------
    locate_points : The nearest line only, also for other geometries than points.

    Examples
    --------
    >>> import geopandas as gpd
    >>> from shapely import LineString, Point
    >>> lines = gpd.GeoSeries(
    ...     [LineString([(0, 0), (10, 0)]), LineString([(10, 5), (0, 5)])],
    ...     index=["a", "b"],
    ... )
    >>> res = nearby_lines(gpd.GeoSeries([Point(2, 1)]), lines, 10)
    >>> res["line"].tolist(), res["position"].tolist(), res["side"].tolist()
    (['a', 'b'], [2.0, 8.0], [1, 1])
    """
    parts, owner, offset = _line_parts(points, lines, max_distance)
    if not np.isfinite(max_distance):
        raise ValueError("max_distance must be finite")
    if max_lines is not None and max_lines < 1:
        raise ValueError("max_lines must be at least 1")
    geoms = np.asarray(points.array)
    if not np.isin(shapely.get_type_id(geoms), [_MISSING, _POINT]).all():
        raise ValueError("points must contain Point geometries")

    row, part = shapely.STRtree(parts).query(
        geoms, predicate="dwithin", distance=max_distance
    )
    distance = shapely.distance(geoms[row], parts[part])
    order = np.lexsort((part, distance, row))
    row, part, distance = row[order], part[order], distance[order]
    if len(parts) > len(lines):
        # the nearest part of each line
        again = pd.DataFrame({"row": row, "line": owner[part]}).duplicated()
        kept = ~again.to_numpy()
        row, part, distance = row[kept], part[kept], distance[kept]
    if max_lines is not None and len(row):
        first = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
        rank = np.arange(len(row)) - np.repeat(first, np.diff(np.r_[first, len(row)]))
        kept = rank < max_lines
        row, part, distance = row[kept], part[kept], distance[kept]
    along, side = _along_side(geoms[row], parts[part])
    index = points.index[row]
    return pd.DataFrame(
        {
            "line": take_labels(lines.index, owner[part], index),
            "distance": distance,
            "position": offset[part] + along,
            "side": side,
        },
        index=index,
    )


def line_vectors(lines: gpd.GeoSeries, start=0.0, end=None) -> pd.DataFrame:
    """Vector between two positions along each line, vectorized.

    With bearing, it gives the direction of a line at one of its ends or around a
    point, over the length wanted.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries in a projected CRS.
    start, end : float, pandas.Series or array-like, default 0 and the whole length
        Distances along the lines, one value or one per line, by position. They are
        limited to the line: from 0 to its length. A start after the end gives the
        vector against the direction of the line.

    Returns
    -------
    pandas.DataFrame
        ``dx`` and ``dy``, with the index of lines, NaN for a missing or empty line.

    Examples
    --------
    >>> way = line_vectors(streets.geometry, end=10)
    >>> bearing(way["dx"], way["dy"])
    """
    values = _linestring_array(lines, "lines")
    length = shapely.length(values)
    known = np.flatnonzero(shapely.get_num_coordinates(values) > 0)
    ends = []
    for at in (start, length if end is None else end):
        at = np.asarray(at, dtype="float64")
        if at.shape not in ((), (len(values),)):
            raise ValueError("start and end must be a number or have a value per line")
        at = np.clip(np.broadcast_to(at, len(values)), 0, length)[known]
        points = shapely.line_interpolate_point(values[known], at)
        ends.append(shapely.get_coordinates(points))
    vector = np.full((len(values), 2), np.nan)
    vector[known] = ends[1] - ends[0]
    return pd.DataFrame(vector, columns=["dx", "dy"], index=lines.index)
