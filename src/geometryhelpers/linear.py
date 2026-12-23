import geopandas as gpd
import numpy as np
import shapely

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


def line_substrings(
    geoms: gpd.GeoSeries, start, end, normalized: bool = True
) -> gpd.GeoSeries:
    """Parts of lines between two positions along them, vectorized.

    Each row gives a line and the start and end positions of the part, measured
    along the 2D length of the line (as shapely length), from 0 to 1 if normalized,
    else in the units of the crs. Positions are clipped to the line, and start must
    not be greater than end. Z coordinates are interpolated if every line has
    them. A part of zero length is a line of two equal points.

    Arguments:
        - geoms : GeoSeries of LineString, one per part (repeat a line for several
          parts)
        - start, end : arrays or Series of positions, of the length of geoms
        - normalized : True for positions as fractions of the line length

    Returns:
        - GeoSeries of LineString, with the index and crs of geoms
    """
    if not is_linestring(geoms, multi=False):
        raise ValueError("geoms must contain LineString geometries")
    start = np.asarray(start, dtype="float64")
    end = np.asarray(end, dtype="float64")
    if start.shape != (len(geoms),) or end.shape != (len(geoms),):
        raise ValueError("start and end must have the length of geoms")
    if (start > end).any():
        raise ValueError("start must not be greater than end")

    values = geoms.to_numpy()
    include_z = bool(shapely.has_z(values).all()) if len(values) else False
    coords, line = shapely.get_coordinates(
        values, include_z=include_z, return_index=True
    )
    n = len(values)
    # first vertex of each line, and the vertex after its last one
    first = np.searchsorted(line, np.arange(n))
    stop = np.append(first[1:], len(coords))

    # cumulative 2D distance of the vertices along their line
    step = np.hypot(*np.diff(coords[:, :2], axis=0).T)
    step = np.append(0.0, step)
    step[first] = 0.0
    cum = np.cumsum(step)
    cum -= cum[first][line]
    length = cum[stop - 1]

    if normalized:
        start, end = start * length, end * length
    start = np.clip(start, 0, length)
    end = np.clip(end, 0, length)

    # a monotonic key over all the vertices: the line number, then the distance
    scale = 2 * (length.max() if n else 0) + 1
    key = line * scale + cum
    base = np.arange(n) * scale
    # vertices strictly inside the part: from i0 to i1 (excluded)
    i0 = np.clip(np.searchsorted(key, base + start, side="right"), first, stop)
    i1 = np.clip(np.searchsorted(key, base + end, side="left"), first, stop)
    i1 = np.maximum(i1, i0)

    def interpolate(position, vertex):
        # point at position on the segment from vertex to vertex + 1
        j = np.clip(vertex, first, stop - 2)
        seg = cum[j + 1] - cum[j]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(seg > 0, (position - cum[j]) / seg, 0.0)
        t = np.clip(t, 0, 1)[:, None]
        return coords[j] + t * (coords[j + 1] - coords[j])

    p_start = interpolate(start, i0 - 1)
    p_end = interpolate(end, i1 - 1)

    # each part: its start point, its inner vertices, its end point
    inner = i1 - i0
    count = inner + 2
    offsets = np.append(0, np.cumsum(count))
    out = np.empty((offsets[-1], coords.shape[1]))
    out[offsets[:-1]] = p_start
    out[offsets[1:] - 1] = p_end
    part = np.repeat(np.arange(n), inner)
    rank = np.arange(len(part)) - np.repeat(np.cumsum(inner) - inner, inner)
    out[offsets[:-1][part] + 1 + rank] = coords[i0[part] + rank]

    lines = shapely.linestrings(out, indices=np.repeat(np.arange(n), count))
    return gpd.GeoSeries(lines, index=geoms.index, crs=geoms.crs)
