"""Rays from lines and polygons, to cast with RayCaster."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .linear import _LINESTRING, _MISSING, _MULTILINESTRING

_POLYGONS = [_MISSING, shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON]


def _with_vectors(
    rays: pd.DataFrame, origin: np.ndarray, vector: np.ndarray
) -> pd.DataFrame:
    """rays with the columns of the rays without geometry of RayCaster"""
    return rays.assign(x=origin[:, 0], y=origin[:, 1], dx=vector[:, 0], dy=vector[:, 1])


def _tangents(parts, length, along, reach):
    """Point at each position of each line, and unit tangent over reach on both
    sides of it (zero for a line of zero length)"""
    before, after, foot = (
        shapely.get_coordinates(shapely.line_interpolate_point(parts, at))
        for at in (
            np.maximum(along - reach, 0),
            np.minimum(along + reach, length),
            along,
        )
    )
    tangent = after - before
    norm = np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    unit = np.divide(tangent, norm, out=np.zeros_like(tangent), where=norm > 0)
    return foot, unit


def perpendicular_rays(
    lines: gpd.GeoSeries,
    step: float,
    length,
    start_offset=0.0,
    end_offset=0.0,
    *,
    fit: bool = False,
    tangent: float = 0.002,
    geometry: bool = True,
) -> gpd.GeoDataFrame | pd.DataFrame:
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
    fit : bool, default False
        Shorten step for each line, so that its last ray is at its end.
    tangent : float, default 0.002
        Length of the line, around each ray, that gives its direction, greater than
        0. A longer one smooths the turns.
    geometry : bool, default True
        False for the columns ``x``, ``y``, ``dx`` and ``dy`` used by RayCaster
        (origin and vector of each ray) instead of the geometry, faster.

    Returns
    -------
    geopandas.GeoDataFrame, or pandas.DataFrame without geometry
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
    if not (np.isfinite(tangent) and tangent > 0):
        raise ValueError("tangent must be a finite number greater than 0")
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
    span = np.where(used, span, 0)
    if fit:
        count = np.maximum(np.ceil(span / step - 1e-9), 1) + 1
        apart = span / (count - 1)
    else:
        count = np.floor(span / step + 1e-9) + 1
        apart = np.full(len(values), float(step))
    count = np.where(used, count, 0).astype("int64")
    row = np.repeat(np.arange(len(values)), count)
    rank = np.arange(len(row)) - np.repeat(np.cumsum(count) - count, count)
    position = start[row] + rank * apart[row]

    # part of each position, from the cumulated length of all parts
    at = begin[row] + position
    part = np.clip(np.searchsorted(total, at, side="right") - 1, 0, None)
    last = np.zeros(len(values), dtype="int64")
    np.maximum.at(last, owner, np.arange(len(parts)))
    part = np.minimum(part, last[row])
    # without the rounding of the cumulated lengths in the first part of a line
    along = np.where(total[part] == begin[row], position, at - total[part])
    along = np.clip(along, 0, part_length[part])

    if len(row):
        foot, unit = _tangents(parts[part], part_length[part], along, tangent / 2)
    else:
        foot = unit = np.empty((0, 2))
    normal = np.column_stack([-unit[:, 1], unit[:, 0]]) * size[row][:, None]
    side = np.tile(np.array([1, -1], dtype="int8"), len(row))
    foot = np.repeat(foot, 2, axis=0)
    vector = np.repeat(normal, 2, axis=0) * side[:, None]
    rays = pd.DataFrame(
        {"row": np.repeat(row, 2), "position": np.repeat(position, 2), "side": side}
    )
    if not geometry:
        return _with_vectors(rays, foot, vector)
    return gpd.GeoDataFrame(
        rays,
        geometry=shapely.linestrings(np.stack([foot, foot + vector], axis=1)),
        crs=lines.crs,
    )


def outward_rays(
    polygons: gpd.GeoSeries, step: float, length: float, turn: float = 7.0
) -> pd.DataFrame:
    """Rays leaving the outline of polygons, vectorized.

    Rays are perpendicular to each edge, from its two ends and every step or a bit
    less between them, with a fan of rays at the corners. At a corner turning
    inwards there is no fan, and the rays of its two edges cross each other. The
    holes have no ray.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygon or MultiPolygon geometries in a projected CRS; missing or empty ones
        have no ray.
    step : float
        Largest distance between two rays of an edge, greater than 0.
    length : float
        Length of the rays, greater than 0.
    turn : float, default 7
        Largest angle between two rays of a corner, in degrees, greater than 0.

    Returns
    -------
    pandas.DataFrame
        One row per ray, in the order of the polygons then along their outline,
        counterclockwise: ``row`` (position of the polygon in polygons) and the
        columns used by RayCaster, ``x``, ``y``, ``dx`` and ``dy``.
    """
    if not isinstance(polygons, gpd.GeoSeries):
        raise TypeError("polygons must be a GeoSeries")
    values = np.asarray(polygons.array)
    if not np.isin(shapely.get_type_id(values), _POLYGONS).all():
        raise ValueError("polygons must contain Polygon or MultiPolygon geometries")
    for name, value in (("step", step), ("length", length), ("turn", turn)):
        if not (np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a finite number greater than 0")

    parts, owner = shapely.get_parts(values, return_index=True)
    rings = shapely.get_exterior_ring(parts)
    rings = np.where(shapely.is_ccw(rings), rings, shapely.reverse(rings))
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    # the edges, without the ones of repeated points
    kept = np.flatnonzero((ring[1:] == ring[:-1]) & (xy[1:] != xy[:-1]).any(axis=1))
    corner, edge, ring = xy[kept], xy[kept + 1] - xy[kept], ring[kept]
    # direction leaving each edge, and turn from the edge before
    angle = np.arctan2(-edge[:, 0], edge[:, 1])
    first = np.flatnonzero(np.r_[True, ring[1:] != ring[:-1]][: len(ring)])
    before = np.arange(len(ring)) - 1
    before[first] = np.r_[first[1:], len(ring)][: len(first)] - 1
    turned = (angle - angle[before]) % (2 * np.pi)
    turned[turned >= np.pi] = 0.0

    fan = np.ceil(np.degrees(turned) / turn).astype("int64")
    along = np.ceil(np.hypot(edge[:, 0], edge[:, 1]) / step).astype("int64") + 1
    count = fan + along
    of = np.repeat(np.arange(len(ring)), count)
    rank = np.arange(len(of)) - np.repeat(np.cumsum(count) - count, count)
    turning = rank < fan[of]
    share = np.where(
        turning,
        rank / np.maximum(fan[of], 1),
        (rank - fan[of]) / np.maximum(along[of] - 1, 1),
    )
    origin = corner[of] + np.where(turning, 0.0, share)[:, None] * edge[of]
    way = angle[of] - np.where(turning, turned[of] * (1 - share), 0.0)
    vector = length * np.column_stack([np.cos(way), np.sin(way)])
    return _with_vectors(pd.DataFrame({"row": owner[ring[of]]}), origin, vector)
