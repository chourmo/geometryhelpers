"""Rays cast on obstacles, vectorized."""

import os
from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from ._labels import take_labels
from .linear import _linestring_array

_POLYGONS = [shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON]
_LINEAR = [
    shapely.GeometryType.LINESTRING,
    shapely.GeometryType.LINEARRING,
    shapely.GeometryType.MULTILINESTRING,
    *_POLYGONS,
]
_COLLECTION = shapely.GeometryType.GEOMETRYCOLLECTION
# distance under which a ray touches a segment
_TOLERANCE = 1e-8
# larger one, of the test done first
_SLACK = 1e-6
# rays cast at once, to bound the memory
_CHUNK = 50_000
_VECTORS = ["x", "y", "dx", "dy"]


def _cross(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


class RayCaster:
    """Obstacles prepared once, on which rays are cast as many times as needed.

    The segments of the obstacles are indexed when the object is built. A ray is
    only compared with the segments whose bounding box meets its own, then with
    those that have an end on each side of it. The object is not changed by a
    cast: threads may share it.

    Parameters
    ----------
    obstacles : geopandas.GeoSeries
        Geometries of any type, in a projected CRS; missing or empty ones are
        ignored.
    threads : int, default 1
        Number of threads of a cast, 0 for one by processor. Keep 1 when the casts
        are already made in threads.

    Examples
    --------
    >>> caster = RayCaster(buildings.geometry)
    >>> rays = perpendicular_rays(streets.geometry, step=5, length=30)
    >>> caster.first(rays.geometry)
    >>> caster.crossings(rays.geometry)
    """

    def __init__(self, obstacles: gpd.GeoSeries, threads: int = 1):
        if not isinstance(obstacles, gpd.GeoSeries):
            raise TypeError("obstacles must be a GeoSeries")
        if threads < 0:
            raise ValueError("threads must not be negative")
        self.obstacles = obstacles
        self.threads = threads or os.cpu_count() or 1

        shapes = np.asarray(obstacles.array)
        empty = shapely.is_missing(shapes) | shapely.is_empty(shapes)
        self._kept = np.flatnonzero(~empty)
        shapes = shapes[self._kept]
        invalid = ~shapely.is_valid(shapes)
        if invalid.any():
            shapes[invalid] = shapely.make_valid(shapes[invalid])
        self._shapes = shapes
        types = shapely.get_type_id(shapes)

        # lines and outlines of the polygons by segment, other shapes with GEOS
        linear = np.isin(types, _LINEAR)
        outlines = shapes[linear]
        polygon = np.isin(types[linear], _POLYGONS)
        outlines[polygon] = shapely.boundary(outlines[polygon])
        parts, owner = shapely.get_parts(outlines, return_index=True)
        xy, part = shapely.get_coordinates(parts, return_index=True)
        same = np.flatnonzero(part[1:] == part[:-1])
        self._start, end = xy[same], xy[same + 1]
        self._edge = end - self._start
        self._owner = np.flatnonzero(linear)[owner[part[same]]]
        self._segments = shapely.STRtree(
            shapely.linestrings(np.stack([self._start, end], axis=1))
        )
        self._others = np.flatnonzero(~linear)
        self._other_tree = shapely.STRtree(shapes[self._others])
        # what may hold the origin of a ray
        self._solid = np.flatnonzero(np.isin(types, [*_POLYGONS, _COLLECTION]))
        self._solid_tree = shapely.STRtree(shapes[self._solid])

    def __repr__(self) -> str:
        return (
            f"<RayCaster: {len(self)} obstacles, {len(self._start)} segments, "
            f"crs={self.crs.to_string() if self.crs else None}>"
        )

    def __len__(self) -> int:
        """Number of obstacles, without the missing and empty ones"""
        return len(self._shapes)

    @property
    def crs(self):
        """CRS of the obstacles"""
        return self.obstacles.crs

    def first(self, rays: gpd.GeoSeries | pd.DataFrame) -> pd.DataFrame:
        """Distance from the start of each ray to the first obstacle it touches.

        Parameters
        ----------
        rays : geopandas.GeoSeries or pandas.DataFrame
            LineString geometries, from their origin outwards, in the CRS of the
            obstacles; or the columns ``x`` and ``y`` of the origins and ``dx`` and
            ``dy`` of the vectors to the ends of the rays, faster. A missing
            geometry or value is a ray that touches nothing.

        Returns
        -------
        pandas.DataFrame
            With the index of rays: ``distance`` (along the ray, NaN when nothing
            is touched), ``obstacle`` (index label of the touched obstacle, NA
            without one, Arrow-backed) and ``covered``, the rays starting inside a
            polygon (a building over the street), which is ignored for them.
        """
        chunks = self._cast(rays, self._first)
        distance, obstacle, covered = (
            np.concatenate(x) for x in zip(*chunks, strict=True)
        )
        return pd.DataFrame(
            {
                "distance": distance,
                "obstacle": take_labels(self.obstacles.index, obstacle, rays.index),
                "covered": covered,
            },
            index=rays.index,
        )

    def crossings(self, rays: gpd.GeoSeries | pd.DataFrame) -> pd.DataFrame:
        """All the points where the rays touch the obstacles.

        Parameters
        ----------
        rays : geopandas.GeoSeries or pandas.DataFrame
            See first.

        Returns
        -------
        pandas.DataFrame
            One row by point, in the order of the rays then of the distances:
            ``ray`` (row number in rays), ``obstacle`` (index label, Arrow-backed)
            and ``distance``. A polygon is touched where its outline is, also from
            the inside. A part of an obstacle lying along the ray is only counted
            at its first point.
        """
        chunks = self._cast(rays, self._all)
        ray, hit, distance = (np.concatenate(x) for x in zip(*chunks, strict=True))
        index = pd.RangeIndex(len(ray))
        return pd.DataFrame(
            {
                "ray": ray,
                "obstacle": take_labels(self.obstacles.index, self._kept[hit], index),
                "distance": distance,
            }
        )

    # ----------------------------------------------------------------------------------

    def _cast(self, rays, function) -> list:
        """function on each chunk of rays: number of the first one, origins, vectors
        and geometries of the bent ones, None without any"""
        lines = None
        if isinstance(rays, gpd.GeoSeries):
            values = _linestring_array(rays, "rays")
            if rays.crs is not None and self.crs is not None and rays.crs != self.crs:
                raise ValueError("rays and obstacles must have the same CRS")
            count = shapely.get_num_coordinates(values)
            origin, end = np.full((2, len(values), 2), np.nan)
            used = np.flatnonzero(count)
            xy = shapely.get_coordinates(values)
            last = np.cumsum(count[used])
            origin[used], end[used] = xy[last - count[used]], xy[last - 1]
            # a ray of length zero has no direction
            other = count > 2
            other[used] |= (origin[used] == end[used]).all(axis=1)
            if other.any():
                lines = np.where(other, values, None)
            vector = end - origin
        elif isinstance(rays, pd.DataFrame):
            missing = [x for x in _VECTORS if x not in rays]
            if missing:
                raise ValueError(f"rays has no column {', '.join(missing)}")
            table = np.array(rays[_VECTORS].to_numpy(dtype="float64", na_value=np.nan))
            table[~np.isfinite(table).all(axis=1)] = np.nan
            origin, vector = table[:, :2], table[:, 2:]
        else:
            raise TypeError("rays must be a GeoSeries or a DataFrame")

        def chunk(start):
            part = slice(start, start + _CHUNK)
            bent = None if lines is None else lines[part]
            return function(start, origin[part], vector[part], bent)

        starts = range(0, max(len(origin), 1), _CHUNK)
        if self.threads == 1 or len(starts) == 1:
            return [chunk(x) for x in starts]
        with ThreadPoolExecutor(self.threads) as pool:
            return list(pool.map(chunk, starts))

    def _touched(self, origin, vector, lines):
        """(ray, shape, distance) of all the contacts of a chunk"""
        reach = np.hypot(*vector.T)
        straight = reach > 0
        if lines is not None:
            straight &= shapely.is_missing(lines)
        rows = np.flatnonzero(straight)
        rays = shapely.linestrings(
            np.stack([origin[rows], origin[rows] + vector[rows]], axis=1)
        )
        found = [self._straight(rows, rays, origin, vector, reach)]
        others = []
        if len(self._others):
            i, j = self._other_tree.query(rays, predicate="intersects")
            others.append((rows[i], rays[i], self._others[j]))
        if lines is not None:
            rows = np.flatnonzero(~shapely.is_missing(lines))
            # few of them: no tree is kept
            tree = shapely.STRtree(self._shapes)
            i, j = tree.query(lines[rows], predicate="intersects")
            others.append((rows[i], lines[rows[i]], j))
        for ray, line, hit in others:
            touched = shapely.intersection(line, self._shapes[hit])
            distance = shapely.distance(shapely.points(origin[ray]), touched)
            found.append((ray, hit, distance))
        return tuple(np.concatenate(x) for x in zip(*found, strict=True))

    def _straight(self, rows, rays, origin, vector, reach):
        """Contacts of the two-point rays with the lines and outlines, computed
        segment by segment"""
        ray, segment = self._segments.query(rays)
        ray = rows[ray]
        a, e = self._start[segment], self._edge[segment]
        q = a - origin[ray]
        # most pairs only have boxes in common: keep the segments with an end on
        # each side of the line of the ray, before the full computation
        unit = vector[ray] / reach[ray][:, None]
        left = _cross(unit, q)
        right = left + _cross(unit, e)
        near = np.minimum(left, right) <= _SLACK
        near &= np.maximum(left, right) >= -_SLACK
        ray, segment, e, q = ray[near], segment[near], e[near], q[near]

        d = vector[ray]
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
        return ray[kept], self._owner[segment[kept]], distance

    def _inside(self, origin):
        """(ray, shape) of the origins strictly inside polygons"""
        rows = np.flatnonzero(~np.isnan(origin[:, 0]))
        points = shapely.points(origin[rows])
        near = np.unique(self._solid_tree.query(points)[1])
        # the points are the ones indexed: the polygons are prepared by the query,
        # much faster, without changing geometries that other threads read
        solid = self._solid[near]
        i, j = shapely.STRtree(points).query(self._shapes[solid], predicate="contains")
        return rows[j], solid[i]

    def _first(self, start, origin, vector, lines):
        """Distance, obstacle (-1 without one) and covered flag of each ray"""
        distance = np.full(len(origin), np.nan)
        obstacle = np.full(len(origin), -1)
        covered = np.zeros(len(origin), dtype=bool)
        if not len(self) or not len(origin):
            return distance, obstacle, covered
        ray, hit, length = self._touched(origin, vector, lines)
        inside_ray, inside_hit = self._inside(origin)
        covered[inside_ray] = True
        size = len(self)
        keep = ~np.isin(ray * size + hit, inside_ray * size + inside_hit)
        ray, hit, length = ray[keep], hit[keep], length[keep]
        order = np.lexsort((hit, np.round(length, 8), ray))
        row, first = np.unique(ray[order], return_index=True)
        distance[row] = length[order[first]]
        obstacle[row] = self._kept[hit[order[first]]]
        return distance, obstacle, covered

    def _all(self, start, origin, vector, lines):
        """Row number, shape and distance of the contacts, each one once"""
        if not len(self) or not len(origin):
            none = np.empty(0, dtype="int64")
            return none, none, np.empty(0)
        ray, hit, length = self._touched(origin, vector, lines)
        # two segments of an obstacle are touched at their common point
        order = np.lexsort((length, hit, ray))
        ray, hit, length = ray[order], hit[order], length[order]
        new = np.ones(len(ray), dtype=bool)
        new[1:] = (np.diff(ray) != 0) | (np.diff(hit) != 0) | (np.diff(length) > _SLACK)
        ray, hit, length = ray[new], hit[new], length[new]
        order = np.lexsort((hit, length, ray))
        return ray[order] + start, hit[order], length[order]


def ray_distances(rays: gpd.GeoSeries, obstacles: gpd.GeoSeries) -> pd.DataFrame:
    """Distance from the start of each ray to the first obstacle it touches,
    vectorized.

    To cast rays several times on the same obstacles, use RayCaster.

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
    if not isinstance(rays, gpd.GeoSeries):
        raise TypeError("rays must be a GeoSeries")
    return RayCaster(obstacles).first(rays)
