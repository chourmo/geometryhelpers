import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .threads import in_threads

# squares of the grid on the side of a larger one, see split_polygons
_SQUARES = 16


def _multipolygons(parts: np.ndarray, index: np.ndarray, size: int) -> np.ndarray:
    """One MultiPolygon per index from polygons sorted by index, None without any"""
    res = np.full(size, None, dtype=object)
    keys, local = np.unique(index, return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


def _like(values: np.ndarray, series: gpd.GeoSeries) -> gpd.GeoSeries:
    return gpd.GeoSeries(values, index=series.index, crs=series.crs, name=series.name)


def clean_polygons(
    polygons: gpd.GeoSeries,
    min_area: float = 0.0,
    min_hole: float | None = 0.0,
    threads: int = 1,
) -> gpd.GeoSeries:
    """Valid MultiPolygons without their small parts and holes, vectorized.

    Geometries are made valid, then their polygons are kept, those of
    collections included: points and lines are dropped. Z coordinates are kept.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Geometries of any type.
    min_area : float, default 0
        Parts with a smaller area are dropped, in the units of the CRS.
    min_hole : float or None, default 0
        Holes with a smaller area are filled, None fills all of them. Parts that
        overlap once their holes are filled are merged.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        MultiPolygons, None for a geometry without any part, with the index,
        name and CRS of polygons.
    """
    if threads != 1:
        return in_threads(clean_polygons, polygons, min_area, min_hole, threads=threads)
    values = shapely.make_valid(np.asarray(polygons.values))
    parts, index = shapely.get_parts(values, return_index=True)
    # collections hold multipolygons
    parts, sub = shapely.get_parts(parts, return_index=True)
    index = index[sub]
    kept = (
        (shapely.get_type_id(parts) == shapely.GeometryType.POLYGON)
        & ~shapely.is_empty(parts)
        & (shapely.area(parts) >= min_area)
    )
    parts, index = parts[kept], index[kept]

    if min_hole is None:
        min_hole = np.inf
    filled = False
    if min_hole > 0 and len(parts):
        # the first ring of a polygon is its outline
        rings, part = shapely.get_rings(parts, return_index=True)
        outline = np.r_[True, part[1:] != part[:-1]]
        big = outline | (shapely.area(shapely.polygons(rings)) >= min_hole)
        filled = not big.all()
        parts = shapely.polygons(rings[big], indices=part[big])
    res = _multipolygons(parts, index, len(polygons))

    if filled:
        # a part inside a filled hole now overlaps the part around it
        wrong = np.flatnonzero(~shapely.is_missing(res) & ~shapely.is_valid(res))
        if len(wrong):
            merged = shapely.make_valid(res[wrong], method="structure")
            parts, index = shapely.get_parts(merged, return_index=True)
            res[wrong] = _multipolygons(parts, index, len(wrong))
    return _like(res, polygons)


def close_slits(
    polygons: gpd.GeoSeries, width: float, threads: int = 1
) -> gpd.GeoSeries:
    """Close the narrow gaps of polygons, such as those left by a union.

    Polygons are grown by half of the width then shrunk back, with mitred
    corners: gaps and holes narrower than width disappear, very sharp corners
    can be cut. Z coordinates are not kept.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygon or MultiPolygon geometries.
    width : float
        Largest width of the gaps to close, in the units of the CRS.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index, name and CRS of polygons.
    """
    if width < 0:
        raise ValueError("width must be positive")
    if threads != 1:
        return in_threads(close_slits, polygons, width, threads=threads)
    values = np.asarray(polygons.values)
    for distance in (width / 2, -width / 2):
        values = shapely.buffer(values, distance, join_style="mitre", mitre_limit=2)
    return _like(values, polygons)


def remove_spikes(
    polygons: gpd.GeoSeries,
    width: float,
    kept: gpd.GeoSeries | None = None,
    min_area: float | None = None,
    threads: int = 1,
) -> gpd.GeoSeries:
    """Polygons without their parts narrower than a width, such as spikes.

    The narrow parts are those that a shrink and grow of half of the width, with
    mitred corners, does not give back. Only they are cut from the polygons: the
    rest keeps its outline. A narrow passage is cut too, which splits a polygon
    in two, and a polygon narrower than width becomes empty. Z coordinates are
    not kept.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygon or MultiPolygon geometries, missing ones stay missing. Invalid
        ones are made valid.
    width : float
        Parts narrower than this are removed, in the units of the CRS.
    kept : geopandas.GeoSeries, optional
        Polygons whose area is never removed, such as roads narrower than width,
        in any number and order.
    min_area : float, optional
        Smallest narrow part removed, so that the sharp corners stay as they are.
        A quarter of the square of width by default.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index, name and CRS of polygons. A
        polygon without narrow part is returned as it is.
    """
    if width < 0:
        raise ValueError("width must be positive")
    if min_area is None:
        min_area = width**2 / 4
    values = shapely.make_valid(np.asarray(polygons.values))
    options = {"join_style": "mitre", "mitre_limit": 2}
    # growing back exactly: a spike is cut at its base, and min_area leaves aside the
    # slivers of the computation along the outlines
    wide = in_threads(shapely.buffer, values, -width / 2, threads=threads, **options)
    wide = in_threads(shapely.buffer, wide, width / 2, threads=threads, **options)
    thin = in_threads(shapely.difference, values, wide, threads=threads)
    if kept is not None:
        thin = remove_polygons(
            gpd.GeoSeries(thin), gpd.GeoSeries(kept.values), threads=threads
        ).to_numpy()
    parts, index = shapely.get_parts(thin, return_index=True)
    narrow = (shapely.area(parts) > min_area) & (
        shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    )
    res = np.asarray(polygons.values).copy()
    rows, local = np.unique(index[narrow], return_inverse=True)
    if len(rows):
        spikes = union_by_group(gpd.GeoSeries(parts[narrow]), local).to_numpy()
        res[rows] = shapely.difference(values[rows], spikes)
    return _like(res, polygons)


def side_buffers(lines: gpd.GeoSeries, left, right) -> gpd.GeoSeries:
    """Polygon around each line, with its own width on each side, vectorized.

    The ends are flat and the corners are mitred.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineString geometries in a projected CRS, missing ones stay missing.
    left, right : float, pandas.Series or array-like
        Width on each side, following the direction of the line: one value or one per
        line, by position, 0 or more.

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index, name and CRS of lines. Empty
        without width.
    """
    # two ends apart by a rounding error make an invalid side
    values = shapely.transform(np.asarray(lines.array), lambda x: x.round(6))
    sides = []
    for name, width, sign in (("left", left, 1), ("right", right, -1)):
        width = np.broadcast_to(np.asarray(width, dtype="float64"), len(values))
        if not (width >= 0).all():
            raise ValueError(f"{name} must be 0 or more, without missing value")
        options = {"single_sided": True, "join_style": "mitre", "mitre_limit": 2}
        side = shapely.buffer(values, sign * width, **options)
        # a width of 0 is a buffer on both sides for GEOS
        side[(width == 0) & ~shapely.is_missing(values)] = shapely.Polygon()
        sides.append(side)
    return _like(shapely.union(*sides), lines)


def touching_parts(
    polygons: gpd.GeoSeries, others: gpd.GeoSeries, distance: float = 0.0
) -> gpd.GeoSeries:
    """Polygons without their parts away from the geometry of the same row, vectorized.

    For example the polygons of streets, without what an obstacle cuts from them.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygons, MultiPolygons or collections, whose lines and points are dropped.
        Invalid ones are made valid, missing ones stay missing.
    others : geopandas.GeoSeries
        Geometries of any type, of the same length (rows by position).
    distance : float, default 0
        The parts at this distance or closer are kept.

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index, name and CRS of polygons. Missing
        when no part is kept.
    """
    if len(polygons) != len(others):
        raise ValueError("polygons and others must have the same length")
    values = shapely.make_valid(np.asarray(polygons.array))
    parts, row = shapely.get_parts(values, return_index=True)
    # the MultiPolygons inside a collection
    parts, inner = shapely.get_parts(parts, return_index=True)
    row = row[inner]
    kept = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    kept &= shapely.dwithin(parts, np.asarray(others.array)[row], distance)
    return _like(_multipolygons(parts[kept], row[kept], len(values)), polygons)


def nearest_parts(
    polygons: gpd.GeoSeries, lines: gpd.GeoSeries, polygon, spacing: float = 5.0
) -> gpd.GeoSeries:
    """Share polygons between lines: each one gets the part of its polygon that is
    nearer to it than to the other lines, vectorized.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Valid Polygon or MultiPolygon geometries, with a unique index.
    lines : geopandas.GeoSeries
        Geometries of any type but missing or empty, in the same CRS.
    polygon : array-like
        Index label of the polygon shared by each line.
    spacing : float, default 5
        Largest distance between two vertices of the lines, which get more if needed:
        the limit between two lines is only exact between their vertices.

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index of lines and the CRS of polygons,
        missing for a line without any part. Without what touches no line, the parts
        of a polygon cover it without overlaps.
    """
    if not spacing > 0:
        raise ValueError("spacing must be greater than 0")
    row = polygons.index.get_indexer(pd.Index(polygon))
    if len(row) != len(lines) or (row < 0).any():
        raise ValueError("polygon must have a label of polygons for each line")
    shapes = shapely.segmentize(np.asarray(lines.array), spacing)
    xy, line = shapely.get_coordinates(shapes, return_index=True)
    points = pd.DataFrame({"row": row[line], "x": xy[:, 0], "y": xy[:, 1]})
    # a point shared by lines goes to the first one
    points = points.assign(line=line).drop_duplicates(["row", "x", "y"])
    points = points.sort_values("row", kind="stable")
    keys, first, code = np.unique(points["row"], return_index=True, return_inverse=True)
    count = np.diff(np.r_[first, len(points)])
    sites = shapely.points(points[["x", "y"]].to_numpy())
    shapes = np.asarray(polygons.array)[keys]
    cells = np.full(len(points), None, dtype=object)
    # a lone point gets all of its polygon
    lone = count[code] == 1
    cells[lone] = shapes[code[lone]]
    if not lone.all():
        groups = np.unique(code[~lone], return_inverse=True)[1]
        several = count > 1
        found = shapely.voronoi_polygons(
            shapely.multipoints(sites[~lone], indices=groups),
            extend_to=shapely.envelope(shapes[several]),
            ordered=True,
        )
        cells[~lone] = shapely.get_parts(found)
        cells[~lone] = shapely.intersection(cells[~lone], shapes[code[~lone]])
    parts = union_by_group(gpd.GeoSeries(cells), points["line"].to_numpy())
    res = np.full(len(lines), None, dtype=object)
    res[parts.index.to_numpy()] = parts.to_numpy()
    res[shapely.is_empty(res)] = None
    return gpd.GeoSeries(res, index=lines.index, crs=polygons.crs)


def union_by_group(polygons: gpd.GeoSeries, group, threads: int = 1) -> gpd.GeoSeries:
    """Union of the polygons of each group, vectorized.

    Same result as `GeoDataFrame.dissolve` without a union call per group.
    Points and lines are ignored. Z coordinates are not kept.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygon or MultiPolygon geometries, missing ones are ignored.
    group : array-like
        Group of each geometry, without missing values.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        One Polygon or MultiPolygon per group, None for a group with only
        missing geometries, indexed by the sorted groups, with the CRS of
        polygons.
    """
    group = np.asarray(group)
    if group.shape != (len(polygons),):
        raise ValueError("group must have the length of polygons")
    codes, labels = pd.factorize(group, sort=True)
    if (codes < 0).any():
        raise ValueError("group must not contain missing values")
    values = np.asarray(polygons.values)
    res = np.full(len(labels), None, dtype=object)
    rows = np.flatnonzero(~shapely.is_missing(values))
    if len(rows):
        rows = rows[np.argsort(codes[rows], kind="stable")]
        keys, local = np.unique(codes[rows], return_inverse=True)
        collections = shapely.geometrycollections(values[rows], indices=local)
        # a null buffer of a collection is the union of its polygons
        res[keys] = in_threads(shapely.buffer, collections, 0, threads=threads)
    return gpd.GeoSeries(res, index=pd.Index(labels), crs=polygons.crs)


def split_polygons(
    polygons: gpd.GeoSeries, size: float, min_points: int = 0, threads: int = 1
) -> gpd.GeoSeries:
    """Cut the wide polygons along a grid, vectorized.

    A polygon of a land cover may spread over a whole city, with a million points and
    thousands of holes. All of it is read and tested each time a small area is needed,
    and checking its validity takes seconds. Its pieces are as many rows with a small
    bounding box, for the spatial indexes and the ``bbox`` of GeoParquet files.

    The grid starts at the origin of the CRS: polygons that touch are cut at the same
    places. The pieces of a polygon cover it without overlap, but they are not the
    polygon any more: group them by their index to count polygons or to measure their
    area, their perimeter or their compactness. ``union_by_group`` puts them together.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Valid Polygon or MultiPolygon geometries, in a projected CRS.
    size : float
        Side of the squares of the grid, in the units of the CRS. The polygons whose
        bounding box is not wider nor higher are not changed.
    min_points : int, default 0
        Polygons with fewer points are not changed: cutting them saves nothing.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        Pieces in the order of polygons, with the index label of their polygon,
        repeated, and the name and CRS of polygons. A piece is a Polygon: a square
        where a polygon has several parts gives several of them. Missing, empty and
        unchanged geometries are kept.

    Examples
    --------
    >>> pieces = split_polygons(cover.geometry, 1000, min_points=1000)
    >>> cover = cover.drop(columns="geometry").join(pieces)
    """
    if not size > 0:
        raise ValueError(f"size must be positive, not {size}")
    values = np.asarray(polygons.values)
    polygon = [shapely.GeometryType.POLYGON, shapely.GeometryType.MULTIPOLYGON]
    known = ~shapely.is_missing(values)
    if not np.isin(shapely.get_type_id(values[known]), polygon).all():
        raise ValueError("polygons must only contain Polygon and MultiPolygon")

    def wide(shapes, side):
        x0, y0, x1, y1 = shapely.bounds(shapes).T
        return np.fmax(x1 - x0, y1 - y0) > side

    cut = wide(values, size) & (shapely.get_num_coordinates(values) >= min_points)
    rows = np.flatnonzero(cut)
    shapes = values[rows]
    done, owners = [values[~cut]], [np.flatnonzero(~cut)]
    # large squares first, if a polygon is on many small ones: each square is cut from
    # a piece, not from the whole polygon
    bounds = shapely.bounds(shapes)
    widest = (bounds[:, 2:] - bounds[:, :2]).max(initial=size)
    levels = int(np.ceil(np.log(widest / size) / np.log(_SQUARES)))
    for level in range(max(levels - 1, 0), -1, -1):
        side = size * _SQUARES**level
        shapes, index = _cut(shapes, side, threads)
        rows = rows[index]
        # small enough, though it may be on several squares
        ready = ~wide(shapes, size)
        done.append(shapes[ready])
        owners.append(rows[ready])
        shapes, rows = shapes[~ready], rows[~ready]
    done.append(shapes)
    owners.append(rows)
    shapes, rows = np.concatenate(done), np.concatenate(owners)
    order = np.argsort(rows, kind="stable")
    return gpd.GeoSeries(
        shapes[order],
        index=polygons.index[rows[order]],
        crs=polygons.crs,
        name=polygons.name,
    )


def _cut(shapes: np.ndarray, side: float, threads: int):
    """Polygons of shapes in each square of a grid, and their position in shapes"""
    if not len(shapes):
        return shapes, np.array([], dtype=int)
    bounds = shapely.bounds(shapes)
    low = np.floor(bounds[:, :2] / side).astype(int)
    count = np.maximum(np.ceil(bounds[:, 2:] / side).astype(int) - low, 1)
    size = count.prod(axis=1)
    index = np.repeat(np.arange(len(shapes)), size)
    rank = np.arange(len(index)) - np.repeat(np.cumsum(size) - size, size)
    x = (low[index, 0] + rank % count[index, 0]) * side
    y = (low[index, 1] + rank // count[index, 0]) * side
    squares = shapely.box(x, y, x + side, y + side)
    parts, square = shapely.get_parts(
        in_threads(shapely.intersection, shapes[index], squares, threads=threads),
        return_index=True,
    )
    # lines and points where a polygon only touches the square, alone or in a collection
    parts, part = shapely.get_parts(parts, return_index=True)
    kept = shapely.get_type_id(parts) == shapely.GeometryType.POLYGON
    kept &= ~shapely.is_empty(parts)
    return parts[kept], index[square[part[kept]]]


def remove_overlaps(
    polygons: gpd.GeoSeries,
    priority,
    cores: gpd.GeoSeries | None = None,
    threads: int = 1,
) -> gpd.GeoSeries:
    """Cut polygons so that none overlaps another, the highest priority winning.

    Every point of the union of the polygons is left to exactly one of them.
    A polygon first keeps its core, the part of it that has to stay with it: the
    other polygons only take what is outside, unless their own core is there too
    and their priority is higher.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Valid Polygon or MultiPolygon geometries, missing ones are kept missing.
    priority : array-like
        Priority of each polygon, the highest one gets a shared area. Of two
        equal priorities, the later row wins.
    cores : geopandas.GeoSeries, optional
        Core of each polygon, by position, clipped to the polygon. None, or a
        missing geometry, for no core.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        Geometries with the index, name and CRS of polygons, unchanged if
        nothing is taken from them, empty if everything is.
    """
    values = np.asarray(polygons.values)
    priority = np.asarray(priority)
    if priority.shape != (len(values),):
        raise ValueError("priority must have the length of polygons")
    if pd.isna(priority).any():
        raise ValueError("priority must not contain missing values")
    kept = np.full(len(values), shapely.Polygon(), dtype=object)
    if cores is not None:
        if len(cores) != len(values):
            raise ValueError("cores must have the length of polygons")
        clipped = in_threads(
            shapely.intersection, values, np.asarray(cores.values), threads=threads
        )
        known = ~shapely.is_missing(clipped)
        kept[known] = clipped[known]

    rank = np.empty(len(values), dtype=int)
    rank[np.argsort(priority, kind="stable")] = np.arange(len(values))
    i, j = shapely.STRtree(values).query(values, predicate="intersects")
    i, j = i[i != j], j[i != j]

    # what i loses to j: all of j if it wins, else its core only, without the
    # core of i, which j takes only when it wins
    wins = rank[j] > rank[i]
    theirs = np.where(wins, values[j], kept[j])
    mine = kept[i].copy()
    mine[wins] = shapely.difference(kept[i[wins]], kept[j[wins]])
    lost = in_threads(shapely.difference, theirs, mine, threads=threads)
    taken = ~shapely.is_empty(lost)

    res = values.copy()
    others = union_by_group(gpd.GeoSeries(lost[taken]), i[taken], threads)
    rows = others.index.to_numpy()
    res[rows] = in_threads(
        shapely.difference, values[rows], np.asarray(others.values), threads=threads
    )
    return _like(res, polygons)


def remove_polygons(
    geometries: gpd.GeoSeries,
    polygons: gpd.GeoSeries,
    pairs: pd.DataFrame | None = None,
    threads: int = 1,
) -> gpd.GeoSeries:
    """Geometries without what polygons cover, vectorized.

    Same result as a difference with the union of all the polygons, much faster:
    each geometry is only compared with the ones it touches.

    Parameters
    ----------
    geometries : geopandas.GeoSeries
        Valid geometries of any type but collections, missing ones are kept missing.
    polygons : geopandas.GeoSeries
        Valid Polygon or MultiPolygon geometries, missing ones are ignored.
    pairs : pandas.DataFrame, optional
        What to remove: columns ``row`` and ``polygon``, positions in
        geometries and polygons. By default all the polygons that touch a geometry.
    threads : int, default 1
        Number of threads, 0 for one by processor. Keep 1 when the caller already
        runs in threads.

    Returns
    -------
    geopandas.GeoSeries
        Geometries with the index, name and CRS of geometries, unchanged if they
        touch no polygon, empty if they are covered.
    """
    if geometries.crs and polygons.crs and geometries.crs != polygons.crs:
        raise ValueError("geometries and polygons must have the same CRS")
    values, others = np.asarray(geometries.values), np.asarray(polygons.values)
    if pairs is None:
        i, j = shapely.STRtree(others).query(values, predicate="intersects")
    else:
        i, j = (pairs[name].to_numpy("int64") for name in ("row", "polygon"))
    taken = union_by_group(gpd.GeoSeries(others[j]), i, threads).dropna()
    rows = taken.index.to_numpy("int64")
    res = values.copy()
    if len(rows):
        res[rows] = in_threads(
            shapely.difference, values[rows], np.asarray(taken.values), threads=threads
        )
    return _like(res, geometries)
