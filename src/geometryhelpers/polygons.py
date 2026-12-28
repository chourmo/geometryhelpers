import geopandas as gpd
import numpy as np
import pandas as pd
import shapely


def _multipolygons(parts: np.ndarray, index: np.ndarray, size: int) -> np.ndarray:
    """One MultiPolygon per index from polygons sorted by index, None without any"""
    res = np.full(size, None, dtype=object)
    keys, local = np.unique(index, return_inverse=True)
    res[keys] = shapely.multipolygons(parts, indices=local)
    return res


def _like(values: np.ndarray, series: gpd.GeoSeries) -> gpd.GeoSeries:
    return gpd.GeoSeries(values, index=series.index, crs=series.crs, name=series.name)


def clean_polygons(
    polygons: gpd.GeoSeries, min_area: float = 0.0, min_hole: float | None = 0.0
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

    Returns
    -------
    geopandas.GeoSeries
        MultiPolygons, None for a geometry without any part, with the index,
        name and CRS of polygons.
    """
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


def close_slits(polygons: gpd.GeoSeries, width: float) -> gpd.GeoSeries:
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

    Returns
    -------
    geopandas.GeoSeries
        Polygons or MultiPolygons, with the index, name and CRS of polygons.
    """
    if width < 0:
        raise ValueError("width must be positive")
    values = np.asarray(polygons.values)
    for distance in (width / 2, -width / 2):
        values = shapely.buffer(values, distance, join_style="mitre", mitre_limit=2)
    return _like(values, polygons)


def union_by_group(polygons: gpd.GeoSeries, group) -> gpd.GeoSeries:
    """Union of the polygons of each group, vectorized.

    Same result as `GeoDataFrame.dissolve` without a union call per group.
    Points and lines are ignored. Z coordinates are not kept.

    Parameters
    ----------
    polygons : geopandas.GeoSeries
        Polygon or MultiPolygon geometries, missing ones are ignored.
    group : array-like
        Group of each geometry, without missing values.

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
        res[keys] = shapely.buffer(collections, 0)
    return gpd.GeoSeries(res, index=pd.Index(labels), crs=polygons.crs)


def remove_overlaps(
    polygons: gpd.GeoSeries, priority, cores: gpd.GeoSeries | None = None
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
        clipped = shapely.intersection(values, np.asarray(cores.values))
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
    lost = shapely.difference(theirs, mine)
    taken = ~shapely.is_empty(lost)

    res = values.copy()
    others = union_by_group(gpd.GeoSeries(lost[taken]), i[taken])
    rows = others.index.to_numpy()
    res[rows] = shapely.difference(values[rows], np.asarray(others.values))
    return _like(res, polygons)
