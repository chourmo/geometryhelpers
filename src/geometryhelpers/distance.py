import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pyproj import Geod

from .angle import _arrow, _like, degree_to_radian

EARTH_RADIUS = 6378137.0  # in meters
EARTH_FLATTENING = 1 / 298.257223563  # WGS-84 flattening factor
WGS84 = Geod(ellps="WGS84")


def _bowring_inverse(lat, lon):
    """Bowring's method for geodetic to geocentric coordinates conversion"""

    e2 = 2.0 * EARTH_FLATTENING - EARTH_FLATTENING * EARTH_FLATTENING
    one_minus_e2 = 1.0 - e2

    lat_array = (
        lat
        if isinstance(lat, (pa.Array, pa.ChunkedArray))
        else pa.array(lat, from_pandas=True)
    )
    lon_array = (
        lon
        if isinstance(lon, (pa.Array, pa.ChunkedArray))
        else pa.array(lon, from_pandas=True)
    )

    lat_rad = degree_to_radian(lat_array)
    lon_rad = degree_to_radian(lon_array)

    sin_lat = pc.sin(lat_rad)
    cos_lat = pc.cos(lat_rad)
    sin_lon = pc.sin(lon_rad)
    cos_lon = pc.cos(lon_rad)

    sin_lat_sq = pc.multiply(sin_lat, sin_lat)
    denom = pc.sqrt(pc.subtract(1.0, pc.multiply(e2, sin_lat_sq)))
    N = pc.divide(EARTH_RADIUS, denom)

    N_cos_lat = pc.multiply(N, cos_lat)

    X = pc.multiply(N_cos_lat, cos_lon)
    Y = pc.multiply(N_cos_lat, sin_lon)
    Z = pc.multiply(pc.multiply(N, one_minus_e2), sin_lat)

    return X, Y, Z


def pythagore_distance(X1, Y1, Z1, X2, Y2, Z2):
    """Distance in 3D between two points, or pairs of points, with pyarrow compute.

    Parameters
    ----------
    X1, Y1, Z1, X2, Y2, Z2 : float, pandas.Series or array-like
        Coordinates of the first and second points; Series must share their index.

    Returns
    -------
    float, pandas.Series or pyarrow.Array
        A float for scalars, a pyarrow array for pyarrow arrays, else a Series
        with the index of the Series inputs, Arrow-backed if one of them is.
    """
    inputs = (X1, Y1, Z1, X2, Y2, Z2)
    series = [v for v in inputs if isinstance(v, pd.Series)]
    if any(not v.index.equals(series[0].index) for v in series[1:]):
        raise ValueError("the Series must have the same index")
    x1, y1, z1, x2, y2, z2 = (_arrow(v) for v in inputs)
    dX = pc.subtract(x2, x1)
    dY = pc.subtract(y2, y1)
    dZ = pc.subtract(z2, z1)

    distance = pc.sqrt(
        pc.add(pc.add(pc.multiply(dX, dX), pc.multiply(dY, dY)), pc.multiply(dZ, dZ))
    )
    return _like(distance, *inputs)


def geographic_distance(lat1, lon1, lat2, lon2):
    """Compute WGS84 geodesic distance in metres between coordinate pairs."""
    arrays = np.broadcast_arrays(
        np.asarray(lat1, dtype=float),
        np.asarray(lon1, dtype=float),
        np.asarray(lat2, dtype=float),
        np.asarray(lon2, dtype=float),
    )
    _, _, distance = WGS84.inv(arrays[1], arrays[0], arrays[3], arrays[2])

    index = lat1.index if isinstance(lat1, pd.Series) else None
    return pd.Series(np.asarray(distance), index=index)


def nearest_points(points, targets, max_distance: float | None = None) -> pd.DataFrame:
    """Nearest target point of each point, in 2D, with a k-d tree on the
    coordinates (no geometry is created).

    Parameters
    ----------
    points, targets : geopandas.GeoSeries
        Point geometries, in the same projected CRS; missing or empty points get
        NA, missing or empty targets are ignored.
    max_distance : float, optional
        Maximum distance, points without a target within it get NA; no maximum
        if None.

    Returns
    -------
    pandas.DataFrame
        ``target`` (index label of the nearest target, NA without one) and
        ``distance``, with the index of points. On equal distances, one of the
        nearest targets.

    Raises
    ------
    TypeError
        If points or targets is not a GeoSeries.
    ValueError
        If they contain other geometries than points, or have different CRS.
    """
    import geopandas as gpd
    import shapely
    from scipy.spatial import cKDTree

    valid = {}
    for name, s in (("points", points), ("targets", targets)):
        if not isinstance(s, gpd.GeoSeries):
            raise TypeError(f"{name} must be a GeoSeries")
        geoms = s.to_numpy()
        types = shapely.get_type_id(geoms)
        if not np.isin(types, [-1, 0]).all():
            raise ValueError(f"{name} must contain Point geometries")
        valid[name] = (types == 0) & ~shapely.is_empty(geoms)
    if points.crs is not None and targets.crs is not None and points.crs != targets.crs:
        raise ValueError("points and targets must have the same CRS")
    target = np.full(len(points), None, dtype=object)
    distance = np.full(len(points), np.nan)
    tv, pv = np.flatnonzero(valid["targets"]), np.flatnonzero(valid["points"])
    if len(tv) and len(pv):
        tree = cKDTree(shapely.get_coordinates(targets.to_numpy()[tv]))
        dist, pos = tree.query(
            shapely.get_coordinates(points.to_numpy()[pv]),
            distance_upper_bound=np.inf if max_distance is None else max_distance,
        )
        found = np.isfinite(dist)
        labels = targets.index.to_numpy()[tv]
        target[pv[found]] = labels[pos[found]]
        distance[pv[found]] = dist[found]
    return pd.DataFrame(
        {
            "target": pd.Series(target, index=points.index, dtype=object),
            "distance": distance,
        },
        index=points.index,
    )
