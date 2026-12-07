import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from pyproj import Geod

from .angle import degree_to_radian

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
    dX = pc.subtract(X2, X1)
    dY = pc.subtract(Y2, Y1)
    dZ = pc.subtract(Z2, Z1)

    distance = pc.sqrt(
        pc.add(pc.add(pc.multiply(dX, dX), pc.multiply(dY, dY)), pc.multiply(dZ, dZ))
    )
    return distance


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
