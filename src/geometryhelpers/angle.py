import math

import numpy as np
import pandas as pd
import pyarrow.compute as pc


def bearing(dx, dy):
    """Return numpy array of bearings in degrees based on difference of x and difference
    of y coordinates
    """
    d = np.degrees(np.arctan2(dx, dy))
    return np.where(d < 0, d + 360, d)


def angle_diff(angle1, angle2, symmetric: bool = False):
    """Calculate the absolute difference between two angles in degrees.

    Parameters
    ----------
    angle1 : float or array-like
        First angle(s) in degrees.
    angle2 : float or array-like
        Second angle(s) in degrees.

    Returns
    -------
    float or np.ndarray
        Absolute difference between the two angles in degrees, wrapped to [0, 180].
    """
    _ang = 180 if symmetric else 360
    diff = np.abs(angle1 - angle2) % _ang
    return np.minimum(diff, _ang - diff)


def degree_to_radian(angle: pd.Series):
    """Convert from degrees to radiants with pyarrow compute"""
    const = math.pi / 180.0
    return pc.multiply(angle, const)


def radian_to_degree(angle: pd.Series):
    """Convert from radiants to degrees with pyarrow compute"""
    const = 180.0 / math.pi
    return pc.multiply(angle, const)
