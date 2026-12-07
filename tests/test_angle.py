import numpy as np
import pyarrow as pa

from geometryhelpers import angle_diff, bearing, degree_to_radian, radian_to_degree


def test_bearing_uses_clockwise_degrees_from_north():
    np.testing.assert_allclose(bearing([0, 1, 0, -1], [1, 0, -1, 0]), [0, 90, 180, 270])


def test_angle_diff_wraps_at_360_degrees():
    assert angle_diff(10, 350) == 20


def test_symmetric_angle_diff_wraps_at_180_degrees():
    assert angle_diff(10, 190, symmetric=True) == 0


def test_degree_radian_round_trip():
    degrees = pa.array([0.0, 90.0, 180.0, -45.0])
    radians = degree_to_radian(degrees)
    np.testing.assert_allclose(
        radians.to_numpy(), [0, np.pi / 2, np.pi, -np.pi / 4]
    )
    np.testing.assert_allclose(radian_to_degree(radians).to_numpy(), degrees)
