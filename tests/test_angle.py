import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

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
    np.testing.assert_allclose(radians.to_numpy(), [0, np.pi / 2, np.pi, -np.pi / 4])
    np.testing.assert_allclose(radian_to_degree(radians).to_numpy(), degrees)


@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
def test_series_keep_their_index_and_backend(dtype):
    angle = pd.Series([0.0, 90.0, None], index=[7, 7, 2], dtype=dtype)
    other = angle + 30
    for result, expected in (
        (bearing(angle, other), [0, np.degrees(np.arctan2(90, 120))]),
        (angle_diff(angle, other), [30, 30]),
        (degree_to_radian(angle), [0, np.pi / 2]),
        (radian_to_degree(degree_to_radian(angle)), [0, 90]),
    ):
        assert isinstance(result, pd.Series)
        assert result.index.equals(angle.index)
        assert str(result.dtype) == dtype
        np.testing.assert_allclose(result.iloc[:2].to_numpy(float), expected)
        assert pd.isna(result.iloc[2])


def test_scalars_give_floats():
    assert bearing(1, 0) == 90
    assert degree_to_radian(180.0) == np.pi
    assert isinstance(radian_to_degree(np.pi), float)


def test_arrays_give_series():
    assert isinstance(bearing([0, 1], [1, 0]), pd.Series)
    assert angle_diff(np.array([10, 10]), 350).tolist() == [20, 20]
