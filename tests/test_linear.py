import geopandas as gpd
import numpy as np
from shapely.geometry import LineString

from geometryhelpers import linear_positions


def test_linear_positions_are_computed_per_group_when_rows_are_interleaved(
    grouped_lines,
):
    result = linear_positions(grouped_lines, "group")

    np.testing.assert_allclose(result["_from"], [0.0, 0.0, 1 / 3])
    np.testing.assert_allclose(result["_to"], [1 / 3, 1.0, 1.0])


def test_linear_positions_keep_fast_path_for_sorted_groups(projected_crs):
    lines = gpd.GeoDataFrame(
        {
            "route": ["a", "a", "b"],
            "geometry": [
                LineString([(0, 0), (2, 0)]),
                LineString([(0, 0), (4, 0)]),
                LineString([(0, 0), (1, 0)]),
            ],
        },
        crs=projected_crs,
    )

    result = linear_positions(lines, "route")

    np.testing.assert_allclose(result["_from"], [0.0, 1 / 3, 0.0])
    np.testing.assert_allclose(result["_to"], [1 / 3, 1.0, 1.0])


def test_linear_positions_can_use_a_length_column(projected_crs):
    lines = gpd.GeoDataFrame(
        {
            "route": ["r", "r"],
            "length_m": [2.0, 3.0],
            "geometry": [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
            ],
        },
        crs=projected_crs,
    )

    result = linear_positions(lines, "route", length="length_m", relative=False)

    assert result["_from"].tolist() == [0.0, 2.0]
    assert result["_to"].tolist() == [2.0, 5.0]
