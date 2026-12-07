import geopandas as gpd
import pytest
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point

from geometryhelpers import (
    group_boundingbox,
    line_between_pts,
    points_at_interval,
    vectors_on_lines,
)


def test_points_at_interval_includes_endpoints(straight_line):
    result = points_at_interval(straight_line, interval=3)

    assert result["pos"].tolist() == [0, 1, 2, 3]
    assert result["intervals"].tolist() == [4, 4, 4, 4]
    np.testing.assert_allclose(result.geometry.x, [0.0, 10 / 3, 20 / 3, 10.0])


def test_points_at_zero_interval_returns_endpoints(straight_line):
    result = points_at_interval(straight_line, interval=0)

    assert len(result) == 2
    assert result.geometry.x.tolist() == [0.0, 10.0]


@pytest.mark.parametrize("interval", [-1, float("nan")])
def test_points_at_interval_rejects_invalid_intervals(straight_line, interval):
    with pytest.raises((ValueError, OverflowError)):
        points_at_interval(straight_line, interval=interval)


def test_points_at_interval_rejects_infinite_intervals(straight_line):
    with pytest.raises(ValueError, match="finite non-negative"):
        points_at_interval(straight_line, interval=float("inf"))


def test_points_at_interval_can_keep_dataframe_content(projected_crs):
    lines = gpd.GeoDataFrame(
        {"name": ["main"], "geometry": [LineString([(0, 0), (2, 0)])]},
        crs=projected_crs,
    )

    result = points_at_interval(lines, interval=0, keep_content=True)

    assert result["name"].tolist() == ["main", "main"]
    assert result.crs == lines.crs


def test_line_between_points_preserves_index_and_crs(points):
    result = line_between_pts(points.iloc[[0]], points.iloc[[1]])

    assert result.index.tolist() == ["a"]
    assert result.crs == points.crs
    assert result.iloc[0].length == 5


def test_vectors_on_lines_calculates_endpoint_directions(straight_line):
    result = vectors_on_lines(straight_line, interval=0)

    assert result["angle"].tolist() == [90.0, 90.0]


def test_points_at_interval_supports_multilinestring(projected_crs):
    lines = gpd.GeoSeries(
        [MultiLineString([[(0, 0), (5, 0)], [(5, 0), (10, 0)]])],
        crs=projected_crs,
    )

    result = points_at_interval(lines, interval=0)

    assert result.geometry.x.tolist() == [0.0, 10.0]


def test_group_boundingbox_preserves_large_coordinate_precision():
    df = gpd.GeoDataFrame(
        {
            "group": [1, 1, 2],
            "geometry": [
                Point(1, 2),
                Point(1_000_000_000_001, 2_000_000_000_002),
                Point(1_000_000_000, 1_000_000_000),
            ],
        },
        crs="EPSG:4326",
    )

    result = group_boundingbox(df, "group")

    assert result.loc[1]["xmin"] == pytest.approx(1.0)
    assert result.loc[1]["xmax"] == pytest.approx(1_000_000_000_001.0)
    assert result.loc[1]["ymin"] == pytest.approx(2.0)
    assert result.loc[1]["ymax"] == pytest.approx(2_000_000_000_002.0)
    assert result.loc[2]["xmin"] == pytest.approx(1_000_000_000.0)
    assert result.loc[2]["xmax"] == pytest.approx(1_000_000_000.0)
