import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiLineString, Point

from geometryhelpers import curvature, segment_slopes


@pytest.fixture
def lines(projected_crs):
    return gpd.GeoSeries(
        [
            LineString([(0, 0), (10, 0)]),
            LineString([(0, 0), (5, 5), (10, 0)]),
            LineString([(0, 0), (10, 0), (10, 10), (0, 0)]),
            LineString(),
        ],
        index=["straight", "detour", "loop", "empty"],
        crs=projected_crs,
    )


def test_curvature(lines):
    result = curvature(lines)

    assert result.index.tolist() == lines.index.tolist()
    assert result["straight"] == 0
    assert result["detour"] == pytest.approx(np.sqrt(2) - 1)
    assert result["loop"] == np.inf
    assert np.isnan(result["empty"])


def test_curvature_clip(lines):
    result = curvature(lines, clip=0.3)

    assert result["detour"] == 0.3
    assert result["loop"] == 0.3
    assert np.isnan(result["empty"])


def test_curvature_multilinestring(projected_crs):
    # ends: first point of the first part, last point of the last part
    line = MultiLineString([[(0, 0), (5, 5)], [(5, 5), (10, 0)]])
    result = curvature(gpd.GeoSeries([line], crs=projected_crs))

    assert result.iloc[0] == pytest.approx(np.sqrt(2) - 1)


def test_curvature_rejects_points(points):
    with pytest.raises(ValueError):
        curvature(points)


def test_segment_slopes(projected_crs):
    df = gpd.GeoSeries(
        [
            LineString([(0, 0, 0), (100, 0, 10), (200, 0, 5)]),
            LineString([(0, 0), (3, 4)]),
        ],
        index=["a", "b"],
        crs=projected_crs,
    )
    result = segment_slopes(df)

    assert result.index.tolist() == ["a", "a", "b"]
    assert result["length"].tolist() == pytest.approx([100, 100, 5])
    assert result["dz"].iloc[:2].tolist() == [10, -5]
    assert result["slope"].iloc[:2].tolist() == pytest.approx([0.1, -0.05])
    # no Z: no slope
    assert np.isnan(result["slope"].iloc[2])


def test_segment_slopes_parts_and_null_length(projected_crs):
    line = MultiLineString(
        [[(0, 0, 0), (10, 0, 1)], [(50, 0, 0), (50, 0, 3), (60, 0, 3)]]
    )
    result = segment_slopes(gpd.GeoSeries([line], crs=projected_crs))

    # no segment between the parts
    assert result["length"].tolist() == [10, 0, 10]
    assert result["dz"].tolist() == [1, 3, 0]
    assert result["slope"].iloc[0] == pytest.approx(0.1)
    assert np.isnan(result["slope"].iloc[1])
    assert result["slope"].iloc[2] == 0


def test_segment_slopes_empty(projected_crs):
    df = gpd.GeoSeries([LineString()], crs=projected_crs)
    result = segment_slopes(df)

    assert result.empty
    assert result.columns.tolist() == ["length", "dz", "slope"]


def test_segment_slopes_rejects_points(projected_crs):
    with pytest.raises(ValueError):
        segment_slopes(gpd.GeoSeries([Point(0, 0)], crs=projected_crs))


def test_missing_geometries(projected_crs):
    df = gpd.GeoSeries([None, LineString([(0, 0, 0), (10, 0, 1)])], crs=projected_crs)

    assert np.isnan(curvature(df).iloc[0])
    assert curvature(df).iloc[1] == 0
    result = segment_slopes(df)
    assert result.index.tolist() == [1]
    assert result["slope"].tolist() == pytest.approx([0.1])
