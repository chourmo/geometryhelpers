import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString, MultiPoint, Point, Polygon

from geometryhelpers import first_point, last_point


@pytest.fixture
def mixed(projected_crs):
    """Lines sharing an index label, missing, empty, multi and point geometries"""
    return gpd.GeoSeries(
        [
            LineString([(0, 0), (1, 0), (2, 0)]),
            LineString([(5, 5), (6, 6)]),
            None,
            LineString(),
            MultiLineString([[(9, 9), (8, 8)], [(7, 7), (6, 6)]]),
            Point(3, 3),
            Point(),
        ],
        index=[0, 0, 1, 2, 3, 4, 5],
        crs=projected_crs,
        name="geom",
    )


@pytest.mark.parametrize(
    "func, expected",
    [
        (
            first_point,
            [Point(0, 0), Point(5, 5), None, None, Point(9, 9), Point(3, 3), None],
        ),
        (
            last_point,
            [Point(2, 0), Point(6, 6), None, None, Point(6, 6), Point(3, 3), None],
        ),
    ],
)
def test_end_points_by_position(mixed, func, expected):
    result = func(mixed)
    assert isinstance(result, gpd.GeoSeries)
    assert result.index.equals(mixed.index)
    assert result.crs == mixed.crs
    assert result.name == "geom"
    assert result.tolist() == expected


def test_end_points_keep_z(projected_crs):
    lines = gpd.GeoSeries([LineString([(0, 0, 1), (1, 1, 2)])], crs=projected_crs)
    assert first_point(lines).tolist() == [Point(0, 0, 1)]
    assert last_point(lines).tolist() == [Point(1, 1, 2)]


def test_end_points_of_geodataframe(projected_crs):
    lines = gpd.GeoDataFrame(
        {"v": [1]}, geometry=[LineString([(0, 0), (1, 1)])], crs=projected_crs
    )
    assert first_point(lines).tolist() == [Point(0, 0)]


def test_end_points_assign_to_column(projected_crs):
    """Assigned to a column of a frame with duplicated labels, each row gets
    its own point."""
    df = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (1, 0)]), LineString([(5, 5), (6, 6)])],
        index=[7, 7],
        crs=projected_crs,
    )
    df["first"] = first_point(df.geometry)
    assert df["first"].tolist() == [Point(0, 0), Point(5, 5)]


def test_end_points_empty(projected_crs):
    result = first_point(gpd.GeoSeries([], crs=projected_crs))
    assert len(result) == 0
    assert result.crs == projected_crs


@pytest.mark.parametrize(
    "geometry", [Polygon([(0, 0), (1, 0), (0, 1)]), MultiPoint([(0, 0), (1, 1)])]
)
def test_end_points_reject_other_types(geometry):
    with pytest.raises(TypeError, match="found"):
        first_point(gpd.GeoSeries([LineString([(0, 0), (1, 1)]), geometry]))


def test_end_points_need_geoseries():
    with pytest.raises(TypeError, match="GeoSeries"):
        last_point(pd.Series([LineString([(0, 0), (1, 1)])]))


def test_end_coordinates(projected_crs):
    from shapely.geometry import LineString as L
    from shapely.geometry import MultiLineString

    from geometryhelpers import end_coordinates

    geoms = gpd.GeoSeries(
        [
            L([(0, 0, 1), (1, 0, 2), (2, 2, 3)]),
            MultiLineString([[(5, 5), (6, 5)], [(7, 7), (8, 9)]]),
            Point(3, 4),
            None,
            L(),
        ],
        index=[4, 4, 1, 2, 3],
        crs=projected_crs,
    )
    res = end_coordinates(geoms)
    assert list(res.columns) == ["x0", "y0", "x1", "y1"]
    assert res.index.tolist() == [4, 4, 1, 2, 3]
    assert res.iloc[0].tolist() == [0, 0, 2, 2]
    assert res.iloc[1].tolist() == [5, 5, 8, 9]
    assert res.iloc[2].tolist() == [3, 4, 3, 4]
    assert res.iloc[3:].isna().all().all()
    z = end_coordinates(geoms, include_z=True)
    assert list(z.columns) == ["x0", "y0", "z0", "x1", "y1", "z1"]
    assert z.iloc[0].tolist() == [0, 0, 1, 2, 2, 3]
    assert np.isnan(z.iloc[1]["z0"])


def test_end_coordinates_match_points(projected_crs):
    from shapely.geometry import LineString as L

    from geometryhelpers import end_coordinates

    lines = gpd.GeoSeries(
        [L([(0, 0), (1, 1)]), L([(2, 3), (4, 5), (6, 7)])], crs=projected_crs
    )
    res = end_coordinates(lines)
    firsts = np.array([[p.x, p.y] for p in first_point(lines)])
    lasts = np.array([[p.x, p.y] for p in last_point(lines)])
    assert np.array_equal(res[["x0", "y0"]].to_numpy(), firsts)
    assert np.array_equal(res[["x1", "y1"]].to_numpy(), lasts)


def test_end_coordinates_errors(projected_crs):
    from shapely.geometry import Polygon

    from geometryhelpers import end_coordinates

    with pytest.raises(TypeError, match="GeoSeries"):
        end_coordinates([Point(0, 0)])
    with pytest.raises(TypeError, match="Points, LineStrings"):
        end_coordinates(gpd.GeoSeries([Polygon([(0, 0), (1, 0), (1, 1)])]))
