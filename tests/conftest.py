import geopandas as gpd
import pytest
from shapely.geometry import LineString, Point


@pytest.fixture
def projected_crs():
    return "EPSG:3857"


@pytest.fixture
def points(projected_crs):
    return gpd.GeoSeries(
        [Point(0, 0), Point(3, 4)],
        index=["a", "b"],
        crs=projected_crs,
    )


@pytest.fixture
def straight_line(projected_crs):
    return gpd.GeoSeries(
        [LineString([(0, 0), (10, 0)])],
        index=["line"],
        crs=projected_crs,
    )


@pytest.fixture
def grouped_lines(projected_crs):
    return gpd.GeoDataFrame(
        {
            "group": ["a", "b", "a"],
            "geometry": [
                LineString([(0, 0), (2, 0)]),
                LineString([(0, 0), (1, 0)]),
                LineString([(0, 0), (4, 0)]),
            ],
        },
        crs=projected_crs,
    )
