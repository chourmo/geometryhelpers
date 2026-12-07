import geopandas as gpd
import pytest
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from geometryhelpers import is_linestring, is_point, is_polygon


def test_validation_accepts_matching_geometry_types():
    assert is_point(gpd.GeoSeries([Point(0, 0)]))
    assert is_linestring(gpd.GeoSeries([LineString([(0, 0), (1, 1)])]))
    assert is_polygon(gpd.GeoSeries([Polygon([(0, 0), (1, 0), (0, 1)])]))


def test_validation_rejects_mixed_geometry_types():
    geometries = gpd.GeoSeries([Point(0, 0), LineString([(0, 0), (1, 1)])])

    assert not is_point(geometries)
    assert not is_linestring(geometries)


def test_validation_supports_multi_geometry_types():
    geometries = gpd.GeoSeries([MultiLineString([[(0, 0), (1, 1)]])])

    assert is_linestring(geometries, multi=True)
    assert not is_linestring(geometries)


def test_validation_rejects_non_geospatial_objects():
    with pytest.raises(TypeError, match="GeoSeries or GeoDataFrame"):
        is_point([Point(0, 0)])


def test_validation_uses_active_geometry_column_for_geodataframes():
    frame = gpd.GeoDataFrame(
        {"geometry": [Point(0, 0)], "shape": [LineString([(0, 0), (1, 1)])]},
        geometry="shape",
    )

    assert is_linestring(frame)
