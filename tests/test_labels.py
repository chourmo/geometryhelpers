import geopandas as gpd
import pandas as pd
import pyarrow as pa
import pytest
import shapely

from geometryhelpers import locate_points, nearest_points, ray_distances


def results(labels):
    """The label column of each function, one row found and one not"""
    crs = "EPSG:2154"
    lines = [shapely.LineString([(0, 0), (10, 0)])]
    near, far = shapely.Point(1, 1), shapely.Point(1, 500)
    points = gpd.GeoSeries([near, far], index=["p", "q"], crs=crs)
    targets = gpd.GeoSeries([near], index=labels, crs=crs)
    lines = gpd.GeoSeries(lines, index=labels, crs=crs)
    rays = gpd.GeoSeries(
        [
            shapely.LineString([(1, -1), (1, 1)]),
            shapely.LineString([(1, 5), (1, 9)]),
        ],
        index=["p", "q"],
        crs=crs,
    )
    return (
        nearest_points(points, targets, max_distance=5)["target"],
        locate_points(points, lines, max_distance=5)["line"],
        ray_distances(rays, lines)["obstacle"],
    )


@pytest.mark.parametrize(
    "labels, is_type",
    [
        (pd.Index([42]), pa.types.is_int64),
        (pd.Index([42], dtype="uint64"), pa.types.is_uint64),
        (
            pd.Index(["a"]),
            lambda t: pa.types.is_string(t) or pa.types.is_large_string(t),
        ),
    ],
)
def test_labels_are_arrow_backed(labels, is_type):
    for column in results(labels):
        assert isinstance(column.dtype, pd.ArrowDtype)
        assert is_type(column.dtype.pyarrow_dtype)
        assert column.index.tolist() == ["p", "q"]
        assert column.iloc[0] == labels[0]
        assert column.iloc[1] is pd.NA


def test_labels_arrow_cannot_hold():
    for column in results(pd.MultiIndex.from_tuples([("a", 1)])):
        assert column.dtype == object
        assert column.iloc[0] == ("a", 1)
        assert column.iloc[1] is None


def test_large_integer_labels_are_exact():
    label = 9_000_000_000_000_001
    for column in results(pd.Index([label], dtype="uint64")):
        assert column.iloc[0] == label
