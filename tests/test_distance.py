import numpy as np
import pandas as pd
import pytest

from geometryhelpers import geographic_distance, pythagore_distance


def test_geographic_distance_uses_wgs84_geodesic_distance():
    result = geographic_distance([0], [0], [0], [180])

    np.testing.assert_allclose(result, [20003931.4586], rtol=1e-8)


def test_geographic_distance_preserves_series_index():
    result = geographic_distance(
        pd.Series([48.8566], index=["paris"]),
        pd.Series([2.3522], index=["paris"]),
        pd.Series([51.5074], index=["london"]),
        pd.Series([-0.1278], index=["london"]),
    )

    assert result.index.tolist() == ["paris"]
    assert result.iloc[0] == result.iloc[0]


def test_nearest_points():
    import geopandas as gpd
    import shapely

    from geometryhelpers import nearest_points

    points = gpd.GeoSeries(
        [shapely.Point(0, 0), shapely.Point(10, 10), shapely.Point(100, 0)],
        index=["p", "q", "r"],
    )
    targets = gpd.GeoSeries(
        [shapely.Point(1, 0), shapely.Point(10, 12)], index=[50, 60]
    )
    res = nearest_points(points, targets, max_distance=5)
    assert res.index.tolist() == ["p", "q", "r"]
    assert res["target"].tolist()[:2] == [50, 60]
    assert pd.isna(res["target"].iloc[2])
    assert res["distance"].tolist()[:2] == [1, 2]
    assert np.isnan(res["distance"].iloc[2])


def test_nearest_points_missing_and_crs():
    import geopandas as gpd
    import pytest
    import shapely

    from geometryhelpers import nearest_points

    points = gpd.GeoSeries([None, shapely.Point(), shapely.Point(0, 0)], crs=2154)
    targets = gpd.GeoSeries([None, shapely.Point(1, 1)], crs=2154)
    res = nearest_points(points, targets)
    assert res["target"].isna().tolist() == [True, True, False]
    assert res["target"].iloc[2] == 1
    with pytest.raises(ValueError, match="CRS"):
        nearest_points(points, targets.set_crs(4326, allow_override=True))
    with pytest.raises(ValueError, match="Point"):
        nearest_points(gpd.GeoSeries([shapely.LineString([(0, 0), (1, 1)])]), targets)


@pytest.mark.parametrize("dtype", ["float64", "double[pyarrow]"])
def test_pythagore_distance_series(dtype):
    x = pd.Series([0.0, 1.0], index=["a", "b"], dtype=dtype)
    result = pythagore_distance(x, x, x, x + 2, x + 3, x + 6)
    assert result.index.tolist() == ["a", "b"]
    assert str(result.dtype) == dtype
    assert result.tolist() == [7, 7]
    assert pythagore_distance(0, 0, 0, 2, 3, 6) == 7
    with pytest.raises(ValueError, match="index"):
        pythagore_distance(x, x, x, x.reset_index(drop=True), x, x)
