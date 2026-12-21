import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point

from geometryhelpers import pairs

CRS = 2154


@pytest.fixture
def left():
    return gpd.GeoDataFrame(
        {"stop": ["a", "b"], "d": [5.0, 50.0], "route": [1, 2]},
        geometry=[Point(0, 0), Point(100, 0)],
        index=pd.Index([10, 20], name="sid"),
        crs=CRS,
    )


@pytest.fixture
def right():
    return gpd.GeoDataFrame(
        {"name": ["x", "y", "z"], "rd": [1.0, 100.0, 3.0], "route": [1, 2, 3]},
        geometry=[Point(3, 0), Point(130, 0), Point(400, 0)],
        index=pd.Index(["X", "Y", "Z"], name="pr"),
        crs=CRS,
    )


def _pairs(res):
    return list(res.index)


def test_number_distance(left, right):
    res = pairs(left, 40, right)
    assert isinstance(res, gpd.GeoDataFrame)
    assert res.index.names == ["sid", "to_pr"]
    assert _pairs(res) == [(10, "X"), (20, "Y")]
    assert res["distance"].tolist() == [3.0, 30.0]
    assert res.columns.tolist() == [
        "stop",
        "d",
        "route",
        "geometry",
        "to_name",
        "to_rd",
        "to_route",
        "to_geometry",
        "distance",
    ]
    assert res.geometry.name == "geometry"
    assert res.crs == CRS


def test_distance_inclusive(left, right):
    assert _pairs(pairs(left, 3, right)) == [(10, "X")]


def test_column_distance(left, right):
    """One distance per origin: a (5) reaches X at 3, b (50) reaches Y at 30."""
    assert _pairs(pairs(left, "d", right)) == [(10, "X"), (20, "Y")]
    assert _pairs(pairs(left, "d", right.iloc[[0]])) == [(10, "X")]


@pytest.mark.parametrize(
    "filter_distance, expected",
    [("lowest", [(20, "Y")]), ("highest", [(10, "X"), (20, "Y")])],
)
def test_right_distance(left, right, filter_distance, expected):
    res = pairs(left, "d", right, "rd", filter_distance=filter_distance)
    assert _pairs(res) == expected


def test_right_distance_reaches_further(left, right):
    """highest: the destination's distance alone can link a pair."""
    far = right.copy()
    far.loc["Y", "rd"] = 300.0
    far.loc["Z", "rd"] = 300.0
    res = pairs(left, "d", far, "rd", filter_distance="highest")
    # a-Y at 130 and b-Z at 300 are within their destination's 300
    assert _pairs(res) == [(10, "X"), (10, "Y"), (20, "Y"), (20, "Z")]


def test_self_pairs(left):
    res = pairs(left, 150)
    assert res.index.names == ["sid", "to_sid"]
    assert _pairs(res) == [(10, 10), (10, 20), (20, 10), (20, 20)]


@pytest.mark.parametrize("key", ["route", ["route"], ["route", "stop"]])
def test_drop_same(left, key):
    res = pairs(left, 150, drop_same=key)
    assert _pairs(res) == [(10, 20), (20, 10)]


def test_drop_same_several_columns(left, right):
    """Pairs are dropped when equal in all the columns."""
    other = right.assign(stop=["a", "b", "c"], route=[9, 2, 3])
    res = pairs(left, 40, other, drop_same=["route", "stop"])
    assert _pairs(res) == [(10, "X")]
    res = pairs(left, 40, other, drop_same="stop")
    assert _pairs(res) == []


def test_drop_same_missing_values(left):
    """Missing values are never equal."""
    df = left.assign(route=pd.array([pd.NA, pd.NA], dtype="Int64"))
    assert len(pairs(df, 150, drop_same="route")) == 4


def test_unnamed_indices(left, right):
    res = pairs(left.reset_index(drop=True), 40, right.reset_index(drop=True))
    assert res.index.names == ["index", "to_index"]
    assert _pairs(res) == [(0, 0), (1, 1)]


def test_duplicated_and_multi_index(left, right):
    left = left.set_index(pd.Index([7, 7]))
    right = right.set_index(pd.MultiIndex.from_tuples([(1, "u"), (1, "v"), (2, "w")]))
    res = pairs(left, 40, right)
    assert res.index.names == ["index", "to_level_0", "to_level_1"]
    assert _pairs(res) == [(7, 1, "u"), (7, 1, "v")]
    assert res["stop"].tolist() == ["a", "b"]


def test_right_projected_to_left(left, right):
    res = pairs(left, 40, right.to_crs(4326))
    assert _pairs(res) == [(10, "X"), (20, "Y")]
    assert np.allclose(res["distance"], [3.0, 30.0], atol=1e-6)
    assert res["to_geometry"].crs == CRS


def test_empty_result(left, right):
    res = pairs(left, 1, right)
    assert len(res) == 0
    assert res.index.names == ["sid", "to_pr"]
    assert "distance" in res.columns


def test_missing_geometry_and_distance(left, right):
    left = left.copy()
    left.loc[10, "geometry"] = None
    left.loc[20, "d"] = np.nan
    assert len(pairs(left, "d", right)) == 0


def test_line_geometry(left, right):
    res = pairs(left, 40, right, line_geometry=True)
    assert res["line_geometry"].tolist() == [
        LineString([(0, 0), (3, 0)]),
        LineString([(100, 0), (130, 0)]),
    ]


def test_prefix(left, right):
    res = pairs(left, 40, right, prefix="dest_")
    assert "dest_name" in res.columns
    assert res.index.names == ["sid", "dest_pr"]


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        ({"distance": 40, "right_distance": "rd"}, ValueError, "column name"),
        ({"distance": "missing"}, ValueError, "missing is not a column of left"),
        ({"distance": 40, "filter_distance": "max"}, ValueError, "filter_distance"),
        ({"distance": 40, "drop_same": "nope"}, ValueError, "nope"),
    ],
)
def test_argument_errors(left, right, kwargs, error, match):
    with pytest.raises(error, match=match):
        pairs(left, right=right, **kwargs)


def test_column_clash(left, right):
    with pytest.raises(ValueError, match="to_name"):
        pairs(left.assign(to_name=1), 40, right)
    with pytest.raises(ValueError, match="distance"):
        pairs(left.assign(distance=1), 40, right)


def test_crs_errors(left, right):
    with pytest.raises(TypeError, match="geographic"):
        pairs(left.to_crs(4326), 40, right)
    with pytest.raises(ValueError, match="CRS"):
        pairs(left.set_crs(None, allow_override=True), 40, right)
    with pytest.raises(TypeError, match="GeoDataFrame"):
        pairs(pd.DataFrame(left), 40, right)
