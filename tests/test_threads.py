"""in_threads and the threads argument of the polygon functions."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from geometryhelpers import clean_polygons, close_slits, in_threads, union_by_group


@pytest.fixture
def houses() -> gpd.GeoSeries:
    x, y = np.random.default_rng(1).uniform(0, 300, (2, 2000))
    boxes = shapely.box(x, y, x + 15, y + 10)
    boxes[::50] = None
    return gpd.GeoSeries(boxes, index=np.arange(2000)[::-1], crs=2154, name="house")


def same(a: gpd.GeoSeries, b: gpd.GeoSeries) -> bool:
    equal = (shapely.to_wkb(a.to_numpy()) == shapely.to_wkb(b.to_numpy())).all()
    return equal and a.index.equals(b.index) and a.crs == b.crs and a.name == b.name


@pytest.mark.parametrize("threads", [0, 1, 3])
def test_in_threads(houses, threads):
    whole = houses.buffer(2)
    found = in_threads(gpd.GeoSeries.buffer, houses, 2, threads=threads)
    assert isinstance(found, gpd.GeoSeries) and same(found, whole)
    options = {"threads": threads, "join_style": "mitre"}
    found = in_threads(shapely.buffer, houses.to_numpy(), 2, **options)
    assert (found == shapely.buffer(houses.to_numpy(), 2, join_style="mitre")).all()


def test_in_threads_several_values(houses):
    other = shapely.box(0, 0, 100, 100)
    found = in_threads(shapely.intersection, houses.to_numpy(), other, threads=4)
    assert (found == shapely.intersection(houses.to_numpy(), other)).all()
    frame = pd.DataFrame({"a": np.arange(500), "b": 1})
    found = in_threads(lambda x, y: x.add(y, axis=0), frame, frame["a"], threads=4)
    pd.testing.assert_frame_equal(found, frame.add(frame["a"], axis=0))


def test_in_threads_rejects_bad_values(houses):
    with pytest.raises(ValueError, match="same number"):
        in_threads(shapely.intersection, houses.to_numpy(), houses.to_numpy()[1:])
    with pytest.raises(ValueError, match="same number"):
        in_threads(shapely.buffer, shapely.Point(0, 0), 2)
    with pytest.raises(ValueError, match="negative"):
        in_threads(shapely.buffer, houses.to_numpy(), 2, threads=-1)


def test_in_threads_error_of_the_function(houses):
    def broken(values):
        raise KeyError("broken")

    with pytest.raises(KeyError, match="broken"):
        in_threads(broken, houses, threads=4)


def test_polygon_functions_in_threads(houses):
    group = np.arange(len(houses)) % 700
    for function, *values in (
        (union_by_group, houses, group),
        (close_slits, houses, 0.5),
        (clean_polygons, houses, 10.0, None),
    ):
        assert same(function(*values, threads=4), function(*values))
