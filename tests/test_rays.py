"""Rays from lines and polygons."""

import geopandas as gpd
import numpy as np
import pytest
import shapely
from shapely import LineString, MultiPolygon, Point, Polygon, box

from geometryhelpers import RayCaster, outward_rays, perpendicular_rays

VECTOR = ["dx", "dy"]


def series(*values) -> gpd.GeoSeries:
    return gpd.GeoSeries(list(values), crs=2154)


def test_perpendicular_rays_without_geometry():
    streets = series(LineString([(0, 0), (30, 0), (30, 40)]), None)
    lines = perpendicular_rays(streets, 7, 20)
    rays = perpendicular_rays(streets, 7, 20, geometry=False)
    assert list(rays) == ["row", "position", "side", "x", "y", "dx", "dy"]
    start, end = rays[["x", "y"]].to_numpy(), rays[["dx", "dy"]].to_numpy()
    drawn = shapely.linestrings(np.stack([start, start + end], axis=1))
    assert (drawn == lines.geometry.to_numpy()).all()

    caster = RayCaster(series(box(5, 5, 50, 6)))
    one, two = caster.first(lines.geometry), caster.first(rays)
    assert one["distance"].notna().any() and one.equals(two)


def test_perpendicular_rays_fit():
    streets = series(LineString([(0, 0), (10, 0)]), LineString([(0, 0), (2, 0)]))
    rays = perpendicular_rays(streets, 4, 5, fit=True)
    left = rays[rays["side"] == 1]
    assert left["row"].tolist() == [0, 0, 0, 0, 1, 1]
    assert left["position"].tolist() == pytest.approx([0, 10 / 3, 20 / 3, 10, 0, 2])
    rays = perpendicular_rays(streets[:1], 4, 5, 1, 1, fit=True)
    assert rays["position"].tolist() == [1, 1, 5, 5, 9, 9]


def test_perpendicular_rays_tangent():
    street = series(LineString([(0, 0), (10, 0), (10, 10)]))
    options = {"geometry": False, "start_offset": 9.0, "end_offset": 10.9}
    sharp = perpendicular_rays(street, 5, 1, **options)
    smooth = perpendicular_rays(street, 5, 1, tangent=4.0, **options)
    assert sharp.loc[0, VECTOR].tolist() == pytest.approx([0, 1])
    # 3 m before the corner and 1 m after it
    assert smooth.loc[0, VECTOR].tolist() == pytest.approx([-1, 3] / np.sqrt(10))
    with pytest.raises(ValueError, match="tangent"):
        perpendicular_rays(street, 5, 1, tangent=0)


@pytest.mark.parametrize("reverse", [False, True])
def test_outward_rays(reverse):
    square = box(0, 0, 10, 10)
    square = shapely.reverse(square) if reverse else square
    rays = outward_rays(series(square), step=5, length=2, turn=45)
    # by side three rays on the edge and two of the fan before it
    assert len(rays) == 4 * (3 + 2) and (rays["row"] == 0).all()
    assert np.hypot(rays["dx"], rays["dy"]).to_numpy() == pytest.approx(2)
    tips = shapely.points(rays["x"] + rays["dx"], rays["y"] + rays["dy"])
    assert shapely.distance(tips, square) == pytest.approx(2)
    # a turn all around, counterclockwise
    angle = np.unwrap(np.arctan2(rays["dy"], rays["dx"]))
    assert (np.diff(angle) > -1e-9).all() and np.ptp(angle) == pytest.approx(2 * np.pi)


def test_outward_rays_inner_corner():
    shape = Polygon([(0, 0), (10, 0), (10, 10), (5, 10), (5, 5), (0, 5)])
    rays = outward_rays(series(shape), step=10, length=1, turn=30)
    inner = rays[(rays["x"] == 5) & (rays["y"] == 5)]
    assert inner[VECTOR].round(9).abs().to_numpy().tolist() == [[1, 0], [0, 1]]
    # the other corners have two rays of their edges and three of a fan
    assert len(rays) == 2 + 5 * 5


def test_outward_rays_many_polygons():
    hole = Polygon(box(0, 0, 9, 9).exterior, [box(2, 2, 4, 4).exterior])
    twice = Polygon([(0, 0), (9, 0), (9, 0), (9, 9), (0, 9)])
    alone = outward_rays(series(box(0, 0, 9, 9)), 3, 1)
    shapes = [None, hole, Polygon(), MultiPolygon([box(0, 0, 9, 9), hole]), twice]
    rays = outward_rays(series(*shapes), 3, 1)
    counts = rays["row"].value_counts().to_dict()
    assert counts == {1: len(alone), 3: 2 * len(alone), 4: len(alone)}
    assert rays["row"].is_monotonic_increasing
    assert outward_rays(series(), 3, 1).empty and outward_rays(series(None), 3, 1).empty


def test_outward_rays_rejects_bad_values():
    square = series(box(0, 0, 1, 1))
    for options in ((0, 1), (1, 0), (1, 1, 0), (np.nan, 1)):
        with pytest.raises(ValueError, match="greater than 0"):
            outward_rays(square, *options)
    with pytest.raises(ValueError, match="Polygon"):
        outward_rays(series(Point(0, 0)), 1, 1)
    with pytest.raises(TypeError):
        outward_rays(square.to_numpy(), 1, 1)
