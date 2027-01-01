import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
    box,
)

from geometryhelpers import (
    clean_polygons,
    close_slits,
    nearest_parts,
    remove_overlaps,
    remove_spikes,
    side_buffers,
    split_polygons,
    touching_parts,
    union_by_group,
)


def series(geometries, crs="EPSG:3857", **kwargs):
    return gpd.GeoSeries(geometries, crs=crs, **kwargs)


def test_clean_polygons_parts_and_holes():
    holes = [box(1, 1, 1.5, 1.5).exterior, box(3, 3, 6, 6).exterior]
    with_holes = Polygon(box(0, 0, 10, 10).exterior, holes)
    bow_tie = Polygon([(0, 0), (2, 2), (2, 0), (0, 2)])
    mixed = GeometryCollection(
        [
            MultiPolygon([box(0, 0, 3, 3), box(5, 5, 5.1, 5.1)]),
            LineString([(0, 9), (1, 9)]),
        ]
    )
    data = series(
        [with_holes, bow_tie, mixed, None, LineString([(0, 0), (1, 1)])],
        index=[7, 7, 1, 2, 3],
        name="shape",
    )
    result = clean_polygons(data, min_area=1.0, min_hole=1.0)

    assert result.index.equals(data.index)
    assert result.name == "shape"
    assert result.crs == data.crs
    assert result.iloc[:3].geom_type.tolist() == ["MultiPolygon"] * 3
    assert result.iloc[3:].isna().all()
    assert result.iloc[0].area == 100 - 9
    assert result.iloc[1].area == 2
    assert result.iloc[2].area == 9
    assert result.iloc[:3].is_valid.all()


def test_clean_polygons_fills_all_holes():
    ring = Polygon(box(0, 0, 10, 10).exterior, [box(2, 2, 8, 8).exterior])
    nested = MultiPolygon([ring, box(4, 4, 6, 6)])
    result = clean_polygons(series([nested]), min_hole=None)

    assert result.is_valid.all()
    assert result.geom_type.tolist() == ["MultiPolygon"]
    assert shapely.equals(result.iloc[0], box(0, 0, 10, 10))


def test_clean_polygons_empty():
    assert len(clean_polygons(series([]))) == 0
    assert clean_polygons(series([Polygon()]), min_hole=1).isna().all()


def test_close_slits():
    pieces = MultiPolygon([box(0, 0, 1, 1), box(1.05, 0, 2, 1)])
    apart = MultiPolygon([box(0, 0, 1, 1), box(1.5, 0, 2, 1)])
    result = close_slits(series([pieces, apart, None], index=[2, 1, 0]), 0.1)

    assert result.index.tolist() == [2, 1, 0]
    assert result.iloc[0].geom_type == "Polygon"
    assert result.iloc[0].area == pytest.approx(2)
    assert result.iloc[1].geom_type == "MultiPolygon"
    assert result.iloc[2] is None
    with pytest.raises(ValueError, match="positive"):
        close_slits(series([pieces]), -1)


def test_union_by_group():
    data = series([box(0, 0, 2, 2), box(5, 0, 6, 1), box(1, 0, 3, 2), None, None])
    result = union_by_group(data, ["b", "a", "b", "a", "c"])

    assert result.index.tolist() == ["a", "b", "c"]
    assert result.crs == data.crs
    assert shapely.equals(result["a"], box(5, 0, 6, 1))
    assert shapely.equals(result["b"], box(0, 0, 3, 2))
    assert result["c"] is None


def test_union_by_group_matches_dissolve():
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, 100, (2, 200))
    data = series(shapely.box(x, y, x + 10, y + 10))
    group = rng.integers(0, 10, 200)
    expected = gpd.GeoDataFrame({"group": group}, geometry=data).dissolve("group")

    result = union_by_group(data, group)
    difference = result.symmetric_difference(expected.geometry, align=True)
    assert difference.area.max() < 1e-6


def test_union_by_group_checks():
    data = series([box(0, 0, 1, 1)])
    with pytest.raises(ValueError, match="length"):
        union_by_group(data, [1, 2])
    with pytest.raises(ValueError, match="missing"):
        union_by_group(data, [np.nan])
    assert len(union_by_group(series([]), [])) == 0


def test_remove_overlaps_priority():
    data = series([box(0, 0, 4, 2), box(2, 0, 6, 2)], index=["x", "y"], name="s")
    result = remove_overlaps(data, [2, 1])

    assert result.index.tolist() == ["x", "y"]
    assert result.name == "s"
    assert shapely.equals(result["x"], box(0, 0, 4, 2))
    assert shapely.equals(result["y"], box(4, 0, 6, 2))
    # equal priorities: the later row wins
    result = remove_overlaps(data, [1, 1])
    assert shapely.equals(result["x"], box(0, 0, 2, 2))


def test_remove_overlaps_cores():
    data = series([box(0, 0, 4, 2), box(2, 0, 6, 2)])
    # the second one wins the shared area, but not the core of the first
    result = remove_overlaps(data, [1, 2], series([box(0, 0, 3, 2), None]))
    assert shapely.equals(result.iloc[0], box(0, 0, 3, 2))
    assert shapely.equals(result.iloc[1], box(3, 0, 6, 2))
    # crossing cores go to the highest priority
    cores = series([box(0, 0, 5, 2), box(2.5, 0, 6, 2)])
    result = remove_overlaps(data, [1, 2], cores)
    assert shapely.equals(result.iloc[0], box(0, 0, 2.5, 2))
    assert shapely.equals(result.iloc[1], box(2.5, 0, 6, 2))


def test_remove_overlaps_partition():
    rng = np.random.default_rng(2)
    x, y = rng.uniform(0, 100, (2, 150))
    data = series(shapely.box(x, y, x + 15, y + 15))
    cores = series(shapely.box(x + 5, y, x + 10, y + 15))
    result = remove_overlaps(data, rng.permutation(150), cores)

    values = np.asarray(result.values)
    i, j = shapely.STRtree(values).query(values, predicate="intersects")
    shared = shapely.area(shapely.intersection(values[i[i < j]], values[j[i < j]]))
    assert shared.max() < 1e-6
    # nothing of the union is lost
    covering = result[~result.is_empty].union_all()
    assert covering.area == pytest.approx(data.union_all().area)


def test_remove_overlaps_missing_and_covered():
    data = series([box(0, 0, 1, 1), None, box(0, 0, 2, 2)])
    result = remove_overlaps(data, [1, 2, 3])
    assert result.iloc[0].is_empty
    assert result.iloc[1] is None
    assert result.iloc[2] == data.iloc[2]
    with pytest.raises(ValueError, match="length"):
        remove_overlaps(data, [1])
    with pytest.raises(ValueError, match="missing"):
        remove_overlaps(data, [1, np.nan, 2])
    with pytest.raises(ValueError, match="cores"):
        remove_overlaps(data, [1, 2, 3], series([box(0, 0, 1, 1)]))
    assert len(remove_overlaps(series([]), [])) == 0


def test_clean_polygons_keeps_holes_by_default():
    ring = Polygon(box(0, 0, 10, 10).exterior, [box(2, 2, 8, 8).exterior])
    assert clean_polygons(series([ring])).area.tolist() == [64]


def test_remove_polygons():
    from geometryhelpers import remove_polygons

    shapes = gpd.GeoSeries(
        [box(0, 0, 10, 10), LineString([(0, 5), (20, 5)]), None, box(50, 0, 60, 10)],
        index=list("abcd"),
        crs=2154,
        name="shape",
    )
    holes = gpd.GeoSeries([box(0, 0, 5, 10), None, box(4, 0, 10, 10)], crs=2154)
    res = remove_polygons(shapes, holes)
    assert res.index.tolist() == list("abcd") and res.name == "shape"
    assert res["a"].is_empty and res["b"].length == 10 and res["c"] is None
    assert res["d"].equals(shapes["d"])
    # only the pairs given
    pairs = pd.DataFrame({"row": [0], "polygon": [2]})
    res = remove_polygons(shapes, holes, pairs)
    assert res["a"].area == 40 and res["b"].length == 20
    none = remove_polygons(shapes, holes, pairs[:0])
    assert none["a"].equals(shapes["a"])
    with pytest.raises(ValueError, match="CRS"):
        remove_polygons(shapes, holes.set_crs(3857, allow_override=True))


def test_remove_polygons_in_threads():
    from geometryhelpers import remove_polygons

    x, y = np.random.default_rng(2).uniform(0, 500, (2, 2000))
    shapes = gpd.GeoSeries(shapely.box(x[:1000], y[:1000], x[:1000] + 30, y[:1000] + 9))
    holes = gpd.GeoSeries(shapely.box(x[1000:], y[1000:], x[1000:] + 9, y[1000:] + 9))
    res = remove_polygons(shapes, holes, threads=4)
    assert (res.to_numpy() == remove_polygons(shapes, holes).to_numpy()).all()
    whole = shapes.difference(holes.union_all())
    assert res.symmetric_difference(whole).area.max() < 1e-9


def test_remove_overlaps_in_threads():
    x, y = np.random.default_rng(3).uniform(0, 500, (2, 1000))
    shapes = gpd.GeoSeries(shapely.box(x, y, x + 30, y + 9))
    priority, cores = np.arange(1000) % 7, shapes.buffer(-3)
    res = remove_overlaps(shapes, priority, cores, threads=4)
    alone = remove_overlaps(shapes, priority, cores)
    assert (shapely.to_wkb(res.to_numpy()) == shapely.to_wkb(alone.to_numpy())).all()


def test_split_polygons_covers_them_without_overlap():
    holes = [box(x, y, x + 2, y + 3).exterior for x in range(5, 95, 9) for y in (3, 13)]
    wide = Polygon(box(-3, 0, 97, 20).exterior, holes)
    parts = MultiPolygon([box(0, 100, 5, 105), box(200, 100, 205, 105)])
    data = series([wide, box(8, 8, 12, 12), parts], index=[4, 4, 9], name="shape")

    res = split_polygons(data, 10)

    assert res.name == "shape" and res.crs == data.crs
    assert res.index.is_monotonic_increasing and set(res.index) == {4, 9}
    assert res.is_valid.all() and (res.geom_type == "Polygon").all()
    size = res.bounds
    assert (size["maxx"] - size["minx"]).max() <= 10
    assert (size["maxy"] - size["miny"]).max() <= 10
    # the narrow polygon is not cut, though it is on four squares
    assert (res.geom_equals(data.iloc[1])).sum() == 1
    assert res.area.sum() == pytest.approx(data.area.sum())
    back = union_by_group(res, res.index)
    assert back[4].symmetric_difference(wide).area == pytest.approx(0, abs=1e-9)
    assert back[9].symmetric_difference(parts).area == pytest.approx(0, abs=1e-9)
    assert res.equals(split_polygons(data, 10, threads=3))
    # on the lines of the grid
    assert res.loc[[9]].bounds["minx"].tolist() == [0, 200]


def test_split_polygons_that_touch_at_the_same_places():
    left = Polygon([(0, 0), (50, 7), (55, 103), (0, 100)])
    right = Polygon([(50, 7), (120, 0), (120, 100), (55, 103)])

    res = split_polygons(series([left, right]), 25).to_numpy()

    i, j = shapely.STRtree(res).query(res, predicate="intersects")
    i, j = i[i < j], j[i < j]
    assert shapely.area(shapely.intersection(res[i], res[j])).max() < 1e-9
    assert shapely.area(res).sum() == pytest.approx(left.area + right.area)


def test_split_polygons_unchanged():
    ring = Point(0, 0).buffer(50)
    data = series([None, Polygon(), box(0, 0, 10, 10), box(0, 0, 100, 1), ring])

    res = split_polygons(data, 10, min_points=6)

    assert res.index.tolist()[:4] == [0, 1, 2, 3] and set(res.index[4:]) == {4}
    assert res.iloc[0] is None and res.iloc[1].is_empty
    assert res.iloc[3].equals(data.iloc[3])
    # a height counts as a width, and a size may be a fraction
    assert len(split_polygons(series([box(0, 0, 0.1, 1)]), 0.25)) == 4
    assert len(split_polygons(data.iloc[:0], 10)) == 0
    assert split_polygons(data.iloc[:1], 10).isna().all()


def test_split_polygons_arguments():
    with pytest.raises(ValueError, match="size"):
        split_polygons(series([box(0, 0, 1, 1)]), 0)
    with pytest.raises(ValueError, match="Polygon"):
        split_polygons(series([LineString([(0, 0), (9, 9)])]), 1)


# a square with a spike 0.5 wide on its right side
SPIKY = box(0, 0, 10, 10).union(box(10, 4, 18, 4.5))


def test_remove_spikes_keeps_the_rest_of_the_outline():
    square = box(0, 0, 10, 10)
    data = series([SPIKY, square, None], index=[3, 3, 1], name="shape")

    res = remove_spikes(data, 2.0)

    assert res.index.tolist() == [3, 3, 1]
    assert res.name == "shape"
    assert res.crs == data.crs
    assert res.iloc[0].equals(square)
    assert res.iloc[1] is square
    assert res.iloc[2] is None


def test_remove_spikes_leaves_what_is_kept_and_sharp_corners():
    triangle = Polygon([(0, 0), (20, 0), (0, 12)])
    road = series([box(9, 4, 30, 4.5)])

    res = remove_spikes(series([SPIKY]), 2.0, kept=road)
    corner = remove_spikes(series([triangle]), 1.0, min_area=2.0)

    assert res.iloc[0].equals(SPIKY)
    assert corner.iloc[0].equals(triangle)


def test_remove_spikes_narrow_polygons_and_errors():
    narrow = series([box(0, 0, 10, 1)])

    assert remove_spikes(narrow, 2.0).iloc[0].is_empty
    assert remove_spikes(series([SPIKY]), 0.4).iloc[0].equals(SPIKY)
    with pytest.raises(ValueError, match="width"):
        remove_spikes(narrow, -1.0)


def test_remove_spikes_in_threads():
    data = series([SPIKY] * 300)

    res = remove_spikes(data, 2.0, threads=4)

    assert res.geom_equals(series([box(0, 0, 10, 10)] * 300)).all()


def test_side_buffers():
    line = LineString([(0, 0), (10, 0)])
    lines = series([line, line, None, line], index=[2, 2, 5, 1], name="band")

    res = side_buffers(lines, [3, 0, 1, 0], np.array([1, 2, 1, 0]))

    assert res.index.tolist() == [2, 2, 5, 1]
    assert res.name == "band" and res.crs == lines.crs
    assert res.iloc[0].equals(box(0, -1, 10, 3))
    assert res.iloc[1].equals(box(0, -2, 10, 0))
    assert res.iloc[2] is None
    assert res.iloc[3].is_empty
    assert side_buffers(lines, 2, 2).iloc[0].equals(box(0, -2, 10, 2))
    for width in (-1, np.nan):
        with pytest.raises(ValueError, match="left"):
            side_buffers(lines, width, 1)


def test_touching_parts():
    line = LineString([(0, 0), (1, 0)])
    two = MultiPolygon([box(0, 0, 1, 1), box(5, 0, 6, 1)])
    mixed = GeometryCollection([two, line])
    shapes = series([two, mixed, box(0, 3, 1, 4), None], index=[4, 4, 1, 0], name="s")
    lines = series([line] * 4)

    res = touching_parts(shapes, lines)

    assert res.index.tolist() == [4, 4, 1, 0]
    assert res.name == "s" and res.crs == shapes.crs
    assert res.iloc[0].equals(box(0, 0, 1, 1)) and res.iloc[1].equals(res.iloc[0])
    assert res.iloc[2] is None and res.iloc[3] is None
    assert touching_parts(shapes, lines, 3).iloc[2].equals(box(0, 3, 1, 4))
    with pytest.raises(ValueError, match="length"):
        touching_parts(shapes, lines.iloc[:2])


def test_nearest_parts():
    square, other = box(0, 0, 10, 10), box(20, 0, 24, 4)
    lines = series(
        [
            LineString([(0, 0), (0, 10)]),
            LineString([(21, 1), (22, 1)]),
            LineString([(10, 0), (10, 10)]),
            Point(23, 3),
        ],
        index=["left", "a", "right", "b"],
    )
    polygons = series([square, other], index=[8, 3])

    res = nearest_parts(polygons, lines, [8, 3, 8, 3], spacing=0.5)

    assert res.index.tolist() == lines.index.tolist() and res.crs == polygons.crs
    assert res["left"].symmetric_difference(box(0, 0, 5, 10)).area < 1e-6
    assert res["right"].symmetric_difference(box(5, 0, 10, 10)).area < 1e-6
    assert res["a"].area + res["b"].area == pytest.approx(other.area)
    assert res["a"].intersection(res["b"]).area < 1e-9


def test_nearest_parts_one_line_and_errors():
    polygons = series([box(0, 0, 1, 1)])

    alone = nearest_parts(polygons, series([Point(0, 0)]), [0])
    far = nearest_parts(polygons, series([Point(0, 0), Point(99, 0)]), [0, 0])

    assert alone.iloc[0].equals(polygons.iloc[0])
    assert far.iloc[0].equals(polygons.iloc[0]) and far.iloc[1] is None
    with pytest.raises(ValueError, match="label"):
        nearest_parts(polygons, series([Point(0, 0)]), [7])
    with pytest.raises(ValueError, match="spacing"):
        nearest_parts(polygons, series([Point(0, 0)]), [0], spacing=0)


def test_side_buffers_of_an_almost_closed_line():
    xy = [(95.3, 92), (140.5, 60.4), (141, 55.9), (128.5, 46.2), (95.3 + 2e-10, 92)]
    lines = gpd.GeoSeries([LineString([(x + 898900, y + 6249900) for x, y in xy])])

    res = side_buffers(lines, 2.0, 2.0)

    assert res.is_valid.all()
    assert res.area[0] == pytest.approx(4 * lines.length[0], rel=0.1)
