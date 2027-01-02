import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString, Point, Polygon

from geometryhelpers import linear_positions


def test_linear_positions_are_computed_per_group_when_rows_are_interleaved(
    grouped_lines,
):
    result = linear_positions(grouped_lines, "group")

    np.testing.assert_allclose(result["_from"], [0.0, 0.0, 1 / 3])
    np.testing.assert_allclose(result["_to"], [1 / 3, 1.0, 1.0])


def test_linear_positions_keep_fast_path_for_sorted_groups(projected_crs):
    lines = gpd.GeoDataFrame(
        {
            "route": ["a", "a", "b"],
            "geometry": [
                LineString([(0, 0), (2, 0)]),
                LineString([(0, 0), (4, 0)]),
                LineString([(0, 0), (1, 0)]),
            ],
        },
        crs=projected_crs,
    )

    result = linear_positions(lines, "route")

    np.testing.assert_allclose(result["_from"], [0.0, 1 / 3, 0.0])
    np.testing.assert_allclose(result["_to"], [1 / 3, 1.0, 1.0])


def test_linear_positions_can_use_a_length_column(projected_crs):
    lines = gpd.GeoDataFrame(
        {
            "route": ["r", "r"],
            "length_m": [2.0, 3.0],
            "geometry": [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
            ],
        },
        crs=projected_crs,
    )

    result = linear_positions(lines, "route", length="length_m", relative=False)

    assert result["_from"].tolist() == [0.0, 2.0]
    assert result["_to"].tolist() == [2.0, 5.0]


@pytest.mark.parametrize("id_dtype", ["int64", "int64[pyarrow]", "string[pyarrow]"])
@pytest.mark.parametrize("length_dtype", ["float64", "double[pyarrow]"])
def test_linear_positions_last_group_with_nullable_dtypes(
    projected_crs, id_dtype, length_dtype
):
    lengths = [10.0, 30.0, 5.0, 1.0, 1.0, 2.0]
    lines = gpd.GeoDataFrame(
        {
            "route": [1, 1, 2, 3, 3, 3],
            "length_m": lengths,
            "geometry": [LineString([(0, 0), (x, 0)]) for x in lengths],
        },
        crs=projected_crs,
    ).astype({"route": id_dtype, "length_m": length_dtype})

    result = linear_positions(lines, "route", length="length_m")

    np.testing.assert_allclose(
        result["_from"].astype(float), [0.0, 0.25, 0.0, 0.0, 0.25, 0.5], rtol=1e-6
    )
    np.testing.assert_allclose(
        result["_to"].astype(float), [0.25, 1.0, 1.0, 0.25, 0.5, 1.0], rtol=1e-6
    )


# -------------------------------------------------------------------------------------
# line_substrings


def test_line_substrings_matches_shapely(projected_crs):
    from shapely.ops import substring

    from geometryhelpers import line_substrings

    lines = [
        LineString([(0, 0), (10, 0), (10, 10), (0, 10)]),
        LineString([(0, 0), (3, 4)]),
        LineString([(0, 0), (5, 0), (5, 0), (5, 5)]),
    ]
    parts = [
        (0, 0, 0.0, 1.0),
        (1, 0, 0.1, 0.5),
        (2, 0, 1 / 3, 2 / 3),
        (3, 0, 0.5, 0.5),
        (4, 1, 0.25, 0.75),
        (5, 2, 0.0, 0.5),
        (6, 2, 0.5, 1.0),
        (7, 2, 0.2, 0.7),
    ]
    geoms = gpd.GeoSeries(
        [lines[li] for _, li, _, _ in parts],
        index=[10 + i for i, *_ in parts],
        crs=projected_crs,
    )
    start = np.array([p[2] for p in parts])
    end = np.array([p[3] for p in parts])
    res = line_substrings(geoms, start, end)

    assert list(res.index) == list(geoms.index)
    assert res.crs == geoms.crs
    for got, (_, li, s, e) in zip(res, parts, strict=True):
        expected = substring(lines[li], s, e, normalized=True)
        assert got.geom_type == "LineString"
        assert got.length == pytest.approx(expected.length)
        # shapely gives a point for a part of zero length
        assert got.hausdorff_distance(expected) < 1e-9
    # the inner vertices are kept
    assert list(res.iloc[1].coords) == [(3.0, 0.0), (10.0, 0.0), (10.0, 5.0)]
    # zero length: two equal points
    assert list(res.iloc[3].coords) == [(10.0, 5.0), (10.0, 5.0)]


def test_line_substrings_z_and_absolute(projected_crs):
    from geometryhelpers import line_substrings

    geoms = gpd.GeoSeries(
        [LineString([(0, 0, 0), (10, 0, 10), (20, 0, 10)])] * 2, crs=projected_crs
    )
    res = line_substrings(geoms, [5, 12], [15, 50], normalized=False)
    assert list(res.iloc[0].coords) == [(5, 0, 5), (10, 0, 10), (15, 0, 10)]
    # end clipped to the line
    assert list(res.iloc[1].coords) == [(12, 0, 10), (20, 0, 10)]


def test_line_substrings_errors(projected_crs):
    from geometryhelpers import line_substrings

    geoms = gpd.GeoSeries([LineString([(0, 0), (1, 0)])], crs=projected_crs)
    with pytest.raises(ValueError, match="greater"):
        line_substrings(geoms, [0.6], [0.4])
    with pytest.raises(ValueError, match="length"):
        line_substrings(geoms, [0.1, 0.2], [0.5, 0.6])
    with pytest.raises(ValueError, match="NaN"):
        line_substrings(geoms, [np.nan], [0.5])
    with pytest.raises(ValueError, match="index"):
        line_substrings(geoms, pd.Series([0.1], index=[7]), [0.5])
    with pytest.raises(ValueError, match="LineString"):
        line_substrings(gpd.GeoSeries([MultiLineString([[(0, 0), (1, 0)]])]), [0], [1])


def test_line_substrings_missing_and_empty(projected_crs):
    from geometryhelpers import line_substrings

    line = LineString([(0, 0), (10, 0)])
    geoms = gpd.GeoSeries([LineString(), line, None], crs=projected_crs)
    res = line_substrings(geoms, [0, 0, 0], [1, 0.5, 1])
    assert res.isna().tolist() == [True, False, True]
    assert res.iloc[1].equals(LineString([(0, 0), (5, 0)]))


def test_line_substrings_no_extra_vertex_at_a_vertex(projected_crs):
    from geometryhelpers import line_substrings

    # many lines: the cumulated distances have rounding errors
    rng = np.random.default_rng(0)
    xy = rng.normal(0, 20, (3000, 2)).cumsum(axis=0) + 600_000
    geoms = gpd.GeoSeries(
        shapely.linestrings(xy, indices=np.repeat(np.arange(1000), 3)),
        crs=projected_crs,
    )
    coords = xy.reshape(1000, 3, 2)
    second = np.hypot(*(coords[:, 1] - coords[:, 0]).T)
    res = line_substrings(geoms, second, geoms.length, normalized=False)
    assert (shapely.get_num_coordinates(res.to_numpy()) == 2).all()
    res = line_substrings(geoms, np.zeros(1000), second, normalized=False)
    assert (shapely.get_num_coordinates(res.to_numpy()) == 2).all()


# median_line


def test_median_line_between_parallel_lines(projected_crs):
    from geometryhelpers import median_line

    a = gpd.GeoSeries(
        [LineString([(0, 0), (10, 0)]), LineString([(0, 0), (4, 3), (8, 0)])],
        index=[3, 1],
        crs=projected_crs,
    )
    b = gpd.GeoSeries(
        [LineString([(0, 4), (5, 4), (10, 4)]), LineString([(0, 2), (4, 5), (8, 2)])],
        index=[3, 1],
        crs=projected_crs,
    )
    res = median_line(a, b)
    assert res.index.tolist() == [3, 1]
    assert res.crs == a.crs
    assert res.iloc[0].equals_exact(LineString([(0, 2), (5, 2), (10, 2)]), 1e-9)
    assert res.iloc[1].equals_exact(LineString([(0, 1), (4, 4), (8, 1)]), 1e-9)


def test_median_line_pairs_the_same_fractions(projected_crs):
    from geometryhelpers import median_line

    # b is twice as long: its middle (10, 2) pairs with the middle of a (5, 0)
    a = gpd.GeoSeries([LineString([(0, 0), (10, 0)])], crs=projected_crs)
    b = gpd.GeoSeries([LineString([(0, 2), (20, 2)])], crs=projected_crs)
    res = median_line(a, b).iloc[0]
    assert res.equals_exact(LineString([(0, 1), (15, 1)]), 1e-9)
    assert shapely.line_interpolate_point(res, 0.5, normalized=True).equals(
        shapely.Point(7.5, 1)
    )


def test_median_line_z_missing_and_empty(projected_crs):
    from geometryhelpers import median_line

    a = gpd.GeoSeries(
        [LineString([(0, 0, 0), (10, 0, 10)]), None, LineString()],
        crs=projected_crs,
    )
    b = gpd.GeoSeries(
        [
            LineString([(0, 2, 2), (10, 2, 12)]),
            LineString([(0, 0), (1, 0)]),
            LineString([(0, 0), (1, 0)]),
        ],
        crs=projected_crs,
    )
    res = median_line(a, b)
    assert res.isna().tolist() == [False, True, True]
    assert res.iloc[0].has_z
    assert res.iloc[0].equals_exact(LineString([(0, 1, 1), (10, 1, 11)]), 1e-9)


def test_median_line_errors(projected_crs):
    from geometryhelpers import median_line

    a = gpd.GeoSeries([LineString([(0, 0), (1, 0)])], crs=projected_crs)
    with pytest.raises(ValueError, match="index"):
        median_line(a, a.set_axis([5]))
    with pytest.raises(ValueError, match="CRS"):
        median_line(a, a.set_crs(4326, allow_override=True))
    with pytest.raises(ValueError, match="LineString"):
        median_line(a, gpd.GeoSeries([shapely.Point(0, 0)], crs=projected_crs))


# join_lines, extend_lines, split_lines, distance_profile


def test_join_lines(projected_crs):
    from geometryhelpers import join_lines

    lines = gpd.GeoSeries(
        [
            LineString([(0, 0, 0), (1, 0, 1)]),
            LineString([(2, 0, 2), (1, 0, 1)]),  # reversed
            LineString([(5, 5, 0), (6, 5, 0)]),
        ],
        crs=projected_crs,
    )
    res = join_lines(lines, ["a", "a", "b"], reverse=[False, True, False])
    assert res.index.tolist() == ["a", "b"]
    assert res.crs == lines.crs
    assert res["a"].equals(LineString([(0, 0, 0), (1, 0, 1), (2, 0, 2)]))
    assert res["a"].has_z
    assert res["b"].equals(LineString([(5, 5), (6, 5)]))
    with pytest.raises(ValueError, match="consecutive"):
        join_lines(lines, ["a", "b", "a"])
    with pytest.raises(ValueError, match="empty"):
        join_lines(gpd.GeoSeries([LineString()]), [0])


def test_extend_lines(projected_crs):
    from geometryhelpers import extend_lines

    lines = gpd.GeoSeries(
        [LineString([(0, 0, 5), (1, 0, 6)]), LineString([(3, 3), (4, 4)])],
        index=[7, 8],
        crs=projected_crs,
    )
    res = extend_lines(
        lines, start=[shapely.Point(-1, 0), None], end=[None, shapely.Point(5, 5)]
    )
    assert res.index.tolist() == [7, 8]
    # the start point gets the Z of the first point of its line
    assert res[7].equals_exact(LineString([(-1, 0, 5), (0, 0, 5), (1, 0, 6)]), 0)
    assert res[8].equals(LineString([(3, 3), (4, 4), (5, 5)]))
    assert extend_lines(lines).equals(lines)


def test_split_lines(projected_crs):
    from geometryhelpers import split_lines

    lines = gpd.GeoSeries(
        [LineString([(0, 0), (10, 0)]), LineString([(0, 5), (4, 5)])],
        crs=projected_crs,
    )
    res = split_lines(lines, [0, 0], [7, 3])
    assert res["line"].tolist() == [0, 0, 0]
    assert res["part"].tolist() == [0, 1, 2]
    assert res["start"].tolist() == [0, 3, 7]
    assert res["end"].tolist() == [3, 7, 10]
    assert res.geometry.length.tolist() == [3, 4, 3]
    assert res.crs == lines.crs
    norm = split_lines(lines, [1], [0.25], normalized=True)
    assert norm.geometry.length.tolist() == [1, 3]


def test_distance_profile(projected_crs):
    from geometryhelpers import distance_profile

    a = gpd.GeoSeries([LineString([(0, 0), (25, 0)])], crs=projected_crs)
    b = gpd.GeoSeries([LineString([(0, 4), (30, 4)])], crs=projected_crs)
    res = distance_profile(a, b, 10)
    assert res["position"].tolist() == [0, 10, 20]
    assert res["distance"].tolist() == [4, 4, 4]
    assert res["position_b"].tolist() == [0, 10, 20]
    assert res["row"].tolist() == [0, 0, 0]
    with pytest.raises(ValueError, match="step"):
        distance_profile(a, b, 0)


def _located(points, lines, **kwargs):
    from geometryhelpers import locate_points

    return locate_points(
        gpd.GeoSeries(points, crs="EPSG:2154"),
        gpd.GeoSeries(lines, index=[f"l{i}" for i in range(len(lines))], crs=2154),
        **kwargs,
    )


def test_locate_points_gives_position_and_side():
    res = _located(
        [Point(2, 3), Point(8, -1), Point(5, 0), Point(12, 0)],
        [LineString([(0, 0), (10, 0)])],
    )
    assert res["line"].tolist() == ["l0"] * 4
    assert res["distance"].tolist() == [3, 1, 0, 2]
    assert res["position"].tolist() == [2, 8, 5, 10]
    assert res["side"].tolist() == [1, -1, 0, 0]


def test_locate_points_side_follows_the_direction_and_corners():
    res = _located([Point(2, 3)], [LineString([(10, 0), (0, 0)])])
    assert res["side"].tolist() == [-1]
    assert res["position"].tolist() == [8]
    # outside of a left turn: on the right of the line
    res = _located([Point(12, -2)], [LineString([(0, 0), (10, 0), (10, 10)])])
    assert res["position"].tolist() == [10]
    assert res["side"].tolist() == [-1]


def test_locate_points_multilinestring_positions_run_over_parts():
    lines = [
        MultiLineString([[(0, 0), (10, 0)], [(20, 0), (30, 0)]]),
        LineString([(0, 50), (10, 50)]),
    ]
    res = _located([Point(25, 1), Point(4, 49)], lines)
    assert res["line"].tolist() == ["l0", "l1"]
    assert res["position"].tolist() == [15, 4]
    assert res["side"].tolist() == [1, -1]


def test_locate_points_polygons_use_a_point_inside():
    res = _located(
        [Polygon([(2, 1), (6, 1), (6, 5), (2, 5)])],
        [LineString([(0, 0), (10, 0)])],
    )
    assert res["distance"].tolist() == [1]
    assert res["position"].tolist() == [4]
    assert res["side"].tolist() == [1]


def test_locate_points_missing_values_and_maximum_distance():
    res = _located(
        [Point(0, 100), None, Point(), Point(0, 1)],
        [None, LineString(), LineString([(0, 0), (10, 0)])],
        max_distance=5,
    )
    assert res["line"].tolist() == [pd.NA, pd.NA, pd.NA, "l2"]
    assert res["side"].isna().tolist() == [True, True, True, False]
    assert res["distance"].isna().tolist() == [True, True, True, False]


def test_locate_points_empty_inputs():
    assert len(_located([], [LineString([(0, 0), (1, 0)])])) == 0
    assert _located([Point(0, 0)], [])["line"].tolist() == [pd.NA]


def test_locate_points_rejects_bad_inputs():
    with pytest.raises(ValueError, match="LineString"):
        _located([Point(0, 0)], [Point(1, 1)])
    with pytest.raises(ValueError, match="max_distance"):
        _located([Point(0, 0)], [LineString([(0, 0), (1, 0)])], max_distance=0)


def _nearby(points, lines, max_distance, **kwargs):
    from geometryhelpers import nearby_lines

    return nearby_lines(
        gpd.GeoSeries(points, index=[f"p{i}" for i in range(len(points))], crs=2154),
        gpd.GeoSeries(lines, index=[f"l{i}" for i in range(len(lines))], crs=2154),
        max_distance,
        **kwargs,
    )


def test_nearby_lines_gives_all_the_lines_nearest_first():
    lines = [
        LineString([(0, 5), (10, 5)]),
        LineString([(10, 0), (0, 0)]),
        LineString([(0, 50), (10, 50)]),
    ]
    res = _nearby([Point(2, 1), Point(8, 5), Point(0, 90)], lines, 10)
    assert res.index.tolist() == ["p0", "p0", "p1", "p1"]
    assert res["line"].tolist() == ["l1", "l0", "l0", "l1"]
    assert res["distance"].tolist() == [1, 4, 0, 5]
    assert res["position"].tolist() == [8, 2, 8, 2]
    assert res["side"].tolist() == [-1, -1, 0, -1]

    nearest = _nearby([Point(2, 1), Point(8, 5)], lines, 10, max_lines=1)
    assert nearest["line"].tolist() == ["l1", "l0"]


def test_nearby_lines_distance_is_inclusive():
    line = [LineString([(0, 0), (10, 0)])]
    assert len(_nearby([Point(5, 3)], line, 3)) == 1
    assert len(_nearby([Point(5, 3)], line, 2.9)) == 0


def test_nearby_lines_multilinestring_is_given_once():
    lines = [
        LineString([(0, 3), (30, 3)]),
        MultiLineString([[(0, 0), (10, 0)], [(12, 0), (30, 0)]]),
    ]
    res = _nearby([Point(11.5, 1)], lines, 10)
    assert res["line"].tolist() == ["l1", "l0"]
    # over the first part, at the start of the second one
    assert res["position"].tolist() == [10, 11.5]


def test_nearby_lines_first_one_is_the_nearest_line():
    rng = np.random.default_rng(0)
    points = [Point(*xy) for xy in rng.random((200, 2)) * 100]
    lines = [LineString(xy) for xy in rng.random((80, 3, 2)) * 100]
    res = _nearby(points, lines, 15)
    first = res[~res.index.duplicated()]
    near = _located(points, lines, max_distance=15)
    near = near.set_axis([f"p{i}" for i in range(200)]).dropna()
    assert first["line"].tolist() == near["line"].tolist()
    for column in ("distance", "position", "side"):
        np.testing.assert_allclose(
            first[column].to_numpy(float), near[column].to_numpy(float)
        )
    # as many pairs as all the distances give
    every = shapely.distance(np.array(points)[:, None], np.array(lines)[None])
    assert len(res) == (every <= 15).sum()


def test_nearby_lines_missing_values_and_empty_inputs():
    line = LineString([(0, 0), (10, 0)])
    res = _nearby([None, Point(), Point(0, 1)], [None, LineString(), line], 5)
    assert res.index.tolist() == ["p2"]
    assert res["line"].tolist() == ["l2"]
    assert _nearby([], [line], 5).empty
    assert _nearby([Point(0, 0)], [], 5).empty


def test_nearby_lines_rejects_bad_inputs():
    line = [LineString([(0, 0), (10, 0)])]
    with pytest.raises(ValueError, match="Point"):
        _nearby(line, line, 5)
    with pytest.raises(ValueError, match="LineString"):
        _nearby([Point(0, 0)], [Point(0, 0)], 5)
    for distance in (0, np.inf, np.nan):
        with pytest.raises(ValueError, match="max_distance"):
            _nearby([Point(0, 0)], line, distance)
    with pytest.raises(ValueError, match="max_lines"):
        _nearby([Point(0, 0)], line, 5, max_lines=0)


def _rays(lines, **kwargs):
    from geometryhelpers import perpendicular_rays

    return perpendicular_rays(gpd.GeoSeries(lines, crs=2154), **kwargs)


def test_perpendicular_rays_on_both_sides_with_offsets():
    res = _rays(
        [LineString([(0, 0), (10, 0)])],
        step=4,
        length=3,
        start_offset=1,
        end_offset=1,
    )
    assert res["position"].tolist() == [1, 1, 5, 5, 9, 9]
    assert res["side"].tolist() == [1, -1] * 3
    assert res.geometry.iloc[0].equals(LineString([(1, 0), (1, 3)]))
    assert res.geometry.iloc[1].equals(LineString([(1, 0), (1, -3)]))
    assert res.crs == "EPSG:2154"


def test_perpendicular_rays_multilines_short_and_missing_lines():
    res = _rays(
        [
            None,
            LineString([(0, 0), (1, 0)]),
            MultiLineString([[(0, 0), (10, 0)], [(20, 0), (20, 10)]]),
            LineString(),
        ],
        step=15,
        length=[1, 1, 2, 1],
        start_offset=[0, 2, 0, 0],
    )
    assert res["row"].tolist() == [2, 2, 2, 2]
    assert res["position"].tolist() == [0, 0, 15, 15]
    assert res.geometry.iloc[2].equals(LineString([(20, 5), (18, 5)]))


def test_perpendicular_rays_rejects_bad_values_and_accepts_empty_input():
    assert len(_rays([], step=5, length=10)) == 0
    with pytest.raises(ValueError, match="step"):
        _rays([LineString([(0, 0), (1, 0)])], step=0, length=10)
    with pytest.raises(ValueError, match="length"):
        _rays([LineString([(0, 0), (1, 0)])], step=1, length=0)


def test_ray_distances_in_a_street_between_buildings():
    from geometryhelpers import perpendicular_rays, ray_distances

    street = gpd.GeoSeries([LineString([(0, 0), (20, 0)])], crs=2154)
    rays = perpendicular_rays(street, step=10, length=30)
    buildings = gpd.GeoSeries(
        [
            Polygon([(-5, 5), (15, 5), (15, 9), (-5, 9)]),
            Polygon([(-5, -8), (5, -8), (5, -6), (-5, -6)]),
            Polygon([(-5, 12), (25, 12), (25, 15), (-5, 15)]),
            # passage over the street, around the point at 20
            Polygon([(18, -2), (22, -2), (22, 2), (18, 2)]),
            None,
        ],
        index=["north", "south", "back", "bridge", "none"],
        crs=2154,
    )
    res = ray_distances(rays.geometry, buildings)
    assert res["obstacle"].tolist() == [
        "north",
        "south",
        "north",
        pd.NA,
        "back",
        pd.NA,
    ]
    np.testing.assert_allclose(res["distance"], [5, 6, 5, np.nan, 12, np.nan])
    assert res["covered"].tolist() == [False] * 4 + [True, True]


def test_ray_distances_lines_bowtie_and_empty_inputs():
    from geometryhelpers import ray_distances

    rays = gpd.GeoSeries([LineString([(0, 0), (0, 10)]), None], index=[7, 8], crs=2154)
    wall = gpd.GeoSeries([LineString([(-1, 4), (1, 4)])], crs=2154)
    res = ray_distances(rays, wall)
    assert res.index.tolist() == [7, 8]
    assert res["distance"].iloc[0] == 4
    assert not res["covered"].any()
    bowtie = gpd.GeoSeries([Polygon([(-1, 3), (1, 5), (1, 3), (-1, 5)])], crs=2154)
    assert ray_distances(rays, bowtie)["distance"].iloc[0] == pytest.approx(4)
    assert ray_distances(rays, gpd.GeoSeries([], crs=2154))["distance"].isna().all()
    assert len(ray_distances(rays.iloc[:0], wall)) == 0
    with pytest.raises(ValueError, match="CRS"):
        ray_distances(rays, wall.set_crs(3857, allow_override=True))


def test_ray_distances_leaves_the_obstacles_untouched(monkeypatch):
    from geometryhelpers import ray_distances

    def forbidden(*args, **kwargs):
        raise AssertionError("obstacles shared between threads must not change")

    # preparing then releasing shared geometries crashed concurrent calls
    monkeypatch.setattr(shapely, "prepare", forbidden)
    monkeypatch.setattr(shapely, "destroy_prepared", forbidden)
    rays = gpd.GeoSeries([LineString([(0, 0), (0, 10)])], crs=2154)
    around = gpd.GeoSeries([shapely.box(-1, -1, 1, 1)], crs=2154)

    assert ray_distances(rays, around)["covered"].all()


def test_extend_lines_without_any_line():
    from geometryhelpers import extend_lines

    for lines in ([], [None], [LineString()]):
        series = gpd.GeoSeries(lines, crs=2154)
        result = extend_lines(series, series.copy() if not lines else [None])
        assert len(result) == len(lines)


def test_ray_distances_as_geos_on_random_shapes(projected_crs):
    from geometryhelpers import ray_distances

    rng = np.random.default_rng(0)
    base = np.array([890_000.0, 6_250_000.0])
    # integer coordinates: rays through corners and along edges
    corner = base + rng.integers(0, 100, (60, 2))
    size = rng.integers(1, 8, (60, 2))
    boxes = shapely.box(*corner.T, *(corner + size).T)
    ends = base + rng.integers(0, 100, (60, 2, 2))
    holed = shapely.difference(boxes[:5], shapely.buffer(boxes[:5], -0.4))
    shapes = gpd.GeoSeries(
        [*boxes, *shapely.linestrings(ends), *holed, *shapely.points(ends[:10, 0])],
        crs=projected_crs,
    )
    start = base + rng.integers(0, 100, (600, 2))
    step = rng.integers(-20, 21, (600, 2))
    step[:200, 0] = 0
    step[200:400, 1] = 0
    step[(step == 0).all(axis=1)] = 1
    lines = [*shapely.linestrings(np.stack([start, start + step], axis=1))]
    lines.append(shapely.LineString([base, base + (50, 0), base + (50, 50)]))
    rays = gpd.GeoSeries(lines, crs=projected_crs)

    res = ray_distances(rays, shapes)

    origin = shapely.get_point(rays.to_numpy(), 0)
    expected = np.full(len(rays), np.inf)
    for shape in shapes:
        touched = shapely.intersection(rays.to_numpy(), shape)
        distance = shapely.distance(origin, touched)
        inside = shape.geom_type != "LineString" and shape.geom_type != "Point"
        if inside:
            distance[shapely.within(origin, shape)] = np.nan
        expected = np.fmin(expected, distance)
    expected[np.isinf(expected)] = np.nan
    np.testing.assert_allclose(res["distance"], expected, atol=1e-6, equal_nan=True)


def test_line_vectors():
    from geometryhelpers import bearing, line_vectors

    lines = gpd.GeoSeries(
        [LineString([(0, 0), (10, 0), (10, 10)]), None, LineString([(0, 0), (0, 4)])],
        index=["a", "b", "c"],
        crs=2154,
    )
    whole = line_vectors(lines)
    assert whole.index.tolist() == ["a", "b", "c"]
    assert whole.loc["a"].tolist() == [10, 10] and whole.loc["b"].isna().all()
    # positions out of a line are its ends
    assert line_vectors(lines, 5, 15).loc["a"].tolist() == [5, 5]
    assert line_vectors(lines, -5, 99).loc["c"].tolist() == [0, 4]
    # from the end of each line
    back = line_vectors(lines, lines.length, lines.length - 2)
    assert back.loc["a"].tolist() == [0, -2] and back.loc["c"].tolist() == [0, -2]
    assert bearing(back["dx"], back["dy"])["a"] == 180
    with pytest.raises(ValueError, match="per line"):
        line_vectors(lines, [1, 2])


def test_replace_ends():
    from geometryhelpers import replace_ends

    lines = gpd.GeoSeries(
        [
            LineString([(0, 0, 1), (5, 0, 2), (9, 0, 3)]),
            LineString([(0, 0), (9, 0)]),
            None,
            LineString([(1, 1), (2, 2)]),
        ],
        index=[3, 2, 1, 0],
        crs=2154,
    )
    start = [Point(0, 1), None, Point(0, 0), None]
    end = gpd.GeoSeries([Point(9, 1, 7), Point(8, 8), None, None])
    res = replace_ends(lines, start, end)
    assert res.index.tolist() == [3, 2, 1, 0] and res.crs == lines.crs
    # without Z, the point keeps the Z of the one it replaces
    assert list(res[3].coords) == [(0, 1, 1), (5, 0, 2), (9, 1, 7)]
    assert list(res[2].coords)[1][:2] == (8, 8)
    assert res[1] is None and res[0].equals(lines[0])
    assert replace_ends(lines).equals(lines)
    flat = replace_ends(lines[1:2], end=[Point(8, 8)])
    assert not flat.has_z.any()
    with pytest.raises(ValueError, match="length of lines"):
        replace_ends(lines, start[1:])


# side_distances
def test_side_distances_sides_parts_and_labels(projected_crs):
    from geometryhelpers import side_distances

    lines = gpd.GeoSeries(
        [LineString([(0, 0), (10, 0)]), None, LineString([(10, 0), (0, 0)])],
        index=["a", "b", "c"],
        crs=projected_crs,
    )
    wall = gpd.GeoSeries([LineString([(-5, 3), (4.5, 3)])], crs=projected_crs)

    res = side_distances(lines, wall, step=4, max_distance=5)

    assert res["line"].tolist() == ["a", "a", "a", "c", "c", "c"]
    assert res["start"].tolist() == [0, 4, 8] * 2
    assert res["end"].tolist() == [4, 8, 10] * 2
    # the same wall is on the left of a line, and on the right of the reversed one
    np.testing.assert_allclose(res["left"], [3, 3, np.nan] + [np.nan] * 3)
    np.testing.assert_allclose(res["right"], [np.nan] * 3 + [np.nan, 3, 3])


def test_side_distances_close_to_rays(projected_crs):
    from shapely import box

    from geometryhelpers import RayCaster, perpendicular_rays, side_distances

    lines = gpd.GeoSeries([LineString([(0, 0), (40, 3)])], crs=projected_crs)
    houses = gpd.GeoSeries(
        [box(5, 6, 15, 12), box(18, 9, 38, 12), box(0, -9, 40, -5)], crs=projected_crs
    )
    rays = perpendicular_rays(lines, 1.0, 30.0, geometry=False)
    hits = RayCaster(houses).first(rays)["distance"]
    expected = hits.groupby([rays["side"], (rays["position"] // 2).astype(int)]).min()

    res = side_distances(lines, houses, 2.0, 30.0, spacing=0.1)

    for side, name in ((1, "left"), (-1, "right")):
        one = expected[side].reindex(range(4, 7))
        np.testing.assert_allclose(res[name].iloc[4:7], one, atol=0.15)


def test_side_distances_without_the_lines_themselves(projected_crs):
    from geometryhelpers import side_distances

    lines = gpd.GeoSeries(
        [LineString([(0, 0), (4, 0)]), LineString([(0, 6), (4, 6)])],
        crs=projected_crs,
    )

    res = side_distances(lines, lines, 4, 10, on_line=False)

    np.testing.assert_allclose(res["left"], [6, np.nan])
    np.testing.assert_allclose(res["right"], [np.nan, 6])
    assert side_distances(lines, lines, 4, 10)["right"].tolist() == [0, 0]


def test_side_distances_empty_and_errors(projected_crs):
    from geometryhelpers import side_distances

    lines = gpd.GeoSeries([LineString([(0, 0), (4, 0)])], crs=projected_crs)
    nothing = gpd.GeoSeries([], crs=projected_crs)

    assert side_distances(nothing, lines, 2, 5).empty
    far = side_distances(lines, nothing, 2, 5)[["left", "right"]]
    assert far.isna().to_numpy().all()
    with pytest.raises(ValueError, match="step"):
        side_distances(lines, lines, 0, 5)
    with pytest.raises(ValueError, match="CRS"):
        side_distances(lines, lines.set_crs(2154, allow_override=True), 2, 5)
    with pytest.raises(TypeError, match="others"):
        side_distances(lines, lines.to_numpy(), 2, 5)


def test_side_distances_by_line():
    from geometryhelpers import side_distances

    lines = gpd.GeoSeries.from_wkt(["LINESTRING (0 0, 4 0)", "LINESTRING (0 9, 4 9)"])
    walls = gpd.GeoSeries.from_wkt(["LINESTRING (0 4, 4 4)"])

    res = side_distances(lines, walls, 4, [3, 6])

    assert res["left"].isna().all()
    assert res["right"].isna().tolist() == [True, False]
    with pytest.raises(ValueError, match="max_distance"):
        side_distances(lines, walls, 4, [3, np.nan])


def test_side_distances_of_a_line_that_comes_back():
    # GEOS makes an empty buffer around a part of it
    from geometryhelpers import side_distances

    lines = gpd.GeoSeries.from_wkt(["LINESTRING (0 0, 50 0, 90 5, 50 0, 0 0)"])
    walls = gpd.GeoSeries.from_wkt(["LINESTRING (-5 8, 95 8)"])

    res = side_distances(lines, walls, 10, 20)

    assert res["left"].between(3, 8.1).any()
    near = res[res["end"] < 45]
    assert near["left"].to_numpy() == pytest.approx(8)
