import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, MultiLineString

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
