import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely

from geometryhelpers import match_linestrings


def one_way(*lines) -> gpd.GeoDataFrame:
    df = gpd.GeoDataFrame(
        {"direction": pd.array([True] * len(lines), dtype="bool[pyarrow]")},
        geometry=[shapely.LineString(line) for line in lines],
        crs=2154,
    )
    df.attrs = {"direction": "direction", "forward": True, "backward": False}
    df.attrs["bidi"] = None
    return df


# the bearings of the street and of the line are on both sides of each axis, as
# 359 and 1 degrees around the north
@pytest.mark.parametrize("bearing", [0, 90, 180, 270])
def test_one_way_directions(bearing):
    angle = np.radians(bearing)
    along = np.array((np.sin(angle), np.cos(angle)))
    side = np.array((along[1], -along[0]))
    ends = [np.zeros(2), 100 * along + 0.4 * side]
    street = one_way(ends)
    line = [side, 100 * along + 0.6 * side]
    # lines far away, so that the box of the lines holds the street
    far = [[(-1000, -1000), (-999, -999)], [(1000, 1000), (1001, 1001)]]

    same = match_linestrings(street, one_way(line, *far), 5, 30, 30)
    opposite = match_linestrings(street, one_way(line[::-1], *far), 5, 30, 30)

    assert same["other_id"].tolist() == [0]
    assert len(opposite) == 0


def test_street_outside_the_box_of_the_lines():
    # parallel to the line, 2 m away: outside its bounding box
    street = one_way([(0, 0), (100, 0)])
    line = one_way([(0, 2), (100, 2)])

    res = match_linestrings(street, line, 5, 30, 30)

    assert res[["ref_id", "other_id"]].values.tolist() == [[0, 0]]
