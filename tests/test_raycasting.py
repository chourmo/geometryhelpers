"""RayCaster: obstacles prepared once, rays cast several times."""

from concurrent.futures import ThreadPoolExecutor

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely import LineString, Point, box

from geometryhelpers import RayCaster, ray_distances, raycasting

WALLS = gpd.GeoSeries(
    [box(10, -5, 20, 5), None, LineString([(5, -5), (5, 5)]), Point(8, 0)],
    index=["house", "none", "fence", "post"],
    crs=2154,
)


def vectors(*rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["x", "y", "dx", "dy"], dtype="float64")


def random_rays(count: int, seed: int = 0) -> pd.DataFrame:
    random = np.random.default_rng(seed)
    start = random.uniform(0, 1000, (count, 2))
    return vectors(*np.hstack([start, random.uniform(-40, 40, (count, 2))]))


@pytest.fixture
def houses() -> gpd.GeoSeries:
    x, y = np.random.default_rng(1).uniform(0, 1000, (2, 500))
    return gpd.GeoSeries(shapely.box(x, y, x + 15, y + 10), crs=2154)


def test_first():
    caster = RayCaster(WALLS)
    rays = vectors([0, 0, 30, 0], [0, 0, 3, 0], [6, 1, 30, 0], [15, 0, 30, 0])
    rays.index = [4, 3, 2, 1]
    res = caster.first(rays)
    assert res.index.tolist() == [4, 3, 2, 1]
    assert res["distance"].tolist() == pytest.approx(
        [5, np.nan, 4, np.nan], nan_ok=True
    )
    assert res["obstacle"].fillna("").tolist() == ["fence", "", "house", ""]
    assert res["covered"].tolist() == [False, False, False, True]


def test_crossings():
    res = RayCaster(WALLS).crossings(vectors([0, 0, -9, 0], [0, 0, 30, 0]))
    assert res["ray"].tolist() == [1, 1, 1, 1]
    assert res["obstacle"].tolist() == ["fence", "post", "house", "house"]
    assert res["distance"].tolist() == pytest.approx([5, 8, 10, 20])
    # the outline is also touched from the inside
    res = RayCaster(WALLS).crossings(vectors([15, 0, 30, 0]))
    assert res["distance"].tolist() == [5]


def test_crossings_count_the_vertex_of_a_line_once():
    # whatever the rounding of the distances to its two segments
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    far = 12.3456785 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    side = 5 * np.stack([-np.sin(angle), np.cos(angle)], axis=1)
    lines = shapely.linestrings(np.stack([far + side, far, 1.1 * far - side], axis=1))
    caster = RayCaster(gpd.GeoSeries(lines))
    res = caster.crossings(vectors(*np.hstack([0 * far, 2 * far])))
    own = res[res["ray"] == res["obstacle"].astype(int)]
    assert len(own) == 400
    assert own["distance"].tolist() == pytest.approx([12.3456785] * 400)


def test_vectors_and_geometries_give_the_same_result(houses):
    rays = random_rays(2000)
    start = rays[["x", "y"]].to_numpy()
    lines = np.stack([start, start + rays[["dx", "dy"]].to_numpy()], axis=1)
    lines = gpd.GeoSeries(shapely.linestrings(lines), crs=2154)
    expected = ray_distances(lines, houses)
    caster = RayCaster(houses)
    pd.testing.assert_frame_equal(caster.first(lines), expected)
    pd.testing.assert_frame_equal(caster.first(rays), expected)
    # the first crossing, for the rays that do not start in a house
    first = caster.crossings(rays).drop_duplicates("ray").set_index("ray")["distance"]
    outside = expected.loc[~expected["covered"], "distance"].dropna()
    assert first.reindex(outside.index).tolist() == pytest.approx(outside.tolist())


def test_chunks_and_threads(houses, monkeypatch):
    rays = random_rays(3000)
    caster = RayCaster(houses)
    first, crossings = caster.first(rays), caster.crossings(rays)
    monkeypatch.setattr(raycasting, "_CHUNK", 170)
    for threads in (1, 4, 0):
        shared = RayCaster(houses, threads=threads)
        pd.testing.assert_frame_equal(shared.first(rays), first)
        pd.testing.assert_frame_equal(shared.crossings(rays), crossings)
    # one object used by several threads
    with ThreadPoolExecutor(4) as pool:
        for res in pool.map(caster.first, [rays] * 8):
            pd.testing.assert_frame_equal(res, first)


def test_bent_missing_and_flat_rays():
    lines = [LineString([(0, 9), (0, 0), (30, 0)]), None, LineString([(0, 0), (0, 0)])]
    res = RayCaster(WALLS).first(gpd.GeoSeries(lines, crs=2154))
    assert res["obstacle"].fillna("").tolist() == ["fence", "", ""]
    res = RayCaster(WALLS).first(vectors([0, 0, np.nan, 0], [0, 0, 0, 0], [0, 0, 9, 0]))
    assert res["obstacle"].fillna("").tolist() == ["", "", "fence"]


def test_empty_inputs():
    none = RayCaster(WALLS.iloc[:0])
    assert len(none) == 0
    assert none.first(vectors([0, 0, 1, 0]))["distance"].isna().all()
    assert none.crossings(vectors([0, 0, 1, 0])).empty
    assert RayCaster(WALLS).first(vectors()).empty
    assert RayCaster(WALLS).crossings(vectors()).empty


def test_length_repr_and_errors():
    caster = RayCaster(WALLS)
    assert len(caster) == 3
    assert repr(caster) == "<RayCaster: 3 obstacles, 5 segments, crs=EPSG:2154>"
    with pytest.raises(TypeError):
        RayCaster(WALLS.to_list())
    with pytest.raises(ValueError):
        RayCaster(WALLS, threads=-1)
    with pytest.raises(TypeError):
        caster.first([1, 2])
    with pytest.raises(ValueError, match="dy"):
        caster.first(vectors([0, 0, 1, 0]).drop(columns="dy"))
    with pytest.raises(ValueError, match="CRS"):
        caster.first(gpd.GeoSeries([LineString([(0, 0), (1, 0)])], crs=3857))
