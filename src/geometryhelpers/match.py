import geopandas as gpd

from .angle import angle_diff
from .geometryhelpers import pairs_by_distance, vectors_on_lines
from .validation import is_linestring


def match_linestrings(
    df: gpd.GeoDataFrame,
    other: gpd.GeoDataFrame,
    interval: float,
    distance: float,
    angle: float,
    geometry: bool = False,
) -> gpd.GeoDataFrame:
    """
    Match two geodataframes based on direction and points at interval distance and
    angle.

    Arguments :
        - df, other, two streets modal geodataframe, with attributes
        - interval : float, distance between points to create on the geometries
        - distance : float, maximum distance between points from other and df to be
          considered a match
        - angle : float, maximum angle difference between points to be considered a
          match
        - geometry : bool, if True, a linestring geometry is created between the matched
          points

    Returns :
        a dataframe with the matched pairs and their linear positions, Multiindex is df
        index and other index.
    """

    # validate that df and other are geodataframes of linestrings
    if not is_linestring(df):
        raise ValueError("df must be a geodataframe of linestrings")
    if not is_linestring(other):
        raise ValueError("other must be a geodataframe of linestrings")
    # validate attributes in dataframe
    _validate_attrs(df, "direction")
    _validate_attrs(other, "direction")

    df_dir = df.attrs["direction"]
    other_dir = other.attrs["direction"]
    sfx = ("ref", "other")
    ref_sfx, other_sfx = sfx

    # Select rows from df within distance of the bounding box of other
    bbox = other.total_bounds
    filtered = df.cx[
        bbox[0] - distance : bbox[2] + distance,
        bbox[1] - distance : bbox[3] + distance,
    ]
    _l = vectors_on_lines(filtered, interval, "angle")
    _r = vectors_on_lines(other, interval, "angle")
    if other_dir == df_dir:
        _r = _r.rename(columns={other_dir: other_dir + "_" + other_sfx})
        other_dir = other_dir + "_" + other_sfx

    pairs = pairs_by_distance(_l, _r, distance, sfx, geometry)
    ptgeom = "point_geometry"
    ptgeom_other = "point_geometry_" + other_sfx
    pairs["_dist"] = pairs[ptgeom_other].distance(pairs[ptgeom])

    if geometry:
        pairs = pairs.rename(columns={"link_geometry": "geometry"})
        pairs = pairs.set_geometry("geometry", crs=df.crs)

    # filter by distance to remove duplicates ref > other
    # filter the shortest distance from ref to other at position
    pairs = pairs.reset_index()
    cols = ["other_id", "pos" + "_" + other_sfx, "ref_id"]
    pairs = pairs.sort_values(cols + ["_dist"], ascending=True)
    pairs = pairs.drop_duplicates(cols, keep="first").set_index(["ref_id", "other_id"])

    # replace distance between points by distance from other point to ref line
    pairs["_dist"] = pairs["point_geometry_" + other_sfx].distance(
        pairs[df.geometry.name + "_" + ref_sfx]
    )
    pairs = pairs.drop(
        columns=[
            ptgeom,
            df.geometry.name + "_" + ref_sfx,
            other.geometry.name + "_" + other_sfx,
            ptgeom_other,
        ]
    )

    # prune by angle difference
    _diff = angle_diff(
        pairs["angle_" + ref_sfx],
        pairs["angle_" + other_sfx],
        symmetric=True,
    )
    pairs = pairs.loc[_diff <= angle]

    # prune by compatible directions
    pairs = _filter_directions(
        pairs,
        "angle_" + ref_sfx,
        "angle_" + other_sfx,
        df_dir,
        other_dir,
        df.attrs,
        other.attrs,
    )

    pairs = _filter_distance(
        pairs, "ref_id", "pos_ref", "other_id", "pos_other", "_dist"
    )
    pairs = pairs.reset_index()
    cols = ["other_id", "pos_other"]
    pairs = pairs.sort_values(cols + ["_dist"]).drop_duplicates(cols, keep="first")

    # keep only one pair per other_id and ref_id, keep the first one in consecutive
    # order
    mask = pairs["other_id"] == pairs["other_id"].shift(1)
    mask &= pairs["ref_id"] == pairs["ref_id"].shift(1)
    pairs = pairs.loc[~mask]

    drop_cols = [
        "angle_" + ref_sfx,
        "angle_" + other_sfx,
        df_dir,
        other_dir,
        "intervals_" + ref_sfx,
        "intervals_" + other_sfx,
        "_dist",
    ]
    pairs = pairs.drop(columns=drop_cols)

    return pairs.reset_index(drop=True)


def _validate_attrs(df, values: str | list[str]):
    """Validate that df has attributes and has all values"""
    if df.attrs is None:
        raise ValueError("Dataframe has no attributes")
    if isinstance(values, str):
        values = [values]
    for val in values:
        if val not in df.attrs:
            raise ValueError(f"Dataframe has no attribute '{val}'")


def _filter_distance(pairs, refid, posref, otherid, posother, dist):
    """Filter references if a ref/other pair never has the smallest distance"""

    cols = [otherid, posother]
    pairs["ismin"] = pairs.groupby(cols)[dist].transform("min")
    pairs["ismin"] = pairs[dist] == pairs["ismin"]

    # do not consider equal min for first and last point as they could share an end
    # point
    pairs["dominated"] = pairs["ismin"]
    pairs["dominated"] &= ~_is_startend_point(pairs, posref, "intervals_ref")
    pairs["dominated"] &= ~_is_startend_point(pairs, posother, "intervals_other")
    pairs["dominated"] = ~pairs["dominated"]

    cols = [refid, otherid]
    pairs["dominated"] = pairs.groupby(cols)["dominated"].transform("all")
    pairs = pairs.loc[~pairs["dominated"]]

    # filter first and last point by shortest distance
    pairs["startendref"] = ~(_is_startend_point(pairs, posref, "intervals_ref"))
    pairs["startendother"] = ~(_is_startend_point(pairs, posother, "intervals_other"))

    mask = ~(_is_startend_point(pairs, posref, "intervals_ref"))
    mask &= ~(_is_startend_point(pairs, posother, "intervals_other"))
    mask |= pairs["ismin"]
    pairs = pairs.loc[mask]

    return pairs.drop(columns=["ismin", "dominated", "startendref", "startendother"])


def _filter_directions(pairs, angle_l, angle_r, dir_l, dir_r, attrs_l, attrs_r):
    """Prune pairs that are on the same direction"""

    _l = len(pairs)

    # the difference of bearings wraps: 359 and 1 degrees are the same direction
    same_dir_mask = angle_diff(pairs[angle_l], pairs[angle_r]) < 90
    same_dir_mask = same_dir_mask.astype("bool[pyarrow]")

    bidi_mask = _nullbool_equal(pairs[dir_l], attrs_l["bidi"])
    bidi_mask |= _nullbool_equal(pairs[dir_r], attrs_r["bidi"])

    df_fwd_mask = _nullbool_equal(pairs[dir_l], attrs_l["forward"])
    other_fwd_mask = _nullbool_equal(pairs[dir_r], attrs_r["forward"])
    df_bwd_mask = _nullbool_equal(pairs[dir_l], attrs_l["backward"])
    other_bwd_mask = _nullbool_equal(pairs[dir_r], attrs_r["backward"])

    fwd_mask = (same_dir_mask) & (df_fwd_mask) & (other_fwd_mask)
    fwd_mask |= (~same_dir_mask) & (df_bwd_mask) & (other_fwd_mask)

    bwd_mask = (same_dir_mask) & (df_bwd_mask) & (other_bwd_mask)
    bwd_mask |= (~same_dir_mask) & (df_fwd_mask) & (other_bwd_mask)

    pairs = pairs.loc[bidi_mask | fwd_mask | bwd_mask]

    return pairs


def _is_startend_point(df, pos, interval):
    return (df[pos] == 0) | (df[pos] == df[interval] - 1)


def _nullbool_equal(df, value):
    """Compare a nullable boolean series to a value (True, False, or None)"""
    if value is True:
        return df
    elif value is False:
        return ~df
    elif value is None:
        return df.isna()
    else:
        raise ValueError("value must be True, False, or None")
