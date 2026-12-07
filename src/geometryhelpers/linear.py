import geopandas as gpd

from .validation import is_linestring


def _linear_positions_fast_path(res, id, relative):
    """Compute positions when IDs are sorted and groups are contiguous."""
    # with nullable dtypes (pyarrow), comparing to the shifted NA gives NA:
    # the first and last rows always start and end a group
    group_start = res[id].ne(res[id].shift()).fillna(True).astype(bool)
    cumulative = res["_to"].cumsum()
    offsets = cumulative.shift(1).where(group_start).ffill().fillna(0)
    res["_to"] = cumulative - offsets
    group_end = res[id].ne(res[id].shift(-1)).fillna(True).astype(bool)
    group_max = res["_to"].where(group_end).bfill()

    if relative:
        res["_to"] = res["_to"].div(group_max).astype("float32[pyarrow]")
    res["_from"] = res["_to"].shift(1)
    res.loc[
        group_start | res["_from"].isna(),
        "_from",
    ] = 0
    return res


def _linear_positions_groupby_path(res, id, relative):
    """Compute positions when IDs are not contiguous."""
    grp = res.groupby(id, as_index=False, sort=False)["_to"]
    group_max = grp.transform("sum")
    res["_to"] = grp.agg("cumsum")

    if relative:
        res["_to"] = res["_to"].div(group_max).astype("float32[pyarrow]")
    res["_from"] = res.groupby(id, sort=False)["_to"].shift(1).fillna(0)
    return res


def linear_positions(df: gpd.GeoDataFrame, id, length=None, relative=True):
    """Create linear positions on a dataframe with id and pos columns"""

    if not is_linestring(df, multi=True):
        raise ValueError("Dataframe must contain linestring geometries")

    res = df[[id]].copy()
    if length is None or length not in df:
        res["_to"] = df.geometry.length
    else:
        res["_to"] = df[length]

    is_grouped = res[id].is_monotonic_increasing
    if is_grouped:
        res = _linear_positions_fast_path(res, id, relative)
    else:
        res = _linear_positions_groupby_path(res, id, relative)
    return res[["_from", "_to"]]
