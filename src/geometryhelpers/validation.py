import geopandas as gpd


def is_linestring(df: gpd.GeoSeries, multi=False) -> bool:
    """Check if a GeoSeries is of line geometry type"""
    ref = ["LineString", "MultiLineString"] if multi else "LineString"
    return is_geomtype(df, ref, multi)


def is_polygon(df: gpd.GeoSeries, multi=False) -> bool:
    """Check if a GeoSeries is of polygon geometry type"""
    ref = ["Polygon", "MultiPolygon"] if multi else "Polygon"
    return is_geomtype(df, ref, multi)


def is_point(df: gpd.GeoSeries, multi=False) -> bool:
    """Check if a GeoSeries is of point geometry type"""
    ref = ["Point", "MultiPoint"] if multi else "Point"
    return is_geomtype(df, ref, multi)


def is_geomtype(df: gpd.GeoSeries, geom_types: list[str] | str, multi: bool) -> bool:
    """Check if a GeoSeries is of a specific geometry type"""

    if isinstance(df, gpd.GeoSeries):
        geom_type = df.geom_type
    elif isinstance(df, gpd.GeoDataFrame):
        if df.geometry.name not in df.columns:
            raise ValueError("GeoDataFrame has no active geometry column")
        geom_type = df.geometry.geom_type
    else:
        raise TypeError("df must be a GeoSeries or GeoDataFrame")

    if multi and isinstance(geom_types, list):
        mask = geom_type.isin(geom_types)
        return mask.all()
    if not multi and isinstance(geom_types, str):
        mask = geom_type == geom_types
        return mask.all()
    raise ValueError(
        "if multi is True, geom_types must be a list of strings, if multi is False, "
        "geom_types must be a string"
    )
