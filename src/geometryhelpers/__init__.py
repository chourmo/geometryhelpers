"""Geometry helpers package."""

from .angle import angle_diff, bearing, degree_to_radian, radian_to_degree
from .distance import geographic_distance, nearest_points, pythagore_distance
from .geometry import (
    Linestrings,
    Points,
    connect_points,
    end_coordinates,
    first_point,
    group_boundingbox,
    last_point,
)
from .geometryhelpers import (
    line_between_pts,
    merge,
    pairs,
    pairs_by_distance,
    points_at_interval,
    vectors_on_lines,
)
from .linear import (
    distance_profile,
    extend_lines,
    join_lines,
    line_substrings,
    line_vectors,
    linear_positions,
    locate_points,
    median_line,
    nearby_lines,
    replace_ends,
    side_distances,
    split_lines,
)
from .match import match_linestrings
from .polygons import (
    clean_polygons,
    close_slits,
    nearest_parts,
    remove_overlaps,
    remove_polygons,
    remove_spikes,
    side_buffers,
    split_polygons,
    touching_parts,
    union_by_group,
)
from .raycasting import RayCaster, ray_distances
from .rays import outward_rays, perpendicular_rays
from .statistics import (
    azimuth_average,
    curvature,
    segment_slopes,
    sinuosity,
    slope_average,
)
from .threads import in_threads
from .validation import is_linestring, is_point, is_polygon

# All imports verified against __all__ list

__all__ = [
    "Linestrings",
    "Points",
    "RayCaster",
    "angle_diff",
    "azimuth_average",
    "bearing",
    "clean_polygons",
    "close_slits",
    "connect_points",
    "curvature",
    "degree_to_radian",
    "distance_profile",
    "end_coordinates",
    "extend_lines",
    "first_point",
    "geographic_distance",
    "group_boundingbox",
    "in_threads",
    "is_linestring",
    "is_point",
    "is_polygon",
    "join_lines",
    "last_point",
    "line_between_pts",
    "line_substrings",
    "line_vectors",
    "linear_positions",
    "locate_points",
    "match_linestrings",
    "median_line",
    "merge",
    "nearest_parts",
    "nearby_lines",
    "nearest_points",
    "outward_rays",
    "pairs",
    "pairs_by_distance",
    "perpendicular_rays",
    "points_at_interval",
    "pythagore_distance",
    "radian_to_degree",
    "ray_distances",
    "remove_overlaps",
    "remove_polygons",
    "remove_spikes",
    "replace_ends",
    "segment_slopes",
    "side_buffers",
    "side_distances",
    "sinuosity",
    "slope_average",
    "split_lines",
    "split_polygons",
    "touching_parts",
    "union_by_group",
    "vectors_on_lines",
]
