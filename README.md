# geometryhelpers

Helpers for geometry-related workflows built on GeoPandas, Shapely and
PyArrow.

## Installation

This package is distributed through Pixi/Conda-Forge:

```bash
pixi add --channel https://prefix.dev/urbandev geometryhelpers
```

For local development:

```bash
pixi install
pixi run test             # tests, latest versions
pixi run -e oldest pytest # tests, oldest supported versions
pixi run lint             # ruff check
pixi run format           # ruff format
```

Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Notes

- Distances returned by projected GeoPandas operations use the CRS units.
- `pairs` requires a projected CRS for planar distance calculations.
- `geographic_distance` returns WGS84 geodesic distances in metres from
  latitude/longitude coordinates.
- Line sampling helpers accept both `LineString` and `MultiLineString`
  geometries.
- `line_substrings` cuts lines between two positions (fractions of the 2D
  length, or distances), vectorized, with Z interpolated; it accepts
  `LineString` only, and gives a missing part for a missing or empty line.
- `median_line` gives the line halfway between two lines of the same
  orientation, pairing the points at the same fractions of their 2D length;
  it is exact (its vertices come from the vertices of both lines), vectorized,
  with Z averaged, and accepts `LineString` only.
- `end_coordinates` gives the coordinates of the ends of each line (or point)
  without creating points, faster than `first_point` and `last_point`.
- `join_lines`, `extend_lines` and `split_lines` join lines that follow each
  other, add points at their ends and cut them at positions, vectorized.
- `distance_profile` measures, every step along lines, the distance to other
  lines; `nearest_points` finds the nearest target point (k-d tree, scipy);
  `locate_points` finds the nearest line of points or polygons, with the
  position along it and the side;
  `nearby_lines` finds all the lines within a distance of points, with the same
  measures, the candidates to match points to a network;
  `perpendicular_rays` builds the segments on both sides of lines every step,
  and `ray_distances` the distance to the first obstacle they touch.
  `RayCaster` prepares the obstacles once to cast rays many times: the first
  obstacle of each ray, or all the crossings. It takes lines, or the columns `x`,
  `y`, `dx` and `dy` given by `perpendicular_rays` (`geometry=False`) and by
  `outward_rays`, the rays leaving the outline of polygons.
- `side_distances` gives the distance from lines to what is on their left and on
  their right, by parts along them, without rays, and `side_buffers` the polygon
  around lines with its own width on each side.
- `line_vectors` gives the vector between two positions along lines, and
  `replace_ends` moves the ends of lines.
- `clean_polygons`, `close_slits` and `union_by_group` tidy and merge
  polygons; `remove_overlaps` cuts them so that none overlaps another, by
  priority, each one keeping an optional core, and `remove_polygons` cuts
  geometries by the polygons they touch. `remove_spikes` cuts the parts of
  polygons narrower than a width, and `touching_parts` the parts away from a
  geometry. `nearest_parts` shares polygons between lines, by distance.
- `split_polygons` cuts the wide polygons along a grid: a land cover has some with a
  million points, that slow down every index and every reading of a small area.
- `in_threads` applies a vectorized function to parts of the rows in several
  threads.
- `curvature` gives the curvature index of lines (2D length / distance between
  the ends - 1, 0 for a straight line), and `segment_slopes` the 2D length,
  height difference and slope of each segment of lines, without joining the
  parts of a `MultiLineString`.
