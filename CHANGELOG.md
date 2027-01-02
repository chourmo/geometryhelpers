# Changelog

Changes of geometryhelpers, by version. Versions are published on the
`https://prefix.dev/urbandev` conda channel.

## 0.4.26 (2027-01-02)

- `nearby_lines`: all the lines within a distance of each point, or the nearest ones
  only, with the position along them and the side, as `locate_points` does for the
  nearest line.

## 0.4.25 (2027-01-01)

- `side_distances` is more than twice as fast: only the points around the lines are
  read. `max_distance` may have one value by line.

## 0.4.24 (2027-01-01)

- `side_distances`: distance from lines to what is on their left and on their right, by
  parts along them, without casting rays.
- `side_buffers`: polygon around lines with its own width on each side.
- `touching_parts`: polygons without their parts away from the geometry of the same row.
- `nearest_parts`: polygons shared between lines, each one getting what is nearer to it.

## 0.4.23 (2027-01-01)

- `remove_spikes`: polygons without their parts narrower than a width, such as
  spikes, keeping the areas given.

## 0.4.22 (2026-12-31)

- `split_polygons`: the wide polygons cut along a grid, the index label of a polygon
  being repeated on its pieces. Spatial indexes, validity checks and the reading of a
  small area of a GeoParquet file are much faster with them.

## 0.4.21 (2026-12-29)

- `outward_rays`: rays leaving the outline of polygons, with fans at the corners.
- `perpendicular_rays`: `geometry=False` gives the columns used by `RayCaster`,
  `fit` ends the rays of each line at its end, and `tangent` sets the length of
  the line that gives their direction.
- `line_vectors`: vector between two positions along each line, for the direction
  of a line with `bearing`.
- `replace_ends`: lines with their first or last point replaced.
- `remove_polygons`: geometries without the polygons they touch, or those of given
  pairs.
- `in_threads`: a vectorized function applied to parts of the rows in several
  threads. `clean_polygons`, `close_slits`, `union_by_group` and `remove_overlaps`
  have a `threads` argument, 1 by default.

## 0.4.20 (2026-12-29)

- `RayCaster`: obstacles prepared once, on which rays are cast many times. `first`
  gives the first obstacle of each ray, as `ray_distances`, and `crossings` all the
  points where the rays touch the obstacles. Rays are lines, or the columns `x`,
  `y`, `dx` and `dy`, without a geometry for each ray. The casts can be shared
  between threads.
- `ray_distances` is now a cast of a `RayCaster`, with the same results.

## 0.4.19 (2026-12-28)

- fix: `match_linestrings` dropped the one way lines whose bearing and that of
  their street were on both sides of the north, as 359 and 1 degrees.
- fix: `match_linestrings` left out the streets within `distance` of the lines but
  outside their bounding box.

## 0.4.18 (2026-12-28)

- `ray_distances` is faster: the pairs of a ray and a segment that only have their
  boxes in common are left out first, and the origins are tested against prepared
  polygons. Same results.

## 0.4.17 (2026-12-28)

- `clean_polygons` makes geometries valid MultiPolygons, without their small
  parts and holes (`min_hole=None` fills all holes).
- `bearing` returns a Series instead of a numpy array.
- `bearing`, `angle_diff`, `degree_to_radian`, `radian_to_degree` and
  `pythagore_distance` give a Series with the index of their Series inputs,
  Arrow-backed if they are. The last three failed on pandas Series, `angle_diff`
  on Arrow-backed ones.
- The label columns `target` of `nearest_points`, `line` of `locate_points` and
  `obstacle` of `ray_distances` are Arrow-backed, with the type of the labels,
  and missing ones are `pd.NA` instead of None.
- `nearest_points` and `locate_points` take `max_distance=None`, their new
  default, for no maximum; `numpy.inf` still works.
- `close_slits` closes the narrow gaps of polygons.
- `union_by_group` unions the polygons of each group, vectorized.
- `remove_overlaps` cuts polygons so that none overlaps another, by priority,
  each one keeping an optional core.

## 0.4.16 (2026-12-27)

- `ray_distances` is several times faster for straight rays against lines and
  polygons: intersections computed in numpy instead of GEOS, same results.

## 0.4.15 (2026-12-27)

- `extend_lines` accepts an empty input or only missing lines (was an
  `IndexError`).
- `ray_distances` gives the distance from the start of rays to the first
  obstacle they touch, with its index label; polygons containing the origin
  are ignored and marked (covered), vectorized.
- `perpendicular_rays` builds, every step along lines, the two perpendicular
  segments (1 left, -1 right) of a given length, with offsets at both ends,
  vectorized.
- `locate_points` gives the nearest line of each point or polygon, with the
  distance, the position along the line and the side (1 left, -1 right),
  vectorized, within a maximum distance; LineString and MultiLineString lines.

## 0.4.14 (2026-12-25)

- `end_coordinates` gives the coordinates of the first and last points of each
  geometry (x0, y0, x1, y1, and the Z if asked), by position, NaN for missing or
  empty geometries: about twice as fast as `first_point` and `last_point` when
  the coordinates are enough, as no point geometry is created.
- `join_lines` joins lines that follow each other into one line per group
  (some of them reversed), vectorized, with Z.
- `extend_lines` adds a point before the start and / or after the end of lines,
  vectorized; a point without Z gets the Z of the end of its line.
- `split_lines` cuts lines at positions along them (absolute or normalized),
  vectorized, with the line, rank, start and end of each part.
- `distance_profile` gives the distance from points every step along the lines
  of a GeoSeries to the lines of another one, row by row, and the position of
  the nearest point along them.
- `nearest_points` gives the nearest target point of each point, within a
  maximum distance, with a k-d tree on the coordinates (scipy); missing or empty
  points get NA, missing or empty targets are ignored, different CRS raise.
- scipy is required (1.18.0 or later).

## 0.4.13 (2026-12-24)

- The conda package declares all its dependencies with explicit bounds: shapely
  was missing (it came only through geopandas), numpy, pyarrow and pyproj had
  no bounds. The lower bounds (pandas 3.0.5, geopandas 1.2.0, numpy 2.5.1,
  pyarrow 24.0.0, pyproj 3.7.1, shapely 2.1.1, listandstruct 0.6.1) are tested
  by the CI in a new `oldest` environment. `[project].dependencies` lists the
  same bounds, except listandstruct (not on PyPI).
- Python 3.12 or later is required (was 3.11): numpy 2.5 is not built for
  Python 3.11.
- Development: ruff (`pixi run lint`, `pixi run format`), this changelog, and a
  CI that checks the versions, the dependency bounds, the lint and the format,
  and runs the tests on Linux (latest and oldest versions), macOS and Windows.

## 0.4.12 (2026-12-24)

- `median_line` gives the line halfway between two lines of the same
  orientation, pairing the points at the same fractions of their 2D length.
  It is exact (its vertices come from the vertices of both lines), vectorized,
  with Z averaged.
- `line_substrings`: a missing or empty line gives a missing part (an empty
  line gave the part of the next line, or an IndexError when last); NaN
  positions raise a ValueError; a Series of positions must have the index of
  the lines; a position exactly at a vertex no longer adds a duplicated point.

## 0.4.11 (2026-12-24)

- `curvature` gives the curvature index of lines (2D length / distance between
  the ends - 1), `segment_slopes` the 2D length, height difference and slope of
  each segment, without joining the parts of a MultiLineString.

## 0.4.10 (2026-12-23)

- `line_substrings` cuts lines between two positions (fractions of the 2D
  length, or distances), vectorized, with Z interpolated.

## 0.4.9 (2026-12-21)

- `pairs`: a named index on the right side no longer raises; a distance column
  of the left side works; the result is indexed by the indices of both sides;
  `drop_same` accepts a list of columns; a right side in a geographic CRS is
  projected to the CRS of the left side. Faster on large inputs.

## 0.4.8 (2026-12-21)

- `first_point` and `last_point` keep the index and the length of the
  geometries (missing or empty ones give None), accept MultiLineStrings and
  Points, and keep Z coordinates.

## 0.4.7 (2026-12-07)

- listandstruct is bounded to `>=0.6.1,<0.7`.

## 0.4.6 (2026-12-07)

- `linear_positions`: the last group gets its positions with pyarrow ids.

## 0.4.5 (2026-12-07)

- `degree_to_radian` and `radian_to_degree` are exported.

Earlier versions: see the git history.
