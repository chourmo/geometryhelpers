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
pixi run test
```

## Notes

- Distances returned by projected GeoPandas operations use the CRS units.
- `pairs` requires a projected CRS for planar distance calculations.
- `geographic_distance` returns WGS84 geodesic distances in metres from
  latitude/longitude coordinates.
- Line sampling helpers accept both `LineString` and `MultiLineString`
  geometries.
- `line_substrings` cuts lines between two positions (fractions of the 2D
  length, or distances), vectorized, with Z interpolated; it accepts
  `LineString` only.
