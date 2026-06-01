"""Generate S2 cell unions from shapely polygons, tagged INTERIOR/BOUNDARY.

The thesis we're showcasing: hierarchical containment is exactly where S2
shines. By pre-tagging each cell in an admin polygon's covering as INTERIOR
(entirely inside the polygon) or BOUNDARY (intersects the polygon edge), we get
a join that answers most queries with a single integer comparison and only pays
the point-in-polygon refinement cost on the small set of boundary cells.

This module wraps a shapely polygon as a region that ``s2sphere.RegionCoverer``
can drive, then post-classifies each cell against the same polygon.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

import s2sphere
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

if TYPE_CHECKING:
    from collections.abc import Iterable


class CellTag(StrEnum):
    INTERIOR = "INTERIOR"  # cell is entirely inside the polygon
    BOUNDARY = "BOUNDARY"  # cell intersects the polygon edge


@dataclass(frozen=True)
class TaggedCell:
    cell_id: int  # 64-bit S2 cell ID
    token: str  # canonical hex token, useful for joins/serialization
    level: int
    tag: CellTag
    range_min: int  # smallest leaf cell ID contained in this cell
    range_max: int  # largest leaf cell ID contained in this cell


class _ShapelyS2Region:
    """Adapter exposing the region interface that ``RegionCoverer`` expects.

    ``RegionCoverer`` only calls ``get_cap_bound``, ``may_intersect(cell)``,
    and ``contains(cell)`` on its region. We back all three with shapely.
    """

    def __init__(self, polygon: BaseGeometry):
        if polygon.is_empty:
            raise ValueError("polygon is empty")
        self.polygon = polygon
        self._cap = self._compute_cap_bound()

    def _compute_cap_bound(self) -> s2sphere.Cap:
        cx, cy = self.polygon.centroid.x, self.polygon.centroid.y
        center_ll = s2sphere.LatLng.from_degrees(cy, cx)
        center_pt = center_ll.to_point()

        max_angle = s2sphere.Angle.from_radians(0.0)
        for x, y in _exterior_coords(self.polygon):
            ll = s2sphere.LatLng.from_degrees(y, x)
            d = center_ll.get_distance(ll)
            if d.radians > max_angle.radians:
                max_angle = d

        # Pad slightly so floating-point doesn't push edge points outside the cap.
        padded = s2sphere.Angle.from_radians(max_angle.radians * 1.001 + 1e-9)
        return s2sphere.Cap.from_axis_angle(center_pt, padded)

    def get_cap_bound(self) -> s2sphere.Cap:
        return self._cap

    def may_intersect(self, cell: s2sphere.Cell) -> bool:
        return self.polygon.intersects(_cell_to_shapely(cell))

    def contains(self, cell: s2sphere.Cell) -> bool:
        return self.polygon.contains(_cell_to_shapely(cell))


def _exterior_coords(polygon: BaseGeometry) -> Iterable[tuple[float, float]]:
    if polygon.geom_type == "Polygon":
        yield from polygon.exterior.coords
    elif polygon.geom_type == "MultiPolygon":
        for p in polygon.geoms:
            yield from p.exterior.coords
    else:
        raise TypeError(f"unsupported geometry type: {polygon.geom_type}")


def _cell_to_shapely(cell: s2sphere.Cell) -> Polygon:
    """Convert an S2 cell to a planar shapely polygon via its 4 lat/lng corners.

    This is an approximation: S2 cell edges are great-circle arcs on the sphere,
    while we're treating them as straight lines in lat/lng space. For levels
    finer than ~6, the bow of the arc is well below the polygon's vertex
    spacing and the contains/intersects tests are stable. For very coarse
    levels we'd need to densify the edges; we don't go that coarse here.
    """
    coords = []
    for i in range(4):
        v = cell.get_vertex(i)
        ll = s2sphere.LatLng.from_point(v)
        coords.append((ll.lng().degrees, ll.lat().degrees))
    coords.append(coords[0])
    return Polygon(coords)


def cover_polygon(
    polygon: BaseGeometry,
    *,
    min_level: int = 4,
    max_level: int = 13,
    max_cells: int = 200,
) -> list[TaggedCell]:
    """Build a multi-level S2 cell union covering the polygon.

    Each returned cell is tagged INTERIOR if the polygon fully contains it,
    BOUNDARY otherwise. The standard (exterior) covering is used so the union
    fully covers the polygon — no false negatives. Boundary cells require
    point-in-polygon refinement at join time.

    For ``MultiPolygon`` inputs we cover each constituent ``Polygon`` indep-
    endently and concatenate. This keeps the planar shapely tests sound for
    polygons whose pieces sit on opposite sides of the antimeridian (e.g.
    PMNM). The trade-off is a thin band of extra subdivision along the
    artificial split; cosmetic only.

    Parameters mirror ``s2sphere.RegionCoverer``:
      - ``min_level`` / ``max_level`` constrain cell sizes
      - ``max_cells`` is a soft target *per constituent polygon*
    """
    if polygon.is_empty:
        raise ValueError("polygon is empty")

    pieces: list[Polygon]
    if polygon.geom_type == "Polygon":
        pieces = [polygon]
    elif polygon.geom_type == "MultiPolygon":
        pieces = list(polygon.geoms)
    else:
        raise TypeError(f"unsupported geometry type: {polygon.geom_type}")

    tagged: list[TaggedCell] = []
    for piece in pieces:
        tagged.extend(_cover_single_polygon(piece, min_level, max_level, max_cells))
    return tagged


def _cover_single_polygon(
    polygon: Polygon,
    min_level: int,
    max_level: int,
    max_cells: int,
) -> list[TaggedCell]:
    coverer = s2sphere.RegionCoverer()
    coverer.min_level = min_level
    coverer.max_level = max_level
    coverer.max_cells = max_cells

    region = _ShapelyS2Region(polygon)
    cell_ids: list[s2sphere.CellId] = coverer.get_covering(region)

    tagged: list[TaggedCell] = []
    for cid in cell_ids:
        cell = s2sphere.Cell(cid)
        tag = CellTag.INTERIOR if region.contains(cell) else CellTag.BOUNDARY
        tagged.append(
            TaggedCell(
                cell_id=cid.id(),
                token=cid.to_token(),
                level=cid.level(),
                tag=tag,
                range_min=cid.range_min().id(),
                range_max=cid.range_max().id(),
            )
        )
    return tagged


def cell_to_lonlat_polygon(cell_id: int) -> Polygon:
    """Public helper: rebuild a cell's planar shapely polygon from its 64-bit ID."""
    return _cell_to_shapely(s2sphere.Cell(s2sphere.CellId(cell_id)))


def approximate_cell_area_km2(level: int) -> float:
    """S2 cell average area in km² for a given level (radius_earth = 6371 km)."""
    sphere_area_km2 = 4 * math.pi * 6371.0**2
    n_cells_at_level = 6 * (4**level)
    return sphere_area_km2 / n_cells_at_level
