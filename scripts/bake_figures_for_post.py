"""Bake static JSON of cell-union geometries for the post's interactive figures.

Outputs:
  /public/data/healthcare-access/figures/italy_cells.json
      { center: [lon, lat], zoom, cells: [{ tag, polygon: [[lon,lat],...] }, ...] }
  /public/data/healthcare-access/figures/reykjavik_bands.json
      { center: [lon, lat], zoom, bands: [{ radius_km, color, cells: [[[lon,lat],...]] }] }

These feed two Astro/MapLibre components that overlay the cells on a real
basemap, replacing the matplotlib-rendered PNGs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import s2sphere
from shapely import wkb
from shapely.geometry import mapping
from shapely.geometry.polygon import orient

from geo.s2_covering import cover_polygon


def _round_coords(obj, ndigits: int = 5):
    if isinstance(obj, list):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, tuple):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, float):
        return round(obj, ndigits)
    return obj


def _to_geojson_geom(geom, simplify_deg: float = 0.005):
    g = geom.simplify(simplify_deg, preserve_topology=True)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        g = orient(g, sign=1.0)
    elif g.geom_type == "MultiPolygon":
        from shapely.geometry import MultiPolygon
        g = MultiPolygon([orient(p, sign=1.0) for p in g.geoms])
    out = mapping(g)
    out["coordinates"] = _round_coords(out["coordinates"])
    return out

OUT_DIR = Path(
    "/home/alex/projects/abahgat.com/public/data/healthcare-access/figures"
)
EARTH_RADIUS_KM = 6371.0


def s2cell_polygon(cell_id: int) -> list[list[float]]:
    cell = s2sphere.Cell(s2sphere.CellId(cell_id))
    out = []
    for i in range(4):
        v = cell.get_vertex(i)
        ll = s2sphere.LatLng.from_point(v)
        out.append([round(ll.lng().degrees, 5), round(ll.lat().degrees, 5)])
    # Close the ring.
    out.append(out[0])
    return out


def bake_italy() -> None:
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    row = con.execute(
        """
        SELECT names.primary AS name, ST_AsWKB(geometry) AS wkb_geom
        FROM 'data/cache/world_divisions.parquet'
        WHERE country = 'IT' AND subtype = 'country'
        ORDER BY ST_Area(geometry) DESC
        LIMIT 1
        """
    ).fetchone()
    _, wkb_bytes = row
    geom = wkb.loads(bytes(wkb_bytes))

    cells = cover_polygon(geom, min_level=4, max_level=7, max_cells=200)
    out_cells = [
        {
            "id": str(s2sphere.CellId(c.cell_id).id()),
            "tag": c.tag.value,
            "polygon": s2cell_polygon(c.cell_id),
        }
        for c in cells
    ]

    payload = {
        "center": [12.5, 42.5],
        "zoom": 4.7,
        "bbox": [5.5, 35.5, 19.5, 47.5],
        "n_interior": sum(1 for c in cells if c.tag.value == "INTERIOR"),
        "n_boundary": sum(1 for c in cells if c.tag.value == "BOUNDARY"),
        "polygon": _to_geojson_geom(geom),
        "cells": out_cells,
    }
    out = OUT_DIR / "italy_cells.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    print(f"  wrote {out} ({len(out_cells)} cells)", file=sys.stderr)


def bake_reykjavik() -> None:
    lat, lon = 64.139, -21.913
    bands = [
        (1,   "#2e7d32", {"min_level":  9, "max_level": 14, "max_cells":  32}),
        (5,   "#9ccc65", {"min_level":  7, "max_level": 12, "max_cells":  40}),
        (15,  "#fdd835", {"min_level":  6, "max_level": 11, "max_cells":  48}),
        (30,  "#fb8c00", {"min_level":  5, "max_level": 10, "max_cells":  56}),
        (100, "#d84315", {"min_level":  4, "max_level":  9, "max_cells":  72}),
    ]

    out_bands = []
    for km, color, cfg in bands:
        angle = s2sphere.Angle.from_radians(km / EARTH_RADIUS_KM)
        center = s2sphere.LatLng.from_degrees(lat, lon).to_point()
        cap = s2sphere.Cap.from_axis_angle(center, angle)
        coverer = s2sphere.RegionCoverer()
        coverer.min_level = cfg["min_level"]
        coverer.max_level = cfg["max_level"]
        coverer.max_cells = cfg["max_cells"]
        cell_ids = coverer.get_covering(cap)
        out_bands.append({
            "radius_km": km,
            "color": color,
            "cells": [s2cell_polygon(cid.id()) for cid in cell_ids],
        })

    # Estimate a tight bounding view: 100 km in lat-degrees ≈ 0.9°.
    span = 1.3
    payload = {
        "center": [lon, lat],
        "zoom": 7.4,
        "bbox": [lon - span * 2.2, lat - span, lon + span * 2.2, lat + span],
        "hospital": {"lat": lat, "lon": lon, "name": "Reykjavik (example point)"},
        "bands": out_bands,
    }
    out = OUT_DIR / "reykjavik_bands.json"
    out.write_text(json.dumps(payload, separators=(",", ":")))
    total = sum(len(b["cells"]) for b in out_bands)
    print(f"  wrote {out} ({total} cells across {len(out_bands)} bands)",
          file=sys.stderr)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Italy cell-union:", file=sys.stderr)
    bake_italy()
    print("\nReykjavik radius bands:", file=sys.stderr)
    bake_reykjavik()


if __name__ == "__main__":
    main()
