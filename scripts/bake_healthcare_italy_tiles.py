"""Bake three Italy-only PMTiles for the embeddable hospital-access demo.

Mirrors the schema of the global PMTiles produced by
`scripts/bake_healthcare_world_geojson.py` so the existing palette/expression
machinery (`aggIsolationFillExpr`, `aggDensityFillExpr`, `isolationFillExpr`)
keeps working, but constrained to Italy because comune coverage is dense and
the tile budget stays under the 25 MB-per-file Cloudflare Pages limit.

Reads:
  - data/cache/it_bbox_places.parquet     (Overture places, IT bbox slice)
  - data/cache/it_bbox_divisions.parquet  (Overture divisions, IT bbox slice)

Writes intermediate GeoJSON under:
  - data/processed/healthcare_italy/geojson/{regioni,comuni,pois}.geojson

Writes final PMTiles to TILES_OUT (default data/processed/healthcare_italy/tiles;
set the TILES_OUT env var to point at a site's public/ dir):
  - {it-regioni,it-comuni,it-pois}.pmtiles

Phases:
  1. Load healthcare POIs + comuni + regioni from the IT-bbox parquet cache.
  2. Per-comune healthcare count: S2 cell-union range-join (same trick as
     `bake_healthcare_italy_demo.py`).
  3. Per-comune isolation band: 1/5/15/30/100 km radius-band cell-unions,
     locality leaf-cell containment test (smallest band wins).
  4. Per-comune area + density + isolation_km, build comuni GeoJSON.
  5. Per-regione rollup via locality-leaf range-join into the regione cell-
     unions (mirrors phase E1 of the global script).
  6. Emit POI GeoJSON points.
  7. Run tippecanoe three times.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import s2sphere
from pyproj import Geod
from shapely import wkb
from shapely.geometry import Point, mapping
from shapely.geometry.polygon import orient

from geo.s2_covering import cover_polygon

# ---------------------------------------------------------------------------
# Paths

ROOT = Path(__file__).resolve().parents[1]
PLACES_CACHE = ROOT / "data/cache/it_bbox_places.parquet"
DIVISIONS_CACHE = ROOT / "data/cache/it_bbox_divisions.parquet"

PROCESSED = ROOT / "data/processed/healthcare_italy"
GEOJSON_DIR = PROCESSED / "geojson"

# Final PMTiles output dir. Defaults to a gitignored path inside the repo so
# the pipeline runs anywhere; set the TILES_OUT env var to publish straight
# into a site's public/ dir (e.g. the blog worktree).
TILES_OUT = Path(os.environ.get("TILES_OUT", PROCESSED / "tiles"))

# ---------------------------------------------------------------------------
# Constants

HEALTHCARE_CATS = ("hospital", "medical_center", "emergency_room", "urgent_care_clinic")
COUNTRY = "IT"
EARTH_RADIUS_KM = 6371.0

BANDS = [
    (1,   {"min_level": 11, "max_level": 14, "max_cells": 16}),
    (5,   {"min_level": 9,  "max_level": 12, "max_cells": 20}),
    (15,  {"min_level": 7,  "max_level": 11, "max_cells": 24}),
    (30,  {"min_level": 6,  "max_level": 10, "max_cells": 28}),
    (100, {"min_level": 4,  "max_level": 9,  "max_cells": 32}),
]

LOCALITY_S2 = {"min": 8, "max": 12, "max_cells": 200}
REGION_S2 = {"min": 6, "max": 10, "max_cells": 200}

# Per-layer pre-tippecanoe shapely simplification (degrees).
SIMPLIFY_DEG = {
    "region": 0.005,    # ~500 m
    "locality": 0.0015, # ~150 m — comune boundaries don't need sub-150m fidelity
}
ROUND_DECIMALS = 5

GEOD = Geod(ellps="WGS84")

# ---------------------------------------------------------------------------
# Helpers


def step(label, fn):
    t0 = time.perf_counter()
    out = fn()
    print(f"  [{time.perf_counter() - t0:6.1f}s] {label}", file=sys.stderr)
    return out


def _round_coords(obj, ndigits=ROUND_DECIMALS):
    if isinstance(obj, list):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, tuple):
        return [_round_coords(x, ndigits) for x in obj]
    if isinstance(obj, float):
        return round(obj, ndigits)
    return obj


def to_geojson_geom(geom, simplify_deg: float):
    if geom is None or geom.is_empty:
        return None
    g = geom.simplify(simplify_deg, preserve_topology=True)
    if g.is_empty:
        return None
    if g.geom_type == "Polygon":
        g = orient(g, sign=1.0)
    elif g.geom_type == "MultiPolygon":
        from shapely.geometry import MultiPolygon

        g = MultiPolygon([orient(p, sign=1.0) for p in g.geoms])
    geo = mapping(g)
    geo["coordinates"] = _round_coords(geo["coordinates"])
    return geo


def write_geojson_features(path: Path, features: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True
        for feat in features:
            if not first:
                f.write(",")
            first = False
            f.write(json.dumps(feat, separators=(",", ":")))
        f.write("]}")


# ---------------------------------------------------------------------------
# Phases


def load_inputs(con):
    """Phase 1: load POIs + comuni + regioni from the cached parquets."""
    cats_sql = ", ".join(f"'{c}'" for c in HEALTHCARE_CATS)

    pois = step(
        "loaded IT healthcare POIs",
        lambda: con.execute(f"""
            SELECT id,
                   names.primary AS name,
                   categories.primary AS category,
                   brand.names.primary AS operator,
                   ST_Y(geometry) AS lat,
                   ST_X(geometry) AS lon
            FROM '{PLACES_CACHE}'
            WHERE categories.primary IN ({cats_sql})
        """).to_arrow_table().to_pandas(),
    )
    print(f"      {len(pois):,} healthcare POIs in the IT bbox", file=sys.stderr)

    comuni = step(
        "loaded IT comuni (subtype=locality)",
        lambda: con.execute(f"""
            SELECT id,
                   names.primary AS name,
                   ST_AsWKB(geometry) AS wkb_geom
            FROM '{DIVISIONS_CACHE}'
            WHERE country = '{COUNTRY}' AND subtype = 'locality'
        """).to_arrow_table().to_pandas(),
    )
    print(f"      {len(comuni):,} comuni", file=sys.stderr)

    regioni = step(
        "loaded IT regioni (subtype=region)",
        lambda: con.execute(f"""
            SELECT id,
                   names.primary AS name,
                   ST_AsWKB(geometry) AS wkb_geom
            FROM '{DIVISIONS_CACHE}'
            WHERE country = '{COUNTRY}' AND subtype = 'region'
        """).to_arrow_table().to_pandas(),
    )
    print(f"      {len(regioni):,} regioni", file=sys.stderr)

    # Decode geometries once.
    comune_geoms: dict[str, object] = {}
    for r in comuni.itertuples():
        try:
            g = wkb.loads(bytes(r.wkb_geom))
            if not g.is_empty:
                comune_geoms[r.id] = g
        except Exception:  # noqa: BLE001
            continue

    regione_geoms: dict[str, object] = {}
    for r in regioni.itertuples():
        try:
            g = wkb.loads(bytes(r.wkb_geom))
            if not g.is_empty:
                regione_geoms[r.id] = g
        except Exception:  # noqa: BLE001
            continue

    return pois, comuni, comune_geoms, regioni, regione_geoms


def per_comune_poi_counts(con, pois, comuni, comune_geoms):
    """Phase 2: per-comune healthcare POI count via S2 cell-union range-join.
    Uses the same primitive as the global pipeline — confirm INTERIOR cells
    directly, refine BOUNDARY cells with shapely contains."""
    # Build cell-union per comune.
    rows = []
    for r in comuni.itertuples():
        geom = comune_geoms.get(r.id)
        if geom is None:
            continue
        try:
            cells = cover_polygon(
                geom,
                min_level=LOCALITY_S2["min"],
                max_level=LOCALITY_S2["max"],
                max_cells=LOCALITY_S2["max_cells"],
            )
        except Exception:  # noqa: BLE001
            continue
        for c in cells:
            cid = s2sphere.CellId(c.cell_id)
            rows.append((
                r.id,
                cid.range_min().id(),
                cid.range_max().id(),
                1 if c.tag.value == "INTERIOR" else 0,
            ))

    # Leaf cell per POI.
    leaves = [
        s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lo)).id()
        for la, lo in zip(pois["lat"], pois["lon"], strict=False)
    ]

    cu_table = pa.table({
        "admin_id":    pa.array([r[0] for r in rows], type=pa.string()),
        "range_min":   pa.array([r[1] for r in rows], type=pa.uint64()),
        "range_max":   pa.array([r[2] for r in rows], type=pa.uint64()),
        "is_interior": pa.array([r[3] for r in rows], type=pa.int8()),
    })
    poi_table = pa.table({
        "poi_id": pa.array(pois["id"].tolist(), type=pa.string()),
        "leaf":   pa.array(leaves, type=pa.uint64()),
        "lat":    pa.array(pois["lat"].tolist(), type=pa.float64()),
        "lon":    pa.array(pois["lon"].tolist(), type=pa.float64()),
    })
    con.register("comune_cu", cu_table)
    con.register("poi_t", poi_table)

    candidates = con.execute("""
        SELECT p.poi_id, p.lat, p.lon, c.admin_id, c.is_interior
        FROM poi_t p JOIN comune_cu c ON p.leaf BETWEEN c.range_min AND c.range_max
    """).to_arrow_table().to_pandas()

    counts: dict[str, int] = {}
    poi_to_comune: dict[str, str] = {}
    for r in candidates.itertuples():
        if r.poi_id in poi_to_comune:
            # Already attached this POI; skip duplicates from boundary noise.
            continue
        if r.is_interior:
            counts[r.admin_id] = counts.get(r.admin_id, 0) + 1
            poi_to_comune[r.poi_id] = r.admin_id
            continue
        poly = comune_geoms.get(r.admin_id)
        if poly is None:
            continue
        if poly.contains(Point(r.lon, r.lat)):
            counts[r.admin_id] = counts.get(r.admin_id, 0) + 1
            poi_to_comune[r.poi_id] = r.admin_id

    n_attached = len(poi_to_comune)
    n_unattached = len(pois) - n_attached
    print(f"      {n_attached:,} POIs attached to a comune; "
          f"{n_unattached:,} unattached (outside IT or in unmapped territory)",
          file=sys.stderr)
    return counts, poi_to_comune


def per_comune_isolation(pois, comuni, comune_geoms):
    """Phase 3: per-comune isolation band via radius-band cell-unions."""
    band_unions: dict[int, s2sphere.CellUnion] = {}
    for radius_km, cfg in BANDS:
        angle = s2sphere.Angle.from_radians(radius_km / EARTH_RADIUS_KM)
        coverer = s2sphere.RegionCoverer()
        coverer.min_level = cfg["min_level"]
        coverer.max_level = cfg["max_level"]
        coverer.max_cells = cfg["max_cells"]
        cells = []
        for la, lo in zip(pois["lat"], pois["lon"], strict=False):
            center = s2sphere.LatLng.from_degrees(la, lo).to_point()
            cap = s2sphere.Cap.from_axis_angle(center, angle)
            cells.extend(coverer.get_covering(cap))
        union = s2sphere.CellUnion(cells)
        union.normalize()
        band_unions[radius_km] = union

    out: dict[str, int | None] = {}
    for r in comuni.itertuples():
        geom = comune_geoms.get(r.id)
        if geom is None:
            continue
        p = geom.representative_point()
        leaf = s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(p.y, p.x))
        band_hit: int | None = None
        for radius_km, _ in BANDS:
            if band_unions[radius_km].contains(leaf):
                band_hit = radius_km
                break
        out[r.id] = band_hit
    return out


def comune_to_regione_map(con, comuni, comune_geoms, regioni, regione_geoms):
    """Phase 5a: map each comune → regione via the S2 cell-union range-join,
    same primitive as `bake_healthcare_world_geojson.py` phase E1."""
    # Build cell-union per regione.
    rows = []
    for r in regioni.itertuples():
        geom = regione_geoms.get(r.id)
        if geom is None:
            continue
        try:
            cells = cover_polygon(
                geom,
                min_level=REGION_S2["min"],
                max_level=REGION_S2["max"],
                max_cells=REGION_S2["max_cells"],
            )
        except Exception:  # noqa: BLE001
            continue
        for c in cells:
            cid = s2sphere.CellId(c.cell_id)
            rows.append((
                r.id,
                cid.range_min().id(),
                cid.range_max().id(),
                1 if c.tag.value == "INTERIOR" else 0,
            ))

    # Comune representative-point leaves.
    leaves: list[tuple[str, int, float, float]] = []
    for r in comuni.itertuples():
        geom = comune_geoms.get(r.id)
        if geom is None:
            continue
        p = geom.representative_point()
        leaf = s2sphere.CellId.from_lat_lng(
            s2sphere.LatLng.from_degrees(p.y, p.x)
        ).id()
        leaves.append((r.id, leaf, p.x, p.y))

    reg_table = pa.table({
        "region_id":   pa.array([r[0] for r in rows], type=pa.string()),
        "range_min":   pa.array([r[1] for r in rows], type=pa.uint64()),
        "range_max":   pa.array([r[2] for r in rows], type=pa.uint64()),
        "is_interior": pa.array([r[3] for r in rows], type=pa.int8()),
    })
    com_table = pa.table({
        "comune_id": pa.array([leaf[0] for leaf in leaves], type=pa.string()),
        "leaf":      pa.array([leaf[1] for leaf in leaves], type=pa.uint64()),
        "lon":       pa.array([leaf[2] for leaf in leaves], type=pa.float64()),
        "lat":       pa.array([leaf[3] for leaf in leaves], type=pa.float64()),
    })
    con.register("reg_cu", reg_table)
    con.register("com_t", com_table)

    candidates = con.execute("""
        SELECT c.comune_id, c.lon, c.lat, r.region_id, r.is_interior
        FROM com_t c JOIN reg_cu r ON c.leaf BETWEEN r.range_min AND r.range_max
    """).to_arrow_table().to_pandas()

    out: dict[str, str] = {}
    for row in candidates.itertuples():
        if row.comune_id in out:
            continue
        if row.is_interior:
            out[row.comune_id] = row.region_id
            continue
        poly = regione_geoms.get(row.region_id)
        if poly is None:
            continue
        if poly.contains(Point(row.lon, row.lat)):
            out[row.comune_id] = row.region_id
    return out


def emit_comuni_geojson(comuni, comune_geoms, counts, isolation) -> tuple[Path, list[dict]]:
    """Phase 4: per-comune GeoJSON Feature list."""
    out = GEOJSON_DIR / "comuni.geojson"
    features: list[dict] = []
    for r in comuni.itertuples():
        geom = comune_geoms.get(r.id)
        if geom is None:
            continue
        gj = to_geojson_geom(geom, SIMPLIFY_DEG["locality"])
        if gj is None:
            continue
        try:
            area_m2 = abs(GEOD.geometry_area_perimeter(geom)[0])
        except Exception:  # noqa: BLE001
            area_m2 = 0.0
        area_km2 = area_m2 / 1e6
        count = int(counts.get(r.id, 0))
        density = (count / area_km2) if area_km2 > 0 else 0.0
        iso = isolation.get(r.id)
        props = {
            "id": r.id,
            "name": r.name,
            "country": COUNTRY,
            "area_km2": round(area_km2, 2),
            "poi_count": count,
            "density_per_km2": round(density, 3),
            "isolation_km": iso,  # int | None
        }
        features.append({"type": "Feature", "properties": props, "geometry": gj})
    write_geojson_features(out, features)
    return out, features


def emit_regioni_geojson(regioni, regione_geoms, comune_to_reg, counts,
                         isolation, n_pois_total, n_pois_attached
                         ) -> tuple[Path, list[dict]]:
    """Phase 5b: per-regione rollup + GeoJSON Feature list."""
    out = GEOJSON_DIR / "regioni.geojson"

    # Aggregate comune-level stats up to regioni.
    agg: dict[str, dict] = {}
    for comune_id, region_id in comune_to_reg.items():
        a = agg.setdefault(region_id, {
            "n_localities": 0,
            "poi_count": 0,
            "n_band_1": 0, "n_band_5": 0, "n_band_15": 0,
            "n_band_30": 0, "n_band_100": 0, "n_unmapped": 0,
        })
        a["n_localities"] += 1
        a["poi_count"] += int(counts.get(comune_id, 0))
        iso = isolation.get(comune_id)
        if iso is None:
            a["n_unmapped"] += 1
        else:
            key = f"n_band_{iso}"
            if key in a:
                a[key] += 1

    features: list[dict] = []
    n_comuni_mapped = 0
    for r in regioni.itertuples():
        geom = regione_geoms.get(r.id)
        if geom is None:
            continue
        gj = to_geojson_geom(geom, SIMPLIFY_DEG["region"])
        if gj is None:
            continue
        try:
            area_m2 = abs(GEOD.geometry_area_perimeter(geom)[0])
        except Exception:  # noqa: BLE001
            area_m2 = 0.0
        area_km2 = area_m2 / 1e6
        a = agg.get(r.id) or {
            "n_localities": 0, "poi_count": 0,
            "n_band_1": 0, "n_band_5": 0, "n_band_15": 0,
            "n_band_30": 0, "n_band_100": 0, "n_unmapped": 0,
        }
        n_comuni_mapped += a["n_localities"]
        density = (a["poi_count"] / area_km2) if area_km2 > 0 else 0.0
        props = {
            "id": r.id,
            "name": r.name,
            "country": COUNTRY,
            "n_localities": int(a["n_localities"]),
            "poi_count": int(a["poi_count"]),
            "area_km2": round(area_km2, 1),
            "density_per_km2": round(density, 4),
            "n_band_1":   int(a["n_band_1"]),
            "n_band_5":   int(a["n_band_5"]),
            "n_band_15":  int(a["n_band_15"]),
            "n_band_30":  int(a["n_band_30"]),
            "n_band_100": int(a["n_band_100"]),
            "n_unmapped": int(a["n_unmapped"]),
        }
        features.append({"type": "Feature", "properties": props, "geometry": gj})

    write_geojson_features(out, features)
    print(f"      {n_comuni_mapped:,} comuni rolled up into {len(features)} regioni",
          file=sys.stderr)
    return out, features


def _clean(x):
    """Coerce pandas NaN / numpy floats to JSON-safe values."""
    if x is None:
        return None
    if isinstance(x, float):
        # pandas leaves missing strings as NaN floats — drop those.
        if x != x:  # NaN
            return None
        return x
    return x


def emit_pois_geojson(pois, poi_to_comune) -> tuple[Path, int]:
    """Phase 6: POI points GeoJSON. Keep only POIs that landed inside an
    Italian comune — the IT bbox extends into FR/CH/SI/AT/DZ/TN, so a strict
    'inside Italy' filter via the comune attachment from phase 2 is both the
    right semantic and the cleanest country-clipper available without
    re-running a spatial join."""
    out = GEOJSON_DIR / "pois.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    n_skipped = 0
    with out.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True
        for r in pois.itertuples():
            if r.id not in poi_to_comune:
                n_skipped += 1
                continue
            props = {
                "id": _clean(r.id),
                "name": _clean(r.name),
                "category": _clean(r.category),
            }
            op = _clean(r.operator)
            if op is not None:
                props["operator"] = op
            feat = {
                "type": "Feature",
                "properties": props,
                "geometry": {"type": "Point",
                             "coordinates": [round(r.lon, ROUND_DECIMALS),
                                             round(r.lat, ROUND_DECIMALS)]},
            }
            if not first:
                f.write(",")
            first = False
            f.write(json.dumps(feat, separators=(",", ":")))
            n += 1
        f.write("]}")
    print(f"      kept {n:,} POIs inside IT, dropped {n_skipped:,} "
          f"(outside the country)", file=sys.stderr)
    return out, n


# ---------------------------------------------------------------------------
# Tippecanoe


def run_tippecanoe(args: list[str]) -> float:
    print(f"  running: {' '.join(args)}", file=sys.stderr)
    t0 = time.perf_counter()
    res = subprocess.run(args, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(f"tippecanoe failed (exit {res.returncode})")
    return elapsed


def bake_regioni_pmtiles(geojson_path: Path) -> tuple[Path, float]:
    out = TILES_OUT / "it-regioni.pmtiles"
    if out.exists():
        out.unlink()
    elapsed = run_tippecanoe([
        "tippecanoe",
        "-o", str(out),
        "-l", "regions",
        "-Z", "3", "-z", "9",
        "--drop-densest-as-needed",
        "--simplification=8",
        "--maximum-tile-bytes=200000",
        "--force",
        str(geojson_path),
    ])
    return out, elapsed


def bake_comuni_pmtiles(geojson_path: Path) -> tuple[Path, float]:
    out = TILES_OUT / "it-comuni.pmtiles"
    if out.exists():
        out.unlink()
    elapsed = run_tippecanoe([
        "tippecanoe",
        "-o", str(out),
        "-l", "localities",
        "-Z", "5", "-z", "12",
        "--drop-densest-as-needed",
        "--coalesce-densest-as-needed",
        "--simplification=10",
        "--maximum-tile-bytes=300000",
        "--force",
        str(geojson_path),
    ])
    return out, elapsed


def bake_pois_pmtiles(geojson_path: Path) -> tuple[Path, float]:
    out = TILES_OUT / "it-pois.pmtiles"
    if out.exists():
        out.unlink()
    elapsed = run_tippecanoe([
        "tippecanoe",
        "-o", str(out),
        "-l", "pois",
        "-Z", "7", "-z", "14",
        # Standard point baking: drop densest as needed lower zooms, allow
        # tippecanoe to keep all features at the deepest zoom via
        # --extend-zooms-if-still-dropping.
        "--drop-densest-as-needed",
        "--extend-zooms-if-still-dropping",
        "--maximum-tile-bytes=200000",
        "--force",
        str(geojson_path),
    ])
    return out, elapsed


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-pmtiles", action="store_true",
                        help="emit GeoJSON only; skip tippecanoe step")
    args = parser.parse_args()

    if not PLACES_CACHE.exists() or not DIVISIONS_CACHE.exists():
        print(
            "Italy bbox cache missing. Build it with the overturemaps CLI:\n"
            "  uv run overturemaps download --bbox=6.0,35.0,19.0,47.5 "
            "-t place -f geoparquet -o data/cache/it_bbox_places.parquet\n"
            "  uv run overturemaps download --bbox=6.0,35.0,19.0,47.5 "
            "-t division_area -f geoparquet -o data/cache/it_bbox_divisions.parquet",
            file=sys.stderr,
        )
        sys.exit(1)

    GEOJSON_DIR.mkdir(parents=True, exist_ok=True)
    TILES_OUT.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    con.execute("SET memory_limit='10GB';")

    t_total = time.perf_counter()

    print("=== Phase 1: load POIs + comuni + regioni ===", file=sys.stderr)
    pois, comuni, comune_geoms, regioni, regione_geoms = load_inputs(con)

    print("=== Phase 2: per-comune POI counts (S2 cell-union range-join) ===",
          file=sys.stderr)
    counts, poi_to_comune = step(
        "per-comune healthcare counts",
        lambda: per_comune_poi_counts(con, pois, comuni, comune_geoms),
    )
    print(f"      {sum(1 for v in counts.values() if v > 0):,} "
          f"comuni with ≥1 healthcare POI", file=sys.stderr)

    print("=== Phase 3: per-comune isolation band ===", file=sys.stderr)
    isolation = step(
        "isolation classifier (1/5/15/30/100 km bands)",
        lambda: per_comune_isolation(pois, comuni, comune_geoms),
    )
    band_summary: dict[int | None, int] = {}
    for v in isolation.values():
        band_summary[v] = band_summary.get(v, 0) + 1
    for b, _ in BANDS:
        print(f"      ≤ {b:>3} km  {band_summary.get(b, 0):>5} comuni",
              file=sys.stderr)
    print(f"      > 100 km  {band_summary.get(None, 0):>5} comuni",
          file=sys.stderr)

    print("=== Phase 4: emit comuni.geojson ===", file=sys.stderr)
    comuni_geojson, _ = step(
        "wrote comuni.geojson",
        lambda: emit_comuni_geojson(comuni, comune_geoms, counts, isolation),
    )
    print(f"      → {comuni_geojson} "
          f"({comuni_geojson.stat().st_size / 1024 / 1024:.1f} MB)",
          file=sys.stderr)

    print("=== Phase 5: comune→regione map + regioni.geojson rollup ===",
          file=sys.stderr)
    comune_to_reg = step(
        "comune→regione (S2 cell-union range-join)",
        lambda: comune_to_regione_map(con, comuni, comune_geoms, regioni,
                                      regione_geoms),
    )
    n_with_region = sum(1 for v in comune_to_reg.values() if v)
    print(f"      {n_with_region:,} / {len(comuni):,} comuni resolved to a "
          f"regione", file=sys.stderr)

    regioni_geojson, _ = step(
        "wrote regioni.geojson",
        lambda: emit_regioni_geojson(
            regioni, regione_geoms, comune_to_reg, counts, isolation,
            n_pois_total=len(pois), n_pois_attached=len(poi_to_comune),
        ),
    )
    print(f"      → {regioni_geojson} "
          f"({regioni_geojson.stat().st_size / 1024:.1f} KB)",
          file=sys.stderr)

    print("=== Phase 6: emit pois.geojson ===", file=sys.stderr)
    pois_geojson, n_pois = step(
        "wrote pois.geojson",
        lambda: emit_pois_geojson(pois, poi_to_comune),
    )
    print(f"      → {pois_geojson} "
          f"({pois_geojson.stat().st_size / 1024:.1f} KB, {n_pois:,} POIs)",
          file=sys.stderr)

    if args.skip_pmtiles:
        print("--skip-pmtiles set; not running tippecanoe", file=sys.stderr)
        return

    print("=== Phase 7: tippecanoe → PMTiles ===", file=sys.stderr)
    reg_out, reg_elapsed = bake_regioni_pmtiles(regioni_geojson)
    com_out, com_elapsed = bake_comuni_pmtiles(comuni_geojson)
    poi_out, poi_elapsed = bake_pois_pmtiles(pois_geojson)

    print("\n=== Summary ===", file=sys.stderr)
    total_bytes = 0
    for label, path, elapsed in [
        ("regioni", reg_out, reg_elapsed),
        ("comuni",  com_out, com_elapsed),
        ("pois",    poi_out, poi_elapsed),
    ]:
        size = path.stat().st_size
        total_bytes += size
        print(f"  {label:<8} {size/1024/1024:6.2f} MB  "
              f"tippecanoe {elapsed:5.1f}s  {path}",
              file=sys.stderr)
    print(f"  TOTAL    {total_bytes/1024/1024:6.2f} MB", file=sys.stderr)
    print(f"  wall    {time.perf_counter() - t_total:6.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
