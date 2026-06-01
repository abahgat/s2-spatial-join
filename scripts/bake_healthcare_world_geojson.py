"""Phase E: aggregate global healthcare data and emit GeoJSON for the viz.

Inputs (from scripts/bake_healthcare_world.py):
  - data/processed/healthcare_world/confirmed.parquet
      (poi_id, admin_id, subtype) — the 4.24M confirmed pairs.
  - data/processed/healthcare_world/locality_isolation.parquet
      (locality_id, isolation_km) — per-locality access band.
  - data/processed/healthcare_world/unified_cell_union.parquet
      (admin_id, subtype, country, range_min, range_max, is_interior).
  - data/cache/world_divisions.parquet — names, geometries, country codes.
  - data/cache/world_places.parquet — for the exact-distance pass (lat/lon).

Outputs (under data/processed/healthcare_world/geojson/):
  - countries.geojson  : per-country aggregate, deduped
  - regions.geojson    : per-region aggregate
  - localities.geojson : per-locality stats + simplified geometry
  - leaderboard.json   : top-30 most-isolated localities (with exact km),
                         top-30 densest localities, per-country headlines.

The pipeline rolls each locality up to its containing region + country via
the *same* unified S2 cell-union range-trick we used for POI-to-admin —
that's the post's pedagogical claim, demonstrated end-to-end at world scale.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import s2sphere
from pyproj import Geod
from shapely import wkb
from shapely.geometry import Point, mapping
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

PROCESSED = Path("data/processed/healthcare_world")
CACHE_DIVISIONS = Path("data/cache/world_divisions.parquet")
CACHE_PLACES = Path("data/cache/world_places.parquet")
OUT_DIR = PROCESSED / "geojson"

HEALTHCARE_CATS = ("hospital", "medical_center", "emergency_room", "urgent_care_clinic")
GEOD = Geod(ellps="WGS84")
EARTH_RADIUS_KM = 6371.0

# Polygon simplification tolerance (degrees) per admin level. Tippecanoe
# resimplifies per-zoom but a coarse pre-pass keeps file sizes reasonable.
SIMPLIFY_DEG = {
    "country":  0.01,    # ~1 km
    "region":   0.005,   # ~500 m
    "locality": 0.001,   # ~100 m
}

# Coordinate rounding precision in the GeoJSON output.
ROUND_DECIMALS = 5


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


def phase_e1_locality_admin_map(con) -> Path:
    """Per-locality → (region_id, country_id) mapping via the same unified
    cell-union range-trick. One leaf-cell lookup per locality resolves both
    levels. This is the post's central claim, used for rollup."""
    out = PROCESSED / "locality_to_admin.parquet"
    if out.exists():
        n = con.execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] locality→admin map: {n:,} rows", file=sys.stderr)
        return out

    # Pull every locality's representative-point leaf cell.
    cur = con.execute(f"""
        SELECT id, ST_AsWKB(geometry) AS wkb_geom
        FROM '{CACHE_DIVISIONS}'
        WHERE subtype = 'locality'
    """)

    rows: list[tuple[str, int]] = []
    n = 0
    t0 = time.perf_counter()
    while True:
        batch = cur.fetchmany(20000)
        if not batch:
            break
        for aid, wkb_bytes in batch:
            try:
                g = wkb.loads(bytes(wkb_bytes))
                if g.is_empty:
                    continue
                p = g.representative_point()
            except Exception:  # noqa: BLE001
                continue
            leaf = s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(p.y, p.x)).id()
            rows.append((aid, leaf))
            n += 1
        rate = n / (time.perf_counter() - t0)
        print(f"    leaf-cell {n:,} localities ({rate:.0f}/s)", file=sys.stderr)

    leaves_path = PROCESSED / "_locality_leaves.parquet"
    pq.write_table(pa.table({
        "locality_id": pa.array([r[0] for r in rows], type=pa.string()),
        "leaf":        pa.array([r[1] for r in rows], type=pa.uint64()),
    }), leaves_path, compression="zstd")

    # Range-join those leaf cells against the unified cell-union, keeping
    # subtype IN (region, country). Same primitive as the POI join.
    candidates_path = PROCESSED / "_locality_admin_candidates.parquet"
    step("range-joining locality leaves to region+country cells", lambda: con.execute(f"""
        COPY (
            SELECT l.locality_id, l.leaf, c.admin_id, c.subtype, c.is_interior
            FROM '{leaves_path}' l
            JOIN '{PROCESSED}/unified_cell_union.parquet' c
              ON l.leaf BETWEEN c.range_min AND c.range_max
            WHERE c.subtype IN ('region', 'country')
        ) TO '{candidates_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """))
    n_cand = con.execute(f"SELECT COUNT(*) FROM '{candidates_path}'").fetchone()[0]
    print(f"      → {n_cand:,} (locality, admin) candidate pairs", file=sys.stderr)

    # INTERIOR rows are confirmed; BOUNDARY needs shapely refinement against
    # the locality's representative point.
    interior_path = PROCESSED / "_locality_admin_interior.parquet"
    boundary_path = PROCESSED / "_locality_admin_boundary.parquet"
    con.execute(f"""COPY (SELECT locality_id, admin_id, subtype FROM '{candidates_path}'
                          WHERE is_interior = 1)
                    TO '{interior_path}' (FORMAT PARQUET)""")
    con.execute(f"""COPY (SELECT locality_id, leaf, admin_id, subtype FROM '{candidates_path}'
                          WHERE is_interior = 0)
                    TO '{boundary_path}' (FORMAT PARQUET)""")

    n_int = con.execute(f"SELECT COUNT(*) FROM '{interior_path}'").fetchone()[0]
    n_bnd = con.execute(f"SELECT COUNT(*) FROM '{boundary_path}'").fetchone()[0]
    print(f"      → {n_int:,} interior; {n_bnd:,} boundary needing refinement",
          file=sys.stderr)

    # Refine boundary candidates: load the admin polygons once, contains-check
    # against each locality's representative point.
    def _refine():
        groups = con.execute(f"""
            SELECT admin_id, subtype, ARRAY_AGG(locality_id) AS lids, ARRAY_AGG(leaf) AS leaves
            FROM '{boundary_path}'
            GROUP BY admin_id, subtype
        """).to_arrow_table().to_pandas()
        if groups.empty:
            return []
        admin_ids = groups["admin_id"].tolist()
        polygons: dict[str, object] = {}
        CHUNK = 5000
        for i in range(0, len(admin_ids), CHUNK):
            chunk = admin_ids[i:i + CHUNK]
            placeholders = ", ".join(f"'{aid}'" for aid in chunk)
            rs = con.execute(f"""
                SELECT id, ST_AsWKB(geometry) AS wkb_geom
                FROM '{CACHE_DIVISIONS}'
                WHERE id IN ({placeholders})
            """).fetchall()
            for aid, wkb_bytes in rs:
                try:
                    g = wkb.loads(bytes(wkb_bytes))
                    if not g.is_empty:
                        polygons[aid] = g
                except Exception:  # noqa: BLE001
                    pass

        # Need locality representative points; pull from leaves (we stored leaf only).
        # Re-derive from divisions cache.
        all_lids = sorted(set([lid for lst in groups["lids"] for lid in lst]))
        loc_points: dict[str, Point] = {}
        for i in range(0, len(all_lids), CHUNK):
            chunk = all_lids[i:i + CHUNK]
            placeholders = ", ".join(f"'{lid}'" for lid in chunk)
            rs = con.execute(f"""
                SELECT id, ST_AsWKB(geometry) AS wkb_geom
                FROM '{CACHE_DIVISIONS}'
                WHERE id IN ({placeholders})
            """).fetchall()
            for lid, wkb_bytes in rs:
                try:
                    g = wkb.loads(bytes(wkb_bytes))
                    if not g.is_empty:
                        loc_points[lid] = g.representative_point()
                except Exception:  # noqa: BLE001
                    pass

        confirmed: list[tuple[str, str, str]] = []
        for r in groups.itertuples():
            poly = polygons.get(r.admin_id)
            if poly is None:
                continue
            for lid in r.lids:
                p = loc_points.get(lid)
                if p is None:
                    continue
                if poly.contains(p):
                    confirmed.append((lid, r.admin_id, r.subtype))
        return confirmed

    confirmed_boundary = step("shapely-refining boundary cells", _refine)
    print(f"      → {len(confirmed_boundary):,} confirmed from boundary refinement",
          file=sys.stderr)

    if confirmed_boundary:
        bnd_tbl = pa.table({
            "locality_id": pa.array([r[0] for r in confirmed_boundary], type=pa.string()),
            "admin_id":    pa.array([r[1] for r in confirmed_boundary], type=pa.string()),
            "subtype":     pa.array([r[2] for r in confirmed_boundary], type=pa.string()),
        })
        bnd_confirmed_path = PROCESSED / "_locality_admin_boundary_confirmed.parquet"
        pq.write_table(bnd_tbl, bnd_confirmed_path, compression="zstd")
        con.execute(f"""COPY (
            SELECT * FROM '{interior_path}'
            UNION ALL
            SELECT * FROM '{bnd_confirmed_path}'
        ) TO '{out}' (FORMAT PARQUET, COMPRESSION ZSTD)""")
    else:
        con.execute(f"COPY (SELECT * FROM '{interior_path}') TO '{out}' (FORMAT PARQUET)")
    n = con.execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
    print(f"  wrote {out}: {n:,} confirmed (locality, admin) pairs", file=sys.stderr)
    return out


def phase_e2_exact_distance(con) -> Path:
    """For the ≥100 km bucket (and the >100 km unmapped bucket combined):
    compute exact great-circle distance from each locality's representative
    point to the nearest healthcare POI via shapely STRtree on POI points."""
    out = PROCESSED / "exact_distance_far_localities.parquet"
    if out.exists():
        n = con.execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] exact-distance: {n:,} rows", file=sys.stderr)
        return out

    # Filter POIs to those that landed inside *some* country polygon — drops
    # the well-known Overture misgeocoded POIs (e.g. fake hospitals at random
    # ocean coordinates) which would otherwise corrupt the leaderboard.
    cats_sql = ", ".join(f"'{c}'" for c in HEALTHCARE_CATS)
    pois = con.execute(f"""
        SELECT ST_X(p.geometry) AS lon, ST_Y(p.geometry) AS lat
        FROM '{CACHE_PLACES}' p
        JOIN (
            SELECT DISTINCT poi_id
            FROM '{PROCESSED}/confirmed.parquet'
            WHERE subtype = 'country'
        ) c ON p.id = c.poi_id
        WHERE p.categories.primary IN ({cats_sql})
    """).to_arrow_table().to_pandas()
    print(f"      {len(pois):,} on-land healthcare POIs for STRtree "
          f"(misgeocoded ocean POIs filtered out)", file=sys.stderr)
    poi_points = [Point(r.lon, r.lat) for r in pois.itertuples()]
    tree = STRtree(poi_points)

    # Localities in the >= 100 km buckets (100 km band hit + None unmapped).
    far_localities = con.execute(f"""
        SELECT iso.locality_id, d.names.primary AS name, d.country
        FROM '{PROCESSED}/locality_isolation.parquet' iso
        JOIN '{CACHE_DIVISIONS}' d ON iso.locality_id = d.id
        WHERE iso.isolation_km IS NULL OR iso.isolation_km >= 100
    """).fetchall()
    print(f"      {len(far_localities):,} localities in 100+ km buckets to score",
          file=sys.stderr)

    # Pull representative points (geometry) for these localities.
    lid_to_repr: dict[str, Point] = {}
    CHUNK = 5000
    lids = [r[0] for r in far_localities]
    for i in range(0, len(lids), CHUNK):
        chunk = lids[i:i + CHUNK]
        placeholders = ", ".join(f"'{lid}'" for lid in chunk)
        rs = con.execute(f"""
            SELECT id, ST_AsWKB(geometry) AS wkb_geom
            FROM '{CACHE_DIVISIONS}'
            WHERE id IN ({placeholders})
        """).fetchall()
        for lid, wkb_bytes in rs:
            try:
                g = wkb.loads(bytes(wkb_bytes))
                if not g.is_empty:
                    lid_to_repr[lid] = g.representative_point()
            except Exception:  # noqa: BLE001
                pass

    # Compute exact distance per locality.
    rows = []
    name_by_lid = {r[0]: r[1] for r in far_localities}
    cc_by_lid = {r[0]: r[2] for r in far_localities}
    t0 = time.perf_counter()
    for n, (lid, p) in enumerate(lid_to_repr.items(), start=1):
        idx = tree.nearest(p)
        nearest_pt = poi_points[int(idx)]
        # Geodesic distance on WGS84.
        _, _, dist_m = GEOD.inv(p.x, p.y, nearest_pt.x, nearest_pt.y)
        rows.append((
            lid,
            name_by_lid.get(lid),
            cc_by_lid.get(lid),
            float(p.y), float(p.x),
            float(nearest_pt.y), float(nearest_pt.x),
            float(dist_m / 1000.0),
        ))
        if n % 2000 == 0:
            print(f"    {n:,} / {len(lid_to_repr):,} ({n/(time.perf_counter()-t0):.0f}/s)",
                  file=sys.stderr)

    tbl = pa.table({
        "locality_id":    pa.array([r[0] for r in rows], type=pa.string()),
        "name":           pa.array([r[1] for r in rows], type=pa.string()),
        "country":        pa.array([r[2] for r in rows], type=pa.string()),
        "lat":            pa.array([r[3] for r in rows], type=pa.float64()),
        "lon":            pa.array([r[4] for r in rows], type=pa.float64()),
        "nearest_lat":    pa.array([r[5] for r in rows], type=pa.float64()),
        "nearest_lon":    pa.array([r[6] for r in rows], type=pa.float64()),
        "nearest_dist_km":pa.array([r[7] for r in rows], type=pa.float64()),
    })
    pq.write_table(tbl, out, compression="zstd")
    print(f"  wrote {out}: {len(rows):,} rows", file=sys.stderr)
    return out


def phase_e3_per_locality_stats(con, locality_admin_path: Path) -> Path:
    """Per-locality stats: poi_count, area_km², density, isolation_km, parent
    region/country."""
    out = PROCESSED / "locality_stats.parquet"
    if out.exists():
        n = con.execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] per-locality stats: {n:,}", file=sys.stderr)
        return out

    # Pull all the small lookup tables first — DuckDB connections support a
    # single live result set, so creating the streaming cursor must come last.
    counts = con.execute(f"""
        SELECT admin_id AS locality_id, COUNT(*) AS poi_count
        FROM '{PROCESSED}/confirmed.parquet'
        WHERE subtype = 'locality'
        GROUP BY admin_id
    """).to_arrow_table().to_pandas()
    n_loc_with_pois = len(counts)
    print(f"      {n_loc_with_pois:,} localities with ≥1 healthcare POI", file=sys.stderr)
    count_by_lid = dict(zip(counts["locality_id"], counts["poi_count"], strict=False))

    iso_df = con.execute(
        f"SELECT locality_id, isolation_km FROM '{PROCESSED}/locality_isolation.parquet'"
    ).to_arrow_table().to_pandas()
    iso_by_lid = dict(zip(iso_df["locality_id"], iso_df["isolation_km"], strict=False))

    la_df = con.execute(
        f"SELECT locality_id, admin_id, subtype FROM '{locality_admin_path}'"
    ).to_arrow_table().to_pandas()
    region_by_lid: dict[str, str] = {}
    country_by_lid: dict[str, str] = {}
    for r in la_df.itertuples():
        if r.subtype == "region":
            region_by_lid[r.locality_id] = r.admin_id
        elif r.subtype == "country":
            country_by_lid[r.locality_id] = r.admin_id

    # NOW open the streaming cursor over locality polygons.
    print("      pulling locality metadata + geometry…", file=sys.stderr)
    cur = con.execute(f"""
        SELECT id, names.primary AS name, country, ST_AsWKB(geometry) AS wkb_geom
        FROM '{CACHE_DIVISIONS}'
        WHERE subtype = 'locality'
    """)

    rows = []
    n = 0
    t0 = time.perf_counter()
    while True:
        batch = cur.fetchmany(20000)
        if not batch:
            break
        for aid, name, country, wkb_bytes in batch:
            try:
                g = wkb.loads(bytes(wkb_bytes))
                if g.is_empty:
                    continue
            except Exception:  # noqa: BLE001
                continue
            try:
                area_m2 = abs(GEOD.geometry_area_perimeter(g)[0])
            except Exception:  # noqa: BLE001
                area_m2 = 0.0
            area_km2 = area_m2 / 1e6
            count = int(count_by_lid.get(aid, 0))
            density = count / area_km2 if area_km2 > 0 else 0.0
            iso = iso_by_lid.get(aid)
            iso_int = int(iso) if iso is not None and not np.isnan(iso) else None
            rows.append((
                aid, name, country,
                round(area_km2, 3), count, round(density, 4), iso_int,
                region_by_lid.get(aid),
                country_by_lid.get(aid),
            ))
            n += 1
        rate = n / (time.perf_counter() - t0)
        print(f"    {n:,} localities scored ({rate:.0f}/s)", file=sys.stderr)

    tbl = pa.table({
        "id":                pa.array([r[0] for r in rows], type=pa.string()),
        "name":              pa.array([r[1] for r in rows], type=pa.string()),
        "country":           pa.array([r[2] for r in rows], type=pa.string()),
        "area_km2":          pa.array([r[3] for r in rows], type=pa.float64()),
        "poi_count":         pa.array([r[4] for r in rows], type=pa.int32()),
        "density_per_km2":   pa.array([r[5] for r in rows], type=pa.float64()),
        "isolation_km":      pa.array([r[6] for r in rows], type=pa.int32()),
        "region_id":         pa.array([r[7] for r in rows], type=pa.string()),
        "country_admin_id":  pa.array([r[8] for r in rows], type=pa.string()),
    })
    pq.write_table(tbl, out, compression="zstd")
    print(f"  wrote {out}: {len(rows):,} rows", file=sys.stderr)
    return out


def phase_e4_emit_localities_geojson(con, stats_path: Path) -> Path:
    """Per-locality GeoJSON FeatureCollection."""
    out = OUT_DIR / "localities.geojson"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if out.exists():
        size_mb = out.stat().st_size / 1024 / 1024
        print(f"  [cached] localities.geojson ({size_mb:.1f} MB)", file=sys.stderr)
        return out

    stats = con.execute(f"SELECT * FROM '{stats_path}'").to_arrow_table().to_pandas()
    stats_by_id = {r.id: r for r in stats.itertuples()}

    cur = con.execute(f"""
        SELECT id, ST_AsWKB(geometry) AS wkb_geom
        FROM '{CACHE_DIVISIONS}'
        WHERE subtype = 'locality'
    """)

    n = 0
    t0 = time.perf_counter()
    with out.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True
        while True:
            batch = cur.fetchmany(20000)
            if not batch:
                break
            for aid, wkb_bytes in batch:
                s = stats_by_id.get(aid)
                if s is None:
                    continue
                try:
                    g = wkb.loads(bytes(wkb_bytes))
                except Exception:  # noqa: BLE001
                    continue
                geom = to_geojson_geom(g, SIMPLIFY_DEG["locality"])
                if geom is None:
                    continue
                def _none_if_nan(x):
                    if x is None:
                        return None
                    if isinstance(x, float) and np.isnan(x):
                        return None
                    return x

                props = {
                    "id": _none_if_nan(s.id),
                    "name": _none_if_nan(s.name),
                    "country": _none_if_nan(s.country),
                    "area_km2": s.area_km2,
                    "poi_count": int(s.poi_count),
                    "density_per_km2": s.density_per_km2,
                    "isolation_km": (
                        None
                        if s.isolation_km is None
                        or (isinstance(s.isolation_km, float) and np.isnan(s.isolation_km))
                        else int(s.isolation_km)
                    ),
                    "region_id": _none_if_nan(s.region_id),
                    "country_admin_id": _none_if_nan(s.country_admin_id),
                }
                if not first:
                    f.write(",")
                first = False
                f.write(json.dumps({"type": "Feature", "properties": props, "geometry": geom},
                                   separators=(",", ":")))
                n += 1
            rate = n / (time.perf_counter() - t0)
            print(f"    emitted {n:,} features ({rate:.0f}/s)", file=sys.stderr)
        f.write("]}")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"  wrote {out} ({size_mb:.1f} MB, {n:,} features)", file=sys.stderr)
    return out


def phase_e5_aggregate_emit_regions(con, stats_path: Path) -> Path:
    """Per-region aggregation (rolled up from locality_stats) + GeoJSON emit."""
    out = OUT_DIR / "regions.geojson"
    if out.exists():
        size_mb = out.stat().st_size / 1024 / 1024
        print(f"  [cached] regions.geojson ({size_mb:.1f} MB)", file=sys.stderr)
        return out

    rows = con.execute(f"""
        SELECT region_id,
               COUNT(*) AS n_localities,
               CAST(SUM(poi_count) AS DOUBLE) AS poi_count,
               CAST(SUM(area_km2) AS DOUBLE) AS area_km2,
               SUM(CASE WHEN isolation_km =   1 THEN 1 ELSE 0 END) AS n_band_1,
               SUM(CASE WHEN isolation_km =   5 THEN 1 ELSE 0 END) AS n_band_5,
               SUM(CASE WHEN isolation_km =  15 THEN 1 ELSE 0 END) AS n_band_15,
               SUM(CASE WHEN isolation_km =  30 THEN 1 ELSE 0 END) AS n_band_30,
               SUM(CASE WHEN isolation_km = 100 THEN 1 ELSE 0 END) AS n_band_100,
               SUM(CASE WHEN isolation_km IS NULL THEN 1 ELSE 0 END) AS n_unmapped
        FROM '{stats_path}'
        WHERE region_id IS NOT NULL
        GROUP BY region_id
    """).to_arrow_table().to_pandas()
    print(f"      aggregated {len(rows):,} regions", file=sys.stderr)
    by_id = {r.region_id: r for r in rows.itertuples()}

    cur = con.execute(f"""
        SELECT id, names.primary AS name, country, ST_AsWKB(geometry) AS wkb_geom
        FROM '{CACHE_DIVISIONS}'
        WHERE subtype = 'region'
    """)
    n = 0
    with out.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True
        for rid, name, country, wkb_bytes in cur.fetchall():
            s = by_id.get(rid)
            if s is None:
                continue
            try:
                g = wkb.loads(bytes(wkb_bytes))
            except Exception:  # noqa: BLE001
                continue
            geom = to_geojson_geom(g, SIMPLIFY_DEG["region"])
            if geom is None:
                continue
            density = s.poi_count / s.area_km2 if s.area_km2 > 0 else 0.0
            props = {
                "id": rid,
                "name": name,
                "country": country,
                "n_localities": int(s.n_localities),
                "poi_count": int(s.poi_count),
                "area_km2": round(float(s.area_km2), 1),
                "density_per_km2": round(density, 4),
                "n_band_1":   int(s.n_band_1),
                "n_band_5":   int(s.n_band_5),
                "n_band_15":  int(s.n_band_15),
                "n_band_30":  int(s.n_band_30),
                "n_band_100": int(s.n_band_100),
                "n_unmapped": int(s.n_unmapped),
            }
            if not first:
                f.write(",")
            first = False
            f.write(json.dumps({"type": "Feature", "properties": props, "geometry": geom},
                               separators=(",", ":")))
            n += 1
        f.write("]}")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"  wrote {out} ({size_mb:.1f} MB, {n:,} features)", file=sys.stderr)
    return out


def phase_e6_aggregate_emit_countries(con, stats_path: Path) -> Path:
    """Per-country aggregation, deduped (Overture has multiple country polygons
    per ISO code; pick the one with the largest area for the geometry, sum the
    stats once per ISO code)."""
    out = OUT_DIR / "countries.geojson"
    if out.exists():
        size_mb = out.stat().st_size / 1024 / 1024
        print(f"  [cached] countries.geojson ({size_mb:.1f} MB)", file=sys.stderr)
        return out

    rows = con.execute(f"""
        SELECT country,
               COUNT(*) AS n_localities,
               CAST(SUM(poi_count) AS DOUBLE) AS poi_count,
               CAST(SUM(area_km2) AS DOUBLE) AS area_km2,
               SUM(CASE WHEN isolation_km =   1 THEN 1 ELSE 0 END) AS n_band_1,
               SUM(CASE WHEN isolation_km =   5 THEN 1 ELSE 0 END) AS n_band_5,
               SUM(CASE WHEN isolation_km =  15 THEN 1 ELSE 0 END) AS n_band_15,
               SUM(CASE WHEN isolation_km =  30 THEN 1 ELSE 0 END) AS n_band_30,
               SUM(CASE WHEN isolation_km = 100 THEN 1 ELSE 0 END) AS n_band_100,
               SUM(CASE WHEN isolation_km IS NULL THEN 1 ELSE 0 END) AS n_unmapped
        FROM '{stats_path}'
        WHERE country IS NOT NULL
        GROUP BY country
    """).to_arrow_table().to_pandas()
    by_cc = {r.country: r for r in rows.itertuples()}
    print(f"      aggregated {len(rows):,} countries (deduped via ISO code)", file=sys.stderr)

    # Pick the largest-area polygon per country.
    candidates = con.execute(f"""
        SELECT country, id, names.primary AS name, ST_AsWKB(geometry) AS wkb_geom
        FROM '{CACHE_DIVISIONS}'
        WHERE subtype = 'country' AND country IS NOT NULL
    """).fetchall()
    biggest: dict[str, tuple[str, str, object, float]] = {}
    for cc, aid, name, wkb_bytes in candidates:
        try:
            g = wkb.loads(bytes(wkb_bytes))
            if g.is_empty:
                continue
            area = abs(GEOD.geometry_area_perimeter(g)[0])
        except Exception:  # noqa: BLE001
            continue
        cur = biggest.get(cc)
        if cur is None or area > cur[3]:
            biggest[cc] = (aid, name, g, area)

    n = 0
    with out.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True
        for cc, (aid, name, g, _area) in biggest.items():
            s = by_cc.get(cc)
            if s is None:
                continue
            geom = to_geojson_geom(g, SIMPLIFY_DEG["country"])
            if geom is None:
                continue
            density = s.poi_count / s.area_km2 if s.area_km2 > 0 else 0.0
            props = {
                "id": aid,
                "country": cc,
                "name": name,
                "n_localities": int(s.n_localities),
                "poi_count": int(s.poi_count),
                "area_km2": round(float(s.area_km2), 0),
                "density_per_km2": round(density, 4),
                "n_band_1":   int(s.n_band_1),
                "n_band_5":   int(s.n_band_5),
                "n_band_15":  int(s.n_band_15),
                "n_band_30":  int(s.n_band_30),
                "n_band_100": int(s.n_band_100),
                "n_unmapped": int(s.n_unmapped),
            }
            if not first:
                f.write(",")
            first = False
            f.write(json.dumps({"type": "Feature", "properties": props, "geometry": geom},
                               separators=(",", ":")))
            n += 1
        f.write("]}")
    size_mb = out.stat().st_size / 1024 / 1024
    print(f"  wrote {out} ({size_mb:.1f} MB, {n:,} features)", file=sys.stderr)
    return out


def phase_e7_emit_leaderboard(con, exact_path: Path) -> Path:
    """Top-N most-isolated (with exact distance) + top-N densest."""
    out = OUT_DIR / "leaderboard.json"
    most_isolated = con.execute(f"""
        SELECT name, country, lat, lon, nearest_lat, nearest_lon,
               ROUND(nearest_dist_km, 1) AS km
        FROM '{exact_path}'
        ORDER BY nearest_dist_km DESC
        LIMIT 500
    """).fetchall()
    # Also: top-1 per distinct country, so the leaderboard has geographic
    # diversity instead of being saturated by sub-Antarctic French islands.
    most_isolated_per_country = con.execute(f"""
        SELECT name, country, lat, lon, nearest_lat, nearest_lon,
               ROUND(nearest_dist_km, 1) AS km
        FROM (
            SELECT *, ROW_NUMBER() OVER (PARTITION BY country ORDER BY nearest_dist_km DESC) AS rk
            FROM '{exact_path}'
            WHERE country IS NOT NULL
        )
        WHERE rk = 1
        ORDER BY nearest_dist_km DESC
        LIMIT 50
    """).fetchall()
    densest = con.execute(f"""
        SELECT name, country, area_km2, poi_count, density_per_km2
        FROM '{PROCESSED}/locality_stats.parquet'
        WHERE poi_count >= 50
        ORDER BY density_per_km2 DESC
        LIMIT 30
    """).fetchall()
    def _row(r):
        return {
            "name": r[0], "country": r[1],
            "lat": r[2], "lon": r[3],
            "nearest_lat": r[4], "nearest_lon": r[5],
            "km": r[6],
        }
    payload = {
        "most_isolated": [_row(r) for r in most_isolated],
        "most_isolated_per_country": [_row(r) for r in most_isolated_per_country],
        "densest": [
            {"name": r[0], "country": r[1], "area_km2": r[2],
             "poi_count": r[3], "density_per_km2": r[4]}
            for r in densest
        ],
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"  wrote {out}", file=sys.stderr)
    print("\n  top-10 most-isolated populated localities on Earth:", file=sys.stderr)
    for r in most_isolated[:10]:
        print(f"    {r[0]!s:<40} {r[1] or '—':<5}  {r[6]:>6.1f} km", file=sys.stderr)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["e1", "e2", "e3", "e4", "e5", "e6", "e7", "all"],
                        default="all")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    con.execute("SET memory_limit='10GB';")

    print("=== Phase E1: locality → region/country mapping (S2 unified-index lookup) ===",
          file=sys.stderr)
    locality_admin_path = phase_e1_locality_admin_map(con)
    if args.phase == "e1":
        return

    print("=== Phase E2: exact distance for >100 km bucket ===", file=sys.stderr)
    exact_path = phase_e2_exact_distance(con)
    if args.phase == "e2":
        return

    print("=== Phase E3: per-locality stats ===", file=sys.stderr)
    stats_path = phase_e3_per_locality_stats(con, locality_admin_path)
    if args.phase == "e3":
        return

    print("=== Phase E4: localities.geojson ===", file=sys.stderr)
    phase_e4_emit_localities_geojson(con, stats_path)
    if args.phase == "e4":
        return

    print("=== Phase E5: regions.geojson ===", file=sys.stderr)
    phase_e5_aggregate_emit_regions(con, stats_path)
    if args.phase == "e5":
        return

    print("=== Phase E6: countries.geojson (deduped) ===", file=sys.stderr)
    phase_e6_aggregate_emit_countries(con, stats_path)
    if args.phase == "e6":
        return

    print("=== Phase E7: leaderboard.json ===", file=sys.stderr)
    phase_e7_emit_leaderboard(con, exact_path)


if __name__ == "__main__":
    main()
