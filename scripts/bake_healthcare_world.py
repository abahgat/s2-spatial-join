"""Global healthcare-access pipeline: density + isolation, all admin levels.

Multi-phase, checkpointed at each stage so we can resume after failures.

Phases:
  A) Build the unified S2 cell-union table for every admin polygon
     (country / region / locality). One row per (admin, cell), with
     range_min/range_max + INTERIOR/BOUNDARY tag. This is the post's central
     pedagogical artifact — the single index that resolves any leaf cell to
     its country *and* region *and* locality with one integer-interval check.
  B) Compute the leaf S2 cell for every healthcare POI.
  C) Range-join POI leaves against the unified cell-union — all levels at
     once. Refine BOUNDARY candidates with shapely.
  D) Build per-radius access bands (1 / 5 / 15 / 30 / 100 km cell-unions)
     and classify each locality's representative point.
  E) Aggregate locality stats to region + country (rollup over the unified
     index, no extra joins). Emit three GeoJSON files for the viz.

Resumes from existing parquet checkpoints in data/processed/healthcare_world/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import s2sphere
from pyproj import Geod
from shapely import wkb
from shapely.geometry import Point

from geo.s2_covering import cover_polygon

PLACES_CACHE = Path("data/cache/world_places.parquet")
DIVISIONS_CACHE = Path("data/cache/world_divisions.parquet")
PROCESSED = Path("data/processed/healthcare_world")

HEALTHCARE_CATS = ("hospital", "medical_center", "emergency_room", "urgent_care_clinic")
EARTH_RADIUS_KM = 6371.0
GEOD = Geod(ellps="WGS84")

# Per-subtype cover params. Coarser for big admin units, finer for localities.
LEVELS = {
    "country":  {"min": 4,  "max": 8,  "max_cells": 200},
    "region":   {"min": 6,  "max": 10, "max_cells": 200},
    "locality": {"min": 8,  "max": 12, "max_cells": 200},
}

BANDS = [
    (1,   {"min_level": 11, "max_level": 14, "max_cells": 16}),
    (5,   {"min_level": 9,  "max_level": 12, "max_cells": 20}),
    (15,  {"min_level": 7,  "max_level": 11, "max_cells": 24}),
    (30,  {"min_level": 6,  "max_level": 10, "max_cells": 28}),
    (100, {"min_level": 4,  "max_level": 9,  "max_cells": 32}),
]


def step(label: str, fn):
    t0 = time.perf_counter()
    out = fn()
    print(f"  [{time.perf_counter() - t0:6.1f}s] {label}", file=sys.stderr)
    return out


def phase_a_unified_cell_union(force: bool) -> Path:
    """For each admin polygon (country/region/locality), produce its S2 cell
    union with range_min/range_max + INTERIOR/BOUNDARY tag. Stream-write to
    parquet so memory stays bounded."""
    out = PROCESSED / "unified_cell_union.parquet"
    if out.exists() and not force:
        n = duckdb.connect().execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] unified cell-union: {n:,} rows in {out}", file=sys.stderr)
        return out

    out.parent.mkdir(parents=True, exist_ok=True)

    schema = pa.schema([
        ("admin_id", pa.string()),
        ("subtype", pa.string()),
        ("country", pa.string()),
        ("range_min", pa.uint64()),
        ("range_max", pa.uint64()),
        ("is_interior", pa.int8()),
    ])

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")

    subtypes = ", ".join(f"'{s}'" for s in LEVELS)
    cur = con.execute(f"""
        SELECT id, subtype, country, ST_AsWKB(geometry) AS wkb_geom
        FROM '{DIVISIONS_CACHE}'
        WHERE subtype IN ({subtypes})
    """)

    BATCH_ADMIN = 5000
    BATCH_FLUSH = 200_000

    writer = pq.ParquetWriter(out, schema, compression="zstd")
    rows: list[tuple] = []
    n_admin = 0
    n_rows = 0
    n_failed = 0
    t0 = time.perf_counter()

    while True:
        batch = cur.fetchmany(BATCH_ADMIN)
        if not batch:
            break
        for admin_id, subtype, country, wkb_bytes in batch:
            try:
                geom = wkb.loads(bytes(wkb_bytes))
                if geom.is_empty:
                    continue
            except Exception:  # noqa: BLE001
                n_failed += 1
                continue
            cfg = LEVELS[subtype]
            try:
                cells = cover_polygon(
                    geom, min_level=cfg["min"], max_level=cfg["max"], max_cells=cfg["max_cells"]
                )
            except Exception:  # noqa: BLE001
                n_failed += 1
                continue
            for c in cells:
                cid = s2sphere.CellId(c.cell_id)
                rows.append((
                    admin_id, subtype, country,
                    cid.range_min().id(), cid.range_max().id(),
                    1 if c.tag.value == "INTERIOR" else 0,
                ))
            n_admin += 1
            if len(rows) >= BATCH_FLUSH:
                tbl = pa.table({k: [r[i] for r in rows] for i, k in enumerate(schema.names)},
                               schema=schema)
                writer.write_table(tbl)
                n_rows += len(rows)
                rows = []
                rate = n_admin / (time.perf_counter() - t0)
                print(
                    f"    progress: {n_admin:,} admin polygons covered "
                    f"({n_rows:,} cell rows, {rate:.0f}/s, {n_failed} failed)",
                    file=sys.stderr,
                )

    if rows:
        tbl = pa.table({k: [r[i] for r in rows] for i, k in enumerate(schema.names)},
                       schema=schema)
        writer.write_table(tbl)
        n_rows += len(rows)
    writer.close()

    print(f"  done: {n_admin:,} admins covered, {n_rows:,} cell rows, "
          f"{n_failed} failures, in {time.perf_counter() - t0:.0f}s",
          file=sys.stderr)
    return out


def phase_b_poi_leaves(force: bool) -> Path:
    out = PROCESSED / "poi_leaves.parquet"
    if out.exists() and not force:
        n = duckdb.connect().execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] POI leaves: {n:,} rows in {out}", file=sys.stderr)
        return out

    cats_sql = ", ".join(f"'{c}'" for c in HEALTHCARE_CATS)
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    pois = step(
        "loading global healthcare POIs from cache",
        lambda: con.execute(f"""
            SELECT id, ST_Y(geometry) AS lat, ST_X(geometry) AS lon
            FROM '{PLACES_CACHE}'
            WHERE categories.primary IN ({cats_sql})
        """).to_arrow_table().to_pandas(),
    )
    print(f"      → {len(pois):,} POIs", file=sys.stderr)

    leaves = step(
        "computing leaf S2 cell per POI",
        lambda: [
            s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(la, lo)).id()
            for la, lo in zip(pois["lat"], pois["lon"], strict=False)
        ],
    )

    tbl = pa.table({
        "poi_id": pa.array(pois["id"].tolist(), type=pa.string()),
        "lat":    pa.array(pois["lat"].tolist(), type=pa.float64()),
        "lon":    pa.array(pois["lon"].tolist(), type=pa.float64()),
        "leaf":   pa.array(leaves, type=pa.uint64()),
    })
    pq.write_table(tbl, out, compression="zstd")
    print(f"  wrote {out}", file=sys.stderr)
    return out


def phase_c_range_join(unified_path: Path, leaves_path: Path, force: bool) -> Path:
    """Single SQL range-join across ALL admin levels. Then refine BOUNDARY
    candidates with shapely (load polygon geom on demand from divisions
    cache)."""
    out_candidates = PROCESSED / "candidates.parquet"
    out_confirmed = PROCESSED / "confirmed.parquet"
    if out_confirmed.exists() and not force:
        n = duckdb.connect().execute(f"SELECT COUNT(*) FROM '{out_confirmed}'").fetchone()[0]
        print(f"  [cached] confirmed (POI, admin) pairs: {n:,} rows", file=sys.stderr)
        return out_confirmed

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    con.execute("SET memory_limit='10GB';")

    step(
        "range-joining POI leaves to unified cell-union (all levels)",
        lambda: con.execute(f"""
            COPY (
                SELECT p.poi_id, p.lat, p.lon, c.admin_id, c.subtype, c.is_interior
                FROM '{leaves_path}' p
                JOIN '{unified_path}' c
                  ON p.leaf BETWEEN c.range_min AND c.range_max
            ) TO '{out_candidates}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """),
    )
    n_cand = con.execute(f"SELECT COUNT(*) FROM '{out_candidates}'").fetchone()[0]
    print(f"      → {n_cand:,} candidate (POI, admin) pairs", file=sys.stderr)

    # INTERIOR rows are confirmed; BOUNDARY rows need shapely refinement.
    interior_path = PROCESSED / "_interior.parquet"
    boundary_path = PROCESSED / "_boundary.parquet"
    con.execute(f"""
        COPY (SELECT poi_id, admin_id, subtype FROM '{out_candidates}' WHERE is_interior = 1)
        TO '{interior_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    con.execute(f"""
        COPY (
            SELECT poi_id, lat, lon, admin_id, subtype
            FROM '{out_candidates}' WHERE is_interior = 0
        )
        TO '{boundary_path}' (FORMAT PARQUET, COMPRESSION ZSTD)
    """)
    n_int = con.execute(f"SELECT COUNT(*) FROM '{interior_path}'").fetchone()[0]
    n_bnd = con.execute(f"SELECT COUNT(*) FROM '{boundary_path}'").fetchone()[0]
    print(f"      → {n_int:,} INTERIOR (auto-confirmed), {n_bnd:,} BOUNDARY to refine",
          file=sys.stderr)

    # Refine BOUNDARY candidates: group by admin_id, load that polygon once,
    # contains-check all candidate POIs.
    def _refine_boundary():
        groups = con.execute(f"""
            SELECT admin_id, subtype, ARRAY_AGG(poi_id) AS poi_ids,
                   ARRAY_AGG(lat) AS lats, ARRAY_AGG(lon) AS lons
            FROM '{boundary_path}'
            GROUP BY admin_id, subtype
        """).to_arrow_table().to_pandas()

        confirmed_rows: list[tuple[str, str, str]] = []
        n_groups = len(groups)
        if n_groups == 0:
            return confirmed_rows

        # Load polygon WKBs for these admin_ids in chunks.
        admin_ids = groups["admin_id"].tolist()
        CHUNK = 5000
        polygons: dict[str, object] = {}
        for i in range(0, len(admin_ids), CHUNK):
            chunk = admin_ids[i:i + CHUNK]
            placeholders = ", ".join(f"'{aid}'" for aid in chunk)
            rs = con.execute(f"""
                SELECT id, ST_AsWKB(geometry) AS wkb_geom
                FROM '{DIVISIONS_CACHE}'
                WHERE id IN ({placeholders})
            """).fetchall()
            for aid, wkb_bytes in rs:
                try:
                    g = wkb.loads(bytes(wkb_bytes))
                    if not g.is_empty:
                        polygons[aid] = g
                except Exception:  # noqa: BLE001
                    pass
        print(f"      loaded {len(polygons):,} boundary-admin polygons", file=sys.stderr)

        for r in groups.itertuples():
            poly = polygons.get(r.admin_id)
            if poly is None:
                continue
            for pid, la, lo in zip(r.poi_ids, r.lats, r.lons, strict=False):
                if poly.contains(Point(lo, la)):
                    confirmed_rows.append((pid, r.admin_id, r.subtype))
        return confirmed_rows

    confirmed_boundary = step("refining BOUNDARY cells with shapely contains",
                              _refine_boundary)
    print(f"      → {len(confirmed_boundary):,} confirmed from boundary refinement",
          file=sys.stderr)

    # Union INTERIOR + confirmed BOUNDARY → out_confirmed.
    if confirmed_boundary:
        bnd_tbl = pa.table({
            "poi_id":   pa.array([r[0] for r in confirmed_boundary], type=pa.string()),
            "admin_id": pa.array([r[1] for r in confirmed_boundary], type=pa.string()),
            "subtype":  pa.array([r[2] for r in confirmed_boundary], type=pa.string()),
        })
        bnd_confirmed_path = PROCESSED / "_boundary_confirmed.parquet"
        pq.write_table(bnd_tbl, bnd_confirmed_path, compression="zstd")
        con.execute(f"""
            COPY (
                SELECT * FROM '{interior_path}'
                UNION ALL
                SELECT * FROM '{bnd_confirmed_path}'
            ) TO '{out_confirmed}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    else:
        con.execute(f"""
            COPY (SELECT * FROM '{interior_path}')
            TO '{out_confirmed}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """)
    n_conf = con.execute(f"SELECT COUNT(*) FROM '{out_confirmed}'").fetchone()[0]
    print(f"      → {n_conf:,} TOTAL confirmed (POI, admin) pairs", file=sys.stderr)
    return out_confirmed


def phase_d_isolation(leaves_path: Path, force: bool) -> Path:
    """For each radius band, build the union of caps across all POIs. Then
    classify each locality's representative point into the smallest band that
    contains it.

    Output: parquet of (locality_id, isolation_km nullable).
    """
    out = PROCESSED / "locality_isolation.parquet"
    if out.exists() and not force:
        n = duckdb.connect().execute(f"SELECT COUNT(*) FROM '{out}'").fetchone()[0]
        print(f"  [cached] locality isolation: {n:,} rows", file=sys.stderr)
        return out

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    leaves_df = step(
        "loading POI leaves",
        lambda: con.execute(f"SELECT lat, lon FROM '{leaves_path}'").to_arrow_table().to_pandas(),
    )
    print(f"      → {len(leaves_df):,} POIs", file=sys.stderr)

    band_unions: dict[int, s2sphere.CellUnion] = {}
    for radius_km, cfg in BANDS:
        t0 = time.perf_counter()
        angle = s2sphere.Angle.from_radians(radius_km / EARTH_RADIUS_KM)
        coverer = s2sphere.RegionCoverer()
        coverer.min_level = cfg["min_level"]
        coverer.max_level = cfg["max_level"]
        coverer.max_cells = cfg["max_cells"]
        cells: list[s2sphere.CellId] = []
        for la, lo in zip(leaves_df["lat"], leaves_df["lon"], strict=False):
            center = s2sphere.LatLng.from_degrees(la, lo).to_point()
            cap = s2sphere.Cap.from_axis_angle(center, angle)
            cells.extend(coverer.get_covering(cap))
        union = s2sphere.CellUnion(cells)
        union.normalize()
        band_unions[radius_km] = union
        print(
            f"  [{time.perf_counter() - t0:6.1f}s] band {radius_km:>3} km: "
            f"{len(union.cell_ids()):>7,} cells (after normalize)",
            file=sys.stderr,
        )

    # Stream localities, compute representative point, classify.
    cur = con.execute(f"""
        SELECT id, ST_AsWKB(geometry) AS wkb_geom
        FROM '{DIVISIONS_CACHE}'
        WHERE subtype = 'locality'
    """)

    rows: list[tuple[str, int | None]] = []
    BATCH = 20000
    n = 0
    t0 = time.perf_counter()
    while True:
        batch = cur.fetchmany(BATCH)
        if not batch:
            break
        for aid, wkb_bytes in batch:
            try:
                geom = wkb.loads(bytes(wkb_bytes))
                if geom.is_empty:
                    continue
                p = geom.representative_point()
            except Exception:  # noqa: BLE001
                continue
            leaf = s2sphere.CellId.from_lat_lng(s2sphere.LatLng.from_degrees(p.y, p.x))
            band_hit: int | None = None
            for radius_km, _ in BANDS:
                if band_unions[radius_km].contains(leaf):
                    band_hit = radius_km
                    break
            rows.append((aid, band_hit))
            n += 1
        rate = n / (time.perf_counter() - t0)
        print(f"    classified {n:,} localities ({rate:.0f}/s)", file=sys.stderr)

    tbl = pa.table({
        "locality_id":  pa.array([r[0] for r in rows], type=pa.string()),
        "isolation_km": pa.array([r[1] for r in rows], type=pa.int32()),
    })
    pq.write_table(tbl, out, compression="zstd")
    print(f"  wrote {out}", file=sys.stderr)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["a", "b", "c", "d", "all"], default="all")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if checkpoint exists")
    args = parser.parse_args()

    PROCESSED.mkdir(parents=True, exist_ok=True)

    print("=== Phase A: unified cell-union (countries + regions + localities) ===",
          file=sys.stderr)
    unified_path = phase_a_unified_cell_union(args.force)
    if args.phase == "a":
        return

    print("=== Phase B: POI leaf cells ===", file=sys.stderr)
    leaves_path = phase_b_poi_leaves(args.force)
    if args.phase == "b":
        return

    print("=== Phase C: range-join + boundary refinement (all levels) ===",
          file=sys.stderr)
    phase_c_range_join(unified_path, leaves_path, args.force)
    if args.phase == "c":
        return

    print("=== Phase D: per-locality isolation distance ===", file=sys.stderr)
    phase_d_isolation(leaves_path, args.force)

    # Phase E (aggregate + emit GeoJSON) goes here once we see the timings.
    print("\nDone phases A–D. Aggregation/emit (phase E) is a follow-up step.",
          file=sys.stderr)


if __name__ == "__main__":
    main()
