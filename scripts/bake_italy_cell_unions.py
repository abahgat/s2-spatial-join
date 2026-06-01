"""Bake an S2 cell-union overlay PMTiles for the Italy hospital-access embed.

This is the algorithm-payoff overlay: each regione and each comune has its
own multi-level S2 covering, with every cell tagged INTERIOR (entirely
inside the polygon, auto-confirmed in the range-join) or BOUNDARY
(straddles the polygon edge, refined via shapely contains). The viz
toggles this on top of the choropleth so readers can see what the join
is actually comparing against — including the truncation that
``cover_polygon`` is forced into when a regione is too sprawling to fit
in ``max_cells``.

Mirrors the phasing + tippecanoe-flag style of
``scripts/bake_healthcare_italy_tiles.py``. Reuses ``cover_polygon``
from ``src/geo/s2_covering.py`` — the same function the demo and tiles
bakes already drive. Cells are emitted exactly as the algorithm
produces them; no client-side cell-union construction, no deduping
across features (a cell that's INTERIOR to one comune is often
BOUNDARY to its neighbor — keeping both copies is part of the story).

Reads:
  - data/cache/it_bbox_divisions.parquet  (filtered to country='IT')

Writes intermediate GeoJSON under:
  - data/processed/healthcare_italy/geojson/cell_unions.geojson
    (single file, per-feature `tippecanoe` object selects layer + zoom)

Writes final PMTiles to TILES_OUT (default data/processed/healthcare_italy/tiles;
set the TILES_OUT env var to point at a site's public/ dir):
  - it-cell-unions.pmtiles
    with two source-layers:
      regione_cells   z3–z8
      comune_cells    z7–z12

Phases:
  1. Load IT regioni + comuni (subtype='region' / 'locality', country='IT').
  2. Cover each regione via cover_polygon(REGION_S2); tag INTERIOR/BOUNDARY.
  3. Cover each comune via cover_polygon(LOCALITY_S2) — same params as
     bake_healthcare_italy_demo.py so the cells match the demo's join.
  4. Emit each tagged cell as a GeoJSON Polygon (4-corner closed ring,
     antimeridian-fixed even though IT doesn't cross ±180°, mirroring
     the cell-grid bake's defensive treatment).
  5. Tippecanoe → single it-cell-unions.pmtiles, two layers, per-layer
     min/max zoom configured via per-feature tippecanoe objects.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import duckdb
from shapely import wkb

from geo.s2_covering import cell_to_lonlat_polygon, cover_polygon

# ---------------------------------------------------------------------------
# Paths

ROOT = Path(__file__).resolve().parents[1]
DIVISIONS_CACHE = ROOT / "data/cache/it_bbox_divisions.parquet"

PROCESSED = ROOT / "data/processed/healthcare_italy"
GEOJSON_DIR = PROCESSED / "geojson"

# Final PMTiles output dir. Defaults to a gitignored path inside the repo so
# the pipeline runs anywhere; set the TILES_OUT env var to publish straight
# into a site's public/ dir (e.g. the blog worktree).
TILES_OUT = Path(os.environ.get("TILES_OUT", PROCESSED / "tiles"))

# ---------------------------------------------------------------------------
# Constants

COUNTRY = "IT"

# Comune cover parameters: identical to bake_healthcare_italy_demo.py
# LOCALITY_S2, so the overlay shows the same cells the demo's join uses.
LOCALITY_S2 = {"min": 8, "max": 12, "max_cells": 200}

# Regione cover parameters: brief's suggestion. Justification — regioni
# range from Valle d'Aosta (~3,300 km²) to Sicily (~25,700 km²) including
# disjoint islands. Level 6 ~5,000 km² / cell is a sensible coarse floor,
# level 9 ~80 km² / cell resolves coastal detail. max_cells=400 is the
# coverer's soft target *per constituent Polygon piece* (per s2_covering.py
# docstring), so MultiPolygons (Sicily, Sardinia, Toscana) get up to 400 per
# island — comfortably enough to keep the cell-union recognizable. Matches
# the same coarseness profile as REGION_S2 in bake_healthcare_italy_tiles.py
# (min=6,max=10,max_cells=200) but tightens the upper level by one (cleaner
# overlay at z8) and doubles max_cells so honesty wins over compactness.
REGION_S2 = {"min": 6, "max": 9, "max_cells": 400}

# Zoom plan: regione cells dominate when regioni are the dominant choropleth
# (z3–z6 in ItalyHealthcareAccessViz). They fade out at z8. Comune cells fade
# in at z7 so there's a brief overlap where reader can see hierarchical
# parent/child cells coexist (a teaching moment), and last to z12 where the
# comuni choropleth fades.
REGIONE_LAYER = "regione_cells"
REGIONE_ZOOM = {"minzoom": 3, "maxzoom": 8}
COMUNE_LAYER = "comune_cells"
COMUNE_ZOOM = {"minzoom": 7, "maxzoom": 12}

ROUND_DECIMALS = 5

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


def cell_to_geojson_geometry(cell_id: int) -> dict | None:
    """4-corner closed-ring GeoJSON Polygon for an S2 cell. Defensively
    routes through antimeridian.fix_geojson() if any consecutive lons span
    > 180°. For IT this is never triggered (Italy doesn't cross ±180°); the
    branch is kept as a no-op so the helper stays reusable for regions that
    do, and `antimeridian` is imported lazily there so it isn't a hard
    dependency of the IT pipeline."""
    poly = cell_to_lonlat_polygon(cell_id)
    coords = list(poly.exterior.coords)
    ring = [[float(x), float(y)] for x, y in coords]
    if ring[0] != ring[-1]:
        ring.append(ring[0])

    lons = [p[0] for p in ring]
    crosses = any(abs(lons[i + 1] - lons[i]) > 180 for i in range(len(lons) - 1))
    geom: dict = {"type": "Polygon", "coordinates": [ring]}
    if crosses:
        try:
            # Lazy import: only an antimeridian-crossing cell needs this (never
            # Italy). Keeping it out of the top-level imports means the package
            # isn't a hard dependency for the IT pipeline; install
            # `antimeridian` only if you reuse this for ±180°-crossing regions.
            import antimeridian

            fixed = antimeridian.fix_geojson(
                {"type": "Feature", "geometry": geom, "properties": {}}
            )
            g = fixed.get("geometry")
            if g is None:
                return None
            geom = g
        except Exception:  # noqa: BLE001
            return None
    geom["coordinates"] = _round_coords(geom["coordinates"])
    return geom


# ---------------------------------------------------------------------------
# Phase 1: load


def load_inputs(con):
    """Phase 1: load IT regioni + comuni, decode WKB once."""
    regioni = step(
        "loaded IT regioni",
        lambda: con.execute(f"""
            SELECT id,
                   names.primary AS name,
                   ST_AsWKB(geometry) AS wkb_geom
            FROM '{DIVISIONS_CACHE}'
            WHERE country = '{COUNTRY}' AND subtype = 'region'
        """).to_arrow_table().to_pandas(),
    )
    print(f"      {len(regioni):,} regioni", file=sys.stderr)

    comuni = step(
        "loaded IT comuni",
        lambda: con.execute(f"""
            SELECT id,
                   names.primary AS name,
                   ST_AsWKB(geometry) AS wkb_geom
            FROM '{DIVISIONS_CACHE}'
            WHERE country = '{COUNTRY}' AND subtype = 'locality'
        """).to_arrow_table().to_pandas(),
    )
    print(f"      {len(comuni):,} comuni", file=sys.stderr)

    regione_geoms: dict[str, object] = {}
    for r in regioni.itertuples():
        try:
            g = wkb.loads(bytes(r.wkb_geom))
            if not g.is_empty:
                regione_geoms[r.id] = g
        except Exception:  # noqa: BLE001
            continue

    comune_geoms: dict[str, object] = {}
    for r in comuni.itertuples():
        try:
            g = wkb.loads(bytes(r.wkb_geom))
            if not g.is_empty:
                comune_geoms[r.id] = g
        except Exception:  # noqa: BLE001
            continue

    return regioni, regione_geoms, comuni, comune_geoms


# ---------------------------------------------------------------------------
# Phase 2 + 3: cover_polygon per feature (parallelized for comuni)
#
# cover_polygon is pure-CPU shapely + s2sphere. 20 regioni are trivial in
# serial; 8,577 comuni take a noticeable wall-clock chunk so we farm them
# out to a ProcessPoolExecutor. Each worker receives a (id, wkb_bytes) tuple
# and returns the list of TaggedCell-like tuples — easier to serialize than
# the dataclass instances.


def _cover_one(args):
    feat_id, wkb_bytes, params = args
    geom = wkb.loads(wkb_bytes)
    if geom.is_empty:
        return feat_id, []
    try:
        cells = cover_polygon(
            geom,
            min_level=params["min"],
            max_level=params["max"],
            max_cells=params["max_cells"],
        )
    except Exception as exc:  # noqa: BLE001
        return feat_id, [("__ERR__", str(exc), 0, 0)]
    # Serialize each TaggedCell to a plain tuple for cross-process transport.
    return feat_id, [(c.token, c.tag.value, c.cell_id, c.level) for c in cells]


def cover_features(
    feats_df,
    geoms: dict[str, object],
    params: dict,
    label: str,
    workers: int = 1,
) -> dict[str, list[tuple[str, str, int, int]]]:
    """Run cover_polygon over every feature. Returns {feature_id: [(token,
    tag, cell_id, level), ...]}."""
    work = []
    for r in feats_df.itertuples():
        if r.id not in geoms:
            continue
        work.append((r.id, bytes(r.wkb_geom), params))

    out: dict[str, list[tuple[str, str, int, int]]] = {}
    n_errors = 0
    truncated: list[tuple[str, str, int]] = []  # (id, name, max_cells_used)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(_cover_one, w): w[0] for w in work}
            done = 0
            for fut in as_completed(futures):
                feat_id, cells = fut.result()
                if cells and cells[0][0] == "__ERR__":
                    n_errors += 1
                    print(f"      cover failed for {feat_id}: {cells[0][1]}",
                          file=sys.stderr)
                    continue
                out[feat_id] = cells
                done += 1
                if done % 1000 == 0:
                    print(f"      {label}: {done:,} / {len(work):,}",
                          file=sys.stderr)
    else:
        for w in work:
            feat_id, cells = _cover_one(w)
            if cells and cells[0][0] == "__ERR__":
                n_errors += 1
                print(f"      cover failed for {feat_id}: {cells[0][1]}",
                      file=sys.stderr)
                continue
            out[feat_id] = cells

    if n_errors:
        print(f"      {n_errors} features failed cover_polygon", file=sys.stderr)

    # Flag truncation cases: any feature where the number of returned cells
    # is at or near max_cells (cover_polygon's docstring notes max_cells is a
    # soft target per-Polygon-piece, so MultiPolygons can exceed). The
    # interesting ones for the post are the truncations that ate into
    # boundary precision — flag them explicitly.
    cap = params["max_cells"]
    name_lookup = dict(zip(feats_df["id"], feats_df["name"], strict=False))
    for fid, cells in out.items():
        # Count by piece — actually piece info is lost in cover_polygon's
        # output; treat the whole MultiPolygon as one. Flag if cells/piece
        # near cap. Since we can't know piece count cheaply here, just
        # report on absolute count exceeding cap as "saturated".
        if len(cells) >= cap:
            truncated.append((fid, name_lookup.get(fid, "?"), len(cells)))
    truncated.sort(key=lambda t: -t[2])
    if truncated:
        print(f"      {len(truncated)} {label} hit/exceeded max_cells={cap}:",
              file=sys.stderr)
        for _fid, name, n in truncated[:10]:
            print(f"        {name:<40} {n:>4} cells", file=sys.stderr)

    total_cells = sum(len(v) for v in out.values())
    n_interior = sum(
        1 for cs in out.values() for c in cs if c[1] == "INTERIOR"
    )
    n_boundary = sum(
        1 for cs in out.values() for c in cs if c[1] == "BOUNDARY"
    )
    print(f"      {label}: {len(out):,} features, {total_cells:,} cells "
          f"(INTERIOR {n_interior:,}, BOUNDARY {n_boundary:,})",
          file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# Phase 4: emit GeoJSON


def cell_to_token16(cell_id: int) -> str:
    """16-hex-char S2 cell token (s2sphere right-pads to fewer chars for
    higher-level cells; we left-justify to 16 for stable display). Keep
    canonical s2sphere token as the truth source if available."""
    # The dataclass already stored the canonical token; we don't recompute.
    return f"{cell_id:016x}"


def emit_geojson(
    regione_cells: dict,
    regione_meta: dict[str, str],
    comune_cells: dict,
    comune_meta: dict[str, str],
) -> tuple[Path, int, int]:
    """Phase 4: emit one combined GeoJSON FeatureCollection. Each feature
    carries a per-feature `tippecanoe` object that pins it to the correct
    source-layer with the right zoom range.

    Per the brief: do not dedupe. A cell INTERIOR to one comune is often
    BOUNDARY to its neighbor — keeping both copies is part of the story.
    """
    out = GEOJSON_DIR / "cell_unions.geojson"
    out.parent.mkdir(parents=True, exist_ok=True)

    n_total = 0
    n_dropped = 0
    n_regione_features = 0
    n_comune_features = 0

    with out.open("w") as f:
        f.write('{"type":"FeatureCollection","features":[')
        first = True

        def emit(parent_kind: str, parent_id: str, parent_name: str,
                 cells: list[tuple[str, str, int, int]],
                 layer: str, zoom: dict):
            nonlocal n_total, n_dropped, first
            nonlocal n_regione_features, n_comune_features
            for token, tag, cell_id, level in cells:
                geom = cell_to_geojson_geometry(cell_id)
                if geom is None:
                    n_dropped += 1
                    continue
                # Property bag is intentionally compact — tile-size-budget
                # sensitive. cell_id is encoded as the 16-char hex token
                # (canonical s2sphere form), cell_level as int.
                props = {
                    "cell_id": token,
                    "cell_level": int(level),
                    "tag": tag,  # 'INTERIOR' or 'BOUNDARY'
                    "parent_kind": parent_kind,
                    "parent_id": parent_id,
                    "parent_name": parent_name,
                }
                feat = {
                    "type": "Feature",
                    "properties": props,
                    "geometry": geom,
                    "tippecanoe": {
                        "layer": layer,
                        "minzoom": zoom["minzoom"],
                        "maxzoom": zoom["maxzoom"],
                    },
                }
                if not first:
                    f.write(",")
                first = False
                f.write(json.dumps(feat, separators=(",", ":")))
                n_total += 1
                if parent_kind == "regione":
                    n_regione_features += 1
                else:
                    n_comune_features += 1

        for rid, cells in regione_cells.items():
            emit("regione", rid, regione_meta.get(rid, "?"), cells,
                 REGIONE_LAYER, REGIONE_ZOOM)
        for cid, cells in comune_cells.items():
            emit("comune", cid, comune_meta.get(cid, "?"), cells,
                 COMUNE_LAYER, COMUNE_ZOOM)

        f.write("]}")

    print(f"      wrote {n_total:,} cell features ({n_dropped} dropped) → "
          f"{out} ({out.stat().st_size / 1024 / 1024:.1f} MB)", file=sys.stderr)
    return out, n_regione_features, n_comune_features


# ---------------------------------------------------------------------------
# Phase 5: tippecanoe


def run_tippecanoe(geojson_path: Path) -> tuple[Path, float]:
    out = TILES_OUT / "it-cell-unions.pmtiles"
    if out.exists():
        out.unlink()

    # IMPORTANT: do NOT tile the combined GeoJSON in one pass relying on the
    # per-feature `tippecanoe: {layer, minzoom, maxzoom}` objects. That path
    # triggers tippecanoe feature-dropping that *not even* `--drop-rate=1`
    # can suppress — it silently discarded ~97% of the cell-union (1,899
    # regione cells collapsed to ~60, 92k comune cells to ~6k), leaving the
    # overlay with a single stray cell near the tileset's center (Aosta).
    #
    # Instead tile each layer in its own pass with an explicit `-l <layer>`,
    # the layer's zoom range, and `--drop-rate=1` (keep every feature at
    # every zoom), then `tile-join` the two single-layer archives. This is
    # the only configuration verified to retain the full cell-union.
    layers = [
        (REGIONE_LAYER, REGIONE_ZOOM),
        (COMUNE_LAYER, COMUNE_ZOOM),
    ]

    # Split the combined FeatureCollection into one file per layer. We strip
    # the per-feature `tippecanoe` object (its presence is what provokes the
    # dropping); layer + zoom range are supplied on the command line instead.
    with geojson_path.open() as f:
        combined = json.load(f)
    by_layer: dict[str, list] = {name: [] for name, _ in layers}
    for feat in combined["features"]:
        name = feat.get("tippecanoe", {}).get("layer")
        if name not in by_layer:
            continue
        by_layer[name].append({
            "type": "Feature",
            "properties": feat["properties"],
            "geometry": feat["geometry"],
        })

    t0 = time.perf_counter()
    layer_pmtiles: list[Path] = []
    for name, zoom in layers:
        split_path = GEOJSON_DIR / f"cell_unions__{name}.geojson"
        with split_path.open("w") as f:
            json.dump({"type": "FeatureCollection",
                       "features": by_layer[name]}, f, separators=(",", ":"))
        layer_out = TILES_OUT / f"it-cell-unions__{name}.pmtiles"
        cmd = [
            "tippecanoe",
            "-o", str(layer_out),
            "-l", name,
            "-Z", str(zoom["minzoom"]), "-z", str(zoom["maxzoom"]),
            # Keep every feature at every zoom. The cell-union is the point;
            # nothing here is dense enough to need thinning.
            "--drop-rate=1",
            "--no-tile-size-limit",
            "--no-feature-limit",
            # Don't simplify cell geometries — they're already only 4 corners.
            # Simplification on degenerate 4-vertex polygons is a known
            # tippecanoe footgun (can collapse the ring entirely).
            "--no-simplification-of-shared-nodes",
            "--simplification=1",
            "--force",
            str(split_path),
        ]
        print(f"  running: {' '.join(cmd)}", file=sys.stderr)
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout, file=sys.stderr)
            print(res.stderr, file=sys.stderr)
            raise SystemExit(f"tippecanoe failed for {name} (exit {res.returncode})")
        layer_pmtiles.append(layer_out)

    join_cmd = [
        "tile-join",
        "-o", str(out),
        "--no-tile-size-limit",
        "--force",
        *[str(p) for p in layer_pmtiles],
    ]
    print(f"  running: {' '.join(join_cmd)}", file=sys.stderr)
    res = subprocess.run(join_cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise SystemExit(f"tile-join failed (exit {res.returncode})")
    elapsed = time.perf_counter() - t0

    # Clean up the per-layer intermediates; keep only the joined archive.
    for p in layer_pmtiles:
        p.unlink(missing_ok=True)

    return out, elapsed


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8,
                        help="parallel cover_polygon workers for comuni "
                             "(default 8; set to 1 for debugging)")
    parser.add_argument("--skip-pmtiles", action="store_true",
                        help="emit GeoJSON only; skip tippecanoe step")
    args = parser.parse_args()

    if not DIVISIONS_CACHE.exists():
        print(f"missing: {DIVISIONS_CACHE}", file=sys.stderr)
        sys.exit(1)

    GEOJSON_DIR.mkdir(parents=True, exist_ok=True)
    TILES_OUT.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    con.execute("SET enable_progress_bar=false;")
    con.execute("SET memory_limit='10GB';")

    t_total = time.perf_counter()

    print("=== Phase 1: load IT regioni + comuni ===", file=sys.stderr)
    regioni, regione_geoms, comuni, comune_geoms = load_inputs(con)
    regione_meta = dict(zip(regioni["id"], regioni["name"], strict=False))
    comune_meta = dict(zip(comuni["id"], comuni["name"], strict=False))

    print("=== Phase 2: cover_polygon over regioni ===", file=sys.stderr)
    # 20 regioni — serial is fine and avoids the process-pool startup cost.
    regione_cells = step(
        "covered regioni",
        lambda: cover_features(regioni, regione_geoms, REGION_S2,
                               label="regione", workers=1),
    )

    print("=== Phase 3: cover_polygon over comuni ===", file=sys.stderr)
    comune_cells = step(
        f"covered comuni (workers={args.workers})",
        lambda: cover_features(comuni, comune_geoms, LOCALITY_S2,
                               label="comune", workers=args.workers),
    )

    print("=== Phase 4: emit cell_unions.geojson ===", file=sys.stderr)
    geojson_path, n_reg_feats, n_com_feats = step(
        "wrote cell_unions.geojson",
        lambda: emit_geojson(regione_cells, regione_meta,
                             comune_cells, comune_meta),
    )

    if args.skip_pmtiles:
        print("--skip-pmtiles set; not running tippecanoe", file=sys.stderr)
        print(f"\n[reg layer features: {n_reg_feats:,}; "
              f"comune layer features: {n_com_feats:,}]", file=sys.stderr)
        return

    print("=== Phase 5: tippecanoe → it-cell-unions.pmtiles ===",
          file=sys.stderr)
    out_path, tippecanoe_elapsed = run_tippecanoe(geojson_path)
    size_bytes = out_path.stat().st_size

    print("\n=== Summary ===", file=sys.stderr)
    print(f"  regione layer features: {n_reg_feats:,}", file=sys.stderr)
    print(f"  comune layer features:  {n_com_feats:,}", file=sys.stderr)
    print(f"  PMTiles:                {out_path}", file=sys.stderr)
    print(f"  PMTiles size:           {size_bytes / 1024 / 1024:.2f} MB",
          file=sys.stderr)
    print(f"  tippecanoe wall:        {tippecanoe_elapsed:.1f}s",
          file=sys.stderr)
    print(f"  total wall:             {time.perf_counter() - t_total:.1f}s",
          file=sys.stderr)


if __name__ == "__main__":
    main()
