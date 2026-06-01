# s2-spatial-join

> **The nearest hospital to every place on Earth, as one S2 range query.**
> Build an S2 index once, then resolve distance _and_ containment for every
> place on Earth in seconds.

_How far is the nearest hospital, for every place on Earth?_ It sounds like a
distance problem with billions of pairs to check. The surprise is that it isn't
a distance problem at all: under S2 indexing it's the same query as _which
country, region, and locality contains this point?_, one integer range check
against one index.

Naively the distance question is **437 billion** great-circle pairs (770k
hospitals × 567k localities). This repo collapses it to a single integer
range-join: about an hour to build the index, then the answer for every locality
on Earth comes back in **seconds**, on one desktop (12 cores, 64 GB RAM), no GPU
and no cluster.

Companion code to the blog post
[The nearest hospital to every place on Earth, as one S2 range query](https://abahgat.com/blog/spatial-joins-with-s2).

## The idea

S2 gives every cell a 64-bit ID and a strict quadtree parent-child invariant, so
every cell is an integer interval `[range_min, range_max]` over leaf-cell IDs. A
point is inside a region exactly when its leaf cell falls in one of the region's
intervals, turning point-in-polygon into a single `BETWEEN` on integers:

```sql
SELECT poi.id, admin.id, admin.subtype
FROM poi_leaves poi
JOIN unified_cell_union admin
  ON poi.leaf BETWEEN admin.range_min AND admin.range_max
```

That single join answers _two_ questions that look unrelated:

1. **Containment**: which country, region, and locality contains each hospital?
   All three admin levels resolve from one unified table, because the nested
   intervals of country ⊃ region ⊃ locality all contain the same leaf cell.
2. **Distance**: how far is the nearest hospital from each locality? Cover a
   spherical cap of radius _r_ around every hospital, union the caps into one
   "within _r_ km of some hospital" cell-union per band, and the smallest band
   whose interval contains a locality's leaf is its isolation distance.

A nearest-neighbor search and a point-in-polygon test become the same
range check. R-trees would need one tree per level and one traversal per query;
H3's resolutions live in disjoint integer spaces, so a multi-level union can't be
range-compared. S2's interval-over-leaves invariant is the property that makes
the unified table work.

## Walkthrough: build the index once, then query in seconds

The cost is almost entirely in building the index. Both indexes are tiny on
disk, and every query against them is fast.

### Phase 1: build the index (~1 hour, one time)

| Build step | Output | On-disk | Time |
| --- | --- | ---: | ---: |
| Admin cell-unions over ~572k country/region/locality polygons | ~5.7M `(admin_id, range_min, range_max, is_interior)` rows | 46 MB | 36 min |
| Radius-band cap coverings: 5 bands (1 / 5 / 15 / 30 / 100 km) unioned across 770k hospitals | 5 cell-unions | ~70 MB | 30 min |

`cover_polygon` (in [`src/geo/s2_covering.py`](src/geo/s2_covering.py)) produces
a mixed-level cell-union per polygon: a handful of large `INTERIOR` cells tile
the bulk, a band of small `BOUNDARY` cells trace the jagged edges. The build
time scales with polygon **perimeter** at the finest level, not area. Most of
the hour is the 1 km radius band's fine-grained caps.

### Phase 2: query (seconds)

| Query step | Scale | Time |
| --- | --- | ---: |
| Compute leaf cell per hospital | 770k POIs | 4 s |
| Containment range-join, **all admin levels at once** | ~5.6M candidate (POI, admin) pairs | < 1 s |
| Boundary refinement with `shapely.contains` | ~4.7M → ~3.3M confirmed | a few min¹ |
| Classify every locality into a nearest-hospital band | 567k localities | 30 s |

Result: **~4.2M confirmed (POI, admin) pairs** across country _and_ region _and_
locality, plus an isolation distance for every locality on Earth.

¹ The boundary refinement is the only query-side step that costs minutes, and
that cost is geometry-loading, not the join: ~965k matches land in `INTERIOR`
cells and are auto-confirmed with zero geometry; only `BOUNDARY` matches get a
real `contains` call, against an already-simplified polygon, in microseconds
each.

## What's here

| Path | What it does |
|---|---|
| `src/geo/s2_covering.py` | The primitive: cover a shapely polygon with a mixed-level S2 cell-union, each cell tagged `INTERIOR`/`BOUNDARY`. |
| `scripts/bake_healthcare_world.py` | Phases A–D: build the unified admin cell-union index, range-join every hospital against it, build the radius-band cell-unions, classify each locality's isolation distance. |
| `scripts/bake_healthcare_world_geojson.py` | Phase E: roll localities up to region + country via the same index, emit GeoJSON layers and the isolation/density leaderboards. |
| `scripts/bake_healthcare_italy_tiles.py` | Build the interactive Italy map: per-comune access/density + the POI points, emitted as PMTiles via `tippecanoe`. |
| `scripts/bake_italy_cell_unions.py` | The algorithm-payoff overlay: each regione/comune's mixed-level S2 cell-union, every cell tagged `INTERIOR`/`BOUNDARY`, emitted as the `it-cell-unions` PMTiles the map's "Show S2 cells" toggle draws. |
| `scripts/bake_figures_for_post.py` | Emit the JSON behind the inline SVG figures (Italy cell-union, Reykjavík radius bands). |
| `scripts/bake_s2_vs_h3_figure.py` | The S2-vs-H3 Lombardia comparison figure (PNG). |
| `scripts/figures_for_post.py` | The Hilbert-curve and other explanatory figures (PNG). |

All data sources are open and auth-free; nothing large is committed (see
`.gitignore`). The pipeline downloads what it needs from Overture at runtime.

## Requirements

- Python ≥ 3.12
- [`uv`](https://docs.astral.sh/uv/) for dependency management
- A workstation comfortable on 12 cores / 64 GB (the indexes themselves are
  tiny: 46 MB admin + ~70 MB radius bands)
- [`tippecanoe`](https://github.com/felt/tippecanoe) on your PATH, only if you
  build the interactive map tiles

## Reproduce

```bash
uv sync

# Pull the two open Overture tiles (a few minutes each).
uv run overturemaps download -t place         -f geoparquet -o data/cache/world_places.parquet
uv run overturemaps download -t division_area -f geoparquet -o data/cache/world_divisions.parquet

# Phase 1 (build the index) + Phase 2 (query), checkpointed at each stage.
uv run python scripts/bake_healthcare_world.py

# Roll up to region + country and emit GeoJSON layers + leaderboards.
uv run python scripts/bake_healthcare_world_geojson.py
```

End-to-end on a workstation runs in under two hours, but almost all of that is
the one-time index build, and the queries answer in seconds once it exists.
Both scripts checkpoint to `data/processed/healthcare_world/`, so a failed run
resumes where it stopped.

### Visualizations

The static figures read the same `world_divisions.parquet` downloaded above:

```bash
uv run python scripts/figures_for_post.py        # Hilbert curve + explanatory PNGs
uv run python scripts/bake_s2_vs_h3_figure.py    # S2-vs-H3 Lombardia comparison (needs h3, matplotlib)
uv run python scripts/bake_figures_for_post.py   # JSON for the inline SVG figures
```

The interactive Italy map needs an Italy-bounding-box extract (places +
divisions) and `tippecanoe` on your PATH:

```bash
uv run overturemaps download --bbox=6.0,35.0,19.0,47.5 -t place         -f geoparquet -o data/cache/it_bbox_places.parquet
uv run overturemaps download --bbox=6.0,35.0,19.0,47.5 -t division_area -f geoparquet -o data/cache/it_bbox_divisions.parquet
uv run python scripts/bake_healthcare_italy_tiles.py   # emits PMTiles for the web viz
```

## Ask a different question

The index doesn't care what kind of POI you put in it. To rank localities by
distance to the nearest school, pharmacy, fire station, or coffee shop instead
of hospital, change the `HEALTHCARE_CATS` filter near the top of
`scripts/bake_healthcare_world.py`. Same primitive, same ~1-hour index build,
same seconds-per-query.

## License

MIT. See [LICENSE](LICENSE). Overture data is licensed separately by the
[Overture Maps Foundation](https://overturemaps.org/).
