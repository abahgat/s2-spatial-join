"""Bake the S2-vs-H3 2-panel figure for the hospital-access post.

The point: S2 cell-unions mix levels to cover a polygon, because finer S2
cells perfectly tile their parents. H3 *cannot* do this — its parent-child
relation is approximate, and finer hexes do not tile a coarser parent hex.

Two panels:

  A. S2 mixed levels 5–9, INTERIOR / BOUNDARY tagged (same palette as
     CountryCellUnionFig). 59 cells cover Lombardia.
  B. H3 res 4 + res 5 overlaid. Res-4 grid as a light blue tinted fill
     with a thick dark blue stroke (each coarse hex reads as a region);
     res-5 grid as thin red strokes laid over the top. The reader sees
     res-5 hex boundaries crossing res-4 hex boundaries — the visual
     demonstration that H3 children don't tile their parents.

  Using res 4 + res 5 (rather than res 5 + res 6) keeps the coarse grid
  small enough to read individually (~14 hexes) and the fine grid sparse
  enough that crossings stand out. Lombardia's outline is muted to dark
  gray in the H3 panel so it doesn't compete with the two hex grids for
  visual weight.

Sanity checks (printed to stderr):
  S2 mixed (5–9, max=400) = 59
  H3 res 4  ≈ 14
  H3 res 5  = 97

Outputs:
  /home/alex/projects/abahgat.com-hospital-post/src/content/post/
      2026-05-10-where-is-your-nearest-hospital/s2_vs_h3_lombardia.png

No commits. User reviews and stages.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import duckdb
import h3
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import s2sphere
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
from shapely import wkb
from shapely.geometry import mapping

from geo.s2_covering import cover_polygon

# ---------------------------------------------------------------------------
# Paths + constants

ROOT = Path(__file__).resolve().parents[1]
DIVISIONS_CACHE = ROOT / "data/cache/it_bbox_divisions.parquet"

OUT_PATH = Path(
    "/home/alex/projects/abahgat.com-hospital-post/src/content/post/"
    "2026-05-10-where-is-your-nearest-hospital/s2_vs_h3_lombardia.png"
)

LOMBARDIA_ID = "453cef79-5a94-4d54-913c-3a84c3f0cb6d"
BERGAMO_ID = "7895f435-e03e-4aa5-8f49-f78e45128844"

# Match CountryCellUnionFig.astro exactly.
INTERIOR_FILL = "#7bbf91"
INTERIOR_STROKE = "#1f5b3a"
BOUNDARY_FILL = "#f4b95e"
BOUNDARY_STROKE = "#a26314"

# Coarse H3 layer (res 4): light blue tint fill + thick dark stroke so
# each big hex reads as a colored region the eye can take in at a glance.
H3_COARSE_FILL = "#cfe1ee"   # very soft cool blue
H3_COARSE_STROKE = "#1f4778"  # deep saturated blue

# Fine H3 layer (res 5): thin red strokes, slight translucency, laid on
# top. The misalignment lives in seeing red lines cross the blue ones.
H3_FINE_STROKE = "#c8312b"

# Lombardia outline — full dark in the S2 panel (essential because
# BOUNDARY cells extend beyond the polygon), muted dark gray in the H3
# panel so it doesn't compete with the two hex grids.
LOMBARDIA_STROKE = "#1a1a1a"
LOMBARDIA_STROKE_MUTED = "#666666"


# ---------------------------------------------------------------------------
# Geometry helpers


def s2cell_polygon(cell_id: int) -> list[tuple[float, float]]:
    cell = s2sphere.Cell(s2sphere.CellId(cell_id))
    out = []
    for i in range(4):
        v = cell.get_vertex(i)
        ll = s2sphere.LatLng.from_point(v)
        out.append((ll.lng().degrees, ll.lat().degrees))
    return out


def h3cell_polygon(cell: str) -> list[tuple[float, float]]:
    """h3 4.x cell-to-boundary returns (lat, lng) tuples. Convert to
    (lon, lat) for matplotlib."""
    boundary = h3.cell_to_boundary(cell)
    return [(lng, lat) for lat, lng in boundary]


def draw_geom_outline(ax, geom, **kw) -> None:
    if geom.geom_type == "Polygon":
        x, y = geom.exterior.xy
        ax.plot(x, y, **kw)
        for r in geom.interiors:
            rx, ry = r.xy
            ax.plot(rx, ry, **kw)
    elif geom.geom_type == "MultiPolygon":
        for p in geom.geoms:
            draw_geom_outline(ax, p, **kw)


# ---------------------------------------------------------------------------
# Data load


def load_polygons():
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial;")
    lomb_row = con.execute(
        f"""
        SELECT names.primary AS name, ST_AsWKB(geometry) AS wkb_geom
        FROM '{DIVISIONS_CACHE}'
        WHERE id = '{LOMBARDIA_ID}'
        """
    ).fetchone()
    berg_row = con.execute(
        f"""
        SELECT names.primary AS name, ST_AsWKB(geometry) AS wkb_geom
        FROM '{DIVISIONS_CACHE}'
        WHERE id = '{BERGAMO_ID}'
        """
    ).fetchone()
    if lomb_row is None or berg_row is None:
        raise SystemExit("Lombardia or Bergamo not found in the cache.")
    lomb = wkb.loads(bytes(lomb_row[1]))
    berg = wkb.loads(bytes(berg_row[1]))
    print(f"  Lombardia: {lomb.geom_type}, {lomb.area:.3f} deg²", file=sys.stderr)
    print(f"  Bergamo:   {berg.geom_type}, {berg.area:.3f} deg²", file=sys.stderr)
    return lomb, berg


# ---------------------------------------------------------------------------
# Coverings


def compute_s2(geom):
    cells = cover_polygon(geom, min_level=5, max_level=9, max_cells=400)
    interior = [c for c in cells if c.tag.value == "INTERIOR"]
    boundary = [c for c in cells if c.tag.value == "BOUNDARY"]
    print(
        f"  S2 (5–9, max=400): {len(cells)} cells "
        f"({len(interior)} INTERIOR, {len(boundary)} BOUNDARY)",
        file=sys.stderr,
    )
    return interior, boundary


def compute_h3(geom, resolution: int) -> list[str]:
    shape = h3.geo_to_h3shape(mapping(geom))
    cells = list(h3.h3shape_to_cells(shape, resolution))
    print(f"  H3 res {resolution}: {len(cells):,} cells", file=sys.stderr)
    return cells


# ---------------------------------------------------------------------------
# Panel rendering


def style_panel(ax, title, bounds, mid_lat, bg="#fafaf7") -> None:
    ax.set_facecolor(bg)
    minx, miny, maxx, maxy = bounds
    ax.set_xlim(minx, maxx)
    ax.set_ylim(miny, maxy)
    ax.set_aspect(1 / math.cos(math.radians(mid_lat)))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cccccc")
        spine.set_linewidth(0.6)
    ax.set_title(title, fontsize=11, pad=6)


def panel_s2(ax, lomb, interior, boundary, bounds, mid_lat) -> None:
    style_panel(
        ax,
        f"S2 — {len(interior) + len(boundary)} cells tile Lombardia "
        f"at mixed levels 5–9",
        bounds,
        mid_lat,
    )
    # BOUNDARY first so INTERIOR sits on top (the rare ones).
    if boundary:
        patches = [MplPolygon(s2cell_polygon(c.cell_id), closed=True)
                   for c in boundary]
        ax.add_collection(PatchCollection(
            patches, facecolor=BOUNDARY_FILL, edgecolor=BOUNDARY_STROKE,
            linewidths=0.6, alpha=0.8,
        ))
    if interior:
        patches = [MplPolygon(s2cell_polygon(c.cell_id), closed=True)
                   for c in interior]
        ax.add_collection(PatchCollection(
            patches, facecolor=INTERIOR_FILL, edgecolor=INTERIOR_STROKE,
            linewidths=0.6, alpha=0.9,
        ))
    draw_geom_outline(ax, lomb, color=LOMBARDIA_STROKE, lw=1.4, alpha=0.95, zorder=8)


def panel_h3_overlay(ax, lomb, coarse_cells, fine_cells,
                     coarse_res, fine_res, bounds, mid_lat) -> None:
    """Overlay two H3 resolutions to show that finer hexes do not tile
    coarser ones — the boundaries cross.

    Layer order (back to front):
      - Coarse hexes with soft fill + thick saturated stroke. Each big
        hex reads as a region.
      - Lombardia outline, muted to dark gray. Provides spatial frame
        without competing for attention.
      - Fine hexes with thin red strokes. The crossings between red
        strokes and the blue coarse boundaries are the whole point.
    """
    style_panel(
        ax,
        f"H3 — res {coarse_res} and res {fine_res} overlaid: "
        "children don't tile parents",
        bounds,
        mid_lat,
    )
    # Coarse layer: soft fill + thick saturated stroke. The fill lets the
    # eye see each big hex as a region; the stroke marks the parent grid.
    coarse_patches = [MplPolygon(h3cell_polygon(c), closed=True)
                      for c in coarse_cells]
    ax.add_collection(PatchCollection(
        coarse_patches,
        facecolor=H3_COARSE_FILL, edgecolor=H3_COARSE_STROKE,
        linewidths=2.2, alpha=0.95, zorder=3,
    ))
    # Lombardia outline, muted so it's a frame rather than a fighter.
    draw_geom_outline(ax, lomb, color=LOMBARDIA_STROKE_MUTED, lw=1.0,
                      alpha=0.7, zorder=5)
    # Fine layer last: thin red strokes laid on top. Translucent so they
    # read as a separate layer, not a wall.
    fine_patches = [MplPolygon(h3cell_polygon(c), closed=True)
                    for c in fine_cells]
    ax.add_collection(PatchCollection(
        fine_patches, facecolor="none", edgecolor=H3_FINE_STROKE,
        linewidths=0.75, alpha=0.85, zorder=7,
    ))


# ---------------------------------------------------------------------------
# Main


def main() -> None:
    print("Loading polygons…", file=sys.stderr)
    lomb, berg = load_polygons()

    print("\nComputing coverings…", file=sys.stderr)
    interior, boundary = compute_s2(lomb)
    h3_r4 = compute_h3(lomb, 4)
    h3_r5 = compute_h3(lomb, 5)

    # Sanity checks: S2 mixed = 59 (matches the post-body table).
    # H3 res 4 / res 5 counts are reported but not asserted; res-4 covers
    # of Lombardia run ~13–15 hexes depending on the exact polygon shape.
    print("\n=== Cell counts ===", file=sys.stderr)
    s2_total = len(interior) + len(boundary)
    s2_flag = "OK" if s2_total == 59 else "MISMATCH"
    print(f"  S2 (5–9, max=400)  computed={s2_total:>4}   expected=59   [{s2_flag}]",
          file=sys.stderr)
    print(f"  H3 res 4 (coarse)  computed={len(h3_r4):>4}",
          file=sys.stderr)
    print(f"  H3 res 5 (fine)    computed={len(h3_r5):>4}",
          file=sys.stderr)

    # Honest-engineering check: confirm res-5 children do NOT tile their
    # res-4 parent geometrically. Pick one res-4 cell well inside
    # Lombardia and measure the symmetric difference between its polygon
    # and the union of its 7 res-5 children.
    from shapely.geometry import Polygon as ShPoly
    from shapely.ops import unary_union
    sample_r4 = h3.latlng_to_cell(45.65, 9.85, 4)
    parent_poly = ShPoly([(lng, lat) for lat, lng
                          in h3.cell_to_boundary(sample_r4)])
    children = h3.cell_to_children(sample_r4, 5)
    child_union = unary_union(
        [ShPoly([(lng, lat) for lat, lng in h3.cell_to_boundary(c)])
         for c in children]
    )
    sym = parent_poly.symmetric_difference(child_union).area
    print(
        f"  Misalignment probe (res-4 cell {sample_r4} vs "
        f"{len(list(children))} res-5 children):\n"
        f"    parent area = {parent_poly.area:.6f}\n"
        f"    children-union area = {child_union.area:.6f}\n"
        f"    symmetric diff = {sym:.6f} "
        f"({100 * sym / parent_poly.area:.1f}% of parent)",
        file=sys.stderr,
    )

    # Shared view bounds (Lombardia plus a small pad).
    minx, miny, maxx, maxy = lomb.bounds
    pad_x = (maxx - minx) * 0.04
    pad_y = (maxy - miny) * 0.04
    bounds = (minx - pad_x, miny - pad_y, maxx + pad_x, maxy + pad_y)
    mid_lat = (miny + maxy) / 2

    print("\nRendering figure…", file=sys.stderr)
    # 2-wide layout, target ~1400×760 px at dpi=140 → figsize=(10, 5.4).
    # Each panel ~700×760 — more room to see fine detail than the 3-panel
    # version had.
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.4), dpi=140)
    fig.patch.set_facecolor("#ffffff")

    panel_s2(axes[0], lomb, interior, boundary, bounds, mid_lat)
    panel_h3_overlay(axes[1], lomb, h3_r4, h3_r5, 4, 5, bounds, mid_lat)

    # S2 panel legend: INTERIOR / BOUNDARY counts.
    s2_legend = [
        mpatches.Patch(facecolor=INTERIOR_FILL, edgecolor=INTERIOR_STROKE,
                       label=f"INTERIOR ({len(interior)})"),
        mpatches.Patch(facecolor=BOUNDARY_FILL, edgecolor=BOUNDARY_STROKE,
                       label=f"BOUNDARY ({len(boundary)})"),
    ]
    axes[0].legend(handles=s2_legend, loc="lower left", framealpha=0.92,
                   fontsize=8, handlelength=1.2)

    # Overlay panel: name both grids so the reader knows which color is
    # which. Use larger swatches to match the bolder visual treatment.
    overlay_legend = [
        mpatches.Patch(facecolor=H3_COARSE_FILL, edgecolor=H3_COARSE_STROKE,
                       linewidth=2.2, label=f"res 4 ({len(h3_r4)})"),
        mpatches.Patch(facecolor="none", edgecolor=H3_FINE_STROKE,
                       linewidth=1.2, label=f"res 5 ({len(h3_r5)})"),
    ]
    axes[1].legend(handles=overlay_legend, loc="lower left", framealpha=0.92,
                   fontsize=8, handlelength=1.4)

    fig.tight_layout(pad=0.6, w_pad=0.8)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)

    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"\nWrote {OUT_PATH} ({size_kb:.1f} KB)", file=sys.stderr)


if __name__ == "__main__":
    main()
