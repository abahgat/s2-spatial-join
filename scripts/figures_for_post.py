"""Generate pedagogical figures for the hospital-access post.

Outputs PNGs to data/processed/figures/, then copies them into the
abahgat.com post directory.

Figures produced:
  1. country_cell_union.png      — Italy's S2 cell-union with INTERIOR /
                                   BOUNDARY tagged different colors. Makes the
                                   "Mapping every POI to every admin level"
                                   step concrete.
  2. radius_bands.png            — Five concentric radius-band cell-unions
                                   around one hospital, in distinct colors.
                                   Mirrors the country figure visually to drive
                                   the "distance is just another kind of
                                   hierarchy" claim.
  3. hilbert_range.png           — Small diagram showing how a single cell's
                                   [range_min, range_max] brackets a contiguous
                                   run of leaf cell IDs along the Hilbert curve.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import duckdb
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import s2sphere
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
from shapely import wkb

from geo.s2_covering import cover_polygon

OUT_DIR = Path("data/processed/figures")
POST_DIR = Path(
    "/home/alex/projects/abahgat.com/src/content/post/"
    "2026-05-10-where-is-your-nearest-hospital"
)

INTERIOR_FILL = "#7bbf91"
INTERIOR_STROKE = "#1f5b3a"
BOUNDARY_FILL = "#f4b95e"
BOUNDARY_STROKE = "#a26314"
POLYGON_STROKE = "#1a1a1a"
HOSPITAL_COLOR = "#cf3b3b"


def s2cell_polygon(cell_id: int) -> list[tuple[float, float]]:
    """Return the cell's four corners as (lon, lat) in degrees."""
    cell = s2sphere.Cell(s2sphere.CellId(cell_id))
    out = []
    for i in range(4):
        v = cell.get_vertex(i)
        ll = s2sphere.LatLng.from_point(v)
        out.append((ll.lng().degrees, ll.lat().degrees))
    return out


def fig1_country_cell_union() -> None:
    """Italy's cell-union with INTERIOR/BOUNDARY tagged."""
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
    name, wkb_bytes = row
    geom = wkb.loads(bytes(wkb_bytes))
    print(f"  Italy polygon: {geom.geom_type}, {geom.area:.2f} deg²", file=sys.stderr)

    # Cover at a level that produces a visually readable set of cells.
    cells = cover_polygon(geom, min_level=4, max_level=7, max_cells=200)
    interior = [c for c in cells if c.tag.value == "INTERIOR"]
    boundary = [c for c in cells if c.tag.value == "BOUNDARY"]
    print(f"  → {len(interior)} INTERIOR + {len(boundary)} BOUNDARY cells",
          file=sys.stderr)

    fig, ax = plt.subplots(figsize=(8.5, 8.5), dpi=140)
    ax.set_facecolor("#fafaf7")

    # Country boundary first (faint outline so cells dominate)
    def draw_geom(g, **kw):
        if g.geom_type == "Polygon":
            x, y = g.exterior.xy
            ax.plot(x, y, **kw)
            for r in g.interiors:
                rx, ry = r.xy
                ax.plot(rx, ry, **kw)
        elif g.geom_type == "MultiPolygon":
            for p in g.geoms:
                draw_geom(p, **kw)
    draw_geom(geom, color=POLYGON_STROKE, lw=0.8, alpha=0.7)

    # Cell quads (BOUNDARY first so INTERIOR sits on top visually)
    def add_cells(cells, facecolor, edgecolor):
        patches = [Polygon(s2cell_polygon(c.cell_id), closed=True) for c in cells]
        pc = PatchCollection(patches, facecolor=facecolor, edgecolor=edgecolor,
                             linewidths=0.6, alpha=0.7)
        ax.add_collection(pc)

    add_cells(boundary, BOUNDARY_FILL, BOUNDARY_STROKE)
    add_cells(interior, INTERIOR_FILL, INTERIOR_STROKE)

    ax.set_xlim(5.5, 19.5)
    ax.set_ylim(35.5, 47.5)
    ax.set_aspect(1 / math.cos(math.radians(42)))  # crude equal-aspect at midlat
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(
        f"S2 cell-union for Italy ({len(interior) + len(boundary)} cells, "
        f"levels 4–7)\nINTERIOR cells skip polygon-contains; only BOUNDARY "
        f"cells need refinement",
        fontsize=10,
    )

    legend = [
        mpatches.Patch(facecolor=INTERIOR_FILL, edgecolor=INTERIOR_STROKE,
                       label=f"INTERIOR ({len(interior)})"),
        mpatches.Patch(facecolor=BOUNDARY_FILL, edgecolor=BOUNDARY_STROKE,
                       label=f"BOUNDARY ({len(boundary)})"),
    ]
    ax.legend(handles=legend, loc="upper right", framealpha=0.9, fontsize=10)

    out = OUT_DIR / "country_cell_union.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}", file=sys.stderr)


def fig2_radius_bands() -> None:
    """Concentric cell-unions at 1 / 5 / 15 / 30 / 100 km around one hospital."""
    EARTH_RADIUS_KM = 6371.0
    # Pick an isolated-ish but recognizable hospital location. Use Reykjavik
    # so the radius bands fan out into water (avoids overlap with other land).
    # Roughly downtown Reykjavik:
    lat, lon = 64.139, -21.913
    bands = [
        (1,   "#2e7d32", {"min_level":  9, "max_level": 14, "max_cells":  32}),
        (5,   "#9ccc65", {"min_level":  7, "max_level": 12, "max_cells":  40}),
        (15,  "#fdd835", {"min_level":  6, "max_level": 11, "max_cells":  48}),
        (30,  "#fb8c00", {"min_level":  5, "max_level": 10, "max_cells":  56}),
        (100, "#d84315", {"min_level":  4, "max_level":  9, "max_cells":  72}),
    ]

    fig, ax = plt.subplots(figsize=(9, 8.5), dpi=140)
    ax.set_facecolor("#e8eef4")

    # Build and plot each band from largest to smallest (so smallest is on top).
    legend = []
    for km, color, cfg in reversed(bands):
        angle = s2sphere.Angle.from_radians(km / EARTH_RADIUS_KM)
        center = s2sphere.LatLng.from_degrees(lat, lon).to_point()
        cap = s2sphere.Cap.from_axis_angle(center, angle)
        coverer = s2sphere.RegionCoverer()
        coverer.min_level = cfg["min_level"]
        coverer.max_level = cfg["max_level"]
        coverer.max_cells = cfg["max_cells"]
        cell_ids = coverer.get_covering(cap)
        patches = [Polygon(s2cell_polygon(cid.id()), closed=True) for cid in cell_ids]
        pc = PatchCollection(patches, facecolor=color, edgecolor="#222222",
                             linewidths=0.5, alpha=0.65)
        ax.add_collection(pc)
        legend.append(mpatches.Patch(facecolor=color, edgecolor="#222222",
                                     label=f"≤ {km} km ({len(cell_ids)} cells)"))

    # The hospital itself
    ax.plot(lon, lat, marker="P", color=HOSPITAL_COLOR, markersize=14,
            markeredgecolor="#1a1a1a", markeredgewidth=1, zorder=10,
            label="Hospital")

    # View window — a couple of degrees around the 100 km cap.
    pad = 1.6
    ax.set_xlim(lon - pad * 2.2, lon + pad * 2.2)
    ax.set_ylim(lat - pad, lat + pad)
    ax.set_aspect(1 / math.cos(math.radians(lat)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(
        "Radius-band cell-unions around one hospital (Reykjavik)\n"
        "Bigger radii merge into coarser parent cells — same hierarchy "
        "primitive as the country cell-union",
        fontsize=10,
    )
    ax.legend(handles=list(reversed(legend)), loc="upper right",
              framealpha=0.92, fontsize=9)

    out = OUT_DIR / "radius_bands.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}", file=sys.stderr)


def fig3_hilbert_range() -> None:
    """Show that an S2 cell's [range_min, range_max] is a contiguous run of
    leaf cell IDs along the Hilbert curve — the trick that turns
    point-in-polygon into an integer-interval check.

    Plot each level-L cell on one face at its true (i, j) grid position, then
    overlay the Hilbert curve by connecting cell centers in S2-ID order. The
    highlighted "parent" cell's range_min/range_max contains a contiguous
    Hilbert-curve segment, which visually IS a connected sub-region of the
    grid (the Hilbert curve's locality property).
    """
    LEVEL = 4         # 16 × 16 = 256 leaves per face — tractable
    face = 0
    parent_level = 2  # 4×4 children per face at parent_level=2; sub-square of 4×4 leaves

    n_per_side = 1 << LEVEL

    # Generate every level-LEVEL cell on `face`, in S2 (Hilbert) order, with
    # its (i, j) position on the face. s2sphere.CellId.from_face_ij takes
    # *leaf-level* (i, j); a level-L cell at face-grid position (gi, gj) is
    # the parent of leaf (gi << shift, gj << shift) where shift = 30 - L.
    SHIFT = 30 - LEVEL
    cells_in_order: list[tuple[s2sphere.CellId, int, int]] = []
    for gi in range(n_per_side):
        for gj in range(n_per_side):
            leaf = s2sphere.CellId.from_face_ij(face, gi << SHIFT, gj << SHIFT)
            cid = leaf.parent(LEVEL)
            cells_in_order.append((cid, gi, gj))
    # Sort by S2 cell id — this gives Hilbert order on the face.
    cells_in_order.sort(key=lambda t: t[0].id())

    # Pick a representative parent cell (level=parent_level) on this face,
    # take its leaf-descendant range, find which level-LEVEL cells fall in it.
    # Pick the parent whose Hilbert position is roughly central for visual interest.
    all_parents = sorted(
        {c.parent(parent_level) for c, _, _ in cells_in_order},
        key=lambda c: c.id(),
    )
    target_parent = all_parents[len(all_parents) // 2 + 1]
    range_min = target_parent.range_min().id()
    range_max = target_parent.range_max().id()

    fig, ax = plt.subplots(figsize=(9, 8), dpi=140)
    ax.set_facecolor("#fafaf7")

    # Squares at the true face-ij positions.
    HALF = 0.5
    for c, i, j in cells_in_order:
        in_range = range_min <= c.id() <= range_max
        ax.add_patch(
            plt.Rectangle(
                (i - HALF, j - HALF), 1, 1,
                facecolor="#d84315" if in_range else "#dde4ec",
                edgecolor="#888",
                linewidth=0.3,
            )
        )

    # Hilbert curve: connect (i, j) of cells in S2-ID order.
    xs = [t[1] for t in cells_in_order]
    ys = [t[2] for t in cells_in_order]
    ax.plot(xs, ys, color="#2554a0", linewidth=1.0, alpha=0.85)
    # Endpoint markers
    ax.plot(xs[0], ys[0], marker="o", color="#2554a0", markersize=6, zorder=5)
    ax.plot(xs[-1], ys[-1], marker="s", color="#2554a0", markersize=6, zorder=5)

    ax.set_xlim(-1, n_per_side)
    ax.set_ylim(-1, n_per_side)
    ax.set_aspect("equal")
    ax.axis("off")

    n_in_range = sum(1 for c, _, _ in cells_in_order
                     if range_min <= c.id() <= range_max)
    ax.set_title(
        f"S2 cells on one face at level {LEVEL} ({n_per_side}×{n_per_side}), "
        f"in Hilbert order\n"
        f"Red cells are the {n_in_range} leaf-cell descendants of a single "
        f"parent at level {parent_level}\n"
        f"— a contiguous integer interval "
        f"[range_min, range_max] that's also a connected square on the curve.",
        fontsize=10,
    )

    out = OUT_DIR / "hilbert_range.png"
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {out}", file=sys.stderr)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    POST_DIR.mkdir(parents=True, exist_ok=True)

    print("Figure 1: country cell-union", file=sys.stderr)
    fig1_country_cell_union()

    print("\nFigure 2: radius bands", file=sys.stderr)
    fig2_radius_bands()

    print("\nFigure 3: Hilbert range trick", file=sys.stderr)
    fig3_hilbert_range()

    print("\nCopying into post dir…", file=sys.stderr)
    for f in OUT_DIR.glob("*.png"):
        dst = POST_DIR / f.name
        shutil.copy(f, dst)
        print(f"  {dst}", file=sys.stderr)


if __name__ == "__main__":
    main()
