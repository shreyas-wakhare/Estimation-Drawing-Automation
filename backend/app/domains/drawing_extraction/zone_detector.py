"""Excavation Zone Polygon Detector & Geometric Nesting Engine.

Detects closed structural boundaries from vector PDFs (`pymupdf` `page.get_drawings()`)
with an OpenCV (`cv2.findContours`) fallback for raster/scanned PDFs, computes exact
Decimal polygon areas/perimeters, binds zones to extracted excavation callouts, and
performs parent-child containment subtraction so inner deeper zones (e.g., Lift Pit)
render above outer zones (`z_index`) and are subtracted from outer zone net areas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import cv2
import ezdxf
import numpy as np
import pymupdf
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon as ShapelyPolygon
from shapely.ops import unary_union

from app.domains.drawing_extraction.base import ExtractedCallout
from app.domains.drawing_extraction.callout_layout import compute_collision_free_labels
from app.domains.drawing_extraction.sheet_layout_isolator import map_point_to_crop_frame
from app.domains.level_verification.sorter import lookup_level_for_elevation
from app.schemas.canonical import NormalizedPoint, PixelPoint, PlotCropBox, PlotZone

TWO_DP = Decimal("0.01")
PDF_POINT_TO_METERS = Decimal("0.000352778")  # 1/72 inch * 0.0254 m/inch


def _q2(value: Decimal) -> Decimal:
    return value.quantize(TWO_DP, rounding=ROUND_HALF_UP)


@dataclass
class RawPolygonGeometry:
    """Intermediate closed polygon in normalized [0..1] page space."""

    polygon_id: str
    points: list[NormalizedPoint]
    centroid: NormalizedPoint
    normalized_area: float


def compute_polygon_centroid(points: list[NormalizedPoint]) -> NormalizedPoint:
    """Compute geometric centroid (fallback to vertex mean for tiny/collinear shapes)."""
    if not points:
        return NormalizedPoint(x=0.5, y=0.5)
    signed_area = 0.0
    cx = 0.0
    cy = 0.0
    n = len(points)
    for i in range(n):
        x0, y0 = points[i].x, points[i].y
        x1, y1 = points[(i + 1) % n].x, points[(i + 1) % n].y
        cross = x0 * y1 - x1 * y0
        signed_area += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross

    if abs(signed_area) < 1e-9:
        avg_x = sum(p.x for p in points) / n
        avg_y = sum(p.y for p in points) / n
        return NormalizedPoint(
            x=min(max(avg_x, 0.0), 1.0),
            y=min(max(avg_y, 0.0), 1.0),
        )

    factor = 1.0 / (3.0 * signed_area)
    return NormalizedPoint(
        x=min(max(cx * factor, 0.0), 1.0),
        y=min(max(cy * factor, 0.0), 1.0),
    )


def compute_polygon_area_and_perimeter_m(
    points: list[NormalizedPoint],
    page_width_m: Decimal,
    page_height_m: Decimal,
) -> tuple[Decimal, Decimal]:
    """Compute real-world polygon area (m²) and perimeter (m) via Decimal shoelace formula."""
    if len(points) < 3:
        return Decimal("0.00"), Decimal("0.00")

    coords = [
        (Decimal(str(pt.x)) * page_width_m, Decimal(str(pt.y)) * page_height_m)
        for pt in points
    ]
    n = len(coords)
    shoelace_sum = Decimal("0")
    perimeter = Decimal("0")

    for i in range(n):
        x0, y0 = coords[i]
        x1, y1 = coords[(i + 1) % n]
        shoelace_sum += x0 * y1 - x1 * y0
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        perimeter += Decimal(str(math.hypot(dx, dy)))

    area = abs(shoelace_sum) / Decimal("2")
    return _q2(area), _q2(perimeter)


def point_in_polygon(point: NormalizedPoint, polygon: list[NormalizedPoint]) -> bool:
    """Ray-casting point-in-polygon containment test (boundary-inclusive)."""
    n = len(polygon)
    if n < 3:
        return False
    x, y = point.x, point.y
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i].x, polygon[i].y
        xj, yj = polygon[j].x, polygon[j].y
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if (yj - yi) != 0.0 else 1e-12) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def _normalized_shoelace_area(points: list[NormalizedPoint]) -> float:
    n = len(points)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = points[i].x, points[i].y
        x1, y1 = points[(i + 1) % n].x, points[(i + 1) % n].y
        acc += x0 * y1 - x1 * y0
    return abs(acc) * 0.5


def _compute_polygon_iou(
    pts_a: list[NormalizedPoint],
    pts_b: list[NormalizedPoint],
) -> float:
    """Compute exact Polygon Intersection-over-Union (IoU) via Shapely."""
    try:
        poly_a = ShapelyPolygon([(p.x, p.y) for p in pts_a])
        poly_b = ShapelyPolygon([(p.x, p.y) for p in pts_b])
        if not poly_a.is_valid:
            poly_a = poly_a.buffer(0)
        if not poly_b.is_valid:
            poly_b = poly_b.buffer(0)
        if poly_a.is_empty or poly_b.is_empty:
            return 0.0
        inter = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
        return float(inter / union) if union > 1e-9 else 0.0
    except Exception:  # noqa: BLE001
        return 0.0


def _is_ground_anchor_sliver(points: list[NormalizedPoint], area: float) -> bool:
    """Reject thin elongated exterior tie-back/ground-anchor strokes & dimension slivers."""
    if len(points) < 3 or area <= 1e-6:
        return True
    if area >= 0.05:
        return False
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    bw = max(xs) - min(xs)
    bh = max(ys) - min(ys)
    if bw <= 1e-6 or bh <= 1e-6:
        return True
    aspect = max(bw / bh, bh / bw)
    fill_ratio = area / max(bw * bh, 1e-9)
    return aspect > 10.0 or fill_ratio < 0.14


def clip_polygon_to_boundary(
    points: list[NormalizedPoint],
    boundary_points: list[NormalizedPoint],
) -> list[NormalizedPoint]:
    """Intersect a zone polygon with the primary closed shoring plot boundary via Shapely.

    Ensures exterior shoring tie-back / ground-anchor protrusions are stripped so translucent
    color fills stay strictly inside the structural excavation footprint.
    """
    if len(points) < 3 or len(boundary_points) < 3:
        return points
    try:
        poly = ShapelyPolygon([(p.x, p.y) for p in points])
        boundary = ShapelyPolygon([(p.x, p.y) for p in boundary_points])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not boundary.is_valid:
            boundary = boundary.buffer(0)
        if poly.is_empty or boundary.is_empty:
            return points

        clipped = poly.intersection(boundary)
        if clipped.is_empty:
            return []

        target_poly: ShapelyPolygon | None = None
        if isinstance(clipped, ShapelyPolygon):
            target_poly = clipped
        elif isinstance(clipped, MultiPolygon):
            target_poly = max(clipped.geoms, key=lambda g: g.area, default=None)
        elif isinstance(clipped, GeometryCollection):
            polys = [g for g in clipped.geoms if isinstance(g, ShapelyPolygon)]
            target_poly = max(polys, key=lambda g: g.area, default=None)

        if target_poly is None or target_poly.area < 1e-6:
            return []

        coords = list(target_poly.exterior.coords)
        if len(coords) >= 2 and coords[0] == coords[-1]:
            coords = coords[:-1]
        if len(coords) < 3:
            return []

        return [
            NormalizedPoint(
                x=round(min(max(float(cx), 0.0), 1.0), 6),
                y=round(min(max(float(cy), 0.0), 1.0), 6),
            )
            for cx, cy in coords
        ]
    except Exception:  # noqa: BLE001
        return points


def detect_primary_plot_boundary(
    raw_polygons: list[RawPolygonGeometry],
    callouts: list[ExtractedCallout],
) -> RawPolygonGeometry | None:
    """Identify the primary closed structural shoring boundary for anchor-exclusion clipping.

    Returns the largest compact closed polygon (`area >= 0.08`) that encloses at least one
    interior zone polygon or strictly encloses >55% of callout anchors—avoiding false clipping
    on drawings with two equal disjoint side-by-side zones and no outer perimeter.
    """
    candidates = [p for p in raw_polygons if p.normalized_area >= 0.08 and len(p.points) >= 3]
    if not candidates:
        return None

    candidates.sort(key=lambda p: p.normalized_area, reverse=True)
    anchored_callouts = [c for c in callouts if c.anchor is not None]

    for cand in candidates:
        try:
            sh_cand = ShapelyPolygon([(p.x, p.y) for p in cand.points])
            if not sh_cand.is_valid:
                sh_cand = sh_cand.buffer(0)
            hull_area = max(sh_cand.convex_hull.area, 1e-9)
            solidity = sh_cand.area / hull_area
            if solidity < 0.65:
                continue
        except Exception:  # noqa: BLE001
            continue

        encloses_other = any(
            other.polygon_id != cand.polygon_id
            and other.normalized_area < cand.normalized_area * 0.96
            and point_in_polygon(other.centroid, cand.points)
            for other in raw_polygons
        )
        if encloses_other:
            return cand

        if anchored_callouts:
            inside_cnt = sum(
                1 for c in anchored_callouts if c.anchor and point_in_polygon(c.anchor, cand.points)
            )
            if inside_cnt / len(anchored_callouts) > 0.55:
                return cand

    return None


def _compute_polygon_overlap_ratio(
    pts_a: list[NormalizedPoint],
    pts_b: list[NormalizedPoint],
) -> float:
    """Return fraction of polygon A's area that lies inside polygon B (`inter / area_a`)."""
    try:
        pa = ShapelyPolygon([(p.x, p.y) for p in pts_a])
        pb = ShapelyPolygon([(p.x, p.y) for p in pts_b])
        if not pa.is_valid:
            pa = pa.buffer(0)
        if not pb.is_valid:
            pb = pb.buffer(0)
        if pa.is_empty or pb.is_empty or pa.area <= 1e-9:
            return 0.0
        return float(pa.intersection(pb).area / pa.area)
    except Exception:  # noqa: BLE001
        return 0.0


def _deduplicate_raw_polygons(polygons: list[RawPolygonGeometry]) -> list[RawPolygonGeometry]:
    """Remove duplicate/overlapping polygons (`IoU > 0.85`), double-stroked borders, and anchor slivers."""
    filtered = [p for p in polygons if not _is_ground_anchor_sliver(p.points, p.normalized_area)]
    ordered = sorted(filtered, key=lambda p: (len(p.points), -p.normalized_area))
    unique: list[RawPolygonGeometry] = []
    for poly in ordered:
        is_dup = False
        for existing in unique:
            dist = math.hypot(
                poly.centroid.x - existing.centroid.x,
                poly.centroid.y - existing.centroid.y,
            )
            area_diff = abs(poly.normalized_area - existing.normalized_area)
            if dist < 0.015 and area_diff <= max(existing.normalized_area, 1e-6) * 0.08:
                is_dup = True
                break
            if _compute_polygon_iou(poly.points, existing.points) > 0.85:
                is_dup = True
                break
        if not is_dup:
            unique.append(poly)
    return unique


def _extract_vector_polygons_from_pdf(pdf_path: Path) -> tuple[list[RawPolygonGeometry], float, float]:
    """Extract closed structural polygons from PyMuPDF vector paths on page 0."""
    polygons: list[RawPolygonGeometry] = []
    with pymupdf.open(pdf_path) as doc:
        if len(doc) == 0:
            return [], 842.0, 595.0
        page = doc[0]
        width = max(float(page.rect.width), 1.0)
        height = max(float(page.rect.height), 1.0)
        drawings = page.get_drawings()

        for drawing in drawings:
            items = drawing.get("items") or []
            if not items:
                continue

            # Case 1: Single vector rectangle item
            if len(items) == 1 and items[0][0] == "re":
                rect = items[0][1]
                pts = [
                    NormalizedPoint(x=min(max(rect.x0 / width, 0.0), 1.0), y=min(max(rect.y0 / height, 0.0), 1.0)),
                    NormalizedPoint(x=min(max(rect.x1 / width, 0.0), 1.0), y=min(max(rect.y0 / height, 0.0), 1.0)),
                    NormalizedPoint(x=min(max(rect.x1 / width, 0.0), 1.0), y=min(max(rect.y1 / height, 0.0), 1.0)),
                    NormalizedPoint(x=min(max(rect.x0 / width, 0.0), 1.0), y=min(max(rect.y1 / height, 0.0), 1.0)),
                ]
                area = _normalized_shoelace_area(pts)
                if 0.010 <= area <= 0.92:
                    polygons.append(
                        RawPolygonGeometry(
                            polygon_id=f"vec-{len(polygons) + 1}",
                            points=pts,
                            centroid=compute_polygon_centroid(pts),
                            normalized_area=area,
                        )
                    )
                continue

            # Case 2: Multi-segment closed vector polygon path
            vertex_list: list[tuple[float, float]] = []
            for item in items:
                kind = item[0]
                if kind == "l":
                    p1, p2 = item[1], item[2]
                    if not vertex_list:
                        vertex_list.append((float(p1.x), float(p1.y)))
                    vertex_list.append((float(p2.x), float(p2.y)))
                elif kind == "re":
                    rect = item[1]
                    pts = [
                        NormalizedPoint(x=min(max(rect.x0 / width, 0.0), 1.0), y=min(max(rect.y0 / height, 0.0), 1.0)),
                        NormalizedPoint(x=min(max(rect.x1 / width, 0.0), 1.0), y=min(max(rect.y0 / height, 0.0), 1.0)),
                        NormalizedPoint(x=min(max(rect.x1 / width, 0.0), 1.0), y=min(max(rect.y1 / height, 0.0), 1.0)),
                        NormalizedPoint(x=min(max(rect.x0 / width, 0.0), 1.0), y=min(max(rect.y1 / height, 0.0), 1.0)),
                    ]
                    area = _normalized_shoelace_area(pts)
                    if 0.002 <= area <= 0.88:
                        polygons.append(
                            RawPolygonGeometry(
                                polygon_id=f"vec-{len(polygons) + 1}",
                                points=pts,
                                centroid=compute_polygon_centroid(pts),
                                normalized_area=area,
                            )
                        )

            if len(vertex_list) >= 3:
                is_closed = bool(drawing.get("closePath")) or (
                    math.hypot(
                        vertex_list[0][0] - vertex_list[-1][0],
                        vertex_list[0][1] - vertex_list[-1][1],
                    )
                    <= max(width, height) * 0.015
                )
                if is_closed:
                    if vertex_list[0] == vertex_list[-1] and len(vertex_list) > 3:
                        vertex_list = vertex_list[:-1]
                    if len(vertex_list) >= 3:
                        pts = [
                            NormalizedPoint(
                                x=min(max(vx / width, 0.0), 1.0),
                                y=min(max(vy / height, 0.0), 1.0),
                            )
                            for vx, vy in vertex_list
                        ]
                        area = _normalized_shoelace_area(pts)
                        if 0.002 <= area <= 0.88:
                            polygons.append(
                                RawPolygonGeometry(
                                    polygon_id=f"vec-{len(polygons) + 1}",
                                    points=pts,
                                    centroid=compute_polygon_centroid(pts),
                                    normalized_area=area,
                                )
                            )

    return _deduplicate_raw_polygons(polygons), width, height


def _extract_raster_polygons_opencv(plot_image_path: Path) -> list[RawPolygonGeometry]:
    """OpenCV contour detection fallback for scanned/raster PDF plots."""
    if not plot_image_path.exists():
        return []

    image = cv2.imread(str(plot_image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return []

    img_h, img_w = image.shape[:2]
    total_px_area = float(img_w * img_h)
    blurred = cv2.GaussianBlur(image, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = np.ones((3, 3), np.uint8)
    closed_edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed_edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[RawPolygonGeometry] = []
    for contour in contours:
        px_area = cv2.contourArea(contour)
        rel_area = px_area / max(total_px_area, 1.0)
        if not (0.010 <= rel_area <= 0.92):
            continue
        # Strip thin protruding exterior ground-anchor whiskers via filled-mask morphological opening
        x, y, w, h = cv2.boundingRect(contour)
        if w > 12 and h > 12:
            mask = np.zeros((h + 4, w + 4), dtype=np.uint8)
            shifted = contour - np.array([[[x - 2, y - 2]]])
            cv2.drawContours(mask, [shifted], -1, 255, thickness=cv2.FILLED)
            open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
            cleaned_contours, _ = cv2.findContours(
                cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if cleaned_contours:
                largest_clean = max(cleaned_contours, key=cv2.contourArea)
                if cv2.contourArea(largest_clean) >= px_area * 0.45:
                    contour = largest_clean + np.array([[[x - 2, y - 2]]])
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.015 * peri, True)
        if len(approx) < 3:
            continue
        pts = [
            NormalizedPoint(
                x=min(max(float(pt[0][0]) / img_w, 0.0), 1.0),
                y=min(max(float(pt[0][1]) / img_h, 0.0), 1.0),
            )
            for pt in approx
        ]
        area = _normalized_shoelace_area(pts)
        if 0.002 <= area <= 0.88:
            polygons.append(
                RawPolygonGeometry(
                    polygon_id=f"cv-{len(polygons) + 1}",
                    points=pts,
                    centroid=compute_polygon_centroid(pts),
                    normalized_area=area,
                )
            )

    return _deduplicate_raw_polygons(polygons)


def resolve_polygon_nesting_and_net_areas(zones: list[PlotZone]) -> list[PlotZone]:
    """Resolve polygon containment, subtract inner zone areas from parents, and assign z-index.

    Engineering Rules:
    1. If Zone A lies geometrically inside Zone B (`raw_area_A < raw_area_B` and A's
       centroid & majority of vertices are inside B), B encloses A.
    2. Zone A's direct parent is the smallest enclosing polygon B.
    3. A parent's net area equals `raw_area_sqm - sum(direct_children.raw_area_sqm)`,
       clamped at `0.00 m²`, preventing double-counting in BOQ totals.
    4. `z_index` is ordered so deeper inner zones always render on top of outer zones.
    """
    if not zones:
        return []

    zone_by_id = {z.zone_id: z for z in zones}
    direct_parent: dict[str, str | None] = {z.zone_id: None for z in zones}

    # Build valid Shapely geometries once for exact geometric containment & difference
    shapely_by_id: dict[str, ShapelyPolygon | None] = {}
    for z in zones:
        poly: ShapelyPolygon | None = None
        if len(z.points) >= 3:
            try:
                p = ShapelyPolygon([(pt.x, pt.y) for pt in z.points])
                if not p.is_valid:
                    p = p.buffer(0)
                if isinstance(p, MultiPolygon):
                    p = max(p.geoms, key=lambda g: g.area, default=None)
                if isinstance(p, ShapelyPolygon) and not p.is_empty and p.area > 1e-9:
                    poly = p
            except Exception:  # noqa: BLE001
                poly = None
        shapely_by_id[z.zone_id] = poly

    for child in zones:
        child_poly = shapely_by_id[child.zone_id]
        child_centroid = compute_polygon_centroid(child.points)
        enclosing_candidates: list[PlotZone] = []
        for candidate in zones:
            if candidate.zone_id == child.zone_id:
                continue
            if candidate.raw_area_sqm <= child.raw_area_sqm:
                continue

            cand_poly = shapely_by_id[candidate.zone_id]
            if child_poly is not None and cand_poly is not None:
                if cand_poly.area <= child_poly.area * 1.02:
                    continue
                try:
                    overlap_ratio = (
                        cand_poly.buffer(1e-4).intersection(child_poly).area
                        / max(child_poly.area, 1e-9)
                    )
                except Exception:  # noqa: BLE001
                    overlap_ratio = 0.0
                if overlap_ratio >= 0.85:
                    enclosing_candidates.append(candidate)
            else:
                if not point_in_polygon(child_centroid, candidate.points):
                    continue
                inside_vertices = sum(
                    1 for pt in child.points if point_in_polygon(pt, candidate.points)
                )
                if inside_vertices >= max(1, (len(child.points) + 1) // 2):
                    enclosing_candidates.append(candidate)

        if enclosing_candidates:
            # Smallest enclosing polygon is the immediate parent
            parent = min(enclosing_candidates, key=lambda item: item.raw_area_sqm)
            direct_parent[child.zone_id] = parent.zone_id

    # Compute nesting depth for every zone
    nesting_depth_map: dict[str, int] = {}
    for zone in zones:
        depth = 0
        cursor = direct_parent[zone.zone_id]
        visited: set[str] = {zone.zone_id}
        while cursor is not None and cursor not in visited:
            visited.add(cursor)
            depth += 1
            cursor = direct_parent.get(cursor)
        nesting_depth_map[zone.zone_id] = depth

    # Group direct children per parent to subtract nested geometry cleanly via outer.difference(inner)
    direct_children: dict[str, list[PlotZone]] = {z.zone_id: [] for z in zones}
    for child_id, parent_id in direct_parent.items():
        if parent_id is not None:
            direct_children[parent_id].append(zone_by_id[child_id])

    # Sort for deterministic z_index: shallowest nesting first, then shallowest elevation
    ordered_for_z = sorted(
        zones,
        key=lambda z: (
            nesting_depth_map[z.zone_id],
            -z.excavation_level_dmd,  # Deeper (more negative DMD) gets higher z_index
            -z.raw_area_sqm,
        ),
    )
    z_index_map = {z.zone_id: idx for idx, z in enumerate(ordered_for_z)}

    updated: list[PlotZone] = []
    for zone in zones:
        children = direct_children[zone.zone_id]
        if not children:
            net_area = zone.raw_area_sqm
        else:
            parent_poly = shapely_by_id[zone.zone_id]
            child_polys = [
                shapely_by_id[c.zone_id]
                for c in children
                if shapely_by_id[c.zone_id] is not None
            ]
            if parent_poly is not None and len(child_polys) == len(children):
                try:
                    children_union = unary_union(child_polys)
                    sum_child_norm_area = sum(p.area for p in child_polys)
                    inter_area = parent_poly.intersection(children_union).area
                    # Exact Decimal subtraction when children are disjoint & fully inside parent
                    if (
                        sum_child_norm_area > 1e-9
                        and children_union.area / sum_child_norm_area >= 0.99
                        and inter_area / max(children_union.area, 1e-9) >= 0.99
                    ):
                        children_area_sum = sum(
                            (child.raw_area_sqm for child in children),
                            Decimal("0.00"),
                        )
                        net_area = _q2(max(Decimal("0.00"), zone.raw_area_sqm - children_area_sum))
                    else:
                        net_geom = parent_poly.difference(children_union)
                        net_fraction = max(
                            0.0, min(1.0, float(net_geom.area) / max(parent_poly.area, 1e-9))
                        )
                        net_area = _q2(zone.raw_area_sqm * Decimal(str(net_fraction)))
                except Exception:  # noqa: BLE001
                    children_area_sum = sum(
                        (child.raw_area_sqm for child in children),
                        Decimal("0.00"),
                    )
                    net_area = _q2(max(Decimal("0.00"), zone.raw_area_sqm - children_area_sum))
            else:
                children_area_sum = sum(
                    (child.raw_area_sqm for child in children),
                    Decimal("0.00"),
                )
                net_area = _q2(max(Decimal("0.00"), zone.raw_area_sqm - children_area_sum))
        updated.append(
            zone.model_copy(
                update={
                    "area_sqm": net_area,
                    "parent_zone_id": direct_parent[zone.zone_id],
                    "nesting_depth": nesting_depth_map[zone.zone_id],
                    "z_index": z_index_map[zone.zone_id],
                }
            )
        )

    return sorted(updated, key=lambda z: z.z_index)


def _extract_dxf_polygons_ezdxf(dxf_path: Path) -> tuple[list[RawPolygonGeometry], Decimal, Decimal]:
    """Extract closed LWPOLYLINE/POLYLINE polygons in exact 1:1 WCS space via `ezdxf`."""
    try:
        doc = ezdxf.readfile(str(dxf_path))
    except Exception:  # noqa: BLE001
        return [], Decimal("30.00"), Decimal("21.00")

    msp = doc.modelspace()
    closed_loops: list[list[tuple[float, float]]] = []
    all_pts: list[tuple[float, float]] = []

    for entity in msp:
        kind = entity.dxftype()
        if kind == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            all_pts.extend(pts)
            if len(pts) >= 3 and (
                entity.closed or math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-3
            ):
                if pts[0] == pts[-1] and len(pts) > 3:
                    pts = pts[:-1]
                closed_loops.append(pts)
        elif kind == "LINE":
            all_pts.append((float(entity.dxf.start.x), float(entity.dxf.start.y)))
            all_pts.append((float(entity.dxf.end.x), float(entity.dxf.end.y)))

    if not closed_loops or not all_pts:
        return [], Decimal("30.00"), Decimal("21.00")

    min_x = min(p[0] for p in all_pts)
    max_x = max(p[0] for p in all_pts)
    min_y = min(p[1] for p in all_pts)
    max_y = max(p[1] for p in all_pts)
    span_x = max(max_x - min_x, 1e-6)
    span_y = max(max_y - min_y, 1e-6)

    # Convert INSUNITS to meters (4 = mm, 5 = cm, 6 = m; default assume meters if unspecified)
    insunits = int(doc.header.get("$INSUNITS", 6) or 6)
    unit_to_m = Decimal("0.001") if insunits == 4 else Decimal("0.01") if insunits == 5 else Decimal("1.0")
    width_m = _q2(max(Decimal(str(span_x)) * unit_to_m, Decimal("1.00")))
    height_m = _q2(max(Decimal(str(span_y)) * unit_to_m, Decimal("1.00")))

    polygons: list[RawPolygonGeometry] = []
    for loop in closed_loops:
        norm_pts = [
            NormalizedPoint(
                x=min(max((vx - min_x) / span_x, 0.0), 1.0),
                y=min(max(1.0 - (vy - min_y) / span_y, 0.0), 1.0),
            )
            for vx, vy in loop
        ]
        area = _normalized_shoelace_area(norm_pts)
        if 0.010 <= area <= 1.001:
            polygons.append(
                RawPolygonGeometry(
                    polygon_id=f"dxf-{len(polygons) + 1}",
                    points=norm_pts,
                    centroid=compute_polygon_centroid(norm_pts),
                    normalized_area=area,
                )
            )
    return _deduplicate_raw_polygons(polygons), width_m, height_m


def _remap_polygons_to_crop(
    polygons: list[RawPolygonGeometry],
    crop: PlotCropBox | None,
) -> list[RawPolygonGeometry]:
    """Filter polygons to the active `plot_crop_box` and remap vertices 1:1 into cropped [0..1]."""
    if crop is None or (
        crop.x_min <= 0.001
        and crop.y_min <= 0.001
        and crop.x_max >= 0.999
        and crop.y_max >= 0.999
    ):
        return polygons

    remapped: list[RawPolygonGeometry] = []
    for poly in polygons:
        if map_point_to_crop_frame(poly.centroid, crop) is None:
            continue
        crop_span_x = max(crop.x_max - crop.x_min, 1e-6)
        crop_span_y = max(crop.y_max - crop.y_min, 1e-6)
        new_pts = [
            NormalizedPoint(
                x=min(max((pt.x - crop.x_min) / crop_span_x, 0.0), 1.0),
                y=min(max((pt.y - crop.y_min) / crop_span_y, 0.0), 1.0),
            )
            for pt in poly.points
        ]
        area = _normalized_shoelace_area(new_pts)
        if 0.002 <= area <= 1.001:
            remapped.append(
                RawPolygonGeometry(
                    polygon_id=poly.polygon_id,
                    points=new_pts,
                    centroid=compute_polygon_centroid(new_pts),
                    normalized_area=area,
                )
            )
    return remapped


def detect_and_bind_zones(
    primary_drawing_path: Path | None,
    plot_image_path: Path | None,
    plot_width_px: int,
    plot_height_px: int,
    drawing_scale: int,
    callouts: list[ExtractedCallout],
    level_lookup: dict[Decimal, tuple[str, str]],
    crop_box: PlotCropBox | None = None,
    target_plot_area_sqm: Decimal | None = None,
) -> list[PlotZone]:
    """Detect plot polygons, clip exterior ground anchors, scale to real area, and bind levels."""
    raw_polygons: list[RawPolygonGeometry] = []
    page_w_pt = 842.0
    page_h_pt = 595.0
    dxf_dims_m: tuple[Decimal, Decimal] | None = None
    used_vector_source = False

    if primary_drawing_path and primary_drawing_path.exists():
        ext = primary_drawing_path.suffix.lower()
        if ext == ".pdf":
            raw_polygons, page_w_pt, page_h_pt = _extract_vector_polygons_from_pdf(
                primary_drawing_path
            )
            used_vector_source = True
        elif ext == ".dxf":
            raw_polygons, dw_m, dh_m = _extract_dxf_polygons_ezdxf(primary_drawing_path)
            if raw_polygons:
                dxf_dims_m = (dw_m, dh_m)
                used_vector_source = True

    if used_vector_source and raw_polygons:
        raw_polygons = _remap_polygons_to_crop(raw_polygons, crop_box)

    if not raw_polygons and plot_image_path and plot_image_path.exists():
        # Skip OpenCV contour tracing on synthetic DWG fallback status sheets
        if not (primary_drawing_path and primary_drawing_path.suffix.lower() == ".dwg"):
            raw_polygons = _extract_raster_polygons_opencv(plot_image_path)

    primary_boundary = detect_primary_plot_boundary(raw_polygons, callouts)

    active_crop = crop_box or PlotCropBox()
    crop_w_ratio = Decimal(str(max(active_crop.x_max - active_crop.x_min, 0.02)))
    crop_h_ratio = Decimal(str(max(active_crop.y_max - active_crop.y_min, 0.02)))

    if dxf_dims_m is not None:
        page_width_m = dxf_dims_m[0] * crop_w_ratio
        page_height_m = dxf_dims_m[1] * crop_h_ratio
    else:
        full_width_m = Decimal(str(page_w_pt)) * PDF_POINT_TO_METERS * Decimal(str(drawing_scale))
        full_height_m = Decimal(str(page_h_pt)) * PDF_POINT_TO_METERS * Decimal(str(drawing_scale))
        page_width_m = full_width_m * crop_w_ratio
        page_height_m = full_height_m * crop_h_ratio

    # Calibrate viewport meters against engineer-supplied Stage 1A Plot Area (m²) when provided
    if target_plot_area_sqm is not None and target_plot_area_sqm > Decimal("0"):
        ref_norm_area = (
            primary_boundary.normalized_area
            if primary_boundary is not None
            else (max((p.normalized_area for p in raw_polygons), default=0.55))
        )
        raw_footprint_sqm = max(ref_norm_area * float(page_width_m * page_height_m), 1e-6)
        linear_scale = Decimal(str(math.sqrt(float(target_plot_area_sqm) / raw_footprint_sqm)))
        page_width_m = page_width_m * linear_scale
        page_height_m = page_height_m * linear_scale

    valid_callouts = [c for c in callouts if c.excavation_level_dmd is not None]
    if not valid_callouts:
        return []

    bound_zones: list[PlotZone] = []
    used_polygon_ids: set[str] = set()

    for idx, callout in enumerate(valid_callouts, start=1):
        assert callout.excavation_level_dmd is not None
        level_entry = lookup_level_for_elevation(callout.excavation_level_dmd, level_lookup)
        if level_entry is None:
            continue
        level_id, color_hex = level_entry
        chosen: RawPolygonGeometry | None = None

        if raw_polygons and callout.anchor is not None:
            # Prefer smallest polygon enclosing the callout anchor point
            enclosing = [
                poly
                for poly in raw_polygons
                if poly.polygon_id not in used_polygon_ids
                and point_in_polygon(callout.anchor, poly.points)
            ]
            if enclosing:
                chosen = min(enclosing, key=lambda p: p.normalized_area)
            else:
                # Nearest unused polygon centroid within 22% page distance (leader-line callout)
                unused = [p for p in raw_polygons if p.polygon_id not in used_polygon_ids]
                if unused:
                    nearest = min(
                        unused,
                        key=lambda p: math.hypot(
                            p.centroid.x - callout.anchor.x,
                            p.centroid.y - callout.anchor.y,
                        ),
                    )
                    if (
                        math.hypot(
                            nearest.centroid.x - callout.anchor.x,
                            nearest.centroid.y - callout.anchor.y,
                        )
                        <= 0.22
                    ):
                        chosen = nearest
        elif raw_polygons and callout.anchor is None:
            unused = [p for p in raw_polygons if p.polygon_id not in used_polygon_ids]
            if unused:
                chosen = max(unused, key=lambda p: p.normalized_area)

        if chosen is not None:
            used_polygon_ids.add(chosen.polygon_id)
            points = chosen.points
            anchor = chosen.centroid
        else:
            # If drawing had text callout without an enclosing vector/raster boundary,
            # attach a clean synthetic zone footprint centered on the callout anchor
            cx = callout.anchor.x if callout.anchor else min(0.2 + 0.14 * (idx - 1), 0.8)
            cy = callout.anchor.y if callout.anchor else 0.5
            half_w, half_h = 0.06, 0.05
            x0, x1 = max(0.02, cx - half_w), min(0.98, cx + half_w)
            y0, y1 = max(0.02, cy - half_h), min(0.98, cy + half_h)
            points = [
                NormalizedPoint(x=x0, y=y0),
                NormalizedPoint(x=x1, y=y0),
                NormalizedPoint(x=x1, y=y1),
                NormalizedPoint(x=x0, y=y1),
            ]
            anchor = compute_polygon_centroid(points)

        # Clip every overlapping zone polygon strictly inside the primary structural shoring boundary
        # so protruding exterior tie-back / ground-anchor regions are never painted
        if primary_boundary is not None and (
            chosen is None or chosen.polygon_id != primary_boundary.polygon_id
        ):
            overlap_ratio = _compute_polygon_overlap_ratio(points, primary_boundary.points)
            if overlap_ratio >= 0.20 or point_in_polygon(anchor, primary_boundary.points):
                clipped_pts = clip_polygon_to_boundary(points, primary_boundary.points)
                if len(clipped_pts) >= 3:
                    points = clipped_pts
                    anchor = compute_polygon_centroid(points)

        raw_area_sqm, perimeter_m = compute_polygon_area_and_perimeter_m(
            points=points,
            page_width_m=page_width_m,
            page_height_m=page_height_m,
        )
        pixel_points = [
            PixelPoint(
                x=round(pt.x * max(plot_width_px, 1), 2),
                y=round(pt.y * max(plot_height_px, 1), 2),
            )
            for pt in points
        ]

        bound_zones.append(
            PlotZone(
                zone_id=f"Z-{idx:02d}",
                level_id=level_id,
                source_tag=callout.source_tag,
                excavation_level_dmd=callout.excavation_level_dmd,
                raw_elevation_m=(
                    callout.raw_elevation_m
                    if callout.raw_elevation_m is not None
                    else callout.excavation_level_dmd
                ),
                datum_offset_m=callout.datum_offset_m,
                detection_source=callout.detection_source,
                x_ratio=round(callout.anchor.x, 4) if callout.anchor else round(anchor.x, 4),
                y_ratio=round(callout.anchor.y, 4) if callout.anchor else round(anchor.y, 4),
                color_hex=color_hex,
                points=points,
                pixel_points=pixel_points,
                label_anchor=anchor,
                raw_area_sqm=raw_area_sqm,
                area_sqm=raw_area_sqm,
                perimeter_m=perimeter_m,
                parent_zone_id=None,
                nesting_depth=0,
                z_index=idx - 1,
            )
        )

    resolved = resolve_polygon_nesting_and_net_areas(bound_zones)
    return compute_collision_free_labels(resolved, force_recompute=False)
