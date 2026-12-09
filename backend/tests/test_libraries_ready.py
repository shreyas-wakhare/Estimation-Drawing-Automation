"""Fast smoke test verifying CAD vector, Shapely 2.0+, OpenCV, NumPy, and RapidOCR readiness."""

from __future__ import annotations

import math

import cv2
import ezdxf
import fitz
import numpy as np
import pytest
import shapely
from rapidocr_onnxruntime import RapidOCR
from shapely import snap
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union


def _extend_segment(seg: LineString, extension: float) -> LineString:
    """Extend both endpoints of a 2-point LineString along its unit direction vector."""
    (x1, y1), (x2, y2) = seg.coords[0], seg.coords[-1]
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    assert length > 0.0
    ux, uy = dx / length, dy / length
    return LineString(
        [
            (x1 - ux * extension, y1 - uy * extension),
            (x2 + ux * extension, y2 + uy * extension),
        ]
    )


def test_pymupdf_fitz_extracts_vector_line_segments() -> None:
    """Verify PyMuPDF (fitz) opens a PDF and extracts vector line segments via page.get_drawings()."""
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)

    corners = [(50, 60), (250, 60), (250, 180), (50, 180)]
    for i in range(4):
        p1 = fitz.Point(*corners[i])
        p2 = fitz.Point(*corners[(i + 1) % 4])
        page.draw_line(p1, p2, color=(0, 0, 0), width=1.5)

    pdf_bytes = doc.tobytes()
    doc.close()

    reopened = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        drawings = reopened[0].get_drawings()
    finally:
        reopened.close()

    line_items = [
        item
        for drawing in drawings
        for item in drawing.get("items", [])
        if item and item[0] == "l"
    ]
    assert len(line_items) == 4

    lengths = sorted(
        math.hypot(item[2].x - item[1].x, item[2].y - item[1].y) for item in line_items
    )
    assert lengths == pytest.approx([120.0, 120.0, 200.0, 200.0], abs=1e-2)


def test_shapely_2_bridges_rotated_dashed_rectangle_and_polygonizes() -> None:
    """Verify Shapely 2.0+ bridges gaps in 4 rotated dashed edges, polygonizes, checks containment & area."""
    major, minor = (int(part) for part in shapely.__version__.split(".")[:2])
    assert (major, minor) >= (2, 0), f"Expected shapely>=2.0.0, got {shapely.__version__}"

    cx, cy = 25.0, 15.0
    width, height = 10.0, 6.0
    angle_rad = math.radians(30.0)
    cos_a, sin_a = math.cos(angle_rad), math.sin(angle_rad)

    local_corners = [
        (-width / 2.0, -height / 2.0),
        (width / 2.0, -height / 2.0),
        (width / 2.0, height / 2.0),
        (-width / 2.0, height / 2.0),
    ]
    world_corners = [
        (cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a)
        for lx, ly in local_corners
    ]

    # Build 4 disconnected dashed line segments by trimming 0.15 units off each corner
    gap_trim = 0.15
    dashed_segments: list[LineString] = []
    for i in range(4):
        x1, y1 = world_corners[i]
        x2, y2 = world_corners[(i + 1) % 4]
        dx, dy = x2 - x1, y2 - y1
        edge_len = math.hypot(dx, dy)
        ux, uy = dx / edge_len, dy / edge_len
        dashed_segments.append(
            LineString(
                [
                    (x1 + ux * gap_trim, y1 + uy * gap_trim),
                    (x2 - ux * gap_trim, y2 - uy * gap_trim),
                ]
            )
        )

    # Confirm disconnected segments do not polygonize before gap-bridging
    assert list(polygonize(unary_union(dashed_segments))) == []

    # Extend segments slightly past dash gaps, snap tiny floating-point tolerances, and node via unary_union
    bridged = [_extend_segment(seg, extension=0.25) for seg in dashed_segments]
    snapped_union = unary_union(bridged)
    snapped_union = snap(snapped_union, snapped_union, tolerance=1e-6)
    polygons = list(polygonize(snapped_union))

    assert len(polygons) == 1
    rect_poly = polygons[0]
    assert isinstance(rect_poly, Polygon)

    center_pt = Point(cx, cy)
    assert rect_poly.contains(center_pt)
    assert center_pt.within(rect_poly)
    assert rect_poly.area == pytest.approx(width * height, rel=1e-3)

    # Verify nested polygon subtraction (difference)
    inner_pit = Polygon(
        [
            (cx - 1.0, cy - 1.0),
            (cx + 1.0, cy - 1.0),
            (cx + 1.0, cy + 1.0),
            (cx - 1.0, cy + 1.0),
        ]
    )
    net_poly = rect_poly.difference(inner_pit)
    assert net_poly.area == pytest.approx(width * height - 4.0, rel=1e-3)


def test_ezdxf_cv2_numpy_rapidocr_initialize_cleanly() -> None:
    """Verify ezdxf, OpenCV (cv2), NumPy, and RapidOCR import and initialize cleanly."""
    # ezdxf closed polyline check
    dxf_doc = ezdxf.new("R2018")
    msp = dxf_doc.modelspace()
    pline = msp.add_lwpolyline([(0, 0), (10, 0), (10, 5), (0, 5)], close=True)
    assert pline.is_closed is True
    assert len(list(msp.query("LWPOLYLINE"))) == 1

    # OpenCV + NumPy contour check
    canvas = np.zeros((100, 100), dtype=np.uint8)
    cv2.rectangle(canvas, (20, 20), (80, 70), 255, thickness=-1)
    contours, _ = cv2.findContours(canvas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    assert len(contours) == 1
    assert cv2.contourArea(contours[0]) == pytest.approx(60.0 * 50.0, rel=1e-2)

    # RapidOCR initialization check
    ocr = RapidOCR()
    assert callable(ocr)
