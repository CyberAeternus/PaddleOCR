"""Cell-level geometry for ocr-ir/1: polygons and table cells.

Pure python (no heavy deps).  Two responsibilities:

1. **Polygons**
   * ``polygon_from_quad``: normalise PaddleOCR-VL ``block_quad`` (4 corner
     points in page pixels) into ``[[x, y], ...]`` in [0, 1], preserving the
     original point order; returns ``None`` when fewer than 3 points or the
     polygon is degenerate.
   * ``rect_polygon_from_bbox``: the four corners of an axis-aligned cell box
     (the table cell detection model returns rectangles, not quads — we do
     not fabricate non-rectangular polygons).

2. **Table cells**
   ``build_table_cells`` turns the output of PaddleOCR's table recognition
   (detected cell boxes + OCR text boxes) into a logical grid
   (``row/col/row_span/col_span``), per-cell ``bbox``/``polygon``/``text``
   and a matching ``<table>`` HTML string generated from the very same grid,
   so cells and HTML are consistent by construction.
"""

from __future__ import annotations  # noqa: F401  (kept for py<3.10 compat)

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "cluster_positions",
    "polygon_from_quad",
    "rect_polygon_from_bbox",
    "build_table_cells",
    "normalize_angle",
    "skew_angle_from_quad",
    "inverse_rotate_point",
    "map_box_to_original",
    "map_point_to_original",
    "map_table_res_to_original",
    "build_rotated_table_cells",
    "text_quality",
    "choose_best_rotation",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _in_unit(v: float) -> bool:
    return 0.0 <= v <= 1.0


def _polygon_area2(points: Sequence[Sequence[float]]) -> float:
    """Twice the signed area (shoelace)."""
    area2 = 0.0
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    return area2


def polygon_from_quad(
    quad: Any,
    width: Optional[float],
    height: Optional[float],
    ndigits: int = 6,
) -> Optional[List[List[float]]]:
    """Normalise a raw quad/polygon ``[[x, y], ...]`` (page pixels) to [0,1].

    Point order is preserved.  Returns ``None`` if the input is missing,
    malformed, has < 3 points, has non-finite coordinates, or is degenerate
    (zero area) after normalisation.
    """
    if not quad or width is None or height is None:
        return None
    try:
        w = float(width)
        h = float(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0 or not isinstance(quad, (list, tuple)):
        return None
    pts: List[List[float]] = []
    for p in quad:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        try:
            x = float(p[0])
            y = float(p[1])
        except (TypeError, ValueError):
            return None
        if x != x or y != y:  # NaN
            return None
        pts.append([round(_clamp01(x / w), ndigits), round(_clamp01(y / h), ndigits)])
    if len(pts) < 3:
        return None
    if abs(_polygon_area2(pts)) / 2.0 <= 1e-12:
        return None
    return pts


def rect_polygon_from_bbox(
    bbox_norm: Sequence[float], ndigits: int = 6
) -> Optional[List[List[float]]]:
    """Four corners (TL, TR, BR, BL) of a normalised bbox as polygon."""
    if bbox_norm is None or len(bbox_norm) != 4:
        return None
    x0, y0, x1, y1 = [float(v) for v in bbox_norm]
    pts = [
        [round(x0, ndigits), round(y0, ndigits)],
        [round(x1, ndigits), round(y0, ndigits)],
        [round(x1, ndigits), round(y1, ndigits)],
        [round(x0, ndigits), round(y1, ndigits)],
    ]
    if abs(_polygon_area2(pts)) / 2.0 <= 1e-12:
        return None
    return pts


def cluster_positions(positions: Sequence[float], tolerance: float) -> List[float]:
    """Cluster sorted 1-D positions: consecutive values within ``tolerance`` merge.

    Same convention as PaddleX's table-recognition ``cluster_positions``
    (tolerance 5 px by default) so the logical grid matches the table model's
    own grid-building convention.
    """
    if not positions:
        return []
    vals = sorted(set(float(p) for p in positions))
    clusters: List[float] = []
    cur = [vals[0]]
    for p in vals[1:]:
        if abs(p - cur[-1]) <= tolerance:
            cur.append(p)
        else:
            clusters.append(sum(cur) / len(cur))
            cur = [p]
    clusters.append(sum(cur) / len(cur))
    return clusters


def _nearest_index(value: float, arr: Sequence[float]) -> int:
    return min(range(len(arr)), key=lambda i: abs(arr[i] - value))


def _norm_bbox(box: Sequence[float], width: float, height: float, ndigits: int = 6):
    x0, y0, x1, y1 = box
    n = [
        round(_clamp01(x0 / width), ndigits),
        round(_clamp01(y0 / height), ndigits),
        round(_clamp01(x1 / width), ndigits),
        round(_clamp01(y1 / height), ndigits),
    ]
    if n[2] <= n[0] or n[3] <= n[1]:
        return None
    return n


def _intersection(a: Sequence[float], b: Sequence[float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _box_to_xyxy(raw: Any) -> Optional[List[float]]:
    """Accept [x0,y0,x1,y1] or 8-value quad/4-point flattened boxes."""
    if raw is None:
        return None
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError):
        return None
    if len(vals) == 4:
        x0, y0, x1, y1 = vals
    elif len(vals) >= 8 and len(vals) % 2 == 0:
        xs = vals[0::2]
        ys = vals[1::2]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
    else:
        return None
    if any(v != v for v in (x0, y0, x1, y1)):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


# ---------------------------------------------------------------------------
# table cells
# ---------------------------------------------------------------------------
def build_table_cells(
    table_id: str,
    page: int,
    table_res: Dict[str, Any],
    *,
    crop_offset: Sequence[float] = (0.0, 0.0),
    page_width: float,
    page_height: float,
    tolerance: Optional[float] = None,
    min_ocr_overlap: float = 0.5,
    confidence_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Build ``table_cells`` + matching HTML from a table recognition result.

    ``table_res`` is ``table_res_list[0]`` from PaddleOCR table recognition:
    ``{"cell_box_list": [[x0,y0,x1,y1], ...], "table_ocr_pred": {"rec_boxes":
    [...], "rec_texts": [...]}, ...}``.  Coordinates are in the cropped table
    image; ``crop_offset`` (x0, y0) maps them back to page pixels.

    Steps:
      1. map boxes to page pixels, cluster x/y edges (tolerance 5 px) into a
         logical grid, assign ``row/col/row_span/col_span``;
      2. overlapping detections (nested/duplicate boxes) are resolved by
         keeping the larger box first (deterministic: area desc, then row,
         col, detection index);
      3. OCR boxes (already split per table cell by PaddleOCR) are assigned to
         the cell covering >= ``min_ocr_overlap`` of the OCR box; texts are
         joined in reading order;
      4. HTML is generated from the same grid+texts, so every HTML ``<td>``
         corresponds 1:1 to an accepted cell (holes are empty ``<td></td>``).

    Returns ``{"ok": bool, "reason": str, "cells": [...], "html": str|None,
    "n_row": int|None, "n_col": int|None, "n_boxes": int,
    "n_accepted": int, "n_rejected": int}``.
    """
    result: Dict[str, Any] = {
        "ok": False,
        "reason": "",
        "cells": [],
        "html": None,
        "n_row": None,
        "n_col": None,
        "n_boxes": 0,
        "n_accepted": 0,
        "n_rejected": 0,
    }
    if not isinstance(table_res, dict):
        result["reason"] = "table result missing"
        return result
    raw_boxes = table_res.get("cell_box_list") or []
    if not isinstance(raw_boxes, list) or not raw_boxes:
        result["reason"] = "no cell boxes"
        return result
    try:
        ox, oy = float(crop_offset[0]), float(crop_offset[1])
        pw, ph = float(page_width), float(page_height)
    except (TypeError, ValueError, IndexError):
        result["reason"] = "invalid crop offset / page size"
        return result
    if pw <= 0 or ph <= 0:
        result["reason"] = "invalid page size"
        return result

    # 1) boxes -> page pixel coordinates, drop invalid boxes
    boxes: List[List[float]] = []
    for raw in raw_boxes:
        b = _box_to_xyxy(raw)
        if b is None:
            continue
        x0 = max(0.0, min(pw, b[0] + ox))
        y0 = max(0.0, min(ph, b[1] + oy))
        x1 = max(0.0, min(pw, b[2] + ox))
        y1 = max(0.0, min(ph, b[3] + oy))
        if x1 - x0 < 1.0 or y1 - y0 < 1.0:
            continue
        boxes.append([x0, y0, x1, y1])
    result["n_boxes"] = len(boxes)
    if not boxes:
        result["reason"] = "no valid cell boxes"
        return result

    xs = [x for b in boxes for x in (b[0], b[2])]
    ys = [y for b in boxes for y in (b[1], b[3])]
    if tolerance is None:
        # Adaptive edge-clustering tolerance: max(5, 0.75% of the table's
        # longer side) capped at 20 px.  PaddleX uses a fixed 5 px, which on
        # large noisy tables (e.g. a whole-page form) fragments the grid into
        # dozens of rows with hundreds of empty slots; 0.75% keeps small
        # tables unchanged while collapsing few-pixel edge jitter on big ones.
        table_w = max(xs) - min(xs)
        table_h = max(ys) - min(ys)
        tolerance = max(5.0, min(20.0, 0.0075 * max(table_w, table_h)))
    xp = cluster_positions(xs, tolerance)
    yp = cluster_positions(ys, tolerance)
    result["tolerance"] = round(float(tolerance), 3)
    if len(xp) < 2 or len(yp) < 2:
        result["reason"] = "grid too small"
        return result

    # 2) grid positions for each box
    grid_cells: List[Dict[str, Any]] = []
    for bi, b in enumerate(boxes):
        c0, c1 = sorted((_nearest_index(b[0], xp), _nearest_index(b[2], xp)))
        r0, r1 = sorted((_nearest_index(b[1], yp), _nearest_index(b[3], yp)))
        grid_cells.append(
            {
                "bi": bi,
                "row": r0,
                "col": c0,
                "row_span": max(1, r1 - r0),
                "col_span": max(1, c1 - c0),
                "area": (b[2] - b[0]) * (b[3] - b[1]),
                "box": b,
            }
        )

    # 3) resolve overlapping detections: larger boxes first
    taken = set()
    accepted: List[Dict[str, Any]] = []
    rejected = 0
    order = sorted(
        grid_cells,
        key=lambda c: (-c["area"], c["row"], c["col"], c["bi"]),
    )
    for cell in order:
        slots = [
            (r, c)
            for r in range(cell["row"], cell["row"] + cell["row_span"])
            for c in range(cell["col"], cell["col"] + cell["col_span"])
        ]
        if any(s in taken for s in slots):
            rejected += 1
            continue
        taken.update(slots)
        accepted.append(cell)
    if not accepted:
        result["reason"] = "no accepted cells"
        return result
    result["n_rejected"] = rejected

    # 4) compact grid: drop empty rows/columns left by rejected boxes
    used_rows = sorted({r for (r, _c) in taken})
    used_cols = sorted({c for (_r, c) in taken})
    row_map = {r: i for i, r in enumerate(used_rows)}
    col_map = {c: i for i, c in enumerate(used_cols)}
    for cell in accepted:
        cell["row"] = row_map[cell["row"]]
        cell["col"] = col_map[cell["col"]]
    n_row = len(used_rows)
    n_col = len(used_cols)

    # 5) OCR texts -> cells
    ocr_pred = table_res.get("table_ocr_pred") or {}
    ocr_boxes_raw = ocr_pred.get("rec_boxes") or []
    ocr_texts = ocr_pred.get("rec_texts") or []
    ocr_scores = ocr_pred.get("rec_scores") or []
    per_cell: Dict[int, List[Tuple[float, float, int, str, Optional[float]]]] = {}
    for oi, (raw_box, text) in enumerate(zip(ocr_boxes_raw, ocr_texts)):
        b = _box_to_xyxy(raw_box)
        if b is None or not isinstance(text, str) or not text.strip():
            continue
        ob = [b[0] + ox, b[1] + oy, b[2] + ox, b[3] + oy]
        area = max(0.0, (ob[2] - ob[0]) * (ob[3] - ob[1]))
        if area <= 0:
            continue
        best_i, best_ratio = -1, 0.0
        for ci, cell in enumerate(accepted):
            inter = _intersection(ob, cell["box"])
            if inter <= 0:
                continue
            ratio = inter / area
            if ratio > best_ratio:
                best_i, best_ratio = ci, ratio
        if best_i >= 0 and best_ratio >= min_ocr_overlap:
            raw_score = ocr_scores[oi] if oi < len(ocr_scores) else None
            score: Optional[float] = None
            try:
                if raw_score is not None and not isinstance(raw_score, bool):
                    val = float(raw_score)
                    if val == val and 0.0 <= val <= 1.0:  # finite, in range
                        score = val
            except (TypeError, ValueError):
                score = None
            per_cell.setdefault(best_i, []).append(
                (ob[1], ob[0], oi, text.strip(), score)
            )

    for ci, cell in enumerate(accepted):
        parts = per_cell.get(ci, [])
        parts.sort(key=lambda t: (t[0], t[1], t[2]))
        text = " ".join(p[3] for p in parts).strip()
        cell["text"] = text
        scores = [p[4] for p in parts if p[4] is not None]
        # cell confidence = mean of the OCR rec scores of the text boxes
        # assigned to this cell; null when the cell has no scored OCR text.
        cell["confidence"] = (
            round(sum(scores) / float(len(scores)), 4) if scores and text else None
        )

    # 6) cells (row-major order) with normalised bbox / polygon
    accepted.sort(key=lambda c: (c["row"], c["col"], c["bi"]))
    cells: List[Dict[str, Any]] = []
    for cell in accepted:
        nb = _norm_bbox(cell["box"], pw, ph)
        if nb is None:
            continue  # degenerate after normalisation: drop (keeps grid/HTML consistent below)
        poly = rect_polygon_from_bbox(nb)
        cells.append(
            {
                "id": f"{table_id}-r{cell['row']}c{cell['col']}",
                "table_id": table_id,
                "page": page,
                "row": cell["row"],
                "col": cell["col"],
                "row_span": cell["row_span"],
                "col_span": cell["col_span"],
                "bbox": nb,
                "polygon": poly,
                "text": cell["text"],
                "html": _escape_html(cell["text"]),
                "confidence": cell.get("confidence"),
                "confidence_source": (
                    confidence_source if cell.get("confidence") is not None else None
                ),
            }
        )
    if not cells:
        result["reason"] = "all cells degenerate after normalisation"
        return result

    # 7) HTML from the same grid (+texts); holes become empty <td></td>
    owner: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for cell in accepted:
        if _norm_bbox(cell["box"], pw, ph) is None:
            continue
        for r in range(cell["row"], cell["row"] + cell["row_span"]):
            for c in range(cell["col"], cell["col"] + cell["col_span"]):
                owner[(r, c)] = cell

    parts: List[str] = ["<table><tbody>"]
    for r in range(n_row):
        parts.append("<tr>")
        c = 0
        guard = 0
        while c < n_col and guard < 10000:
            guard += 1
            cell = owner.get((r, c))
            if cell is None:
                parts.append("<td></td>")
                c += 1
                continue
            if cell["row"] == r and cell["col"] == c:
                attrs = ""
                if cell["row_span"] > 1:
                    attrs += f' rowspan="{cell["row_span"]}"'
                if cell["col_span"] > 1:
                    attrs += f' colspan="{cell["col_span"]}"'
                parts.append(f"<td{attrs}>{_escape_html(cell['text'])}</td>")
            c += cell["col_span"]
        parts.append("</tr>")
    parts.append("</tbody></table>")
    html = "".join(parts)

    result.update(
        {
            "ok": True,
            "cells": cells,
            "html": html,
            "n_row": n_row,
            "n_col": n_col,
            "n_accepted": len(accepted),
        }
    )
    return result


def _escape_html(text: str) -> str:
    if not text:
        return ""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# rotation correction: angle estimation, inverse mapping, orientation scoring
# ---------------------------------------------------------------------------
def normalize_angle(deg: float) -> float:
    """Normalise an angle in degrees to [0, 360)."""
    a = float(deg) % 360.0
    if a >= 360.0 - 1e-6 or a < 1e-6:
        return 0.0
    return a


def skew_angle_from_quad(quad: Any) -> Optional[float]:
    """Estimate the CCW rotation (PIL ``Image.rotate`` convention) that aligns a
    layout quad to the page axes.

    ``quad`` is PP-DocLayoutV4's ``block_quad`` / ``block_polygon_points`` in
    page pixels.  Each edge's screen angle (``atan2(dy, dx)``, y pointing down)
    is folded into [-45, 45); the length-weighted average is the correction
    angle.  Because rotating an image by ``r`` (PIL CCW, visually) shifts screen
    directions by ``-r``, the returned value is the ``r`` that makes the quad's
    edges axis-aligned.

    Returns:
        * ``None`` if the quad is missing / malformed / degenerate;
        * ``0.0`` when the quad is (effectively) axis-aligned;
        * the correction angle in degrees, in [-45, 45].

    Note: a rectangle whose long axis is vertical or horizontal (e.g. a table
    printed sideways on the page) is still axis-aligned from the layout
    detector's point of view — this function then returns ~0 and the 90/180/270
    orientation has to come from the orientation classifier / multi-direction
    fallback (see :func:`choose_best_rotation`).
    """
    if not isinstance(quad, (list, tuple)) or len(quad) < 3:
        return None
    pts: List[Tuple[float, float]] = []
    for p in quad:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError):
            return None
        if x != x or y != y:  # NaN
            return None
        pts.append((x, y))
    n = len(pts)
    weighted = 0.0
    total_len = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        phi = math.degrees(math.atan2(dy, dx))
        folded = ((phi + 45.0) % 90.0) - 45.0  # [-45, 45)
        weighted += folded * length
        total_len += length
    if total_len <= 0:
        return None
    if weighted == 0:
        return 0.0
    return weighted / total_len


def inverse_rotate_point(
    xp: float,
    yp: float,
    from_size: Sequence[float],
    to_size: Sequence[float],
    angle_ccw: float,
) -> Tuple[float, float]:
    """Map a point in a PIL-rotated image back to the source image coordinates.

    ``Image.rotate(angle, expand=True)`` rotates the source (``from_size`` =
    (W, H)) counter-clockwise by ``angle`` about its centre and yields an image
    of ``to_size`` = (W', H').  Forward mapping (verified against PIL for
    arbitrary angles)::

        x' =  c (x - W/2) + s (y - H/2) + W'/2
        y' = -s (x - W/2) + c (y - H/2) + H'/2

    This function applies the inverse (rotated -> source).
    """
    W, H = float(from_size[0]), float(from_size[1])
    W2, H2 = float(to_size[0]), float(to_size[1])
    th = math.radians(float(angle_ccw))
    c, s = math.cos(th), math.sin(th)
    dxp = xp - W2 / 2.0
    dyp = yp - H2 / 2.0
    x = c * dxp - s * dyp + W / 2.0
    y = s * dxp + c * dyp + H / 2.0
    return x, y


def _box_corners(box: Sequence[float]) -> List[List[float]]:
    x0, y0, x1, y1 = [float(v) for v in box[:4]]
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def map_point_to_original(x: float, y: float, steps: Sequence[Dict[str, Any]]) -> Tuple[float, float]:
    """Map a point from the final rotated image back to the original crop image."""
    for step in reversed(list(steps or [])):
        x, y = inverse_rotate_point(
            x,
            y,
            step["from_size"],
            step["to_size"],
            float(step.get("angle_ccw", 0.0)),
        )
    return x, y


def map_box_to_original(
    box: Sequence[float], steps: Sequence[Dict[str, Any]]
) -> Tuple[List[float], List[List[float]]]:
    """Map an axis-aligned box through the inverse of ``steps`` (applied order).

    Returns ``(aabb, corners)`` in original crop coordinates.  For 90-degree
    multiple rotations the mapped corners stay axis-aligned; for arbitrary
    skew angles ``corners`` is the rotated quad and ``aabb`` its bounding box.
    """
    corners = _box_corners(box)
    if not steps:
        return [float(v) for v in box[:4]], corners
    mapped = [list(map_point_to_original(x, y, steps)) for x, y in corners]
    xs = [p[0] for p in mapped]
    ys = [p[1] for p in mapped]
    aabb = [min(xs), min(ys), max(xs), max(ys)]
    return aabb, mapped


def map_table_res_to_original(
    table_res: Dict[str, Any], steps: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    """Return a copy of a table-recognition result with coordinates mapped back
    through ``steps`` (rotated image -> original crop pixels).

    ``cell_box_list`` and ``table_ocr_pred.rec_boxes`` are mapped to their
    axis-aligned bounding boxes in original crop coordinates; ``rec_polys``
    points are mapped point-by-point.  With empty ``steps`` the input is
    returned unchanged (same object semantics as a deep copy of the dict).
    """
    if not isinstance(table_res, dict):
        return table_res
    if not steps:
        return {
            **table_res,
            "cell_box_list": [list(b) for b in (table_res.get("cell_box_list") or [])],
            "table_ocr_pred": {
                **(table_res.get("table_ocr_pred") or {}),
                "rec_boxes": [list(b) for b in ((table_res.get("table_ocr_pred") or {}).get("rec_boxes") or [])],
                "rec_polys": [
                    [list(p) for p in poly]
                    for poly in ((table_res.get("table_ocr_pred") or {}).get("rec_polys") or [])
                ],
            },
        }

    def _map_box(b: Any) -> List[float]:
        vals = _box_to_xyxy(b)
        if vals is None:
            return list(b) if isinstance(b, (list, tuple)) else b
        aabb, _corners = map_box_to_original(vals, steps)
        return [round(v, 4) for v in aabb]

    out = dict(table_res)
    out["cell_box_list"] = [_map_box(b) for b in (table_res.get("cell_box_list") or [])]
    tp = dict(table_res.get("table_ocr_pred") or {})
    if "rec_boxes" in tp and tp["rec_boxes"] is not None:
        tp["rec_boxes"] = [_map_box(b) for b in tp["rec_boxes"]]
    if "rec_polys" in tp and tp["rec_polys"] is not None:
        mapped_polys = []
        for poly in tp["rec_polys"]:
            try:
                mapped_polys.append(
                    [list(map_point_to_original(float(p[0]), float(p[1]), steps)) for p in poly]
                )
            except (TypeError, ValueError, IndexError):
                mapped_polys.append(poly)
        tp["rec_polys"] = mapped_polys
    out["table_ocr_pred"] = tp
    return out


def build_rotated_table_cells(
    table_id: str,
    page: int,
    table_res: Dict[str, Any],
    *,
    steps: Sequence[Dict[str, Any]],
    crop_offset: Sequence[float] = (0.0, 0.0),
    page_width: float,
    page_height: float,
    min_ocr_overlap: float = 0.5,
    confidence_source: Optional[str] = None,
) -> Dict[str, Any]:
    """Build cells/HTML in the upright image space, then map geometry to the page.

    ``table_res`` is the table recognition result in the **upright (rotated)**
    image coordinates; ``steps`` are the recorded PIL-CCW rotation steps
    (applied order, each ``{"angle_ccw", "from_size", "to_size"}``).  The
    logical grid (``row/col/row_span/col_span``), cell ids, ``n_row/n_col`` and
    the HTML are produced in the upright reading orientation; each cell's bbox
    corners are then inverse-rotated back to the original crop, shifted by
    ``crop_offset`` and normalised against the page size.

    * ``bbox`` is the axis-aligned bounding box of the mapped corners;
    * ``polygon`` is the mapped corner cycle (for 90-degree-multiple rotation
      this is an axis-aligned rectangle in page coordinates; for arbitrary
      skew angles it is the rotated quad).

    With empty ``steps`` this is exactly :func:`build_table_cells`.
    """
    if not steps:
        return build_table_cells(
            table_id,
            page,
            table_res,
            crop_offset=crop_offset,
            page_width=page_width,
            page_height=page_height,
            min_ocr_overlap=min_ocr_overlap,
            confidence_source=confidence_source,
        )
    base = build_table_cells(
        table_id,
        page,
        table_res,
        crop_offset=(0.0, 0.0),
        page_width=float(steps[-1]["to_size"][0]),
        page_height=float(steps[-1]["to_size"][1]),
        min_ocr_overlap=min_ocr_overlap,
        confidence_source=confidence_source,
    )
    if not base.get("ok"):
        return base
    try:
        uw = float(steps[-1]["to_size"][0])
        uh = float(steps[-1]["to_size"][1])
        ox, oy = float(crop_offset[0]), float(crop_offset[1])
        pw, ph = float(page_width), float(page_height)
    except (TypeError, ValueError, IndexError, KeyError):
        out = dict(base)
        out.update({"ok": False, "reason": "invalid rotation steps / page size", "cells": [], "html": None})
        return out
    if pw <= 0 or ph <= 0 or uw <= 0 or uh <= 0:
        out = dict(base)
        out.update({"ok": False, "reason": "invalid page / upright size", "cells": [], "html": None})
        return out

    mapped_cells: List[Dict[str, Any]] = []
    for cell in base["cells"]:
        ub = cell.get("bbox")
        if not (isinstance(ub, (list, tuple)) and len(ub) == 4):
            continue
        upx = [ub[0] * uw, ub[1] * uh, ub[2] * uw, ub[3] * uh]
        _aabb, corners = map_box_to_original(upx, steps)
        page_corners = [
            [
                round(_clamp01((x + ox) / pw), 6),
                round(_clamp01((y + oy) / ph), 6),
            ]
            for x, y in corners
        ]
        xs = [p[0] for p in page_corners]
        ys = [p[1] for p in page_corners]
        nb = [min(xs), min(ys), max(xs), max(ys)]
        if nb[2] <= nb[0] or nb[3] <= nb[1]:
            continue
        poly = page_corners if abs(_polygon_area2(page_corners)) / 2.0 > 1e-12 else None
        c2 = dict(cell)
        c2["bbox"] = nb
        c2["polygon"] = poly
        mapped_cells.append(c2)
    if not mapped_cells:
        out = dict(base)
        out.update({"ok": False, "reason": "all cells degenerate after rotation mapping", "cells": [], "html": None})
        return out
    out = dict(base)
    out["cells"] = mapped_cells
    return out


def text_quality(table_res: Dict[str, Any]) -> float:
    """Orientation-agnostic OCR quality score in [0, 1] for a table result.

    ``mean(rec_scores) * (0.5 + 0.5 * non_empty_ratio)`` — a garbled/rotated
    reading has both low recognition scores and empty/lost tokens, while a
    correct orientation scores ~0.9+.
    """
    if not isinstance(table_res, dict):
        return 0.0
    tp = table_res.get("table_ocr_pred") or {}
    if not isinstance(tp, dict):
        return 0.0
    texts = tp.get("rec_texts") or []
    scores = tp.get("rec_scores") or []
    if not texts:
        return 0.0
    try:
        score_vals = [float(s) for s in scores]
    except (TypeError, ValueError):
        score_vals = []
    if not score_vals:
        return 0.0
    mean_score = sum(score_vals) / len(score_vals)
    nonempty = sum(1 for t in texts if str(t).strip())
    ratio = nonempty / float(len(texts))
    if ratio <= 0:
        return 0.0
    return round(max(0.0, min(1.0, mean_score)) * (0.5 + 0.5 * ratio), 6)


def choose_best_rotation(
    qualities: Dict[float, float],
    preferred: Optional[float] = None,
    margin: float = 0.15,
) -> float:
    """Choose a rotation angle (degrees CCW) from candidate quality scores.

    The incumbent is ``preferred`` (when present in ``qualities``), else 0.0
    (when present), else the best-scoring candidate.  A challenger replaces the
    incumbent only when it beats it by more than ``margin``: on small/nearly
    square crops OCR may read rotated text with a similar score (e.g. a 1×1
    table box), so an unrotated reading is kept unless another angle is clearly
    better.
    """
    if not qualities:
        raise ValueError("qualities must not be empty")
    keys = list(qualities.keys())
    if preferred is not None and preferred in qualities:
        incumbent = preferred
    elif 0.0 in qualities:
        incumbent = 0.0
    else:
        return max(keys, key=lambda a: qualities[a])
    others = [a for a in keys if a != incumbent]
    if not others:
        return incumbent
    best_other = max(others, key=lambda a: qualities[a])
    if qualities[best_other] > qualities[incumbent] + margin:
        return best_other
    return incumbent
