"""Independent table-cells module (schema ``cells-module/1``).

Callable by any backend (the PaddleOCR-VL-1.8 pipeline is **not** imported or
loaded here): given one page image and a manifest listing table regions in
*page-image pixel coordinates*, it runs the Paddle table-recognition worker
(``table_worker.py``: cell detection + orientation correction + de-skew),
builds the deterministic logical grid / same-source HTML via
:mod:`paddleocr_ir.cells`, maps cell boxes/polygons back to the page-image
frame, and writes ``cells_result.json``.

This module contains the pure logic (manifest parsing/validation, region
clamping, result assembly, result validation); the CLI orchestration lives in
:mod:`paddleocr_ir.cells_cli`.

Manifest (JSON)::

    {
      "page": 0,                                  # optional, default 0
      "page_image": "page_i.png",                 # relative to manifest dir or absolute;
                                                  # may be omitted if --page-image is given
      "coordinate_frame": "page_image_px",        # optional (only value supported)
      "rotation": {"total_angle": 0, "applied": false},   # optional, recorded only
      "tables": [
        {"id": "p0-t0", "bbox": [x0, y0, x1, y1],  # required, page-image px
         "polygon": [[x, y], ...]}                 # optional (>=3 points, page-image px;
                                                   # used only for table de-skew)
      ]
    }

Result (``<output-dir>/cells_result.json``)::

    {
      "schema_version": "cells-module/1",
      "page": 0,
      "page_image": "<resolved absolute path>",
      "page_width": W, "page_height": H,
      "coordinate_frame": "page_image_px",
      "cell_bbox_source": "paddle_table_module",
      "page_rotation": {...} | omitted,          # echo of manifest.rotation
      "tables": [
        {"id": "p0-t0", "status": "ok"|"error", "error": null|"...",
         "n_row": 4, "n_col": 9, "html": "<table>...</table>",
         "rotation_deg": 270.0, "rotation_source": "orientation_classifier",
         "source_bbox_px": [x0, y0, x1, y1],
         "cells": [
           {"cell_id": "p0-t0-r0c0", "row": 0, "col": 0,
            "row_span": 1, "col_span": 1,
            "bbox_px": [x0, y0, x1, y1], "bbox": [nx0, ny0, nx1, ny1],
            "polygon_px": [[x, y], ...], "polygon": [[nx, ny], ...],
            "text": "...", "html": "<td>..."}
         ]}
      ]
    }

Coordinate / rotation conventions:
  * everything in the manifest and result is in the **page-image pixel frame**
    (``coordinate_frame="page_image_px"``).  If the caller already rotated the
    page to upright, it must pass the upright page image and upright table
    boxes; this module performs **no page-level orientation detection** — only
    per-table crop rotation (orientation classifier / multi-direction fallback)
    and optional de-skew from ``tables[].polygon`` (same semantics as the
    PaddleOCR-VL ``block_quad``).
  * ``bbox``/``polygon`` are normalised to ``page_width``/``page_height``;
    ``bbox_px``/``polygon_px`` are the same values scaled back to page pixels
    (2 decimal places).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .cells import normalize_angle

CELLS_MODULE_SCHEMA = "cells-module/1"
COORDINATE_FRAME = "page_image_px"
CELL_BBOX_SOURCE = "paddle_table_module"
DEFAULT_CROP_PAD = 8  # px padding around the table bbox when cropping
VALID_STATUSES = ("ok", "error")


class CellsManifestError(ValueError):
    """Fatal manifest problem (CLI -> exit 1, no result written)."""


# ---------------------------------------------------------------------------
# validation helpers
# ---------------------------------------------------------------------------
def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def parse_bbox(value: Any) -> Tuple[Optional[List[float]], Optional[str]]:
    """Validate a 4-number ``[x0,y0,x1,y1]`` bbox (reorders reversed edges)."""
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None, "bbox must be [x0, y0, x1, y1] (4 numbers)"
    if not all(_is_num(v) for v in value):
        return None, "bbox contains non-numeric values"
    x0, y0, x1, y1 = [float(v) for v in value]
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if x1 <= x0 or y1 <= y0:
        return None, "bbox is degenerate after normalisation (x1<=x0 or y1<=y0)"
    return [x0, y0, x1, y1], None


def parse_polygon(value: Any) -> Optional[List[List[float]]]:
    """Return a valid polygon (>=3 [x,y] finite points) or ``None`` (ignored)."""
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    pts: List[List[float]] = []
    for p in value:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        if not (_is_num(p[0]) and _is_num(p[1])):
            return None
        pts.append([float(p[0]), float(p[1])])
    return pts


def parse_manifest(
    manifest: Any,
    manifest_dir: Path,
    page_image_arg: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate the manifest and resolve paths.

    Raises :class:`CellsManifestError` for fatal/structural problems.  Bad
    per-table bbox values are kept as ``bbox_error`` on the table entry so the
    table can be reported as ``status="error"`` without failing the whole run.
    """
    if not isinstance(manifest, dict):
        raise CellsManifestError("manifest must be a JSON object")

    frame = manifest.get("coordinate_frame")
    if frame is None:
        frame = COORDINATE_FRAME
    if frame != COORDINATE_FRAME:
        raise CellsManifestError(
            f"unsupported coordinate_frame {frame!r}; only {COORDINATE_FRAME!r} is supported"
        )

    page = manifest.get("page", 0)
    if page is None:
        page = 0
    if not isinstance(page, int) or isinstance(page, bool) or page < 0:
        raise CellsManifestError(f"manifest.page must be a non-negative integer, got {page!r}")

    page_image_val: Optional[str] = None
    if page_image_arg is not None:
        img_path = Path(page_image_arg)
    else:
        raw_img = manifest.get("page_image")
        if not isinstance(raw_img, str) or not raw_img.strip():
            raise CellsManifestError(
                "no page image: pass --page-image or set manifest.page_image"
            )
        page_image_val = raw_img.strip()
        img_path = Path(page_image_val)
        if not img_path.is_absolute():
            img_path = Path(manifest_dir) / img_path
    img_path = img_path.resolve()

    rotation = manifest.get("rotation")
    if rotation is not None and not isinstance(rotation, dict):
        rotation = None  # recorded only; non-dict ignored

    tables_raw = manifest.get("tables")
    if not isinstance(tables_raw, list):
        raise CellsManifestError("manifest.tables must be a list")

    tables: List[Dict[str, Any]] = []
    seen_ids = set()
    for i, t in enumerate(tables_raw):
        if not isinstance(t, dict):
            raise CellsManifestError(f"manifest.tables[{i}] must be an object")
        tid = t.get("id")
        if not isinstance(tid, str) or not tid.strip():
            raise CellsManifestError(f"manifest.tables[{i}].id must be a non-empty string")
        tid = tid.strip()
        if tid in seen_ids:
            raise CellsManifestError(f"duplicate table id {tid!r} in manifest")
        seen_ids.add(tid)
        bbox, bbox_err = parse_bbox(t.get("bbox"))
        polygon = parse_polygon(t.get("polygon"))
        tables.append(
            {
                "id": tid,
                "bbox": bbox,
                "bbox_error": bbox_err,
                "polygon": polygon,
            }
        )

    return {
        "page": int(page),
        "page_image": img_path,
        "page_image_raw": page_image_val if page_image_val is not None else str(img_path),
        "coordinate_frame": frame,
        "rotation": rotation,
        "tables": tables,
    }


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def clamp_region_to_page(
    bbox: Sequence[float],
    width: int,
    height: int,
    pad: int = DEFAULT_CROP_PAD,
) -> Tuple[Optional[List[int]], Optional[List[int]], Optional[str]]:
    """Clamp the table bbox to the page and compute the padded crop region.

    Returns ``(source_bbox_px, crop_bbox_px, error)``.  ``error`` is set when
    the table bbox has no usable overlap with the page image (or is < 2 px in
    either dimension after clamping) — the caller reports that table as
    ``status="error"``.
    """
    if not bbox or len(bbox) != 4:
        return None, None, "invalid bbox"
    try:
        w, h = int(width), int(height)
    except (TypeError, ValueError):
        return None, None, "invalid page size"
    if w <= 0 or h <= 0:
        return None, None, "invalid page size"
    x0 = int(round(max(0.0, min(float(w), float(bbox[0])))))
    y0 = int(round(max(0.0, min(float(h), float(bbox[1])))))
    x1 = int(round(max(0.0, min(float(w), float(bbox[2])))))
    y1 = int(round(max(0.0, min(float(h), float(bbox[3])))))
    if x1 <= x0 or y1 <= y0:
        return None, None, "table bbox is outside the page image"
    if (x1 - x0) < 2 or (y1 - y0) < 2:
        return None, None, "table bbox is too small (<2 px) after clamping to the page"
    crop = [
        max(0, x0 - int(pad)),
        max(0, y0 - int(pad)),
        min(w, x1 + int(pad)),
        min(h, y1 + int(pad)),
    ]
    return [x0, y0, x1, y1], crop, None


def table_bbox_tolerance(width: int, height: int) -> float:
    """Allowed cell overflow beyond the table bbox, in px (same rule as schema.py)."""
    return max(12.0, 0.01 * max(float(width), float(height)))


def cells_overflow_px(
    cells: Sequence[Dict[str, Any]],
    table_bbox_px: Sequence[float],
    width: int,
    height: int,
) -> float:
    """Largest overflow (px) of normalised cell bboxes beyond ``table_bbox_px``."""
    if not table_bbox_px or len(table_bbox_px) != 4:
        return 0.0
    w, h = float(width), float(height)
    worst = 0.0
    for c in cells or []:
        b = c.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        px = [float(b[0]) * w, float(b[1]) * h, float(b[2]) * w, float(b[3]) * h]
        over = max(
            float(table_bbox_px[0]) - px[0],
            float(table_bbox_px[1]) - px[1],
            px[2] - float(table_bbox_px[2]),
            px[3] - float(table_bbox_px[3]),
        )
        if over > worst:
            worst = over
    return worst


# ---------------------------------------------------------------------------
# result assembly / validation
# ---------------------------------------------------------------------------
def error_table_entry(
    table_id: str,
    error: str,
    *,
    source_bbox_px: Optional[Sequence[int]] = None,
    rotation_deg: float = 0.0,
    rotation_source: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "id": table_id,
        "status": "error",
        "error": str(error),
        "n_row": None,
        "n_col": None,
        "html": None,
        "rotation_deg": round(float(rotation_deg or 0.0), 4),
        "rotation_source": rotation_source,
        "source_bbox_px": list(source_bbox_px) if source_bbox_px is not None else None,
        "cells": [],
    }


def cell_res_to_table_entry(
    table_id: str,
    cell_res: Dict[str, Any],
    *,
    source_bbox_px: Sequence[int],
    rotation_deg: float,
    rotation_source: Optional[str],
    page_width: int,
    page_height: int,
) -> Dict[str, Any]:
    """Convert a :func:`cells.build_rotated_table_cells` result into a module table entry."""
    if not cell_res or not cell_res.get("ok"):
        return error_table_entry(
            table_id,
            (cell_res or {}).get("reason") or "table cells unavailable",
            source_bbox_px=source_bbox_px,
            rotation_deg=rotation_deg,
            rotation_source=rotation_source,
        )
    w, h = float(page_width), float(page_height)
    out_cells: List[Dict[str, Any]] = []
    for c in cell_res.get("cells") or []:
        b = c.get("bbox")
        if not (isinstance(b, (list, tuple)) and len(b) == 4):
            continue
        poly = c.get("polygon")
        poly_px = None
        if isinstance(poly, (list, tuple)) and poly:
            poly_px = [[round(float(p[0]) * w, 2), round(float(p[1]) * h, 2)] for p in poly]
        out_cells.append(
            {
                "cell_id": c.get("id"),
                "row": int(c.get("row", 0)),
                "col": int(c.get("col", 0)),
                "row_span": int(c.get("row_span", 1)),
                "col_span": int(c.get("col_span", 1)),
                "bbox_px": [
                    round(float(b[0]) * w, 2),
                    round(float(b[1]) * h, 2),
                    round(float(b[2]) * w, 2),
                    round(float(b[3]) * h, 2),
                ],
                "bbox": [float(v) for v in b],
                "polygon_px": poly_px,
                "polygon": poly if isinstance(poly, (list, tuple)) else None,
                "text": c.get("text") or "",
                "html": c.get("html") or "",
            }
        )
    return {
        "id": table_id,
        "status": "ok",
        "error": None,
        "n_row": cell_res.get("n_row"),
        "n_col": cell_res.get("n_col"),
        "html": cell_res.get("html"),
        "rotation_deg": round(normalize_angle(float(rotation_deg or 0.0)), 4),
        "rotation_source": rotation_source,
        "source_bbox_px": list(source_bbox_px),
        "cells": out_cells,
    }


def build_cells_result(
    *,
    page: int,
    page_image: str,
    page_width: int,
    page_height: int,
    tables: List[Dict[str, Any]],
    coordinate_frame: str = COORDINATE_FRAME,
    page_rotation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "schema_version": CELLS_MODULE_SCHEMA,
        "page": int(page),
        "page_image": str(page_image),
        "page_width": int(page_width),
        "page_height": int(page_height),
        "coordinate_frame": coordinate_frame,
        "cell_bbox_source": CELL_BBOX_SOURCE,
        "tables": tables,
    }
    if page_rotation is not None:
        result["page_rotation"] = page_rotation
    return result


def _norm_bbox_ok(v: Any) -> bool:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return False
    if not all(_is_num(x) for x in v):
        return False
    return 0.0 <= float(v[0]) < float(v[2]) <= 1.0 and 0.0 <= float(v[1]) < float(v[3]) <= 1.0


def _polygon_ok(v: Any) -> bool:
    if v is None:
        return True
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        return False
    return all(
        isinstance(p, (list, tuple))
        and len(p) == 2
        and _is_num(p[0])
        and _is_num(p[1])
        and 0.0 <= float(p[0]) <= 1.0
        and 0.0 <= float(p[1]) <= 1.0
        for p in v
    )


def validate_cells_result(data: Any) -> List[str]:
    """Validate a ``cells-module/1`` document; returns a list of errors (empty = valid)."""
    errors: List[str] = []
    if not isinstance(data, dict):
        return ["top-level must be a JSON object"]
    if data.get("schema_version") != CELLS_MODULE_SCHEMA:
        errors.append(f"schema_version must be {CELLS_MODULE_SCHEMA!r}")
    if not isinstance(data.get("page"), int) or isinstance(data.get("page"), bool) or data["page"] < 0:
        errors.append("page must be a non-negative integer")
    if not isinstance(data.get("page_image"), str) or not data.get("page_image"):
        errors.append("page_image must be a non-empty string")
    pw, ph = data.get("page_width"), data.get("page_height")
    if not isinstance(pw, int) or isinstance(pw, bool) or pw <= 0:
        errors.append("page_width must be a positive integer")
    if not isinstance(ph, int) or isinstance(ph, bool) or ph <= 0:
        errors.append("page_height must be a positive integer")
    if data.get("coordinate_frame") != COORDINATE_FRAME:
        errors.append(f"coordinate_frame must be {COORDINATE_FRAME!r}")
    if data.get("cell_bbox_source") != CELL_BBOX_SOURCE:
        errors.append(f"cell_bbox_source must be {CELL_BBOX_SOURCE!r}")
    tables = data.get("tables")
    if not isinstance(tables, list):
        errors.append("tables must be a list")
        return errors
    seen_tables = set()
    for i, t in enumerate(tables):
        tp = f"tables[{i}]"
        if not isinstance(t, dict):
            errors.append(f"{tp}: expected object")
            continue
        tid = t.get("id")
        if not isinstance(tid, str) or not tid:
            errors.append(f"{tp}.id: expected non-empty string")
        elif tid in seen_tables:
            errors.append(f"{tp}.id: duplicate id {tid!r}")
        else:
            seen_tables.add(tid)
        status = t.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"{tp}.status: expected 'ok' or 'error'")
        if status == "error":
            if not isinstance(t.get("error"), str) or not t.get("error"):
                errors.append(f"{tp}.error: expected non-empty message for status=error")
        else:
            if t.get("error") is not None:
                errors.append(f"{tp}.error: expected null for status=ok")
            if not isinstance(t.get("html"), str):
                errors.append(f"{tp}.html: expected string")
            for key in ("n_row", "n_col"):
                v = t.get(key)
                if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                    errors.append(f"{tp}.{key}: expected non-negative int")
        rot = t.get("rotation_deg")
        if not _is_num(rot) or not (0.0 <= float(rot) < 360.0):
            errors.append(f"{tp}.rotation_deg: expected number in [0,360)")
        sb = t.get("source_bbox_px")
        if sb is not None and not (isinstance(sb, list) and len(sb) == 4 and all(_is_num(v) for v in sb)):
            errors.append(f"{tp}.source_bbox_px: expected 4 numbers or null")
        cells = t.get("cells")
        if not isinstance(cells, list):
            errors.append(f"{tp}.cells: expected list")
            continue
        if status == "ok" and not cells:
            errors.append(f"{tp}.cells: status=ok requires at least one cell")
        if status == "error" and cells:
            errors.append(f"{tp}.cells: status=error must have empty cells")
        seen_cells = set()
        for j, c in enumerate(cells):
            cp = f"{tp}.cells[{j}]"
            if not isinstance(c, dict):
                errors.append(f"{cp}: expected object")
                continue
            cid = c.get("cell_id")
            if not isinstance(cid, str) or not cid:
                errors.append(f"{cp}.cell_id: expected non-empty string")
            elif cid in seen_cells:
                errors.append(f"{cp}.cell_id: duplicate {cid!r}")
            else:
                seen_cells.add(cid)
            for key in ("row", "col"):
                if not isinstance(c.get(key), int) or isinstance(c.get(key), bool) or c[key] < 0:
                    errors.append(f"{cp}.{key}: expected non-negative int")
            for key in ("row_span", "col_span"):
                if not isinstance(c.get(key), int) or isinstance(c.get(key), bool) or c[key] < 1:
                    errors.append(f"{cp}.{key}: expected int >= 1")
            if not _norm_bbox_ok(c.get("bbox")):
                errors.append(f"{cp}.bbox: expected normalised [x0,y0,x1,y1] in [0,1]")
            bpx = c.get("bbox_px")
            if not (isinstance(bpx, list) and len(bpx) == 4 and all(_is_num(v) for v in bpx)):
                errors.append(f"{cp}.bbox_px: expected 4 numbers")
            if not _polygon_ok(c.get("polygon")):
                errors.append(f"{cp}.polygon: expected null or normalised >=3-pt polygon")
            pp = c.get("polygon_px")
            if pp is not None and not (
                isinstance(pp, list) and len(pp) >= 3 and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in pp)
            ):
                errors.append(f"{cp}.polygon_px: expected null or >=3 [x,y] points")
            for key in ("text", "html"):
                if not isinstance(c.get(key), str):
                    errors.append(f"{cp}.{key}: expected string")
    return errors
