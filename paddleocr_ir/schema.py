"""ocr-ir/1 schema validation (pure python, no external deps).

``validate_ir(ir)`` returns a list of error strings; an empty list means the
document conforms to the ocr-ir/1 contract implemented by this adapter.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from .mapping import ALLOWED_GEOMETRY_FLAGS, COMMON_TYPES

SCHEMA_ID = "ocr-ir/1"

REQUIRED_CAPABILITY_KEYS = (
    "block_bbox",
    "cell_bbox",
    "reading_order",
    "html_tables",
    "confidence",
    "polygon",
    "page_image",
    "image_crops",
    "multi_page_postprocess",
    "chart_seal_default_image",
)

# issue #8 optional enums (KunOCR ocr-ir/1)
PAGE_STATUSES = ("ok", "partial_failed", "failed")
BLOCK_STATUSES = ("ok", "failed", "skipped_no_vlm", "skipped_seal", "skipped")
REGION_SCORE_LEVELS = ("none", "independent")
EXTRA_BOOL_CAPABILITIES = (
    "block_polygon",
    "region_status",
    "streaming",
    "kie",
    "rotation_auto",
    "native_text_layer",
    "chart_to_table",
    "seal",
    "formula",
)

_BLOCK_ID_RE = re.compile(r"^p\d+-b\d+$")
_TABLE_ID_RE = re.compile(r"^p\d+-t\d+$")
_CELL_ID_RE = re.compile(r"^p\d+-t\d+-r\d+c\d+$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

BLOCK_REQUIRED_KEYS = (
    "id",
    "page",
    "type",
    "sub_type",
    "source_label",
    "bbox",
    "source_bbox_px",
    "polygon",
    "text",
    "html",
    "order",
    "parent_table",
    "confidence",
    "image_path",
)

TABLE_REQUIRED_KEYS = (
    "id",
    "page",
    "block_id",
    "bbox",
    "html",
    "n_row",
    "n_col",
)


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_bbox(prefix: str, v: Any, errors: List[str], integer: bool = False) -> None:
    if v is None:
        return
    if not isinstance(v, list) or len(v) != 4:
        errors.append(f"{prefix}: expected 4-element list, got {v!r}")
        return
    for i, x in enumerate(v):
        if integer:
            if not _is_int(x):
                errors.append(f"{prefix}[{i}]: expected int, got {x!r}")
        else:
            if not _is_num(x):
                errors.append(f"{prefix}[{i}]: expected number, got {x!r}")
            elif not (0.0 <= float(x) <= 1.0):
                errors.append(f"{prefix}[{i}]: out of [0,1]: {x!r}")
    if _is_num(v[0]) and _is_num(v[2]) and v[2] < v[0]:
        errors.append(f"{prefix}: x1 < x0 ({v})")
    if _is_num(v[1]) and _is_num(v[3]) and v[3] < v[1]:
        errors.append(f"{prefix}: y1 < y0 ({v})")


def _check_polygon(prefix: str, v: Any, errors: List[str]) -> None:
    """Validate an optional normalised polygon ``[[x, y], ...]`` (>=3 pts, non-degenerate)."""
    if v is None:
        return
    if not isinstance(v, list) or len(v) < 3:
        errors.append(f"{prefix}: expected null or >=3 [x,y] points, got {v!r}")
        return
    pts = []
    for p in v:
        if not isinstance(p, (list, tuple)) or len(p) != 2 or not (_is_num(p[0]) and _is_num(p[1])):
            errors.append(f"{prefix}: invalid point {p!r}")
            return
        x, y = float(p[0]), float(p[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            errors.append(f"{prefix}: point out of [0,1]: {p!r}")
            return
        pts.append((x, y))
    area2 = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area2 += x1 * y2 - x2 * y1
    if abs(area2) / 2.0 <= 1e-12:
        errors.append(f"{prefix}: degenerate polygon (zero area)")


def _check_capabilities(caps: Any, errors: List[str]) -> None:
    if not isinstance(caps, dict):
        errors.append("capabilities: expected object")
        return
    for key in REQUIRED_CAPABILITY_KEYS:
        if key not in caps:
            errors.append(f"capabilities: missing key {key!r}")
    for key in (
        "block_bbox",
        "cell_bbox",
        "reading_order",
        "html_tables",
        "polygon",
        "page_image",
        "image_crops",
        "chart_seal_default_image",
    ) + EXTRA_BOOL_CAPABILITIES:
        if key in caps and not isinstance(caps[key], bool):
            errors.append(f"capabilities.{key}: expected bool, got {caps[key]!r}")
    if "confidence" in caps and caps["confidence"] not in ("full", "layout_only", "none"):
        errors.append(
            f"capabilities.confidence: expected 'full'|'layout_only'|'none', got {caps['confidence']!r}"
        )
    if "region_score" in caps and caps["region_score"] not in REGION_SCORE_LEVELS:
        errors.append(
            f"capabilities.region_score: expected 'none'|'independent', got {caps['region_score']!r}"
        )
    lang = caps.get("language")
    if lang is not None and not (
        isinstance(lang, list) and all(isinstance(x, str) for x in lang)
    ):
        errors.append(f"capabilities.language: expected list[str], got {lang!r}")
    mpp = caps.get("multi_page_postprocess")
    if mpp is not None and not (
        isinstance(mpp, list) and all(isinstance(x, str) for x in mpp)
    ):
        errors.append(
            f"capabilities.multi_page_postprocess: expected list[str], got {mpp!r}"
        )


def validate_ir(ir: Any) -> List[str]:
    """Validate an ocr-ir/1 document; returns a list of human-readable errors."""
    errors: List[str] = []
    if not isinstance(ir, dict):
        return ["top-level: expected JSON object"]

    for key in (
        "schema_version",
        "source",
        "backend",
        "capabilities",
        "pages",
        "blocks",
        "tables",
        "table_cells",
        "markdown",
        "doc",
    ):
        if key not in ir:
            errors.append(f"top-level: missing key {key!r}")

    if ir.get("schema_version") != SCHEMA_ID:
        errors.append(f"schema_version: expected {SCHEMA_ID!r}, got {ir.get('schema_version')!r}")

    # source
    source = ir.get("source")
    if not isinstance(source, dict):
        errors.append("source: expected object")
    else:
        if not isinstance(source.get("file"), str) or not source.get("file"):
            errors.append("source.file: expected non-empty string")
        sha = source.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.match(sha):
            errors.append("source.sha256: expected 64-char lowercase hex string")
        if not _is_int(source.get("page_count")) or source.get("page_count", -1) < 0:
            errors.append("source.page_count: expected non-negative int")

    # backend
    backend = ir.get("backend")
    if not isinstance(backend, dict):
        errors.append("backend: expected object")
    else:
        for key in ("id", "profile", "engine", "version"):
            if not isinstance(backend.get(key), str) or not backend.get(key):
                errors.append(f"backend.{key}: expected non-empty string")
        if backend.get("models") is not None and not isinstance(backend.get("models"), dict):
            errors.append("backend.models: expected object")
        # optional extension fields: resolved device and VL recognition backend
        for key in ("device", "vl_backend"):
            v = backend.get(key)
            if v is not None and (not isinstance(v, str) or not v):
                errors.append(f"backend.{key}: expected non-empty string or null")

    _check_capabilities(ir.get("capabilities"), errors)
    caps = ir.get("capabilities") if isinstance(ir.get("capabilities"), dict) else {}

    # pages
    pages = ir.get("pages")
    page_indices = set()
    page_dims: Dict[int, tuple] = {}
    if not isinstance(pages, list):
        errors.append("pages: expected list")
        pages = []
    else:
        for i, p in enumerate(pages):
            if not isinstance(p, dict):
                errors.append(f"pages[{i}]: expected object")
                continue
            for key in ("index", "width", "height", "image"):
                if key not in p:
                    errors.append(f"pages[{i}]: missing key {key!r}")
            if not _is_int(p.get("index")) or p.get("index", -1) < 0:
                errors.append(f"pages[{i}].index: expected non-negative int")
            else:
                if p["index"] in page_indices:
                    errors.append(f"pages[{i}].index: duplicate index {p['index']}")
                page_indices.add(p["index"])
            if not _is_int(p.get("width")) or p.get("width", 0) <= 0:
                errors.append(f"pages[{i}].width: expected positive int")
            if not _is_int(p.get("height")) or p.get("height", 0) <= 0:
                errors.append(f"pages[{i}].height: expected positive int")
            if (
                _is_int(p.get("index"))
                and _is_int(p.get("width"))
                and _is_int(p.get("height"))
                and p["width"] > 0
                and p["height"] > 0
            ):
                page_dims[p["index"]] = (p["width"], p["height"])
            img = p.get("image")
            if img is not None and not isinstance(img, str):
                errors.append(f"pages[{i}].image: expected string or null")
            pstatus = p.get("status")
            if pstatus is not None and pstatus not in PAGE_STATUSES:
                errors.append(
                    f"pages[{i}].status: {pstatus!r} not in {PAGE_STATUSES}"
                )

    # blocks
    blocks = ir.get("blocks")
    block_ids = set()
    _page_orders = set()
    if not isinstance(blocks, list):
        errors.append("blocks: expected list")
        blocks = []
    else:
        for i, b in enumerate(blocks):
            prefix = f"blocks[{i}]"
            if not isinstance(b, dict):
                errors.append(f"{prefix}: expected object")
                continue
            for key in BLOCK_REQUIRED_KEYS:
                if key not in b:
                    errors.append(f"{prefix}: missing key {key!r}")
            bid = b.get("id")
            if not isinstance(bid, str) or not _BLOCK_ID_RE.match(bid):
                errors.append(f"{prefix}.id: expected 'p<page>-b<n>', got {bid!r}")
            elif bid in block_ids:
                errors.append(f"{prefix}.id: duplicate id {bid!r}")
            else:
                block_ids.add(bid)
            if not _is_int(b.get("page")) or b.get("page", -1) < 0:
                errors.append(f"{prefix}.page: expected non-negative int")
            elif page_indices and b["page"] not in page_indices:
                errors.append(f"{prefix}.page: {b['page']} not in pages[]")
            if b.get("type") not in COMMON_TYPES:
                errors.append(f"{prefix}.type: {b.get('type')!r} not in common type set")
            if b.get("sub_type") is not None and not isinstance(b.get("sub_type"), str):
                errors.append(f"{prefix}.sub_type: expected string or null")
            if b.get("source_label") is not None and not isinstance(b.get("source_label"), str):
                errors.append(f"{prefix}.source_label: expected string or null")
            _check_bbox(f"{prefix}.bbox", b.get("bbox"), errors)
            _check_bbox(f"{prefix}.source_bbox_px", b.get("source_bbox_px"), errors, integer=True)
            if b.get("polygon") is not None and caps.get("polygon") is False:
                errors.append(
                    f"{prefix}.polygon: non-null but capabilities.polygon is false"
                )
            _check_polygon(f"{prefix}.polygon", b.get("polygon"), errors)
            if b.get("text") is not None and not isinstance(b.get("text"), str):
                errors.append(f"{prefix}.text: expected string or null")
            if b.get("html") is not None and not isinstance(b.get("html"), str):
                errors.append(f"{prefix}.html: expected string or null")
            if b.get("type") == "table" and b.get("html") is None:
                errors.append(f"{prefix}.html: table block must carry html")
            if not _is_int(b.get("order")):
                errors.append(f"{prefix}.order: expected int, got {b.get('order')!r}")
            elif _is_int(b.get("page")):
                sig = (b["page"], b["order"])
                if sig in _page_orders:
                    errors.append(
                        f"{prefix}: duplicate (page, order) = {sig} (validator requires unique)"
                    )
                _page_orders.add(sig)
            if b.get("parent_table") is not None and not isinstance(b.get("parent_table"), str):
                errors.append(f"{prefix}.parent_table: expected string or null")
            bstatus = b.get("status")
            if bstatus is not None and bstatus not in BLOCK_STATUSES:
                errors.append(
                    f"{prefix}.status: {bstatus!r} not in {BLOCK_STATUSES}"
                )
            conf = b.get("confidence")
            if conf is not None and (not _is_num(conf) or not (0.0 <= float(conf) <= 1.0)):
                errors.append(f"{prefix}.confidence: expected null or number in [0,1]")
            if b.get("image_path") is not None and not isinstance(b.get("image_path"), str):
                errors.append(f"{prefix}.image_path: expected string or null")
            # optional extension: geometry_flags (missing / null tolerated for old IRs)
            gf = b.get("geometry_flags")
            if gf is not None:
                if not isinstance(gf, list) or not all(isinstance(x, str) for x in gf):
                    errors.append(f"{prefix}.geometry_flags: expected list[str] or null, got {gf!r}")
                else:
                    bad = [x for x in gf if x not in ALLOWED_GEOMETRY_FLAGS]
                    if bad:
                        errors.append(
                            f"{prefix}.geometry_flags: unsupported value(s) {bad!r}; "
                            f"allowed: {list(ALLOWED_GEOMETRY_FLAGS)}"
                        )
                    if len(set(gf)) != len(gf):
                        errors.append(f"{prefix}.geometry_flags: duplicate values {gf!r}")
            # optional extension: line_polygons (--line-polys POC; null / missing tolerated)
            if "line_polygons" in b:
                lp = b.get("line_polygons")
                if lp is not None:
                    if not isinstance(lp, list):
                        errors.append(
                            f"{prefix}.line_polygons: expected list of polygons or null, got {type(lp).__name__}"
                        )
                    else:
                        for li, lpoly in enumerate(lp):
                            _check_polygon(f"{prefix}.line_polygons[{li}]", lpoly, errors)
                        if b.get("type") == "table" or b.get("type") in ("image", "chart", "seal"):
                            if lp:
                                errors.append(
                                    f"{prefix}.line_polygons: non-empty for non-text block type {b.get('type')!r}"
                                )

    # tables
    tables = ir.get("tables")
    table_ids = set()
    if not isinstance(tables, list):
        errors.append("tables: expected list")
    else:
        for i, t in enumerate(tables):
            prefix = f"tables[{i}]"
            if not isinstance(t, dict):
                errors.append(f"{prefix}: expected object")
                continue
            for key in TABLE_REQUIRED_KEYS:
                if key not in t:
                    errors.append(f"{prefix}: missing key {key!r}")
            tid = t.get("id")
            if not isinstance(tid, str) or not _TABLE_ID_RE.match(tid):
                errors.append(f"{prefix}.id: expected 'p<page>-t<n>', got {tid!r}")
            elif tid in table_ids:
                errors.append(f"{prefix}.id: duplicate id {tid!r}")
            else:
                table_ids.add(tid)
            if not _is_int(t.get("page")) or t.get("page", -1) < 0:
                errors.append(f"{prefix}.page: expected non-negative int")
            b_ref = t.get("block_id")
            if not isinstance(b_ref, str) or b_ref not in block_ids:
                errors.append(f"{prefix}.block_id: {b_ref!r} does not reference a block")
            _check_bbox(f"{prefix}.bbox", t.get("bbox"), errors)
            if t.get("html") is not None and not isinstance(t.get("html"), str):
                errors.append(f"{prefix}.html: expected string or null")
            for key in ("html_vl18", "cells_source"):
                if key in t and t[key] is not None and not isinstance(t[key], str):
                    errors.append(f"{prefix}.{key}: expected string or null")
            for key in ("n_row", "n_col"):
                v = t.get(key)
                if v is not None and (not _is_int(v) or v < 0):
                    errors.append(f"{prefix}.{key}: expected non-negative int or null")
            for key in ("merged_across_pages",):
                if key in t and not isinstance(t[key], bool):
                    errors.append(f"{prefix}.{key}: expected bool")
            for key in ("continued_from",):
                if key in t and t[key] is not None and not isinstance(t[key], str):
                    errors.append(f"{prefix}.{key}: expected string or null")
            # optional extension fields: rotation correction metadata
            rot_deg = t.get("rotation_deg")
            if rot_deg is not None and (
                not _is_num(rot_deg) or not (0.0 <= float(rot_deg) < 360.0)
            ):
                errors.append(f"{prefix}.rotation_deg: expected number in [0,360)")
            rot_src = t.get("rotation_source")
            if rot_src is not None and not isinstance(rot_src, str):
                errors.append(f"{prefix}.rotation_source: expected string or null")

    # table_cells
    cells = ir.get("table_cells")
    table_pages: Dict[str, int] = {}
    if isinstance(tables, list):
        for t in tables:
            if isinstance(t, dict) and isinstance(t.get("id"), str) and _is_int(t.get("page")):
                table_pages[t["id"]] = t["page"]
    cell_ids = set()
    cells_by_table: Dict[str, List[Dict[str, Any]]] = {}
    if not isinstance(cells, list):
        errors.append("table_cells: expected list")
    else:
        for i, c in enumerate(cells):
            prefix = f"table_cells[{i}]"
            if not isinstance(c, dict):
                errors.append(f"{prefix}: expected object")
                continue
            cid = c.get("id")
            if not isinstance(cid, str) or not _CELL_ID_RE.match(cid):
                errors.append(
                    f"{prefix}.id: expected 'p<page>-t<n>-r<r>c<c>', got {cid!r}"
                )
            elif cid in cell_ids:
                errors.append(f"{prefix}.id: duplicate id {cid!r}")
            else:
                cell_ids.add(cid)
            tid = c.get("table_id")
            if not isinstance(tid, str) or not tid:
                errors.append(f"{prefix}.table_id: expected non-empty string")
            elif tid not in table_pages:
                errors.append(f"{prefix}.table_id: {tid!r} does not reference a table")
            if not _is_int(c.get("page")) or c.get("page", -1) < 0:
                errors.append(f"{prefix}.page: expected non-negative int")
            elif isinstance(tid, str) and tid in table_pages and c["page"] != table_pages[tid]:
                errors.append(
                    f"{prefix}.page: {c['page']} != table page {table_pages[tid]}"
                )
            for key in ("row", "col"):
                if not _is_int(c.get(key)) or c.get(key, -1) < 0:
                    errors.append(f"{prefix}.{key}: expected non-negative int")
            for key in ("row_span", "col_span"):
                if not _is_int(c.get(key)) or c.get(key, 0) < 1:
                    errors.append(f"{prefix}.{key}: expected int >= 1")
            if c.get("bbox") is None:
                errors.append(f"{prefix}.bbox: cell bbox is required")
            _check_bbox(f"{prefix}.bbox", c.get("bbox"), errors)
            if c.get("polygon") is not None and caps.get("polygon") is False:
                errors.append(
                    f"{prefix}.polygon: non-null but capabilities.polygon is false"
                )
            _check_polygon(f"{prefix}.polygon", c.get("polygon"), errors)
            for key in ("text", "html"):
                if c.get(key) is not None and not isinstance(c.get(key), str):
                    errors.append(f"{prefix}.{key}: expected string or null")
            cconf = c.get("confidence")
            if cconf is not None:
                if not _is_num(cconf) or not (0.0 <= float(cconf) <= 1.0):
                    errors.append(f"{prefix}.confidence: expected null or number in [0,1]")
            csrc = c.get("confidence_source")
            if csrc is not None and not isinstance(csrc, str):
                errors.append(f"{prefix}.confidence_source: expected string or null")
            if isinstance(tid, str):
                cells_by_table.setdefault(tid, []).append(c)

        # cells <-> table grid consistency
        for tid, t_cells in cells_by_table.items():
            table = next(
                (
                    t
                    for t in (tables if isinstance(tables, list) else [])
                    if isinstance(t, dict) and t.get("id") == tid
                ),
                None,
            )
            if table is None:
                continue
            grid: Dict[Any, str] = {}
            max_r = 0
            max_c = 0
            for c in t_cells:
                if not (
                    _is_int(c.get("row"))
                    and _is_int(c.get("col"))
                    and _is_int(c.get("row_span"))
                    and _is_int(c.get("col_span"))
                ):
                    continue
                r, col = c["row"], c["col"]
                rs, cs = max(1, c["row_span"]), max(1, c["col_span"])
                max_r = max(max_r, r + rs)
                max_c = max(max_c, col + cs)
                for rr in range(r, r + rs):
                    for cc in range(col, col + cs):
                        other = grid.get((rr, cc))
                        if other is not None and other != c.get("id"):
                            errors.append(
                                f"table_cells: cells {other!r} and {c.get('id')!r} overlap at (row {rr}, col {cc})"
                            )
                        grid[(rr, cc)] = c.get("id")
            n_row, n_col = table.get("n_row"), table.get("n_col")
            if _is_int(n_row) and n_row != max_r:
                errors.append(
                    f"tables[{tid}].n_row={n_row} does not match cells grid height {max_r}"
                )
            if _is_int(n_col) and n_col != max_c:
                errors.append(
                    f"tables[{tid}].n_col={n_col} does not match cells grid width {max_c}"
                )
            # cells must lie inside the table block bbox (small pixel tolerance
            # for the crop padding used by table recognition)
            tb = table.get("source_bbox_px")
            dims = page_dims.get(table.get("page"))
            if (
                isinstance(tb, (list, tuple))
                and len(tb) == 4
                and all(_is_num(v) for v in tb)
                and dims is not None
            ):
                pw, ph = float(dims[0]), float(dims[1])
                tol = max(12.0, 0.01 * max(pw, ph))
                for c in t_cells:
                    cb = c.get("bbox")
                    if not (isinstance(cb, (list, tuple)) and len(cb) == 4 and all(_is_num(v) for v in cb)):
                        continue
                    px = [cb[0] * pw, cb[1] * ph, cb[2] * pw, cb[3] * ph]
                    overflow = max(
                        float(tb[0]) - px[0],
                        float(tb[1]) - px[1],
                        px[2] - float(tb[2]),
                        px[3] - float(tb[3]),
                    )
                    if overflow > tol:
                        errors.append(
                            f"table_cells: cell {c.get('id')!r} exceeds table {tid} bbox by "
                            f"{overflow:.1f}px (tolerance {tol:.1f}px)"
                        )
    if caps.get("cell_bbox") is False and isinstance(cells, list) and cells:
        errors.append("table_cells: must be empty when capabilities.cell_bbox is false")

    # markdown / doc
    if not isinstance(ir.get("markdown"), str):
        errors.append("markdown: expected string")
    doc = ir.get("doc")
    if not isinstance(doc, dict):
        errors.append("doc: expected object")
    else:
        pm = doc.get("postprocess_markdown")
        if pm is not None and not isinstance(pm, str):
            errors.append("doc.postprocess_markdown: expected string or null")

    return errors
