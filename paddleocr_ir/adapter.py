"""Build ocr-ir/1 documents from PaddleOCR-VL per-page results.

This module is deliberately free of any ``paddleocr`` / ``paddlex`` import so
the mapping logic can be unit-tested offline against saved raw result JSON.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .cells import build_rotated_table_cells, build_table_cells, normalize_angle, polygon_from_quad
from .mapping import (
    CROP_TYPES,
    default_capabilities,
    is_crop_block,
    normalize_label,
)
from .normalize import match_layout_scores, normalize_bbox, to_int_bbox
from .schema import SCHEMA_ID
from .tables import parse_table_shape

DEFAULT_BACKEND = {
    "id": "paddleocr_vl",
    "profile": "v1.8",
    "engine": "unknown",
    "version": "unknown",
    "models": {},
}


@dataclass
class PageResult:
    """One processed page: raw PaddleOCR result + rendered page image."""

    index: int
    raw: Dict[str, Any]
    width: int
    height: int
    # Relative path written into pages[].image, e.g. "pages/page_0.png".
    image: Optional[str] = None
    # Absolute path of the rendered page image (used for cropping).
    image_abs_path: Optional[Path] = None
    # Markdown produced by PaddleOCR for this page (res.markdown["markdown_text"]).
    markdown_text: Optional[str] = None
    # Coordinate-space size if it differs from the page image pixel size.
    coord_width: Optional[int] = None
    coord_height: Optional[int] = None


@dataclass
class PostprocessInfo:
    applied: bool = False
    markdown_text: Optional[str] = None
    merge_tables: bool = True
    relevel_titles: bool = True
    # Optional cross-page table merge info keyed by table id or (page, block_id).
    merged_tables: List[Dict[str, Any]] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def unwrap_result(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Accept both ``{"res": {...}}`` wrappers and bare result dicts."""
    if not isinstance(raw, dict):
        return {}
    if "res" in raw and isinstance(raw["res"], dict):
        inner = raw["res"]
        # A bare result may itself contain other keys; prefer the wrapped body
        # whenever it looks like the actual result payload.
        if any(
            k in inner
            for k in (
                "parsing_res_list",
                "layout_det_res",
                "model_settings",
                "page_index",
            )
        ):
            return inner
    return raw


def _as_int_or_none(v: Any) -> Optional[int]:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN
        return None
    return int(f)


def assign_orders(parsing: List[Any]) -> List[int]:
    """Compute per-page ``order`` values (int, unique, monotonic in reading order).

    Rule (finalized contract + MinerU strict validator):
      * use ``block_order`` when present (PaddleOCR assigns it to ordered
        labels only; skipped labels such as table/image/header get ``None``);
      * otherwise fall back to the ``parsing_res_list`` index;
      * the candidate must be strictly greater than the previous block's order
        (parsing_res_list is already in reading order and MinerU requires
        ``(page, order)`` to be unique), otherwise it becomes ``last + 1``.
    """
    orders: List[int] = []
    last = -1
    for n, blk in enumerate(parsing):
        raw_order = _as_int_or_none(blk.get("block_order")) if isinstance(blk, dict) else None
        candidate = raw_order if raw_order is not None else n
        if candidate <= last:
            candidate = last + 1
        orders.append(candidate)
        last = candidate
    return orders


def _layout_boxes(res: Dict[str, Any]) -> List[Dict[str, Any]]:
    layout = res.get("layout_det_res")
    if not isinstance(layout, dict):
        return []
    boxes = layout.get("boxes")
    if not isinstance(boxes, list):
        return []
    return [b for b in boxes if isinstance(b, dict)]


def _synthesize_page_markdown(blocks: List[Dict[str, Any]]) -> str:
    """Fallback markdown from IR blocks when PaddleOCR markdown is unavailable."""
    parts: List[str] = []
    for b in blocks:
        text = b.get("text") or ""
        t = b.get("type")
        if t == "table":
            piece = b.get("html") or text
        elif t == "doc_title":
            piece = f"# {text}" if text else ""
        elif t == "paragraph_title":
            piece = f"## {text}" if text else ""
        else:
            piece = text
        if piece:
            parts.append(piece)
    return "\n\n".join(parts)


def _crop_image(
    image_abs: Path,
    bbox_px: List[int],
    coord_w: int,
    coord_h: int,
    dest: Path,
) -> bool:
    """Crop ``bbox_px`` (in coord space) from the page image and save PNG."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - Pillow is a hard dep of the runner
        return False
    try:
        with Image.open(image_abs) as im:
            iw, ih = im.size
            if coord_w <= 0 or coord_h <= 0:
                return False
            sx = iw / float(coord_w)
            sy = ih / float(coord_h)
            x0 = max(0, min(iw, int(round(bbox_px[0] * sx))))
            y0 = max(0, min(ih, int(round(bbox_px[1] * sy))))
            x1 = max(0, min(iw, int(round(bbox_px[2] * sx))))
            y1 = max(0, min(ih, int(round(bbox_px[3] * sy))))
            if x1 <= x0 or y1 <= y0:
                return False
            dest.parent.mkdir(parents=True, exist_ok=True)
            im.crop((x0, y0, x1, y1)).save(dest, format="PNG")
            return True
    except Exception:
        return False


def _find_merged_info(
    merged_tables: List[Dict[str, Any]], page: int, bbox_px: Optional[List[int]]
) -> Dict[str, Any]:
    """Find postprocess merge metadata for a table block (matched by page+bbox)."""
    if bbox_px is None:
        return {}
    for entry in merged_tables or []:
        if not isinstance(entry, dict):
            continue
        if entry.get("page") != page:
            continue
        ebbox = entry.get("bbox")
        if ebbox is not None and [int(v) for v in ebbox] == [int(v) for v in bbox_px]:
            return entry
    return {}


def build_ir(
    pages: List[PageResult],
    *,
    source_file: str,
    sha256: str,
    total_page_count: Optional[int] = None,
    backend: Optional[Dict[str, Any]] = None,
    capabilities: Optional[Dict[str, Any]] = None,
    output_dir: Optional[Path] = None,
    postprocess: Optional[PostprocessInfo] = None,
    crop_images: bool = True,
    options: Optional[Dict[str, Any]] = None,
    table_records: Optional[Dict[str, Dict[str, Any]]] = None,
    cells: bool = True,
    polygons: bool = True,
) -> Dict[str, Any]:
    """Build an ocr-ir/1 dict from per-page PaddleOCR results.

    ``pages`` must be ordered by page index.  When ``output_dir`` is given,
    image/chart/seal blocks are cropped to ``<output_dir>/block_images/`` and
    ``blocks[].image_path`` is set to the relative path.

    ``table_records`` maps table id (``p{page}-t{n}``) to the raw result of the
    table-recognition model run on that table's block region (see
    :func:`paddleocr_ir.cells.build_table_cells`).  When ``cells`` is true and
    a record is usable, ``table_cells[]`` and ``tables[].html`` are generated
    from the same cell grid (1.8's HTML is kept as ``tables[].html_vl18``).
    When ``polygons`` is true, ``blocks[].polygon`` is normalised from the raw
    ``block_quad`` and cell polygons are the rectangle corners of cell boxes.
    """
    pages = sorted(pages, key=lambda p: p.index)
    out_dir = Path(output_dir) if output_dir is not None else None
    warnings: List[str] = []
    table_records = table_records or {}

    # Capabilities are authoritative: a false capability suppresses the
    # corresponding data (e.g. rebuilding an old raw dir whose meta says
    # polygon=false must not emit polygons).
    caps = default_capabilities(**(capabilities or {}))
    if not caps.get("polygon", True):
        polygons = False
    if not caps.get("cell_bbox", True):
        cells = False
    caps["polygon"] = bool(polygons)
    caps["cell_bbox"] = bool(cells)

    ir_pages: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    all_cells: List[Dict[str, Any]] = []
    md_pages: List[str] = []
    merged_tables = postprocess.merged_tables if postprocess else []
    tables_with_cells = 0

    for page in pages:
        res = unwrap_result(page.raw)
        page_index = page.index
        ir_pages.append(
            {
                "index": page_index,
                "width": int(page.width),
                "height": int(page.height),
                "image": page.image,
            }
        )

        parsing = res.get("parsing_res_list")
        if not isinstance(parsing, list):
            parsing = []
        layout_boxes = _layout_boxes(res)

        raw_bboxes: List[Optional[List[int]]] = []
        labels: List[Optional[str]] = []
        for blk in parsing:
            if not isinstance(blk, dict):
                raw_bboxes.append(None)
                labels.append(None)
                continue
            raw_bboxes.append(to_int_bbox(blk.get("block_bbox")))
            labels.append(blk.get("block_label"))

        scores = match_layout_scores(raw_bboxes, labels, layout_boxes)
        orders = assign_orders(parsing)

        coord_w = int(page.coord_width or page.width or 0)
        coord_h = int(page.coord_height or page.height or 0)

        page_blocks: List[Dict[str, Any]] = []
        table_counter = 0
        for n, blk in enumerate(parsing):
            if not isinstance(blk, dict):
                continue
            block_id = f"p{page_index}-b{n}"
            raw_label = blk.get("block_label")
            source_label = str(raw_label).strip() if raw_label is not None else None
            if source_label == "":
                source_label = None
            block_type, sub_type = normalize_label(source_label)

            bbox_px = raw_bboxes[n]
            bbox_norm = normalize_bbox(bbox_px, page.width, page.height)
            if bbox_px is not None and bbox_norm is None:
                warnings.append(
                    f"{block_id}: could not normalize bbox with page size "
                    f"{page.width}x{page.height}"
                )
            if bbox_px is None and blk.get("block_bbox") is not None:
                warnings.append(f"{block_id}: malformed block_bbox ignored")

            order = orders[n] if n < len(orders) else n

            content = blk.get("block_content")
            if content is not None and not isinstance(content, str):
                content = str(content)
            text = content if content is not None else ""

            html = content if (block_type == "table" and content) else None

            image_path: Optional[str] = None
            if crop_images and is_crop_block(block_type, source_label):
                if bbox_px is None:
                    warnings.append(f"{block_id}: no bbox, image crop skipped")
                elif out_dir is None or page.image_abs_path is None:
                    warnings.append(
                        f"{block_id}: page image unavailable, image crop skipped"
                    )
                else:
                    rel = f"block_images/{block_id}.png"
                    ok = _crop_image(
                        Path(page.image_abs_path),
                        bbox_px,
                        coord_w,
                        coord_h,
                        out_dir / rel,
                    )
                    if ok:
                        image_path = rel
                    else:
                        warnings.append(f"{block_id}: image crop failed")

            block_polygon: Optional[List[List[float]]] = None
            if polygons:
                quad = blk.get("block_quad")
                if quad is None:
                    quad = blk.get("block_polygon_points")
                block_polygon = polygon_from_quad(quad, page.width, page.height)

            block = {
                "id": block_id,
                "page": page_index,
                "type": block_type,
                "sub_type": sub_type,
                "source_label": source_label,
                "bbox": bbox_norm,
                "source_bbox_px": bbox_px,
                "polygon": block_polygon,
                "text": text,
                "html": html,
                "order": order,
                "parent_table": None,
                "confidence": scores[n] if n < len(scores) else None,
                "image_path": image_path,
            }
            page_blocks.append(block)
            blocks.append(block)

            if block_type == "table":
                tid = f"p{page_index}-t{table_counter}"
                table_counter += 1
                html_vl18 = html
                table_html = html_vl18
                n_row, n_col = parse_table_shape(html_vl18)
                cells_source: Optional[str] = None
                if cells:
                    record = table_records.get(tid)
                    if isinstance(record, dict) and not record.get("error"):
                        table_res = record.get("table_res")
                        crop_bbox = record.get("crop_bbox_px") or [0, 0]
                        rot_meta = record.get("rotation") if isinstance(record.get("rotation"), dict) else {}
                        rot_steps = rot_meta.get("steps") or []
                        cell_res = build_rotated_table_cells(
                            tid,
                            page_index,
                            table_res if isinstance(table_res, dict) else {},
                            steps=rot_steps,
                            crop_offset=(crop_bbox[0], crop_bbox[1]),
                            page_width=page.width,
                            page_height=page.height,
                        )
                        if cell_res["ok"]:
                            table_html = cell_res["html"]
                            n_row = cell_res["n_row"]
                            n_col = cell_res["n_col"]
                            cells_source = "table_recognition_v2"
                            for c in cell_res["cells"]:
                                if not polygons:
                                    c["polygon"] = None
                                all_cells.append(c)
                            tables_with_cells += 1
                        else:
                            warnings.append(
                                f"{tid}: table cells unavailable ({cell_res['reason']}); "
                                f"falling back to PaddleOCR-VL HTML"
                            )
                    elif isinstance(record, dict) and record.get("error"):
                        warnings.append(f"{tid}: table recognition failed: {record['error']}")
                    else:
                        warnings.append(f"{tid}: no table recognition record; using PaddleOCR-VL HTML")
                merged = _find_merged_info(merged_tables, page_index, bbox_px)
                # optional rotation-correction metadata (extension fields)
                rotation_deg = 0.0
                rotation_source: Optional[str] = None
                record = table_records.get(tid)
                if isinstance(record, dict) and isinstance(record.get("rotation"), dict):
                    rot = record["rotation"]
                    try:
                        rotation_deg = normalize_angle(float(rot.get("angle_ccw", 0.0)))
                    except (TypeError, ValueError):
                        rotation_deg = 0.0
                    if rotation_deg != 0.0 or rot.get("steps"):
                        src = rot.get("source")
                        rotation_source = str(src) if src else None
                table_entry = {
                    "id": tid,
                    "page": page_index,
                    "block_id": block_id,
                    "bbox": bbox_norm,
                    "source_bbox_px": bbox_px,
                    "html": table_html,
                    "html_vl18": html_vl18,
                    "cells_source": cells_source,
                    "n_row": n_row,
                    "n_col": n_col,
                    "merged_across_pages": bool(merged.get("merged_across_pages", False)),
                    "continued_from": merged.get("continued_from"),
                    "rotation_deg": round(rotation_deg, 4),
                    "rotation_source": rotation_source,
                }
                tables.append(table_entry)

        if page.markdown_text is not None:
            md_pages.append(page.markdown_text)
        else:
            md_pages.append(_synthesize_page_markdown(page_blocks))

    markdown = "\n\n".join(m for m in md_pages if m is not None).strip()
    if markdown:
        markdown += "\n"

    pp_markdown: Optional[str] = None
    if postprocess is not None and postprocess.applied and postprocess.markdown_text is not None:
        pp_markdown = postprocess.markdown_text
        if pp_markdown and not pp_markdown.endswith("\n"):
            pp_markdown += "\n"

    doc: Dict[str, Any] = {
        "postprocess_markdown": pp_markdown,
        "postprocess": {
            "applied": bool(postprocess.applied) if postprocess else False,
            "merge_tables": bool(postprocess.merge_tables) if postprocess else False,
            "relevel_titles": bool(postprocess.relevel_titles) if postprocess else False,
        },
        "processed_page_indices": [p.index for p in pages],
        "cells": {
            "enabled": bool(cells),
            "polygons_enabled": bool(polygons),
            "tables_total": len(tables),
            "tables_with_cells": tables_with_cells,
            "cell_count": len(all_cells),
        },
        "warnings": warnings,
    }
    if options:
        doc["options"] = options

    caps = default_capabilities(**(capabilities or {}))
    if not polygons:
        caps["polygon"] = False
    if not cells:
        caps["cell_bbox"] = False

    ir: Dict[str, Any] = {
        "schema_version": SCHEMA_ID,
        "source": {
            "file": str(source_file),
            "sha256": sha256,
            "page_count": int(total_page_count if total_page_count is not None else len(pages)),
        },
        "backend": dict(backend) if backend else dict(DEFAULT_BACKEND),
        "capabilities": caps,
        "pages": ir_pages,
        "blocks": blocks,
        "tables": tables,
        "table_cells": all_cells,
        "markdown": markdown,
        "doc": doc,
    }
    return ir


def write_outputs(
    ir: Dict[str, Any], output_dir: Path, extra_files: Optional[List[str]] = None
) -> Dict[str, Path]:
    """Write ocr_ir.json / markdown.md / postprocess_markdown.md to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    ir_path = output_dir / "ocr_ir.json"
    with open(ir_path, "w", encoding="utf-8") as f:
        json.dump(ir, f, ensure_ascii=False, indent=2)
    paths["ir"] = ir_path

    md_path = output_dir / "markdown.md"
    md_path.write_text(ir.get("markdown") or "", encoding="utf-8")
    paths["markdown"] = md_path

    pp = (ir.get("doc") or {}).get("postprocess_markdown")
    if pp is not None:
        pp_path = output_dir / "postprocess_markdown.md"
        pp_path.write_text(pp, encoding="utf-8")
        paths["postprocess_markdown"] = pp_path

    return paths
