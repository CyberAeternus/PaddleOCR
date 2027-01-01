"""Prepare Jev scoring inputs from an ocr-ir/1 document.

Produces, under ``--out-dir``:

* ``<block_id>.png`` — the block region cropped from the IR's 200 DPI page
  image (``pages[].image``); the crop frame equals the IR coordinate frame.
* ``payloads.json`` — ``schema_version="jev-payloads/1"`` with

      {"doc", "source_ir", "generated_at", "candidate_policy",
       "items": [{"block_id", "page", "type", "category", "text_field",
                  "candidate", "candidate_chars", "image_file",
                  "image_base64"}],
       "skipped": [{"block_id", "page", "type", "reason"}]}

Category mapping (Jev ``category`` must match the real block type):

* ``type == "table"`` → ``category="table"``, candidate = the complete
  **same-source grid HTML** ``tables[].html`` (block ↔ table via
  ``tables[].block_id``); ``text_field="tables[].html"``.
* ``type == "formula"`` → ``category="formula"``, candidate = the complete
  LaTeX string in ``text``; ``text_field="text"``.
* other text-bearing block types (text, doc_title, paragraph_title, header,
  footer, page_number, list, table_caption, table_footnote, other) →
  ``category="text"``, candidate = the complete ``text``; ``text_field="text"``.
* image / seal / chart, empty text, empty table HTML, missing bbox or
  degenerate crop → skipped with a reason (recorded in ``skipped``).

Candidate policy: candidates are **complete block outputs** — never
fragments/truncations.  (If a VLM/short-answer candidate is ever used, it must
be aligned back to the complete block text before scoring; this module always
sends the complete text/HTML.)

Usage::

    python -m paddleocr_ir.jev_prepare --ir <ocr_ir.json> --out-dir <dir> [--doc name]
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PAYLOADS_SCHEMA = "jev-payloads/1"
TEXT_BLOCK_TYPES = frozenset(
    {
        "text",
        "doc_title",
        "paragraph_title",
        "header",
        "footer",
        "page_number",
        "list",
        "table_caption",
        "table_footnote",
        "other",
    }
)
CANDIDATE_POLICY = (
    "complete block candidate: text blocks use the full block.text; formula blocks use the "
    "full LaTeX block.text; table blocks use the complete same-source grid HTML tables[].html "
    "(block<->table via tables[].block_id). No fragments and no truncation."
)


TABLE_HTML_FIELDS = {"grid": ("html", "tables[].html"), "vl18": ("html_vl18", "tables[].html_vl18")}


def classify_block(
    block: Dict[str, Any],
    tables_by_block_id: Dict[str, Dict[str, Any]],
    table_html: str = "grid",
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """Return ``(category, candidate, text_field, skip_reason)`` for one IR block.

    ``table_html`` selects the table candidate: ``"grid"`` (default) uses the
    same-source grid HTML ``tables[].html`` (same grid as ``table_cells``);
    ``"vl18"`` uses the PaddleOCR-VL-1.8 VLM HTML ``tables[].html_vl18``.
    """
    btype = str(block.get("type") or "other")
    if btype == "table":
        tid = block.get("id")
        table = tables_by_block_id.get(tid)
        if table is None:
            return None, None, None, "table block has no matching tables[] entry"
        if table_html not in TABLE_HTML_FIELDS:
            raise ValueError(f"invalid table_html {table_html!r} (expected 'grid' or 'vl18')")
        key, field = TABLE_HTML_FIELDS[table_html]
        html = table.get(key)
        if not isinstance(html, str) or not html.strip():
            return None, None, None, f"empty table {key}"
        return "table", html, field, None
    if btype == "formula":
        text = block.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, None, None, "empty text"
        return "formula", text, "text", None
    if btype in TEXT_BLOCK_TYPES:
        text = block.get("text")
        if not isinstance(text, str) or not text.strip():
            return None, None, None, "empty text"
        return "text", text, "text", None
    return None, None, None, f"non_text_type:{btype}"


def crop_block_region(image, bbox: List[float], width: float, height: float):
    """Crop a block bbox (normalised to ``width``/``height``) from a PIL image.

    Returns ``(pil_crop, bbox_px)`` or ``(None, None)`` when the bbox is
    unusable after clamping.
    """
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    except (TypeError, ValueError):
        return None, None
    px = [x0 * width, y0 * height, x1 * width, y1 * height]
    ix0 = int(round(max(0.0, min(width, px[0]))))
    iy0 = int(round(max(0.0, min(height, px[1]))))
    ix1 = int(round(max(0.0, min(width, px[2]))))
    iy1 = int(round(max(0.0, min(height, px[3]))))
    if ix1 - ix0 < 1 or iy1 - iy0 < 1:
        return None, None
    return image.crop((ix0, iy0, ix1, iy1)), [ix0, iy0, ix1, iy1]


def prepare_inputs(
    ir_path: Path,
    out_dir: Path,
    doc: Optional[str] = None,
    table_html: str = "grid",
) -> Dict[str, Any]:
    """Write region PNGs + payloads.json; returns the payloads document.

    ``table_html``: ``"grid"`` (default, same-source ``tables[].html``) or
    ``"vl18"`` (PaddleOCR-VL-1.8 VLM ``tables[].html_vl18``).
    """
    from PIL import Image

    if table_html not in TABLE_HTML_FIELDS:
        raise ValueError(f"invalid table_html {table_html!r} (expected 'grid' or 'vl18')")

    ir_path = Path(ir_path).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(ir_path, "r", encoding="utf-8") as f:
        ir = json.load(f)
    pages = {int(p["index"]): p for p in ir.get("pages") or []}
    tables_by_block_id: Dict[str, Dict[str, Any]] = {}
    for t in ir.get("tables") or []:
        bid = t.get("block_id")
        if isinstance(bid, str):
            tables_by_block_id[bid] = t

    # cache open page images
    page_images: Dict[int, Any] = {}
    items: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    blocks = sorted(
        (ir.get("blocks") or []),
        key=lambda b: (int(b.get("page", 0) or 0), int(b.get("order", 0) or 0), str(b.get("id"))),
    )
    for block in blocks:
        bid = str(block.get("id") or "")
        page_idx = int(block.get("page", 0) or 0)
        btype = str(block.get("type") or "other")
        category, candidate, text_field, skip_reason = classify_block(block, tables_by_block_id, table_html)
        if skip_reason is not None:
            skipped.append({"block_id": bid, "page": page_idx, "type": btype, "reason": skip_reason})
            continue
        page = pages.get(page_idx)
        if page is None:
            skipped.append({"block_id": bid, "page": page_idx, "type": btype, "reason": "page not in pages[]"})
            continue
        bbox = block.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            skipped.append({"block_id": bid, "page": page_idx, "type": btype, "reason": "no bbox"})
            continue
        if page_idx not in page_images:
            img_path = (ir_path.parent / str(page.get("image") or "")).resolve()
            page_images[page_idx] = Image.open(img_path).convert("RGB")
            page_images[page_idx].load()
        im = page_images[page_idx]
        w, h = im.size
        crop, bbox_px = crop_block_region(im, list(bbox), float(w), float(h))
        if crop is None:
            skipped.append({"block_id": bid, "page": page_idx, "type": btype, "reason": "degenerate bbox"})
            continue
        png_name = f"{bid}.png"
        png_path = out_dir / png_name
        crop.save(png_path, format="PNG")
        png_bytes = png_path.read_bytes()
        items.append(
            {
                "block_id": bid,
                "page": page_idx,
                "type": btype,
                "category": category,
                "text_field": text_field,
                "candidate": candidate,
                "candidate_chars": len(candidate),
                "image_file": png_name,
                "image_base64": base64.b64encode(png_bytes).decode("ascii"),
                "region_bbox_px": bbox_px,
            }
        )

    payload = {
        "schema_version": PAYLOADS_SCHEMA,
        "doc": doc or ir_path.parent.name,
        "source_ir": str(ir_path),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "candidate_policy": CANDIDATE_POLICY
        + (
            ""
            if table_html == "grid"
            else " [table_html=vl18: table candidates use the PaddleOCR-VL-1.8 VLM HTML tables[].html_vl18]"
        ),
        "table_html": table_html,
        "items": items,
        "skipped": skipped,
    }
    with open(out_dir / "payloads.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Prepare Jev scoring inputs (PNG crops + payloads.json) from an ocr-ir/1 document")
    p.add_argument("--ir", required=True, help="path to ocr_ir.json (e.g. invoice1_cells_rot/ocr_ir.json)")
    p.add_argument("--out-dir", required=True, help="output dir for <block_id>.png + payloads.json")
    p.add_argument("--doc", default=None, help="document name recorded in payloads.json (default: IR parent dir name)")
    p.add_argument(
        "--table-html",
        choices=["grid", "vl18"],
        default="grid",
        help="table candidate source: grid (default: same-source tables[].html) or vl18 (tables[].html_vl18)",
    )
    args = p.parse_args(argv)
    try:
        payload = prepare_inputs(Path(args.ir), Path(args.out_dir), doc=args.doc, table_html=args.table_html)
    except Exception as exc:  # noqa: BLE001
        print(f"[jev_prepare] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    by_cat: Dict[str, int] = {}
    for it in payload["items"]:
        by_cat[it["category"]] = by_cat.get(it["category"], 0) + 1
    summary = {
        "ok": True,
        "doc": payload["doc"],
        "out_dir": str(Path(args.out_dir).resolve()),
        "items": len(payload["items"]),
        "by_category": by_cat,
        "skipped": len(payload["skipped"]),
        "payloads": str((Path(args.out_dir) / "payloads.json").resolve()),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
