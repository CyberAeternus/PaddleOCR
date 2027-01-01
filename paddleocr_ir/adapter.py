"""Build ocr-ir/1 documents from PaddleOCR-VL per-page results.

This module is deliberately free of any ``paddleocr`` / ``paddlex`` import so
the mapping logic can be unit-tested offline against saved raw result JSON.
"""

from __future__ import annotations

import difflib
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .cells import build_rotated_table_cells, build_table_cells, normalize_angle, polygon_from_quad
from .mapping import (
    CROP_TYPES,
    GEOMETRY_BBOX_MEDIAN_RATIO,
    GEOMETRY_BBOX_SHORT_HEIGHT_PX,
    GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT,
    TEXT_LIKE_LABELS,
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


def _block_height_px(block: Dict[str, Any]) -> Optional[float]:
    b = block.get("source_bbox_px")
    if isinstance(b, (list, tuple)) and len(b) == 4:
        try:
            return float(b[3]) - float(b[1])
        except (TypeError, ValueError):
            return None
    return None


def page_bbox_height_median(blocks: List[Dict[str, Any]]) -> Optional[float]:
    """Median bbox height (px) over all blocks of one page that carry a bbox."""
    heights = [h for h in (_block_height_px(b) for b in blocks) if h is not None]
    if not heights:
        return None
    heights.sort()
    n = len(heights)
    if n % 2 == 1:
        return heights[n // 2]
    return (heights[n // 2 - 1] + heights[n // 2]) / 2.0


def is_text_like_for_geometry(block_type: Optional[str], source_label: Optional[str]) -> bool:
    """Text-like blocks eligible for geometry flags (formula/table/image etc. are not)."""
    if block_type == "text":
        return True
    return (source_label or "").strip().lower() in TEXT_LIKE_LABELS


# ---------------------------------------------------------------------------
# block / page status (issue #8 B1; approximation of the 1.8 whole-page flow)
# ---------------------------------------------------------------------------
BLOCK_STATUS_OK = "ok"
BLOCK_STATUS_FAILED = "failed"
BLOCK_STATUS_SKIPPED_NO_VLM = "skipped_no_vlm"
BLOCK_STATUS_SKIPPED_SEAL = "skipped_seal"
BLOCK_STATUS_SKIPPED = "skipped"
BLOCK_STATUSES = (
    BLOCK_STATUS_OK,
    BLOCK_STATUS_FAILED,
    BLOCK_STATUS_SKIPPED_NO_VLM,
    BLOCK_STATUS_SKIPPED_SEAL,
    BLOCK_STATUS_SKIPPED,
)
PAGE_STATUSES = ("ok", "partial_failed", "failed")

# Raw labels that are cropped to block_images/ but never sent to the VLM
# (plain images and header/footer logo images).
IMAGE_ONLY_LABELS = frozenset({"image", "figure", "picture", "header_image", "footer_image"})


def block_status_for(
    block_type: Optional[str],
    source_label: Optional[str],
    *,
    chart_enabled: bool,
    seal_enabled: bool,
) -> str:
    """Derive ``blocks[].status`` for one PaddleOCR-VL block.

    PaddleOCR-VL-1.8 is a whole-page pipeline without per-block retry, so the
    status is a deterministic function of the block label and the enabled
    recognizers (approximation, never a fabricated per-block failure):

    * ``seal``  -> ``ok`` when seal recognition is enabled, else ``skipped_seal``
    * ``chart`` -> ``ok`` when chart recognition is enabled, else ``skipped``
    * ``image`` / ``header_image`` / ``footer_image`` -> ``skipped_no_vlm``
      (cropped only, never sent to the VLM)
    * everything else (text, titles, table, formula, ...) -> ``ok``
    """
    label = (source_label or "").strip().lower()
    if block_type == "seal" or label in ("seal", "stamp"):
        return BLOCK_STATUS_OK if seal_enabled else BLOCK_STATUS_SKIPPED_SEAL
    if block_type == "chart" or label == "chart":
        return BLOCK_STATUS_OK if chart_enabled else BLOCK_STATUS_SKIPPED
    if block_type == "image" or label in IMAGE_ONLY_LABELS:
        return BLOCK_STATUS_SKIPPED_NO_VLM
    return BLOCK_STATUS_OK


def page_status_from_block_statuses(statuses: List[str]) -> str:
    """``failed`` if every block failed, ``partial_failed`` if some failed, else ``ok``."""
    if not statuses:
        return "ok"
    failed = sum(1 for st in statuses if st == BLOCK_STATUS_FAILED)
    if failed == 0:
        return "ok"
    if failed >= len(statuses):
        return "failed"
    return "partial_failed"


def compute_geometry_flags(page_blocks: List[Dict[str, Any]]) -> None:
    """Set ``geometry_flags`` on all blocks of one page (in place; marker only).

    ``bbox_shorter_than_content``: text-like block with >= 2 non-empty content
    lines (split on ``\\n``) whose bbox height ``h`` (200 DPI px) is
    ``h < 45`` or ``h < page_median_block_height * 1.3``.  bbox/polygon are
    never changed here.
    """
    median = page_bbox_height_median(page_blocks)
    for block in page_blocks:
        flags: List[str] = []
        block["geometry_flags"] = flags
        if not is_text_like_for_geometry(block.get("type"), block.get("source_label")):
            continue
        text = block.get("text") or ""
        lines = [ln for ln in str(text).split("\n") if ln.strip()]
        if len(lines) < 2:
            continue
        h = _block_height_px(block)
        if h is None:
            continue
        if h < GEOMETRY_BBOX_SHORT_HEIGHT_PX or (
            median is not None and h < median * GEOMETRY_BBOX_MEDIAN_RATIO
        ):
            flags.append(GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT)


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


# ---------------------------------------------------------------------------
# optional line-level polygons (item 25 POC, --line-polys)
# ---------------------------------------------------------------------------
LINE_POLY_MATCH_MIN_SIM = 0.7
LINE_POLY_CONTAIN_MIN_LEN = 5


def _alnum_lower(text: Optional[str]) -> str:
    """Lower-case alphanumerics only (used to match block text lines to OCR lines)."""
    return "".join(ch for ch in str(text or "").lower() if ch.isalnum())


def line_text_match_score(expected: Optional[str], candidate: Optional[str]) -> float:
    """Similarity in [0, 1] between an expected block text line and an OCR line."""
    a = _alnum_lower(expected)
    b = _alnum_lower(candidate)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if (len(a) >= LINE_POLY_CONTAIN_MIN_LEN and a in b) or (
        len(b) >= LINE_POLY_CONTAIN_MIN_LEN and b in a
    ):
        return 0.8 + 0.19 * (min(len(a), len(b)) / float(max(len(a), len(b))))
    return difflib.SequenceMatcher(None, a, b).ratio()


def _line_bbox_and_poly(poly: Any) -> Optional[Dict[str, Any]]:
    """Return pixel bbox + points for one dt_poly (quad, >=3 points), else None."""
    if not isinstance(poly, (list, tuple)) or len(poly) < 3:
        return None
    pts: List[List[float]] = []
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if x != x or y != y:  # NaN
            continue
        pts.append([x, y])
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return {"pts": pts, "bbox": [min(xs), min(ys), max(xs), max(ys)]}


def _line_near_block(line_bbox: List[float], block_bbox: List[float]) -> bool:
    """Heuristic spatial proximity between a text line and a block bbox (px)."""
    lx0, ly0, lx1, ly1 = line_bbox
    bx0, by0, bx1, by1 = block_bbox
    bh = max(1.0, by1 - by0)
    lh = max(1.0, ly1 - ly0)
    vov = max(0.0, min(ly1, by1) - max(ly0, by0)) / max(1e-6, min(bh, lh))
    hgap = max(0.0, bx0 - lx1, lx0 - bx1)
    if vov >= 0.5 and hgap <= max(120.0, 3.0 * bh):
        return True
    hov = max(0.0, min(lx1, bx1) - max(lx0, bx0)) / max(1e-6, lx1 - lx0)
    vgap = max(0.0, by0 - ly1, ly0 - by1)
    if hov >= 0.5 and vgap <= max(60.0, 2.0 * bh):
        return True
    return False


def attribute_line_polys(
    page_blocks: List[Dict[str, Any]],
    line_record: Dict[str, Any],
    page_width: int,
    page_height: int,
) -> Dict[str, Any]:
    """Attribute PP-StructureV3 line boxes (dt_polys) to text-like blocks of one page.

    Pass 1: a line whose centre falls inside a text-like block bbox (or whose
    area is >= 50% covered by it) belongs to that block.
    Pass 2: for block text lines not covered by pass 1 (e.g. blocks whose bbox
    only frames the first line), unassigned lines that are spatially adjacent
    to the block bbox and whose OCR text matches the expected block text line
    (``line_text_match_score >= LINE_POLY_MATCH_MIN_SIM``) are attributed.

    Returns ``{"blocks": {block_id: {"polygons": [...], "line_indices": [...],
    "line_texts": [...], "union_bbox_px": [x0,y0,x1,y1] | None}},
    "stats": {...}}``.  Polygons are normalised ``[[x, y] * 4]`` (page frame).
    """
    blocks_out: Dict[str, Any] = {}
    stats = {
        "lines_total": 0,
        "lines_valid": 0,
        "lines_assigned_pass1": 0,
        "lines_assigned_pass2": 0,
        "lines_reassigned_pass2": 0,
        "blocks_text_like": 0,
        "blocks_with_lines": 0,
    }
    rec = line_record if isinstance(line_record, dict) else {}
    raw_polys = rec.get("dt_polys_px") or []
    raw_texts = rec.get("rec_texts") or []
    img_w = float(rec.get("image_width") or page_width or 0)
    img_h = float(rec.get("image_height") or page_height or 0)
    pw = float(page_width or 0)
    ph = float(page_height or 0)
    stats["lines_total"] = len(raw_polys)
    if pw <= 0 or ph <= 0:
        return {"blocks": blocks_out, "stats": stats}
    sx = pw / img_w if img_w > 0 else 1.0
    sy = ph / img_h if img_h > 0 else 1.0

    lines: List[Dict[str, Any]] = []
    for i, poly in enumerate(raw_polys):
        info = _line_bbox_and_poly(poly)
        if info is None:
            continue
        pts = [[p[0] * sx, p[1] * sy] for p in info["pts"]]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        bbox = [min(xs), min(ys), max(xs), max(ys)]
        text = raw_texts[i] if i < len(raw_texts) else ""
        lines.append(
            {
                "idx": len(lines),
                "src_idx": i,
                "bbox": bbox,
                "norm_poly": [[round(x / pw, 6), round(y / ph, 6)] for x, y in pts],
                "text": str(text or ""),
            }
        )
    stats["lines_valid"] = len(lines)

    text_blocks: List[Dict[str, Any]] = []
    for b in page_blocks:
        bid = b.get("id")
        bb = b.get("source_bbox_px")
        if (
            isinstance(bid, str)
            and is_text_like_for_geometry(b.get("type"), b.get("source_label"))
            and isinstance(bb, (list, tuple))
            and len(bb) == 4
        ):
            text_blocks.append(b)
            blocks_out[bid] = {"polygons": [], "line_indices": [], "line_texts": [], "union_bbox_px": None}
    stats["blocks_text_like"] = len(text_blocks)

    def _area(b: List[float]) -> float:
        return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])

    def _inter(a: List[float], b: List[float]) -> float:
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
            0.0, min(a[3], b[3]) - max(a[1], b[1])
        )

    assigned: Dict[str, List[int]] = {b["id"]: [] for b in text_blocks}
    owner: Dict[int, str] = {}

    # Pass 1: containment / centre inside
    for ln in lines:
        lb = ln["bbox"]
        cx = (lb[0] + lb[2]) / 2.0
        cy = (lb[1] + lb[3]) / 2.0
        cands: List[Tuple[float, str]] = []
        for b in text_blocks:
            bb = [float(v) for v in b["source_bbox_px"]]
            if bb[0] - 1e-6 <= cx <= bb[2] + 1e-6 and bb[1] - 1e-6 <= cy <= bb[3] + 1e-6:
                cands.append((_area(bb), b["id"]))
        chosen: Optional[str] = None
        if cands:
            cands.sort()
            chosen = cands[0][1]
        else:
            la = max(1e-6, _area(lb))
            best = 0.0
            for b in text_blocks:
                bb = [float(v) for v in b["source_bbox_px"]]
                frac = _inter(lb, bb) / la
                if frac > best:
                    best = frac
                    chosen = b["id"]
            if best < 0.5:
                chosen = None
        if chosen is not None and ln["idx"] not in owner:
            owner[ln["idx"]] = chosen
            assigned[chosen].append(ln["idx"])
            stats["lines_assigned_pass1"] += 1

    # Pass 2: recover lines outside the bbox (or inside another block whose own
    # text does not claim the line) by text match + proximity.
    expected_by_block: Dict[str, List[str]] = {}
    for b in text_blocks:
        expected_by_block[b["id"]] = [
            ln_.strip() for ln_ in str(b.get("text") or "").split("\n") if ln_.strip()
        ]

    def _block_claims(bid: Optional[str], line_text: str) -> bool:
        if bid is None:
            return False
        return any(
            line_text_match_score(exp, line_text) >= LINE_POLY_MATCH_MIN_SIM
            for exp in expected_by_block.get(bid, [])
        )

    proposals: List[Tuple[float, float, str, int, int]] = []
    for b in text_blocks:
        bid = b["id"]
        bb = [float(v) for v in b["source_bbox_px"]]
        expected = expected_by_block.get(bid) or []
        if not expected:
            continue
        covered = [False] * len(expected)
        for li in assigned[bid]:
            for ei, exp in enumerate(expected):
                if covered[ei]:
                    continue
                if line_text_match_score(exp, lines[li]["text"]) >= LINE_POLY_MATCH_MIN_SIM:
                    covered[ei] = True
        if all(covered):
            continue
        for ei, exp in enumerate(expected):
            if covered[ei]:
                continue
            for ln in lines:
                li = ln["idx"]
                if li in owner and _block_claims(owner[li], ln["text"]):
                    continue
                if not _line_near_block(ln["bbox"], bb):
                    continue
                sc = line_text_match_score(exp, ln["text"])
                if sc < LINE_POLY_MATCH_MIN_SIM:
                    continue
                lb = ln["bbox"]
                gapx = max(0.0, bb[0] - lb[2], lb[0] - bb[2])
                gapy = max(0.0, bb[1] - lb[3], lb[1] - bb[3])
                dist = (gapx * gapx + gapy * gapy) ** 0.5
                proposals.append((-sc, dist, bid, ei, li))
    proposals.sort()
    done_exp = set()
    for neg_sc, dist, bid, ei, li in proposals:
        if (bid, ei) in done_exp:
            continue
        cur = owner.get(li)
        if cur is not None:
            if cur == bid or _block_claims(cur, lines[li]["text"]):
                continue
            # Reassign a line that sits inside another block whose own text
            # does not claim it (e.g. 1.8 emitted an empty-text block for the
            # continuation lines of a multi-line block).
            if li in assigned.get(cur, []):
                assigned[cur].remove(li)
            stats["lines_reassigned_pass2"] += 1
        owner[li] = bid
        assigned[bid].append(li)
        done_exp.add((bid, ei))
        stats["lines_assigned_pass2"] += 1

    # Reading order within the block: same-row lines by x, rows by y
    for bid, idxs in assigned.items():
        if not idxs:
            continue

        def _key(li: int) -> Tuple[float, float]:
            lb = lines[li]["bbox"]
            cy = (lb[1] + lb[3]) / 2.0
            cx = (lb[0] + lb[2]) / 2.0
            return (round(cy / 12.0), cx)

        ordered = sorted(idxs, key=_key)
        info = blocks_out[bid]
        info["line_indices"] = ordered
        info["polygons"] = [lines[li]["norm_poly"] for li in ordered]
        info["line_texts"] = [lines[li]["text"] for li in ordered]
        xs = [c for li in ordered for c in (lines[li]["bbox"][0], lines[li]["bbox"][2])]
        ys = [c for li in ordered for c in (lines[li]["bbox"][1], lines[li]["bbox"][3])]
        info["union_bbox_px"] = [min(xs), min(ys), max(xs), max(ys)]
        stats["blocks_with_lines"] += 1
    return {"blocks": blocks_out, "stats": stats}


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
    line_records: Optional[Dict[int, Dict[str, Any]]] = None,
    line_polys: bool = False,
    cells_source_label: str = "table_recognition_v2",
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
    caps["block_polygon"] = bool(polygons)
    caps["cell_bbox"] = bool(cells)
    chart_enabled = bool(caps.get("chart_to_table"))
    seal_enabled = bool(caps.get("seal"))
    block_status_counts: Dict[str, int] = {}
    page_status_counts: Dict[str, int] = {}
    line_records = line_records or {}
    line_enabled = bool(line_polys or line_records)
    line_stats_total = {
        "enabled": bool(line_polys),
        "pages_with_lines": 0,
        "lines_total": 0,
        "lines_valid": 0,
        "lines_assigned_pass1": 0,
        "lines_assigned_pass2": 0,
        "lines_reassigned_pass2": 0,
        "blocks_text_like": 0,
        "blocks_with_lines": 0,
    }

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
        page_entry: Dict[str, Any] = {
            "index": page_index,
            "width": int(page.width),
            "height": int(page.height),
            "image": page.image,
            "status": "ok",
        }
        ir_pages.append(page_entry)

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
                "status": block_status_for(
                    block_type,
                    source_label,
                    chart_enabled=chart_enabled,
                    seal_enabled=seal_enabled,
                ),
                "geometry_flags": [],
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
                        rec_engine = record.get("ocr_engine") or (options or {}).get("ocr_engine")
                        if rec_engine not in ("ppocrv4", "ppocrv6"):
                            rec_engine = None
                        conf_source = f"{rec_engine}_rec" if rec_engine else None
                        cell_res = build_rotated_table_cells(
                            tid,
                            page_index,
                            table_res if isinstance(table_res, dict) else {},
                            steps=rot_steps,
                            crop_offset=(crop_bbox[0], crop_bbox[1]),
                            page_width=page.width,
                            page_height=page.height,
                            confidence_source=conf_source,
                        )
                        if cell_res["ok"]:
                            table_html = cell_res["html"]
                            n_row = cell_res["n_row"]
                            n_col = cell_res["n_col"]
                            cells_source = str(cells_source_label or "table_recognition_v2")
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

        # Marker only (item 19): flag text-like blocks whose bbox is shorter
        # than their multi-line content.  Never modifies bbox/polygon.
        compute_geometry_flags(page_blocks)

        # Block/page status (issue #8 B1): approximation for the 1.8 whole-page
        # flow (skipped_* per label + enabled recognizers; no per-block retry).
        page_status = page_status_from_block_statuses([b.get("status", "ok") for b in page_blocks])
        page_entry["status"] = page_status
        page_status_counts[page_status] = page_status_counts.get(page_status, 0) + 1
        for b in page_blocks:
            st = b.get("status", "ok")
            block_status_counts[st] = block_status_counts.get(st, 0) + 1

        # Optional line-level polygons (item 25 POC, --line-polys): attribute
        # PP-StructureV3 dt_polys lines to text-like blocks (extension field
        # ``blocks[].line_polygons``; bbox/polygon are never modified).
        if line_enabled:
            for b in page_blocks:
                if is_text_like_for_geometry(b.get("type"), b.get("source_label")):
                    b["line_polygons"] = []
                else:
                    b["line_polygons"] = None
            rec = line_records.get(page_index)
            if isinstance(rec, dict) and not rec.get("error"):
                lres = attribute_line_polys(page_blocks, rec, page.width, page.height)
                line_stats_total["pages_with_lines"] += 1
                ls = lres["stats"]
                for k in (
                    "lines_total",
                    "lines_valid",
                    "lines_assigned_pass1",
                    "lines_assigned_pass2",
                    "lines_reassigned_pass2",
                    "blocks_text_like",
                    "blocks_with_lines",
                ):
                    line_stats_total[k] += int(ls.get(k, 0))
                for b in page_blocks:
                    info = lres["blocks"].get(b.get("id"))
                    if info is not None and b.get("line_polygons") is not None:
                        b["line_polygons"] = info["polygons"]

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
        "status_counts": {
            "blocks": dict(sorted(block_status_counts.items())),
            "pages": dict(sorted(page_status_counts.items())),
        },
    }
    if line_enabled:
        doc["line_polys"] = line_stats_total
    if options:
        doc["options"] = options

    caps = default_capabilities(**(capabilities or {}))
    if not polygons:
        caps["polygon"] = False
        caps["block_polygon"] = False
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
