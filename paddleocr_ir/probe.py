"""Lightweight input probe for scene-adaptive routing (``--probe``).

Output schema: ``ocr-probe/1``.

The probe never imports/loads the PaddleOCR-VL-1.8 pipeline or the table
recognition pipeline.  It only uses:

* ``pypdfium2`` — PDF page count / page sizes, text layer extraction (text +
  per-character boxes) and 200 DPI page rendering;
* ``PIL`` — image inputs / saving temporary page PNGs;
* optionally (``--orientation auto``) the 6.6 MB ``PP-LCNet_x1_0_doc_ori``
  orientation classifier via ``DocImgOrientationClassification(device="cpu")``
  — a lazy import, CPU only, so the probe allocates no GPU memory.

Definitions (also documented in README §3.12):

* ``text_layer.ratio`` = ``pages_with_text / selected_pages`` where a page is
  "with text" when its extracted text has >= ``MIN_TEXT_CHARS_PER_PAGE`` (20)
  non-whitespace characters.  ``selected_pages`` are the ``--pages`` subset
  (all pages by default).
* ``scanned`` = ``text_layer.ratio < SCANNED_TEXT_RATIO_THRESHOLD`` (0.1).
* ``garbled_ratio`` = fraction of non-whitespace text-layer characters that
  are U+FFFD or Unicode categories Cc/Cf/Co/Cs/Cn.
* ``script_hint`` ratios are fractions of all non-whitespace text-layer
  characters (digits/punctuation included in the denominator):
  ``cjk_ratio`` = common Han (U+4E00–9FFF, U+F900–FAFF) + rare Han,
  ``latin_ratio`` = Latin letters, ``rare_char_ratio`` = rare Han
  (CJK Ext A U+3400–4DBF, Ext B–F U+20000–2FA1F, Ext G–H U+30000–323AF).
  ``scripts`` lists detected script families (e.g. ["han", "latin"]).
* ``page_sizes`` = 200 DPI rendered pixel size: ``ceil(pt * 200 / 72)``,
  which matches ``pypdfium2`` ``page.render(scale=200/72)`` output size.
* ``table_hint``: ``likely`` when the text layer shows a column-aligned table
  (>=3 rows with >=3 segments aligned on >=3 x-positions), otherwise
  ``unknown`` (scans and prose are always ``unknown``; ``known`` is reserved
  and never emitted by this probe).
* ``doc_orientation_dist`` counts sampled pages whose classifier confidence is
  >= ``ORIENTATION_MIN_SCORE`` (0.5) under the CCW angle label of
  ``PP-LCNet_x1_0_doc_ori``; low-confidence / failed pages are listed in
  ``notes`` instead.  ``orientation_sampled_pages`` = number of pages counted.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PROBE_SCHEMA = "ocr-probe/1"
PROBE_DPI = 200
MIN_TEXT_CHARS_PER_PAGE = 20
SCANNED_TEXT_RATIO_THRESHOLD = 0.1
ORIENTATION_MODEL = "PP-LCNet_x1_0_doc_ori"
ORIENTATION_MIN_SCORE = 0.5
DEFAULT_MAX_ORIENT_PAGES = 5

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
CANONICAL_ORIENTATIONS = (0, 90, 180, 270)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def nonws_chars(text: str) -> int:
    return sum(1 for c in text if not c.isspace())


def garbled_ratio(text: str) -> float:
    """Fraction of non-whitespace chars that are U+FFFD / control / private / unassigned."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    bad = 0
    for c in chars:
        if c == "\ufffd":
            bad += 1
            continue
        if unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs", "Cn"):
            bad += 1
    return round(bad / float(len(chars)), 6)


def text_layer_metrics(page_texts: Sequence[str]) -> Dict[str, Any]:
    """Compute the ``text_layer`` block over the selected pages' texts."""
    total_pages = len(page_texts)
    counts = [nonws_chars(t or "") for t in page_texts]
    pages_with_text = sum(1 for c in counts if c >= MIN_TEXT_CHARS_PER_PAGE)
    ratio = round(pages_with_text / float(total_pages), 4) if total_pages else 0.0
    chars_total = int(sum(counts))
    avg = round(chars_total / float(total_pages), 1) if total_pages else 0.0
    garbled = garbled_ratio("\n".join(t or "" for t in page_texts))
    return {
        "pages_with_text": pages_with_text,
        "ratio": ratio,
        "chars_total": chars_total,
        "chars_per_page_avg": avg,
        "garbled_ratio": garbled,
    }


def is_scanned(text_layer_ratio: float) -> bool:
    return float(text_layer_ratio) < SCANNED_TEXT_RATIO_THRESHOLD


# ---------------------------------------------------------------------------
# script hint
# ---------------------------------------------------------------------------
_SCRIPT_PREFIXES: Tuple[Tuple[str, str], ...] = (
    ("LATIN", "latin"),
    ("CYRILLIC", "cyrillic"),
    ("GREEK", "greek"),
    ("HIRAGANA", "kana"),
    ("KATAKANA", "kana"),
    ("HANGUL", "hangul"),
    ("ARABIC", "arabic"),
    ("HEBREW", "hebrew"),
    ("DEVANAGARI", "devanagari"),
    ("BENGALI", "bengali"),
    ("THAI", "thai"),
    ("ARMENIAN", "armenian"),
    ("GEORGIAN", "georgian"),
    ("TAMIL", "tamil"),
    ("TELUGU", "telugu"),
    ("MYANMAR", "myanmar"),
    ("KHMER", "khmer"),
    ("LAO", "lao"),
)


def _is_han_name(name: str) -> bool:
    return "CJK UNIFIED IDEOGRAPH" in name or "CJK COMPATIBILITY IDEOGRAPH" in name


def _is_common_han(cp: int) -> bool:
    return 0x4E00 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF


def _is_rare_han(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x20000 <= cp <= 0x2FA1F
        or 0x30000 <= cp <= 0x323AF
    )


def script_hint(text: str) -> Dict[str, Any]:
    """CJK / Latin / rare-character ratios and detected script families."""
    chars = [c for c in (text or "") if not c.isspace()]
    total = len(chars)
    if total == 0:
        return {"cjk_ratio": 0.0, "latin_ratio": 0.0, "rare_char_ratio": 0.0, "scripts": []}
    cjk = latin = rare = 0
    scripts = set()
    for ch in chars:
        cp = ord(ch)
        name = unicodedata.name(ch, "")
        if _is_han_name(name) or _is_rare_han(cp) or _is_common_han(cp):
            scripts.add("han")
            if _is_rare_han(cp):
                rare += 1
            else:
                cjk += 1
            continue
        matched = False
        for prefix, script in _SCRIPT_PREFIXES:
            if name.startswith(prefix):
                scripts.add(script)
                if script == "latin":
                    latin += 1
                matched = True
                break
        if matched:
            continue
        # Unknown letter-bearing script (category L*) -> "other"
        if unicodedata.category(ch).startswith("L"):
            scripts.add("other")
    return {
        "cjk_ratio": round((cjk + rare) / float(total), 4),
        "latin_ratio": round(latin / float(total), 4),
        "rare_char_ratio": round(rare / float(total), 4),
        "scripts": sorted(scripts),
    }


# ---------------------------------------------------------------------------
# table hint from text-layer character boxes
# ---------------------------------------------------------------------------
def table_hint_from_char_boxes(
    char_boxes: Iterable[Sequence[Any]],
    *,
    min_rows: int = 3,
    min_cols: int = 3,
) -> str:
    """Return ``"likely"`` when char boxes show a column-aligned table, else ``"unknown"``.

    ``char_boxes`` items: ``(ch, x0, y0, x1, y1)`` in page points (any consistent
    y direction).  Heuristic:
      1. group characters into text lines by y-centre (tolerance 0.5×median char height);
      2. split a line into segments where the horizontal gap exceeds
         ``max(1.5×char_height, 6pt)`` (word spaces stay inside one segment);
      3. keep lines with >= ``min_cols`` segments; cluster segment left-x
         positions (tolerance 0.75×char height);
      4. ``likely`` if >= ``min_cols`` x-clusters each occur on >= ``min_rows`` lines.
    """
    boxes: List[Tuple[float, float, float, float]] = []
    for item in char_boxes or []:
        try:
            ch = item[0]
            x0, y0, x1, y1 = (float(item[1]), float(item[2]), float(item[3]), float(item[4]))
        except (TypeError, ValueError, IndexError):
            continue
        if not ch or str(ch).isspace():
            continue
        if not (x1 > x0 and y1 > y0):
            continue
        boxes.append((x0, y0, x1, y1))
    if len(boxes) < min_rows * min_cols * 2:
        return "unknown"

    heights = sorted(b[3] - b[1] for b in boxes)
    h = heights[len(heights) // 2]
    if h <= 0:
        return "unknown"

    y_tol = max(2.0, 0.5 * h)
    order = sorted(range(len(boxes)), key=lambda i: (boxes[i][1] + boxes[i][3]) / 2.0)
    lines: List[Dict[str, Any]] = []
    for i in order:
        yc = (boxes[i][1] + boxes[i][3]) / 2.0
        if lines and abs(yc - lines[-1]["y"]) <= y_tol:
            lines[-1]["boxes"].append(boxes[i])
        else:
            lines.append({"y": yc, "boxes": [boxes[i]]})

    gap_threshold = max(1.5 * h, 6.0)
    tabular_lines: List[List[float]] = []
    for ln in lines:
        bs = sorted(ln["boxes"], key=lambda b: b[0])
        segs: List[List[Tuple[float, float, float, float]]] = [[bs[0]]]
        for b in bs[1:]:
            if b[0] - segs[-1][-1][2] > gap_threshold:
                segs.append([b])
            else:
                segs[-1].append(b)
        if len(segs) >= min_cols:
            tabular_lines.append([min(b[0] for b in s) for s in segs])
    if len(tabular_lines) < min_rows:
        return "unknown"

    x_tol = max(2.0, 0.75 * h)
    all_lefts = sorted(x for lefts in tabular_lines for x in lefts)
    clusters: List[List[float]] = []
    for x in all_lefts:
        if clusters and x - clusters[-1][-1] <= x_tol:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    column_clusters = 0
    for cl in clusters:
        lo, hi = min(cl) - x_tol, max(cl) + x_tol
        n_lines = sum(1 for lefts in tabular_lines if any(lo <= x <= hi for x in lefts))
        if n_lines >= min_rows:
            column_clusters += 1
    return "likely" if column_clusters >= min_cols else "unknown"


# ---------------------------------------------------------------------------
# orientation sampling / summary (pure parts)
# ---------------------------------------------------------------------------
def sample_page_indices(indices: Sequence[int], max_n: int) -> List[int]:
    """Deterministically pick up to ``max_n`` page indices (evenly spaced, order kept)."""
    idx = list(indices)
    if max_n <= 0 or not idx:
        return []
    if len(idx) <= max_n:
        return idx
    if max_n == 1:
        return [idx[0]]
    picks: List[int] = []
    last = len(idx) - 1
    for i in range(max_n):
        pos = int(round(i * last / float(max_n - 1)))
        pos = max(0, min(last, pos))
        picks.append(idx[pos])
    # de-duplicate while preserving order
    seen = set()
    out = []
    for p in picks:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _canonical_orientation(angle: Optional[float]) -> Optional[int]:
    if angle is None:
        return None
    try:
        a = float(angle) % 360.0
    except (TypeError, ValueError):
        return None
    for cand in CANONICAL_ORIENTATIONS:
        if abs(a - cand) < 1e-3 or abs(a - cand - 360.0) < 1e-3:
            return cand
    return None


def summarize_orientation(
    predictions: Sequence[Tuple[int, Optional[float], Optional[float]]]
) -> Dict[str, Any]:
    """Summarise ``(page_index, label_angle_ccw, score)`` classifier predictions."""
    dist = {"0": 0, "90": 0, "180": 0, "270": 0}
    notes: List[str] = []
    sampled = 0
    for page_idx, angle, score in predictions:
        if angle is None:
            notes.append(f"orientation: page {page_idx} classifier produced no result")
            continue
        canon = _canonical_orientation(angle)
        if canon is None:
            notes.append(f"orientation: page {page_idx} non-canonical label {angle!r} ignored")
            continue
        if score is None or float(score) < ORIENTATION_MIN_SCORE:
            notes.append(
                f"orientation: page {page_idx} low confidence "
                f"{'n/a' if score is None else round(float(score), 3)} (label {canon}); ignored"
            )
            continue
        dist[str(canon)] += 1
        sampled += 1
    return {"dist": dist, "sampled_pages": sampled, "notes": notes}


# ---------------------------------------------------------------------------
# native extraction (pypdfium2 / PIL)
# ---------------------------------------------------------------------------
def _pdf_extract(
    path: Path,
    pages_spec: Optional[str],
    dpi: int = PROBE_DPI,
) -> Dict[str, Any]:
    """Return page count, all page sizes (200 DPI px) and text/charboxes of selected pages."""
    import pypdfium2 as pdfium

    from .runner import parse_pages_arg

    pdf = pdfium.PdfDocument(str(path))
    try:
        total = len(pdf)
        selected = parse_pages_arg(pages_spec, total) or list(range(total))
        page_sizes: List[List[int]] = []
        for i in range(total):
            page = pdf[i]
            try:
                w_pt, h_pt = page.get_size()
            finally:
                close = getattr(page, "close", None)
                if callable(close):
                    close()
            page_sizes.append(
                [
                    int(math.ceil(float(w_pt) * dpi / 72.0)),
                    int(math.ceil(float(h_pt) * dpi / 72.0)),
                ]
            )
        page_texts: List[str] = []
        page_chars: List[List[Tuple[str, float, float, float, float]]] = []
        for idx in selected:
            page = pdf[idx]
            tp = None
            try:
                tp = page.get_textpage()
                n = tp.count_chars()
                text = tp.get_text_range()
                chars: List[Tuple[str, float, float, float, float]] = []
                for k in range(min(n, len(text))):
                    ch = text[k]
                    if ch.isspace():
                        continue
                    try:
                        box = tp.get_charbox(k)
                    except Exception:
                        box = None
                    if box is None:
                        continue
                    chars.append((ch, float(box[0]), float(box[1]), float(box[2]), float(box[3])))
                page_texts.append(text)
                page_chars.append(chars)
            finally:
                if tp is not None:
                    close = getattr(tp, "close", None)
                    if callable(close):
                        close()
                close = getattr(page, "close", None)
                if callable(close):
                    close()
        return {
            "total_pages": total,
            "selected": selected,
            "page_sizes": page_sizes,
            "page_texts": page_texts,
            "page_chars": page_chars,
        }
    finally:
        pdf.close()


def _image_info(path: Path, pages_spec: Optional[str]) -> Dict[str, Any]:
    from PIL import Image

    from .runner import parse_pages_arg

    parse_pages_arg(pages_spec, 1)  # validates the spec against 1 page
    with Image.open(path) as im:
        w, h = im.size
    return {
        "total_pages": 1,
        "selected": [0],
        "page_sizes": [[int(w), int(h)]],
        "page_texts": [""],
        "page_chars": [[]],
    }


def _render_pages_to_pngs(path: Path, native_format: str, page_indices: Sequence[int], dpi: int, tmpdir: Path) -> List[Path]:
    """Render the given pages (PDF) or copy the image path; return PNG paths."""
    if native_format == "image":
        return [path]
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    out: List[Path] = []
    try:
        for idx in page_indices:
            page = pdf[idx]
            try:
                bitmap = page.render(scale=float(dpi) / 72.0)
                try:
                    img = bitmap.to_pil().convert("RGB")
                finally:
                    close = getattr(bitmap, "close", None)
                    if callable(close):
                        close()
            finally:
                close = getattr(page, "close", None)
                if callable(close):
                    close()
            p = tmpdir / f"page_{idx}.png"
            img.save(p, format="PNG")
            out.append(p)
    finally:
        pdf.close()
    return out


# ---------------------------------------------------------------------------
# orientation classifier (lazy, CPU only)
# ---------------------------------------------------------------------------
class _CpuOrientationClassifier:
    def __init__(self) -> None:
        from paddleocr import DocImgOrientationClassification

        self.model = DocImgOrientationClassification(device="cpu")

    def predict_path(self, png_path: Path) -> Tuple[Optional[float], Optional[float]]:
        outs = list(self.model.predict(str(png_path)))
        if not outs:
            return None, None
        r = outs[0]
        j = r.json
        if callable(j):
            j = j()
        res = j.get("res", j) if isinstance(j, dict) else {}
        labels = res.get("label_names") or []
        scores = res.get("scores") or []
        if not labels:
            return None, None
        try:
            angle = float(labels[0])
        except (TypeError, ValueError):
            return None, None
        score = float(scores[0]) if scores else None
        return angle, score


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------
def probe_input(
    input_path: Path,
    *,
    pages: Optional[str] = None,
    orientation: str = "auto",
    max_orient_pages: int = DEFAULT_MAX_ORIENT_PAGES,
    dpi: int = PROBE_DPI,
    log=None,
) -> Dict[str, Any]:
    """Run the lightweight probe and return the ``ocr-probe/1`` dict."""
    t_start = time.perf_counter()
    path = Path(input_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")
    if orientation not in ("auto", "off"):
        raise ValueError(f"invalid --orientation: {orientation!r} (expected 'auto' or 'off')")
    if not isinstance(max_orient_pages, int) or isinstance(max_orient_pages, bool) or max_orient_pages < 0:
        raise ValueError(f"invalid --max-orient-pages: {max_orient_pages!r}")
    if dpi <= 0:
        raise ValueError(f"invalid dpi: {dpi}")

    notes: List[str] = []
    suffix = path.suffix.lower()
    sha = sha256_file(path)

    if suffix in PDF_SUFFIXES:
        native_format = "pdf"
        info = _pdf_extract(path, pages, dpi=dpi)
    elif suffix in IMAGE_SUFFIXES:
        native_format = "image"
        info = _image_info(path, pages)
    else:
        native_format = suffix.lstrip(".") or "unknown"
        info = {
            "total_pages": 0,
            "selected": [],
            "page_sizes": [],
            "page_texts": [],
            "page_chars": [],
        }
        notes.append(
            f"unsupported native format '.{native_format}': only pdf/image are inspected; "
            "text_layer/table_hint/script_hint/orientation left empty"
        )

    total_pages = int(info["total_pages"])
    selected = list(info["selected"])
    page_texts = list(info["page_texts"])
    page_chars = list(info["page_chars"])

    if native_format in ("pdf", "image") and pages:
        notes.append(
            f"page selection: {pages!r} -> {len(selected)} selected page(s) "
            f"of {total_pages}; text_layer/orientation use the selected pages, "
            "source.page_count/page_sizes describe the whole document"
        )

    text_metrics = text_layer_metrics(page_texts)
    if total_pages == 0:
        scanned = False
    else:
        scanned = is_scanned(text_metrics["ratio"])
        notes.append(
            f"scanned={scanned} (text_layer.ratio={text_metrics['ratio']} "
            f"{'<' if scanned else '>='} {SCANNED_TEXT_RATIO_THRESHOLD}; "
            f"page counts as text-bearing at >= {MIN_TEXT_CHARS_PER_PAGE} non-ws chars)"
        )

    # table hint
    table_hint = "unknown"
    if not scanned and native_format in ("pdf", "image"):
        if any(
            table_hint_from_char_boxes(chars) == "likely" for chars in page_chars
        ):
            table_hint = "likely"

    # script hint
    all_text = "\n".join(t or "" for t in page_texts)
    script = script_hint(all_text)

    # orientation
    dist = {"0": 0, "90": 0, "180": 0, "270": 0}
    orientation_source = "skipped"
    orientation_sampled = 0
    if orientation == "off":
        notes.append("orientation: skipped (--orientation off)")
    elif native_format not in ("pdf", "image") or total_pages == 0:
        notes.append("orientation: skipped (no inspectable pages for this format)")
    elif max_orient_pages == 0:
        notes.append("orientation: skipped (--max-orient-pages 0)")
    else:
        sample = sample_page_indices(selected, int(max_orient_pages))
        notes.append(
            f"orientation: sampling {len(sample)} of {len(selected)} selected page(s) "
            f"(max {max_orient_pages}) with {ORIENTATION_MODEL}"
        )
        try:
            classifier = _CpuOrientationClassifier()
        except Exception as exc:  # noqa: BLE001
            orientation_source = "unavailable"
            notes.append(
                f"orientation: model unavailable ({type(exc).__name__}: {exc})"
            )
            if log:
                log(f"[paddleocr_ir.probe] orientation model unavailable: {exc}")
        else:
            preds: List[Tuple[int, Optional[float], Optional[float]]] = []
            with tempfile.TemporaryDirectory(prefix="paddleocr_ir_probe_") as td:
                tmpdir = Path(td)
                pngs = _render_pages_to_pngs(path, native_format, sample, dpi, tmpdir)
                for page_idx, png in zip(sample, pngs):
                    try:
                        angle, score = classifier.predict_path(png)
                    except Exception as exc:  # noqa: BLE001
                        notes.append(
                            f"orientation: page {page_idx} classifier error "
                            f"({type(exc).__name__}: {exc})"
                        )
                        angle, score = None, None
                    preds.append((page_idx, angle, score))
            summary = summarize_orientation(preds)
            dist = summary["dist"]
            orientation_sampled = summary["sampled_pages"]
            notes.extend(summary["notes"])
            orientation_source = ORIENTATION_MODEL

    elapsed_ms = int(round((time.perf_counter() - t_start) * 1000))
    return {
        "schema_version": PROBE_SCHEMA,
        "source": {
            "file": str(path),
            "sha256": sha,
            "page_count": total_pages,
            "page_sizes": info["page_sizes"],
        },
        "native_format": native_format,
        "text_layer": text_metrics,
        "scanned": bool(scanned),
        "doc_orientation_dist": dist,
        "orientation_source": orientation_source,
        "orientation_sampled_pages": orientation_sampled,
        "table_hint": table_hint,
        "script_hint": script,
        "notes": notes,
        "elapsed_ms": elapsed_ms,
    }
