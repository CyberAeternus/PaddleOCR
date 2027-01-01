"""Preliminary relative-ranking check for Jev region scores.

Pairs PaddleOCR-VL blocks (from an ocr-ir/1 document) with a MinerU reference
(another ``ocr_ir.json`` or a workbench ``document_blocks.json``) by page +
bbox IoU, computes a normalised text similarity between the Paddle candidate
(text or same-source table HTML) and the reference text, and reports the
Spearman rank correlation between Jev ``region_score`` and that similarity.

This is a **preliminary observation only**: the sample is small, the reference
is itself an OCR result, and Jev absolute scores are not calibrated — no
threshold is derived or applied.  Meant to be run after Jev scores exist::

    python -m paddleocr_ir.jev_rank --scores samples/jev/scores_paddleocr_vl_invoice1.json \
        --paddle-ir C:/pro/src/paddleOCR/.orca/ir-samples/invoice1_cells_rot/ocr_ir.json \
        --reference C:/pro/src/customMineru/.orca/workbench/<task>/output/ocr_ir.json \
        --out samples/jev/rank_check_invoice1.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

RANK_SCHEMA = "jev-rank-check/1"
RELATIVE_ONLY_NOTE = (
    "Preliminary observation only: small sample, OCR-derived reference, Jev scores are not "
    "calibrated (absolute scores can be very low even for correct table transcriptions). "
    "Use relative ordering only; no threshold is derived or applied."
)


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------
def normalize_text(text: str) -> str:
    s = re.sub(r"<[^>]+>", " ", str(text or ""))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def text_similarity(a: str, b: str) -> float:
    na, nb = normalize_text(a), normalize_text(b)
    if not na or not nb:
        return 0.0
    return round(difflib.SequenceMatcher(None, na, nb).ratio(), 4)


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    u = aa + ab - inter
    return inter / u if u > 0 else 0.0


def average_ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    n = min(len(xs), len(ys))
    if n < 2:
        return None
    rx = average_ranks(list(xs[:n]))
    ry = average_ranks(list(ys[:n]))
    mx = sum(rx) / n
    my = sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx)
    dy = sum((b - my) ** 2 for b in ry)
    if dx <= 0 or dy <= 0:
        return None
    return round(num / (dx * dy) ** 0.5, 4)


def pair_blocks(
    paddle_items: List[Dict[str, Any]],
    ref_items: List[Dict[str, Any]],
    min_iou: float = 0.3,
) -> List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], float]]:
    """Greedy one-to-one pairing per page by bbox IoU (best IoU first)."""
    used_ref = set()
    out: List[Tuple[Dict[str, Any], Optional[Dict[str, Any]], float]] = []
    for p in paddle_items:
        best_ref = None
        best_iou = 0.0
        for ri, r in enumerate(ref_items):
            if ri in used_ref or r.get("page") != p.get("page"):
                continue
            if not (r.get("bbox") and p.get("bbox")):
                continue
            v = iou(p["bbox"], r["bbox"])
            if v > best_iou:
                best_iou, best_ref = v, ri
        if best_ref is not None and best_iou >= min_iou:
            used_ref.add(best_ref)
            out.append((p, ref_items[best_ref], round(best_iou, 4)))
        else:
            out.append((p, None, 0.0))
    return out


def paddle_candidate_map(ir: Dict[str, Any]) -> Dict[str, str]:
    """Map Paddle block id -> candidate text (table blocks use tables[].html)."""
    tables_by_block = {}
    for t in ir.get("tables") or []:
        bid = t.get("block_id")
        if isinstance(bid, str) and isinstance(t.get("html"), str):
            tables_by_block[bid] = t["html"]
    out: Dict[str, str] = {}
    for b in ir.get("blocks") or []:
        bid = str(b.get("id") or "")
        if not bid:
            continue
        if b.get("type") == "table":
            html = tables_by_block.get(bid)
            if html:
                out[bid] = html
        else:
            text = b.get("text")
            if isinstance(text, str) and text.strip():
                out[bid] = text
    return out


def ref_items_from_document(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Build reference items from a MinerU ocr_ir.json or document_blocks.json."""
    items: List[Dict[str, Any]] = []
    for b in doc.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        page = b.get("page", b.get("page_idx"))
        bid = b.get("id", b.get("block_id"))
        text = b.get("text")
        if page is None or not isinstance(b.get("bbox"), (list, tuple)) or len(b["bbox"]) != 4:
            continue
        items.append(
            {
                "id": str(bid),
                "page": int(page),
                "bbox": [float(v) for v in b["bbox"]],
                "text": text if isinstance(text, str) else "",
                "type": str(b.get("type") or ""),
            }
        )
    # MinerU IR keeps tables separately: use their HTML as reference text
    for t in doc.get("tables") or []:
        if not isinstance(t, dict):
            continue
        if t.get("page") is None or not isinstance(t.get("bbox"), (list, tuple)):
            continue
        html = t.get("html")
        if not isinstance(html, str) or not html.strip():
            continue
        items.append(
            {
                "id": str(t.get("id")),
                "page": int(t["page"]),
                "bbox": [float(v) for v in t["bbox"]],
                "text": html,
                "type": "table",
            }
        )
    return items


# ---------------------------------------------------------------------------
# check flow
# ---------------------------------------------------------------------------
def run_rank_check(
    scores_doc: Dict[str, Any],
    paddle_ir: Dict[str, Any],
    reference_doc: Dict[str, Any],
    *,
    min_iou: float = 0.3,
) -> Dict[str, Any]:
    cands = paddle_candidate_map(paddle_ir)
    blocks_by_id = {str(b.get("id")): b for b in paddle_ir.get("blocks") or [] if isinstance(b, dict)}
    ref_items = ref_items_from_document(reference_doc)
    scores = [s for s in scores_doc.get("scores") or [] if isinstance(s, dict)]
    paddle_items = []
    for s in scores:
        b = blocks_by_id.get(str(s.get("block_id")))
        if b is None or not isinstance(b.get("bbox"), (list, tuple)) or len(b["bbox"]) != 4:
            continue
        paddle_items.append(
            {
                "block_id": str(s["block_id"]),
                "page": int(b.get("page", 0) or 0),
                "bbox": [float(v) for v in b["bbox"]],
                "category": s.get("category"),
                "region_score": float(s.get("region_score")),
                "candidate": cands.get(str(s["block_id"]), ""),
            }
        )
    pairs = pair_blocks(paddle_items, ref_items, min_iou=min_iou)
    rows: List[Dict[str, Any]] = []
    for p, r, iou_v in pairs:
        sim = text_similarity(p["candidate"], r["text"]) if r is not None else None
        rows.append(
            {
                "block_id": p["block_id"],
                "page": p["page"],
                "category": p["category"],
                "region_score": p["region_score"],
                "candidate_chars": len(p["candidate"]),
                "ref_block_id": r["id"] if r is not None else None,
                "iou": iou_v,
                "text_similarity": sim,
            }
        )
    paired = [r for r in rows if r["text_similarity"] is not None]
    by_cat: Dict[str, Optional[float]] = {}
    for cat in sorted({r["category"] for r in paired}):
        sub = [r for r in paired if r["category"] == cat]
        by_cat[cat] = spearman([r["region_score"] for r in sub], [r["text_similarity"] for r in sub])
    overall = (
        spearman([r["region_score"] for r in paired], [r["text_similarity"] for r in paired])
        if paired
        else None
    )
    return {
        "schema_version": RANK_SCHEMA,
        "doc": scores_doc.get("doc"),
        "n_scores": len(scores),
        "n_scored_with_bbox": len(paddle_items),
        "n_ref_items": len(ref_items),
        "n_pairs": len(paired),
        "min_iou": min_iou,
        "spearman": {"all": overall, **by_cat},
        "pairs": rows,
        "note": RELATIVE_ONLY_NOTE,
    }


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Preliminary Jev-score vs text-similarity rank check")
    p.add_argument("--scores", required=True, help="jev-scores/1 JSON produced by jev_score")
    p.add_argument("--paddle-ir", required=True, help="PaddleOCR-VL ocr_ir.json (the scored document)")
    p.add_argument("--reference", required=True, help="MinerU reference ocr_ir.json or document_blocks.json")
    p.add_argument("--out", required=True, help="output JSON path")
    p.add_argument("--min-iou", type=float, default=0.3, help="minimum IoU to pair a block (default 0.3)")
    args = p.parse_args(argv)
    try:
        with open(args.scores, "r", encoding="utf-8") as f:
            scores_doc = json.load(f)
        with open(args.paddle_ir, "r", encoding="utf-8") as f:
            paddle_ir = json.load(f)
        with open(args.reference, "r", encoding="utf-8") as f:
            reference = json.load(f)
        out = run_rank_check(scores_doc, paddle_ir, reference, min_iou=args.min_iou)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        print(f"[jev_rank] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "ok": True,
                "out": str(Path(args.out).resolve()),
                "n_pairs": out["n_pairs"],
                "spearman": out["spearman"],
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
