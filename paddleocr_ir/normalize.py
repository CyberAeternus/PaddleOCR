"""Geometry helpers: bbox normalization and layout-score matching."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

BBox = Sequence[float]


def _clamp01(v: float) -> float:
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def to_int_bbox(bbox: Optional[Iterable[float]]) -> Optional[List[int]]:
    """Convert a raw ``block_bbox`` (x0,y0,x1,y1) to integer pixels.

    Returns ``None`` when the bbox is missing/malformed.  Coordinates are
    rounded to the nearest integer; the tuple is *not* reordered, matching
    PaddleOCR's [xmin, ymin, xmax, ymax] convention.
    """
    if bbox is None:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if len(vals) != 4:
        return None
    x0, y0, x1, y1 = vals
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))]


def normalize_bbox(
    bbox_px: Optional[Sequence[float]],
    width: Optional[float],
    height: Optional[float],
    ndigits: int = 6,
) -> Optional[List[float]]:
    """Normalize a pixel bbox to ``[x0, y0, x1, y1]`` in 0..1.

    ``width``/``height`` are the rendered page-image pixel dimensions (same
    coordinate space as the bbox).  Result is clamped to [0, 1].  Returns
    ``None`` if inputs are unusable.
    """
    if bbox_px is None or len(bbox_px) != 4:
        return None
    try:
        w = float(width)
        h = float(height)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    x0, y0, x1, y1 = [float(v) for v in bbox_px]
    return [
        round(_clamp01(x0 / w), ndigits),
        round(_clamp01(y0 / h), ndigits),
        round(_clamp01(x1 / w), ndigits),
        round(_clamp01(y1 / h), ndigits),
    ]


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection-over-union of two [x0,y0,x1,y1] boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = ix1 - ix0, iy1 - iy0
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def _intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw = min(ax1, bx1) - max(ax0, bx0)
    ih = min(ay1, by1) - max(ay0, by0)
    if iw <= 0 or ih <= 0:
        return 0.0
    return iw * ih


def containment(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection / area of the smaller box (1.0 when one box is inside the other)."""
    inter = _intersection_area(a, b)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    min_area = min(area_a, area_b)
    if min_area <= 0:
        return 0.0
    return inter / min_area


def match_layout_scores(
    block_boxes: Sequence[Optional[Sequence[float]]],
    block_labels: Sequence[Optional[str]],
    layout_boxes: Sequence[dict],
    min_iou: float = 0.5,
    min_containment: float = 0.7,
) -> List[Optional[float]]:
    """Match parsing blocks to layout-detection boxes and return scores.

    ``layout_boxes`` are PaddleOCR ``layout_det_res.boxes`` entries:
    ``{"label": str, "score": float, "coordinate": [x0,y0,x1,y1]}``.

    A pair is a candidate when IoU >= ``min_iou`` (same region) or the
    smaller box is >= ``min_containment`` inside the larger one (PaddleOCR may
    merge several layout regions into one parsing block, so the layout box is
    then fully contained in the block).  Matching is a greedy one-to-one
    assignment preferring same-label pairs and then larger IoU.  Blocks with
    no match get ``None``.

    The returned score is the *layout detection* score — it is NOT a
    recognition confidence.
    """
    scores: List[Optional[float]] = [None] * len(block_boxes)
    if not layout_boxes:
        return scores

    candidates: List[Tuple[int, float, float, int, int]] = []  # (label_match, iou, contain, bi, li)
    for bi, bbox in enumerate(block_boxes):
        if bbox is None or len(bbox) != 4:
            continue
        blabel = (block_labels[bi] or "").strip().lower()
        try:
            block_f = [float(v) for v in bbox]
        except (TypeError, ValueError):
            continue
        for li, lb in enumerate(layout_boxes):
            coord = lb.get("coordinate") or lb.get("bbox")
            if coord is None or len(coord) != 4:
                continue
            try:
                box_f = [float(v) for v in coord]
            except (TypeError, ValueError):
                continue
            box_iou = iou(block_f, box_f)
            contain = containment(block_f, box_f)
            if box_iou < min_iou and contain < min_containment:
                continue
            llabel = str(lb.get("label") or "").strip().lower()
            label_match = 1 if (blabel and llabel == blabel) else 0
            candidates.append((label_match, box_iou, contain, bi, li))

    # Highest score first: prefer same label, then larger IoU (for contained
    # boxes IoU is proportional to box size, so the largest contained region
    # wins).  Greedy one-to-one assignment.
    candidates.sort(key=lambda t: (t[0], t[1], t[2]), reverse=True)
    used_blocks = set()
    used_layout = set()
    for _label_match, _box_iou, _contain, bi, li in candidates:
        if bi in used_blocks or li in used_layout:
            continue
        score = layout_boxes[li].get("score")
        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None
        scores[bi] = score
        used_blocks.add(bi)
        used_layout.add(li)
    return scores
