"""Shared helpers for the offline adapter tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def make_block(
    label: str,
    bbox,
    content: str = "",
    block_order: Optional[int] = None,
    block_id: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "block_bbox": list(bbox) if bbox is not None else None,
        "block_label": label,
        "block_content": content,
        "block_id": block_id if block_id is not None else 0,
        "block_order": block_order,
    }


def make_layout_box(label: str, coordinate, score: float) -> Dict[str, Any]:
    return {
        "cls_id": 0,
        "label": label,
        "score": score,
        "coordinate": list(coordinate),
    }


def make_raw_page(
    parsing_res_list: List[Dict[str, Any]],
    layout_boxes: Optional[List[Dict[str, Any]]] = None,
    page_index: Optional[int] = 0,
    layout_present: bool = True,
) -> Dict[str, Any]:
    res: Dict[str, Any] = {
        "input_path": "fixture.png",
        "page_index": page_index,
        "model_settings": {
            "use_doc_preprocessor": False,
            "use_layout_detection": True,
            "use_chart_recognition": False,
            "format_block_content": False,
        },
        "parsing_res_list": parsing_res_list,
    }
    if layout_present:
        res["layout_det_res"] = {"input_path": None, "boxes": layout_boxes or []}
    return {"res": res}


def make_page_png(path: Path, width: int = 200, height: int = 100, color=(255, 255, 255)) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (width, height), color).save(path, format="PNG")
    return path


def write_raw_fixture(
    base_dir: Path,
    pages: List[Dict[str, Any]],
    page_size=(200, 100),
    postprocess_markdown: Optional[str] = None,
    source_file: str = "fixture.pdf",
    sha256: str = "0" * 64,
    table_records: Optional[Dict[str, Dict[str, Any]]] = None,
    cells_enabled: Optional[bool] = None,
    polygons_enabled: bool = True,
) -> Path:
    """Create a minimal raw/ + pages/ layout that rebuild_from_raw can consume."""
    base_dir = Path(base_dir)
    raw_dir = base_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (base_dir / "pages").mkdir(parents=True, exist_ok=True)
    meta_pages = []
    for raw in pages:
        inner = raw.get("res", raw)
        idx = inner.get("page_index")
        if idx is None:
            idx = len(meta_pages)
        make_page_png(base_dir / "pages" / f"page_{idx}.png", page_size[0], page_size[1])
        with open(raw_dir / f"p{idx}_res.json", "w", encoding="utf-8") as f:
            json.dump(raw, f, ensure_ascii=False)
        meta_pages.append(
            {
                "index": idx,
                "width": page_size[0],
                "height": page_size[1],
                "image": f"pages/page_{idx}.png",
            }
        )
    table_record_meta = []
    for tid, record in (table_records or {}).items():
        rec = dict(record)
        rec.setdefault("table_id", tid)
        with open(raw_dir / f"table_{tid}.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        table_record_meta.append({"table_id": tid, "file": f"raw/table_{tid}.json"})
    if cells_enabled is None:
        cells_enabled = bool(table_records)
    meta = {
        "source": {"file": source_file, "sha256": sha256, "page_count": len(pages)},
        "backend": {
            "id": "paddleocr_vl",
            "profile": "v1.8",
            "engine": "native",
            "version": "paddleocr 3.8.0",
            "models": {"layout_detection": "PP-DocLayoutV4", "vl_recognition": "PaddleOCR-VL-1.8-0.9B"},
        },
        "capabilities": {
            "block_bbox": True,
            "cell_bbox": cells_enabled,
            "reading_order": True,
            "html_tables": True,
            "confidence": "layout_only",
            "polygon": polygons_enabled,
            "page_image": True,
            "image_crops": True,
            "multi_page_postprocess": ["merge_tables", "relevel_titles"],
            "chart_seal_default_image": True,
        },
        "pages": meta_pages,
        "postprocess": {
            "applied": postprocess_markdown is not None,
            "merge_tables": postprocess_markdown is not None,
            "relevel_titles": postprocess_markdown is not None,
            "markdown_file": "raw/postprocess_markdown.txt" if postprocess_markdown else None,
        },
        "cells": {"enabled": bool(cells_enabled), "polygons_enabled": bool(polygons_enabled)},
        "table_records": table_record_meta,
        "options": {},
    }
    if postprocess_markdown is not None:
        (raw_dir / "postprocess_markdown.txt").write_text(postprocess_markdown, encoding="utf-8")
    with open(raw_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return raw_dir
