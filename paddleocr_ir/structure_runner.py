"""PP-StructureV3 "structure" profile: ocr-ir/1 without the PaddleOCR-VL VLM.

Issue #8 follow-up (item 29, POC): a VLM-free / CPU-capable fast profile that
runs PaddleOCR 3.8's ``PPStructureV3`` pipeline directly (layout detection +
OCR + table structure/cells + reading order) and emits the same
``ocr-ir/1`` contract as the v1.8 VLM profile.

Entry point (CLI): ``cli.py --pipeline structure --input ... --output-dir ...``

Minimal configuration used (see README "structure 子档"):
  * PP-StructureV3 with the table module ON; seal / chart / formula OFF
    (formula recognition is currently unusable in this environment: the
    PP-FormulaNet decoder needs ``tokenizers.Tokenizer.from_buffer`` which the
    installed tokenizers build lacks), region detection OFF;
  * PP-OCRv6 det/rec models by default (``--ocr-engine ppocrv4`` switches to
    PP-OCRv4_server_det / PP-OCRv4_server_rec_doc), matching the adapter's
    default cell OCR engine;
  * page-level orientation (``PP-LCNet_x1_0_doc_ori``) ON when
    ``--doc-orientation auto`` (default), OFF for ``off``; coordinates are
    mapped back to the original page frame (runner.map_doc_preprocessor_result);
  * ``PaddleOCRVL`` (the 0.9B VLM) is never imported or initialized.

Notes on IR field mapping (honest capabilities):
  * blocks: ``parsing_res_list`` (label/content/bbox/order) + layout scores
    (``layout_only``); no quads are returned by this pipeline, so
    ``polygon=false`` and every block/cell polygon is null;
  * tables: cells come from PP-StructureV3's ``table_res_list`` (cell boxes +
    OCR boxes already in page coordinates) and are rebuilt into the same-source
    logical grid/HTML with :mod:`paddleocr_ir.cells`; the native
    PP-StructureV3 (SLANeXt) HTML is kept in ``tables[].html_vl18`` (fallback
    and comparison only);
  * ``multi_page_postprocess=[]`` (no restructure step); ``formula=false``,
    ``chart_to_table=false``, ``seal=false``, ``chart_seal_default_image=true``;
  * ``blocks[].status`` / ``pages[].status`` use the same approximation as the
    v1.8 profile (image/chart/seal blocks are not sent to any recognizer).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .adapter import (
    PageResult,
    PostprocessInfo,
    build_ir,
    sha256_file,
    write_outputs,
)
from .mapping import (
    PPOCRV6_CORE_LANG_CODES,
    PPOCRV6_LATIN_LANG_CODES,
    default_capabilities,
)
from .normalize import to_int_bbox
from .runner import (
    ALLOWED_ENGINES,
    OCR_ENGINE_DEFAULT,
    OCR_ENGINE_MODELS,
    _GpuSampler,
    _pdf_page_count,
    _result_json,
    _result_markdown,
    map_doc_preprocessor_result,
    normalize_doc_orientation,
    normalize_ocr_engine,
    normalize_device,
    parse_pages_arg,
    render_input_pages,
    validate_engine_args,
)

STRUCTURE_PROFILE = "structure"
STRUCTURE_LAYOUT_MODEL = "PP-DocLayout_plus-L"
STRUCTURE_TABLE_MODELS = {
    "table_classification": "PP-LCNet_x1_0_table_cls",
    "table_structure": ["SLANeXt_wired", "SLANet_plus"],
    "table_cells_detection": [
        "RT-DETR-L_wired_table_cell_det",
        "RT-DETR-L_wireless_table_cell_det",
    ],
}
PPOCRV6_LANGUAGES = tuple(PPOCRV6_CORE_LANG_CODES + PPOCRV6_LATIN_LANG_CODES)


def build_structure_capabilities(
    *,
    cells: bool = True,
    doc_orientation: str = "auto",
    ocr_engine: str = OCR_ENGINE_DEFAULT,
) -> Dict[str, Any]:
    """Capability matrix for the PP-StructureV3 profile (what it actually emits)."""
    eng = normalize_ocr_engine(ocr_engine)
    lang = list(PPOCRV6_LANGUAGES) if eng == "ppocrv6" else ["zh", "en"]
    return default_capabilities(
        block_bbox=True,
        cell_bbox=bool(cells),
        reading_order=True,
        html_tables=True,
        confidence="layout_only",
        polygon=False,
        block_polygon=False,
        page_image=True,
        image_crops=True,
        multi_page_postprocess=[],
        chart_seal_default_image=True,
        region_status=True,
        region_score="none",
        streaming=False,
        kie=False,
        rotation_auto=(normalize_doc_orientation(doc_orientation) == "auto"),
        native_text_layer=False,
        language=lang,
        chart_to_table=False,
        seal=False,
        formula=False,
    )


def build_structure_backend(
    *,
    engine: Optional[str] = None,
    device: Optional[str] = None,
    ocr_engine: str = OCR_ENGINE_DEFAULT,
    version: Optional[str] = None,
) -> Dict[str, Any]:
    """``backend`` block for the structure profile (same id, profile="structure")."""
    eng = normalize_ocr_engine(ocr_engine)
    models = OCR_ENGINE_MODELS[eng]
    if version is None:
        try:
            import paddleocr as _po

            version = f"paddleocr {getattr(_po, '__version__', 'unknown')}"
        except Exception:  # noqa: BLE001
            version = "paddleocr unknown"
    backend: Dict[str, Any] = {
        "id": "paddleocr_vl",
        "profile": STRUCTURE_PROFILE,
        "engine": str(engine or "paddle"),
        "device": normalize_device(device) or "auto",
        "vl_backend": "none",
        "version": str(version),
        "models": {
            "layout_detection": STRUCTURE_LAYOUT_MODEL,
            "text_detection": models["text_detection"],
            "text_recognition": models["text_recognition"],
            **STRUCTURE_TABLE_MODELS,
        },
    }
    return backend


def build_structure_table_records(
    page_index: int,
    parsing: List[Dict[str, Any]],
    table_res_list: Optional[List[Dict[str, Any]]],
    *,
    ocr_engine: str = OCR_ENGINE_DEFAULT,
    processed_table_res_list: Optional[List[Dict[str, Any]]] = None,
    rotation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Match PP-StructureV3 table blocks to ``table_res_list`` entries.

    Table ids follow the adapter convention ``p{page}-t{n}`` (page-local table
    counter over ``parsing_res_list``).  Each matched entry becomes a table
    record compatible with :func:`paddleocr_ir.cells.build_table_cells`:
    ``cell_box_list`` / ``table_ocr_pred`` are already in page pixel
    coordinates, so ``crop_bbox_px`` is ``[0, 0]``.  Unmatched table blocks
    are left out (the adapter then keeps the native PP-StructureV3 HTML).
    """
    results = [t for t in (table_res_list or []) if isinstance(t, dict)]
    used: set = set()
    records: Dict[str, Dict[str, Any]] = {}
    counter = 0
    for blk in parsing or []:
        if not isinstance(blk, dict):
            continue
        label = str(blk.get("block_label") or "").strip().lower()
        if label != "table":
            continue
        tid = f"p{page_index}-t{counter}"
        counter += 1
        bbox = to_int_bbox(blk.get("block_bbox"))
        content = blk.get("block_content")
        content = content if isinstance(content, str) else ""
        best_i: Optional[int] = None
        best_score = 0.0
        for i, tr in enumerate(results):
            if i in used:
                continue
            score = 0.0
            pred_html = tr.get("pred_html")
            if content and isinstance(pred_html, str) and content == pred_html:
                score += 10.0
            boxes = tr.get("cell_box_list") or []
            if bbox and boxes:
                inside = 0
                total = 0
                for b in boxes:
                    if not (isinstance(b, (list, tuple)) and len(b) == 4):
                        continue
                    try:
                        cx = (float(b[0]) + float(b[2])) / 2.0
                        cy = (float(b[1]) + float(b[3])) / 2.0
                    except (TypeError, ValueError):
                        continue
                    total += 1
                    if (
                        bbox[0] - 8 <= cx <= bbox[2] + 8
                        and bbox[1] - 8 <= cy <= bbox[3] + 8
                    ):
                        inside += 1
                if total:
                    score += 5.0 * inside / float(total)
            if best_i is None or score > best_score:
                best_i = i
                best_score = score
        if best_i is None or best_score <= 0.0:
            continue
        used.add(best_i)
        tr = results[best_i]
        # When the page was rotated by the doc preprocessor, the grid is built
        # in the upright (processed) frame from the original table result and
        # mapped back to the page via ``rotation.steps`` (same convention as
        # the v1.8 table worker: row/col follow the reading orientation).
        src_tr = tr
        if (
            isinstance(processed_table_res_list, list)
            and best_i < len(processed_table_res_list)
            and isinstance(processed_table_res_list[best_i], dict)
        ):
            src_tr = processed_table_res_list[best_i]
        record: Dict[str, Any] = {
            "table_id": tid,
            "page": page_index,
            "crop_bbox_px": [0, 0],
            "table_bbox_px": bbox,
            "mode": "structure_table_cells",
            "ocr_engine": normalize_ocr_engine(ocr_engine),
            "source": "pp_structurev3",
            "error": None,
            "seconds": None,
            "rotation": rotation,
            "table_res": {
                "cell_box_list": src_tr.get("cell_box_list") or [],
                "pred_html": src_tr.get("pred_html") or "",
                "table_ocr_pred": src_tr.get("table_ocr_pred") or {},
            },
        }
        records[tid] = record
    return records


def _create_structure_pipeline(
    *,
    device: Optional[str],
    engine: Optional[str],
    doc_orientation: str,
    ocr_engine: str,
) -> Any:
    """Instantiate PP-StructureV3 with the minimal configuration (no VLM)."""
    from paddleocr import PPStructureV3

    models = OCR_ENGINE_MODELS[normalize_ocr_engine(ocr_engine)]
    kwargs: Dict[str, Any] = {
        "use_doc_orientation_classify": (doc_orientation == "auto"),
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "use_seal_recognition": False,
        "use_chart_recognition": False,
        "use_formula_recognition": False,
        "use_table_recognition": True,
        "use_region_detection": False,
        "text_detection_model_name": models["text_detection"],
        "text_recognition_model_name": models["text_recognition"],
    }
    if device:
        kwargs["device"] = device
    if engine:
        kwargs["engine"] = engine
    return PPStructureV3(**kwargs)


def _release_pipeline(pipeline: Any) -> None:
    try:
        pipeline.close()
    except Exception:  # noqa: BLE001
        pass
    del pipeline
    gc.collect()
    try:
        import paddle  # type: ignore

        paddle.device.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run_structure_pipeline(
    input_path: Path,
    output_dir: Path,
    *,
    pages: Optional[str] = None,
    dpi: int = 200,
    device: Optional[str] = None,
    engine: Optional[str] = "paddle",
    doc_orientation: Optional[str] = "auto",
    ocr_engine: str = OCR_ENGINE_DEFAULT,
    cells: bool = True,
    crop_images: bool = True,
    stats_path: Optional[Path] = None,
    pipeline_factory: Optional[Callable[..., Any]] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Run PP-StructureV3 on ``input_path`` and write ocr-ir/1 outputs.

    ``pipeline_factory(**kwargs) -> pipeline`` can be injected by tests (it
    receives ``device/engine/doc_orientation/ocr_engine``); the real factory
    is :func:`_create_structure_pipeline`.
    """
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")
    # engine / device validation reuses the same rules as the v1.8 profile
    engine_opts = validate_engine_args(
        engine=engine, vl_backend="native", vl_server_url=None, device=device
    )
    engine = engine_opts["engine"]
    device = engine_opts["device"]
    doc_orientation = normalize_doc_orientation(doc_orientation)
    ocr_engine = normalize_ocr_engine(ocr_engine)

    t_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    is_pdf = input_path.suffix.lower() in {".pdf"}
    total_pages = _pdf_page_count(input_path) if is_pdf else 1
    page_indices = parse_pages_arg(pages, total_pages) or list(range(total_pages))
    t_render0 = time.time()
    _, page_infos = render_input_pages(input_path, output_dir, page_indices, dpi=dpi)
    t_render = time.time() - t_render0
    log(
        f"[paddleocr_ir] rendered {len(page_infos)}/{total_pages} page(s) "
        f"at {dpi} dpi in {t_render:.2f}s"
    )

    t_init0 = time.time()
    factory = pipeline_factory or _create_structure_pipeline
    pipeline = factory(
        device=device,
        engine=engine,
        doc_orientation=doc_orientation,
        ocr_engine=ocr_engine,
    )
    t_init = time.time() - t_init0
    backend = build_structure_backend(
        engine=engine, device=device, ocr_engine=ocr_engine
    )
    caps = build_structure_capabilities(
        cells=cells, doc_orientation=doc_orientation, ocr_engine=ocr_engine
    )
    log(
        f"[paddleocr_ir] PP-StructureV3 ready in {t_init:.2f}s "
        f"(profile=structure, engine={engine}, device={backend['device']}, "
        f"ocr={ocr_engine}, doc_orientation={doc_orientation})"
    )

    sampler = _GpuSampler(interval=1.0)
    sampler.start()
    page_results: List[PageResult] = []
    page_stats: List[Dict[str, Any]] = []
    table_records: Dict[str, Dict[str, Any]] = {}
    try:
        for info in page_infos:
            t0 = time.time()
            outs = list(pipeline.predict(str(info["image_abs"])))
            elapsed = time.time() - t0
            if not outs:
                raise RuntimeError(f"PP-StructureV3 returned no result for page {info['index']}")
            res_obj = outs[0]
            raw_processed = _result_json(res_obj)
            inner_proc = (
                raw_processed.get("res", raw_processed)
                if isinstance(raw_processed, dict)
                else {}
            )
            processed_table_res_list: List[Any] = []
            if isinstance(inner_proc, dict) and isinstance(inner_proc.get("table_res_list"), list):
                processed_table_res_list = json.loads(
                    json.dumps(inner_proc["table_res_list"], ensure_ascii=False)
                )
            raw_json = raw_processed
            doc_angle: Optional[int] = None
            if doc_orientation == "auto":
                raw_json, doc_angle = map_doc_preprocessor_result(
                    raw_json, int(info["width"]), int(info["height"])
                )
            md_text = _result_markdown(res_obj, str(info["image_abs"]))
            idx = info["index"]
            inner = raw_json.get("res", raw_json) if isinstance(raw_json, dict) else {}
            if isinstance(inner, dict):
                inner["width"] = int(info["width"])
                inner["height"] = int(info["height"])
            rotation: Optional[Dict[str, Any]] = None
            if doc_angle in (90, 180, 270):
                ow, oh = int(info["width"]), int(info["height"])
                if doc_angle in (90, 270):
                    pw_, ph_ = oh, ow
                else:
                    pw_, ph_ = ow, oh
                rotation = {
                    "angle_ccw": float(doc_angle),
                    "source": "doc_orientation",
                    "quad_skew_deg": None,
                    "orientation": None,
                    "steps": [
                        {
                            "angle_ccw": float(doc_angle),
                            "from_size": [ow, oh],
                            "to_size": [pw_, ph_],
                            "reason": "doc_orientation",
                        }
                    ],
                    "candidates": [{"base_angle": float(doc_angle), "quality": None}],
                    "crop_size": [ow, oh],
                    "upright_size": [pw_, ph_],
                }
            with open(raw_dir / f"p{idx}_res.json", "w", encoding="utf-8") as f:
                json.dump(raw_json, f, ensure_ascii=False)
            with open(raw_dir / f"p{idx}_markdown.json", "w", encoding="utf-8") as f:
                json.dump({"markdown_text": md_text}, f, ensure_ascii=False)

            parsing = inner.get("parsing_res_list") if isinstance(inner, dict) else None
            if not isinstance(parsing, list):
                parsing = []
            table_res_list = inner.get("table_res_list") if isinstance(inner, dict) else None
            if not isinstance(table_res_list, list):
                table_res_list = []
            if cells:
                recs = build_structure_table_records(
                    idx,
                    parsing,
                    table_res_list,
                    ocr_engine=ocr_engine,
                    processed_table_res_list=processed_table_res_list,
                    rotation=rotation,
                )
                for tid, rec in recs.items():
                    table_records[tid] = rec
                    with open(raw_dir / f"table_{tid}.json", "w", encoding="utf-8") as f:
                        json.dump(rec, f, ensure_ascii=False)
            page_results.append(
                PageResult(
                    index=idx,
                    raw=raw_json,
                    width=int(info["width"]),
                    height=int(info["height"]),
                    image=info["image"],
                    image_abs_path=Path(info["image_abs"]),
                    markdown_text=md_text,
                )
            )
            page_stats.append(
                {
                    "page_index": idx,
                    "seconds": round(elapsed, 3),
                    "input_px": [info["width"], info["height"]],
                    "doc_angle": doc_angle,
                    "n_blocks": len(parsing),
                }
            )
            log(
                f"[paddleocr_ir] page {idx}: {len(parsing)} blocks "
                f"({len(table_res_list)} table result(s)) in {elapsed:.2f}s"
            )
    finally:
        sampler.stop()
        sampler.join(timeout=2)
        _release_pipeline(pipeline)

    options: Dict[str, Any] = {
        "pipeline": STRUCTURE_PROFILE,
        "pages": pages,
        "dpi": dpi,
        "engine": engine,
        "device": device,
        "vl_backend": None,
        "doc_orientation": doc_orientation,
        "ocr_engine": ocr_engine,
        "use_chart_recognition": False,
        "use_seal_recognition": False,
        "use_formula_recognition": False,
        "use_region_detection": False,
        "postprocess_requested": False,
        "cells_requested": bool(cells),
        "polygons_requested": False,
        "table_worker_url": None,
        "line_polys": False,
    }
    ir = build_ir(
        page_results,
        source_file=str(input_path),
        sha256=sha256_file(input_path),
        total_page_count=total_pages,
        backend=backend,
        capabilities=caps,
        output_dir=output_dir,
        postprocess=PostprocessInfo(applied=False, merge_tables=False, relevel_titles=False),
        crop_images=crop_images,
        table_records=table_records if cells else {},
        cells=bool(cells),
        polygons=False,
        cells_source_label="pp_structurev3_table",
        options=options,
    )
    write_outputs(ir, output_dir)

    meta = {
        "source": ir["source"],
        "backend": backend,
        "capabilities": ir["capabilities"],
        "pages": [
            {
                "index": p["index"],
                "width": p["width"],
                "height": p["height"],
                "image": p["image"],
            }
            for p in ir["pages"]
        ],
        "postprocess": {"applied": False, "merge_tables": False, "relevel_titles": False},
        "cells": {"enabled": bool(cells), "polygons_enabled": False},
        "table_records": [
            {"table_id": tid, "file": f"raw/table_{tid}.json"}
            for tid in sorted(table_records)
        ],
        "line_polys": {"enabled": False, "records": []},
        "options": ir["doc"].get("options", {}),
    }
    with open(raw_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    stats: Dict[str, Any] = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "pipeline": STRUCTURE_PROFILE,
        "pipeline_version": None,
        "total_pages": total_pages,
        "processed_pages": [p.index for p in page_results],
        "dpi": dpi,
        "init_seconds": round(t_init, 3),
        "render_seconds": round(t_render, 3),
        "page_stats": page_stats,
        "predict_seconds": round(sum(s["seconds"] for s in page_stats), 3),
        "total_seconds": round(time.time() - t_start, 3),
        "gpu_peak_mem_mb": sampler.peak_mb(),
        "gpu_mem_samples": sampler.samples,
        "engine": backend.get("engine"),
        "device": backend.get("device"),
        "vl_backend": None,
        "ocr_engine": ocr_engine,
        "ocr_models": OCR_ENGINE_MODELS.get(ocr_engine),
        "doc_orientation": {
            "mode": doc_orientation,
            "pages": [
                {"page_index": ps["page_index"], "angle": ps.get("doc_angle")}
                for ps in page_stats
            ],
        },
        "cells": {
            "enabled": bool(cells),
            "polygons_enabled": False,
            "tables_total": len(ir["tables"]),
            "tables_with_cells": ir["doc"].get("cells", {}).get("tables_with_cells"),
            "cell_count": len(ir.get("table_cells") or []),
        },
        "table_recognition": {
            "source": "pp_structurev3",
            "tables": [
                {
                    "table_id": tid,
                    "n_cell_boxes": len(
                        (rec.get("table_res") or {}).get("cell_box_list") or []
                    ),
                }
                for tid, rec in sorted(table_records.items())
            ],
        },
    }
    if stats_path:
        stats_path = Path(stats_path)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    try:
        with open(raw_dir / "run_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    except OSError:
        pass

    log(
        f"[paddleocr_ir] done (structure): {len(ir['blocks'])} blocks, "
        f"{len(ir['tables'])} tables, {len(ir.get('table_cells') or [])} cells, "
        f"{stats['total_seconds']}s total, gpu_peak={stats['gpu_peak_mem_mb']} MB"
    )
    return ir
