"""PaddleOCR-VL runtime driver for the ocr-ir/1 adapter.

Only this module imports ``paddleocr`` / ``paddlex`` (lazily, inside
``run_pipeline``).  Everything else in the package is pure python.
"""

from __future__ import annotations

import copy
import gc
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .adapter import (
    DEFAULT_BACKEND,
    PageResult,
    PostprocessInfo,
    build_ir,
    sha256_file,
    unwrap_result,
    write_outputs,
)
from .mapping import SUPPORTED_LANGUAGES, default_capabilities
from .normalize import to_int_bbox

PDF_SUFFIXES = {".pdf"}
TABLE_CROP_PAD = 8

DEFAULT_MODELS = {
    "layout_detection": "PP-DocLayoutV4",
    "vl_recognition": "PaddleOCR-VL-1.8-0.9B",
}

DEFAULT_BACKEND = {
    "id": "paddleocr_vl",
    "profile": "v1.8",
    "engine": "unknown",
    "device": None,
    "vl_backend": None,
    "version": "unknown",
    "models": {},
}


# ---------------------------------------------------------------------------
# page selection / rendering
# ---------------------------------------------------------------------------
def parse_pages_arg(spec: Optional[str], total_pages: Optional[int] = None) -> List[int]:
    """Parse a 1-based page selection like ``"1-3,5"`` into 0-based indices.

    Returns ``[]`` when ``spec`` is empty/None (caller treats that as "all").
    Raises ``ValueError`` on malformed input or out-of-range pages.
    """
    if spec is None:
        return []
    spec = str(spec).strip()
    if not spec:
        return []
    indices: List[int] = []
    seen = set()
    for token in spec.replace(" ", "").split(","):
        if not token:
            raise ValueError(f"invalid --pages token in {spec!r}")
        if "-" in token:
            parts = token.split("-")
            if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
                raise ValueError(f"invalid --pages range {token!r}")
            a, b = int(parts[0]), int(parts[1])
            if a < 1 or b < a:
                raise ValueError(f"invalid --pages range {token!r}")
            rng = range(a, b + 1)
        else:
            if not token.isdigit():
                raise ValueError(f"invalid --pages value {token!r}")
            n = int(token)
            if n < 1:
                raise ValueError(f"--pages is 1-based; got {n}")
            rng = range(n, n + 1)
        for n in rng:
            if total_pages is not None and n > total_pages:
                raise ValueError(
                    f"page {n} out of range (document has {total_pages} pages)"
                )
            idx = n - 1
            if idx not in seen:
                seen.add(idx)
                indices.append(idx)
    return indices


def _pdf_page_count(path: Path) -> int:
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(path))
    try:
        return len(pdf)
    finally:
        pdf.close()


def render_input_pages(
    input_path: Path,
    output_dir: Path,
    page_indices: Optional[List[int]] = None,
    dpi: int = 200,
) -> Tuple[int, List[Dict[str, Any]]]:
    """Render the selected pages of ``input_path`` to ``<output_dir>/pages/``.

    Returns ``(total_page_count, [page_info, ...])`` where each page_info has
    ``index``, ``width``, ``height``, ``image`` (relative), ``image_abs``.
    For non-PDF inputs the image itself is copied as ``pages/page_0.png``.
    """
    input_path = Path(input_path)
    pages_dir = Path(output_dir) / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)

    if input_path.suffix.lower() in PDF_SUFFIXES:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(input_path))
        try:
            total = len(pdf)
            if page_indices is None:
                page_indices = list(range(total))
            infos: List[Dict[str, Any]] = []
            scale = float(dpi) / 72.0
            for idx in page_indices:
                if idx < 0 or idx >= total:
                    raise ValueError(
                        f"page index {idx} out of range (document has {total} pages)"
                    )
                page = pdf[idx]
                try:
                    bitmap = page.render(scale=scale)
                    try:
                        pil_img = bitmap.to_pil().convert("RGB")
                    finally:
                        close = getattr(bitmap, "close", None)
                        if callable(close):
                            close()
                finally:
                    close_page = getattr(page, "close", None)
                    if callable(close_page):
                        close_page()
                rel = f"pages/page_{idx}.png"
                abs_path = pages_dir / f"page_{idx}.png"
                pil_img.save(abs_path, format="PNG")
                infos.append(
                    {
                        "index": idx,
                        "width": int(pil_img.width),
                        "height": int(pil_img.height),
                        "image": rel,
                        "image_abs": abs_path,
                    }
                )
            return total, infos
        finally:
            pdf.close()

    # Single-image input
    from PIL import Image

    with Image.open(input_path) as im:
        im = im.convert("RGB")
        abs_path = pages_dir / "page_0.png"
        im.save(abs_path, format="PNG")
        info = {
            "index": 0,
            "width": int(im.width),
            "height": int(im.height),
            "image": "pages/page_0.png",
            "image_abs": abs_path,
        }
    return 1, [info]


# ---------------------------------------------------------------------------
# json helpers (numpy-safe)
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Convert numpy arrays / scalars (and nested containers) to JSON types."""
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    # numpy / paddle scalar or array
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        try:
            return to_jsonable(tolist())
        except Exception:
            pass
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return to_jsonable(item())
        except Exception:
            pass
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    return str(obj)


def _result_json(res: Any) -> Dict[str, Any]:
    j = getattr(res, "json", None)
    if callable(j):
        j = j()
    return to_jsonable(j) if j is not None else {}


def _result_markdown(res: Any, input_path: Optional[str] = None) -> Optional[str]:
    """Extract markdown text from a PaddleOCRVLResult.

    ``res.markdown`` is a dict like
    ``{"markdown_texts": {input_path: "..."}, "markdown_images": {...}, ...}``
    (newer paddlex); older shapes used a single ``markdown_text`` key.
    """
    md = getattr(res, "markdown", None)
    if callable(md):
        md = md()
    if md is None:
        return None
    if isinstance(md, str):
        return md
    if isinstance(md, dict):
        texts = md.get("markdown_texts")
        if isinstance(texts, str):
            return texts
        if isinstance(texts, dict):
            if input_path and input_path in texts:
                val = texts[input_path]
                return val if isinstance(val, str) else None
            for val in texts.values():
                if isinstance(val, str):
                    return val
            return None
        text = md.get("markdown_text")
        return text if isinstance(text, str) else None
    return None


def _extract_merged_tables(pp_jsons: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Derive cross-page table merge flags from restructure_pages() results.

    PaddleX marks cross-page merged tables with ``global_block_id`` /
    ``global_group_id``: the continuation block has empty content and a
    ``global_group_id`` pointing at the first table's ``global_block_id``.
    Returns entries keyed by page + integer bbox so the adapter can match
    them to the original single-page table blocks.
    """
    pages_blocks: List[Tuple[int, List[Dict[str, Any]]]] = []
    gid_map: Dict[Any, Tuple[int, Any]] = {}
    for pi, raw in enumerate(pp_jsons):
        inner = raw.get("res", raw) if isinstance(raw, dict) else {}
        idx = inner.get("page_index")
        if not isinstance(idx, int):
            idx = pi
        prl = inner.get("parsing_res_list")
        if not isinstance(prl, list):
            prl = []
        pages_blocks.append((idx, prl))
        for bi, b in enumerate(prl):
            if not isinstance(b, dict):
                continue
            gid = b.get("global_block_id")
            if gid is not None:
                bbox = b.get("block_bbox")
                bbox_key = None
                if bbox is not None and len(bbox) == 4:
                    try:
                        bbox_key = tuple(int(round(float(v))) for v in bbox)
                    except (TypeError, ValueError):
                        bbox_key = None
                gid_map[gid] = (idx, bbox_key, bi)

    entries: Dict[Any, Dict[str, Any]] = {}
    for idx, prl in pages_blocks:
        for b in prl:
            if not isinstance(b, dict):
                continue
            if str(b.get("block_label") or "").strip().lower() != "table":
                continue
            gid = b.get("global_block_id")
            ggroup = b.get("global_group_id")
            if gid is None or ggroup is None or gid == ggroup:
                continue
            bbox = b.get("block_bbox")
            if bbox is None or len(bbox) != 4:
                continue
            try:
                bbox_key = tuple(int(round(float(v))) for v in bbox)
            except (TypeError, ValueError):
                continue
            target = gid_map.get(ggroup)
            continued_from = None
            if target is not None:
                t_page, t_bbox, t_bi = target
                continued_from = f"p{t_page}-b{t_bi}"
                if t_bbox is not None:
                    entries.setdefault(
                        (t_page, t_bbox),
                        {
                            "page": t_page,
                            "bbox": list(t_bbox),
                            "merged_across_pages": True,
                            "continued_from": None,
                        },
                    )
            entries[(idx, bbox_key)] = {
                "page": idx,
                "bbox": list(bbox_key),
                "merged_across_pages": True,
                "continued_from": continued_from,
            }
    return list(entries.values())


# ---------------------------------------------------------------------------
# GPU stats
# ---------------------------------------------------------------------------
def _nvidia_smi_mem_mb() -> Optional[float]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode != 0:
            return None
        first = out.stdout.strip().splitlines()[0].strip()
        return float(first)
    except Exception:
        return None


class _GpuSampler(threading.Thread):
    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.samples: List[Dict[str, Any]] = []

    def run(self) -> None:  # type: ignore[override]
        while not self._stop_evt.is_set():
            mem = _nvidia_smi_mem_mb()
            if mem is not None:
                self.samples.append({"t": time.time(), "mem_used_mb": mem})
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()

    def peak_mb(self) -> Optional[float]:
        if not self.samples:
            return None
        return max(s["mem_used_mb"] for s in self.samples)


# ---------------------------------------------------------------------------
# pipeline creation
# ---------------------------------------------------------------------------
# Inference engine / VL backend options accepted by PaddleOCR 3.8
# (mirrors paddleocr._common_args.SUPPORTED_INFERENCE_ENGINE_LIST and
# paddleocr._pipelines.paddleocr_vl._SUPPORTED_VL_BACKENDS).
ALLOWED_ENGINES = (
    "paddle",
    "paddle_static",
    "paddle_dynamic",
    "transformers",
    "onnxruntime",
)
ALLOWED_VL_BACKENDS = (
    "native",
    "vllm-server",
    "sglang-server",
    "fastdeploy-server",
    "mlx-vlm-server",
    "llama-cpp-server",
)

# OCR models used for table-cell text recognition inside the table worker.
# "ppocrv4" keeps the TableRecognitionV2 pipeline default (PP-OCRv4_server_det +
# PP-OCRv4_server_rec_doc); "ppocrv6" swaps in PaddleOCR 3.8's PP-OCRv6 pair.
ALLOWED_OCR_ENGINES = ("ppocrv4", "ppocrv6")
OCR_ENGINE_MODELS = {
    "ppocrv4": {
        "text_detection": "PP-OCRv4_server_det",
        "text_recognition": "PP-OCRv4_server_rec_doc",
    },
    "ppocrv6": {
        "text_detection": "PP-OCRv6_medium_det",
        "text_recognition": "PP-OCRv6_medium_rec",
    },
}


OCR_ENGINE_DEFAULT = "ppocrv6"


def normalize_ocr_engine(ocr_engine: Optional[str]) -> str:
    """Validate ``--ocr-engine``; default (None/empty) is ppocrv6; raises ValueError (CLI -> exit 1)."""
    val = (str(ocr_engine).strip().lower() if ocr_engine is not None else "") or OCR_ENGINE_DEFAULT
    if val not in ALLOWED_OCR_ENGINES:
        raise ValueError(
            f"invalid --ocr-engine {ocr_engine!r}; supported values: {', '.join(ALLOWED_OCR_ENGINES)}"
        )
    return val


def normalize_device(device: Optional[str]) -> Optional[str]:
    """Normalise a Paddle device string for the ``backend.device`` record.

    ``gpu`` / ``GPU`` -> ``gpu:0`` (Paddle's implicit first GPU); ``cpu`` stays
    ``cpu``; explicit ``gpu:N`` (and other device types such as ``xpu``,
    ``npu``, ``metax_gpu``) are kept as given (lower-cased, whitespace
    stripped).  ``None`` / empty -> ``None``.
    """
    if device is None:
        return None
    text = str(device).strip().lower()
    if not text:
        return None
    if text in ("gpu", "cuda"):
        return "gpu:0"
    return text


def validate_engine_args(
    engine: Optional[str] = None,
    vl_backend: Optional[str] = None,
    vl_server_url: Optional[str] = None,
    device: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    """Validate and normalise ``--engine`` / ``--vl-backend`` / ``--vl-server-url`` / ``--device``.

    Raises ``ValueError`` on invalid values (CLI turns this into exit 1).
    """
    eng = (str(engine).strip() if engine is not None else "") or "paddle"
    if eng not in ALLOWED_ENGINES:
        raise ValueError(
            f"invalid --engine {engine!r}; supported values: {', '.join(ALLOWED_ENGINES)}"
        )
    vb = (str(vl_backend).strip() if vl_backend is not None else "") or "native"
    if vb not in ALLOWED_VL_BACKENDS:
        raise ValueError(
            f"invalid --vl-backend {vl_backend!r}; supported values: {', '.join(ALLOWED_VL_BACKENDS)}"
        )
    url = str(vl_server_url).strip() if vl_server_url is not None else ""
    if vb != "native" and not url:
        raise ValueError(
            f"--vl-backend {vb} requires --vl-server-url (e.g. http://127.0.0.1:8118/v1)"
        )
    dev = normalize_device(device)
    return {
        "engine": eng,
        "vl_backend": vb,
        "vl_server_url": url or None,
        "device": dev,
    }


def _detect_vl_backend(pipeline, fallback: str = "native") -> str:
    """Best-effort detection of the VL recognition backend from the pipeline config."""
    try:
        cfg = getattr(pipeline, "_merged_paddlex_config", None)
        if cfg is not None:
            vl = (cfg.get("SubModules") or {}).get("VLRecognition") or {}
            genai = vl.get("genai_config") or {}
            backend = genai.get("backend")
            if backend:
                return str(backend)
    except Exception:
        pass
    return fallback


def _default_device() -> Optional[str]:
    try:
        from paddlex.utils.device import get_default_device

        return str(get_default_device())
    except Exception:
        return None


def _detect_models(pipeline) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    try:
        cfg = getattr(pipeline, "_merged_paddlex_config", None)
        if cfg is not None:
            sub = cfg.get("SubModules") or {}
            ld = sub.get("LayoutDetection") or {}
            vl = sub.get("VLRecognition") or {}
            if ld.get("model_name"):
                models["layout_detection"] = ld.get("model_name")
            if vl.get("model_name"):
                models["vl_recognition"] = vl.get("model_name")
            if vl.get("model_dir"):
                models["vl_recognition_dir"] = vl.get("model_dir")
            if ld.get("model_dir"):
                models["layout_detection_dir"] = ld.get("model_dir")
    except Exception:
        pass
    return models or dict(DEFAULT_MODELS)


ALLOWED_DOC_ORIENTATION = ("auto", "off")


def normalize_doc_orientation(value: Optional[str]) -> str:
    """Validate ``--doc-orientation`` (``auto`` | ``off``); raises ValueError."""
    val = (str(value).strip().lower() if value is not None else "") or "auto"
    if val not in ALLOWED_DOC_ORIENTATION:
        raise ValueError(
            f"invalid --doc-orientation {value!r}; supported values: {', '.join(ALLOWED_DOC_ORIENTATION)}"
        )
    return val


def _doc_angle_from_raw(raw_json: Dict[str, Any]) -> Optional[int]:
    res = raw_json.get("res", raw_json) if isinstance(raw_json, dict) else {}
    if not isinstance(res, dict):
        return None
    dp = res.get("doc_preprocessor_res")
    if not isinstance(dp, dict):
        return None
    try:
        return int(round(float(dp.get("angle"))))
    except (TypeError, ValueError):
        return None


def _init_point_map(angle: int, orig_w: int, orig_h: int):
    """Return processed-pixel -> original-page-pixel inverse of cv2 rotate_image.

    PaddleX DocPreprocessor rotates the page with ``cv2.getRotationMatrix2D``
    (counter-clockwise) by the classifier angle (0/90/180/270) and the layout
    model then runs on the rotated image.  For the 90-degree multiples the
    inverse is exact (derived from the affine matrix):
      90:  (x, y) -> (W - y, x)        270: (x, y) -> (y, H - x)
      180: (x, y) -> (W - x, H - y)    0:   identity
    where (x, y) are coordinates in the processed image.
    """
    a = int(round(angle)) % 360
    W, H = float(orig_w), float(orig_h)

    def _f(x: float, y: float):
        if a == 90:
            return (W - y, x)
        if a == 180:
            return (W - x, H - y)
        if a == 270:
            return (y, H - x)
        return (x, y)

    return _f


def _map_box(bbox: Any, fn) -> Any:
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return bbox
    try:
        x0, y0, x1, y1 = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return bbox
    p0 = fn(x0, y0)
    p1 = fn(x1, y1)
    return [min(p0[0], p1[0]), min(p0[1], p1[1]), max(p0[0], p1[0]), max(p0[1], p1[1])]


def _map_quad(quad: Any, fn) -> Any:
    if not isinstance(quad, (list, tuple)):
        return quad
    out = []
    for pt in quad:
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            try:
                x, y = fn(float(pt[0]), float(pt[1]))
                out.append([x, y])
            except (TypeError, ValueError):
                out.append(pt)
        else:
            out.append(pt)
    return out


def map_doc_preprocessor_result(
    raw_json: Dict[str, Any], orig_w: int, orig_h: int
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Map a PaddleOCR-VL page result from doc-preprocessor pixels to page pixels.

    When ``use_doc_orientation_classify`` rotates the page, the pipeline runs
    layout/VLM on the rotated image and reports ``parsing_res_list`` /
    ``layout_det_res`` in the rotated frame (``width``/``height`` swapped for
    90/270).  This maps block/layout boxes, quads and polygons back to the
    original rendered page frame, restores ``width``/``height`` to the page
    size and records the mapping in ``doc_preprocessor_res``.  Returns
    ``(mapped_raw_json, angle)``; ``angle`` is None when no doc preprocessor
    info is present.  For angle 0 the payload is unchanged apart from size
    bookkeeping.
    """
    out = copy.deepcopy(raw_json)
    res = out.get("res", out) if isinstance(out, dict) else {}
    if not isinstance(res, dict):
        return out, None
    dp = res.get("doc_preprocessor_res")
    angle = _doc_angle_from_raw(out)
    if not isinstance(dp, dict) or angle is None:
        return out, None
    if angle not in (0, 90, 180, 270):
        # e.g. angle == -1 when the preprocessor ran with orientation disabled
        res["width"] = int(orig_w)
        res["height"] = int(orig_h)
        return out, None
    a = int(round(angle)) % 360
    fn = _init_point_map(a, orig_w, orig_h)
    if a in (90, 270):
        proc_w, proc_h = int(orig_h), int(orig_w)
    else:
        proc_w, proc_h = int(orig_w), int(orig_h)
    for blk in res.get("parsing_res_list") or []:
        if not isinstance(blk, dict):
            continue
        if "block_bbox" in blk:
            blk["block_bbox"] = _map_box(blk.get("block_bbox"), fn)
        if blk.get("block_quad") is not None:
            blk["block_quad"] = _map_quad(blk.get("block_quad"), fn)
        if blk.get("block_polygon_points") is not None:
            blk["block_polygon_points"] = _map_quad(blk.get("block_polygon_points"), fn)
    ld = res.get("layout_det_res")
    if isinstance(ld, dict):
        for box in ld.get("boxes") or []:
            if not isinstance(box, dict):
                continue
            if "coordinate" in box:
                box["coordinate"] = _map_box(box.get("coordinate"), fn)
            if box.get("quad") is not None:
                box["quad"] = _map_quad(box.get("quad"), fn)
    # PP-StructureV3 table results (and 1.8-style table_res_list when present):
    # cell boxes / OCR boxes are in the processed page frame too.
    for tr in res.get("table_res_list") or []:
        if not isinstance(tr, dict):
            continue
        if isinstance(tr.get("cell_box_list"), list):
            tr["cell_box_list"] = [_map_box(b, fn) for b in tr["cell_box_list"]]
        if isinstance(tr.get("cell_polygon_list"), list):
            tr["cell_polygon_list"] = [_map_quad(p, fn) for p in tr["cell_polygon_list"]]
        tp = tr.get("table_ocr_pred")
        if isinstance(tp, dict):
            if isinstance(tp.get("rec_boxes"), list):
                tp["rec_boxes"] = [_map_box(b, fn) for b in tp["rec_boxes"]]
            for key in ("rec_polys", "dt_polys"):
                if isinstance(tp.get(key), list):
                    tp[key] = [_map_quad(pl, fn) for pl in tp[key]]
    ocr = res.get("overall_ocr_res")
    if isinstance(ocr, dict):
        if isinstance(ocr.get("rec_boxes"), list):
            ocr["rec_boxes"] = [_map_box(b, fn) for b in ocr["rec_boxes"]]
        for key in ("rec_polys", "dt_polys"):
            if isinstance(ocr.get(key), list):
                ocr[key] = [_map_quad(pl, fn) for pl in ocr[key]]
    res["width"] = int(orig_w)
    res["height"] = int(orig_h)
    dp2 = dict(dp)
    dp2["angle"] = a
    dp2["processed_width"] = proc_w
    dp2["processed_height"] = proc_h
    dp2["mapped_to_original"] = True
    res["doc_preprocessor_res"] = dp2
    return out, a


def _make_pipeline(
    pipeline_version: str,
    chart: Optional[bool] = None,
    seal: Optional[bool] = None,
    deform: Optional[bool] = None,
    device: Optional[str] = None,
    engine: Optional[str] = None,
    vl_backend: Optional[str] = None,
    vl_server_url: Optional[str] = None,
    vl_api_model_name: Optional[str] = None,
    doc_orientation: Optional[str] = None,
):
    from paddleocr import PaddleOCRVL

    kwargs: Dict[str, Any] = {"pipeline_version": pipeline_version}
    if chart is not None:
        kwargs["use_chart_recognition"] = chart
    if seal is not None:
        kwargs["use_seal_recognition"] = seal
    if deform is not None:
        kwargs["use_layout_deform"] = deform
    if doc_orientation == "auto":
        # page-level orientation classification (PP-LCNet_x1_0_doc_ori);
        # doc unwarping (UVDoc) is not enabled.
        kwargs["use_doc_orientation_classify"] = True
        kwargs["use_doc_unwarping"] = False
    if device:
        kwargs["device"] = device
    if engine:
        kwargs["engine"] = engine
    # Non-native VL backends (vllm-server / sglang-server / ...) are forwarded
    # to PaddleOCRVL's vl_rec_* arguments; "native" is PaddleOCR's default and
    # is not passed explicitly.
    if vl_backend and vl_backend != "native":
        kwargs["vl_rec_backend"] = vl_backend
        if vl_server_url:
            kwargs["vl_rec_server_url"] = vl_server_url
        if vl_api_model_name:
            kwargs["vl_rec_api_model_name"] = vl_api_model_name
    return PaddleOCRVL(**kwargs)


def _backend_info(
    pipeline,
    pipeline_version: str,
    *,
    engine: Optional[str] = None,
    device: Optional[str] = None,
    vl_backend: Optional[str] = None,
) -> Dict[str, Any]:
    info = dict(DEFAULT_BACKEND)
    info["profile"] = pipeline_version
    try:
        import paddleocr as _po

        info["version"] = f"paddleocr {getattr(_po, '__version__', 'unknown')}"
    except Exception:
        pass
    # engine: PaddleX inference engine actually used (paddle / transformers / ...)
    common = getattr(pipeline, "_common_args", None)
    common = common if isinstance(common, dict) else {}
    actual_engine = common.get("engine") or engine or "paddle"
    info["engine"] = str(actual_engine)
    # device: resolved device (user value, else PaddleOCR default)
    resolved_device = normalize_device(common.get("device") or device)
    if not resolved_device:
        resolved_device = normalize_device(_default_device())
    info["device"] = str(resolved_device) if resolved_device else "unknown"
    # vl_backend: VL recognition backend (native or an external inference server)
    if vl_backend:
        info["vl_backend"] = str(vl_backend)
    else:
        info["vl_backend"] = _detect_vl_backend(pipeline, "native")
    info["models"] = _detect_models(pipeline)
    return info


# ---------------------------------------------------------------------------
# table recognition (cell boxes) — runs in a separate subprocess
# ---------------------------------------------------------------------------
def prepare_table_crops(
    page_results: List[PageResult],
    output_dir: Path,
    raw_dir: Path,
    *,
    pad: int = TABLE_CROP_PAD,
    log=print,
) -> List[Dict[str, Any]]:
    """Crop each ``table`` block region from the rendered page image.

    Returns manifest entries for :mod:`paddleocr_ir.table_worker`; table ids
    follow the adapter convention ``p{page}-t{n}`` (page-local table counter).
    """
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        log("[paddleocr_ir] warning: Pillow unavailable, table crops skipped")
        return []
    crops_dir = Path(raw_dir) / "table_crops"
    manifest_tables: List[Dict[str, Any]] = []
    for page in sorted(page_results, key=lambda p: p.index):
        res = unwrap_result(page.raw)
        parsing = res.get("parsing_res_list")
        if not isinstance(parsing, list):
            continue
        table_counter = 0
        page_idx = page.index
        for blk in parsing:
            if not isinstance(blk, dict):
                continue
            label = str(blk.get("block_label") or "").strip().lower()
            if label != "table":
                continue
            tid = f"p{page_idx}-t{table_counter}"
            table_counter += 1
            bbox_px = to_int_bbox(blk.get("block_bbox"))
            if bbox_px is None or page.image_abs_path is None:
                log(f"[paddleocr_ir] warning: {tid} skipped (no bbox or page image)")
                continue
            try:
                with Image.open(page.image_abs_path) as im:
                    iw, ih = im.size
                    sx = iw / float(page.coord_width or page.width or iw)
                    sy = ih / float(page.coord_height or page.height or ih)
                    x0 = max(0, int(round(bbox_px[0] * sx)) - pad)
                    y0 = max(0, int(round(bbox_px[1] * sy)) - pad)
                    x1 = min(iw, int(round(bbox_px[2] * sx)) + pad)
                    y1 = min(ih, int(round(bbox_px[3] * sy)) + pad)
                    if x1 - x0 < 2 or y1 - y0 < 2:
                        log(f"[paddleocr_ir] warning: {tid} bbox too small, table recognition skipped")
                        continue
                    crops_dir.mkdir(parents=True, exist_ok=True)
                    crop_abs = crops_dir / f"{tid}.png"
                    im.crop((x0, y0, x1, y1)).save(crop_abs, format="PNG")
            except Exception as exc:  # noqa: BLE001
                log(f"[paddleocr_ir] warning: {tid} crop failed: {exc}")
                continue
            # crop offset is expressed in page coordinate space
            quad = blk.get("block_quad")
            if quad is None:
                quad = blk.get("block_polygon_points")
            manifest_tables.append(
                {
                    "table_id": tid,
                    "page": page_idx,
                    "crop_path": str(crop_abs.resolve()),
                    "raw_path": str((Path(raw_dir) / f"table_{tid}.json").resolve()),
                    "crop_bbox_px": [
                        int(round(x0 / sx)),
                        int(round(y0 / sy)),
                        int(round(x1 / sx)),
                        int(round(y1 / sy)),
                    ],
                    "table_bbox_px": bbox_px,
                    "block_quad": quad,
                    "page_size": [int(page.width), int(page.height)],
                    "page_image": page.image,
                }
            )
    return manifest_tables


TABLE_WORKER_DEFAULT_URL = "http://127.0.0.1:18621"


def table_worker_health(url: str, timeout: float = 1.0) -> bool:
    """Return True when a ``table_worker.py --serve`` instance answers /health."""
    try:
        req = urllib.request.Request(url.rstrip("/") + "/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            if getattr(resp, "status", 200) != 200:
                return False
            data = json.loads(resp.read().decode("utf-8"))
        return isinstance(data, dict) and data.get("status") == "ok"
    except Exception:  # noqa: BLE001
        return False


def resolve_table_worker_url(
    table_worker_url: Optional[str], log=print
) -> Optional[str]:
    """Resolve ``--table-worker-url`` (None/'spawn' -> None, 'auto' -> probe default)."""
    raw = str(table_worker_url or "").strip()
    if not raw or raw.lower() in ("0", "off", "false", "no", "spawn", "subprocess"):
        return None
    if raw.lower() == "auto":
        if table_worker_health(TABLE_WORKER_DEFAULT_URL):
            return TABLE_WORKER_DEFAULT_URL
        return None
    base = raw.rstrip("/")
    if not base.startswith(("http://", "https://")):
        base = "http://" + base
    if table_worker_health(base):
        return base
    log(
        f"[paddleocr_ir] warning: persistent table worker at {base} is not reachable; "
        "falling back to spawning table_worker subprocess"
    )
    return None


def _run_table_recognition_remote(
    base_url: str,
    manifest: Dict[str, Any],
    manifest_tables: List[Dict[str, Any]],
    stats_path: Path,
    timeout: int,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    body = json.dumps(manifest, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/run",
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, dict) or not data.get("ok"):
        raise RuntimeError(f"table worker error: {(data or {}).get('error')}")
    records: Dict[str, Dict[str, Any]] = {}
    raw_records = data.get("records")
    if isinstance(raw_records, dict):
        for k, v in raw_records.items():
            if isinstance(v, dict):
                records[str(k)] = v
    if not records:
        for item in manifest_tables:
            p = Path(item["raw_path"])
            if p.is_file():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        records[item["table_id"]] = json.load(f)
                except (OSError, ValueError):
                    pass
    stats: Dict[str, Any] = {}
    if isinstance(data.get("stats"), dict):
        stats = dict(data["stats"])
    elif stats_path.is_file():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
        except (OSError, ValueError):
            stats = {}
    stats["wall_seconds"] = round(time.time() - t0, 3)
    stats["worker_mode"] = "persistent_http"
    stats["worker_url"] = base_url
    return records, stats


def run_table_recognition(
    manifest_tables: List[Dict[str, Any]],
    raw_dir: Path,
    *,
    device: Optional[str] = None,
    ocr_engine: str = OCR_ENGINE_DEFAULT,
    timeout: int = 3600,
    worker_url: Optional[str] = None,
    log=print,
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    """Run table recognition via a persistent worker (if configured) or subprocess.

    ``worker_url``: persistent ``table_worker.py --serve`` base URL, ``"auto"``
    (probe ``http://127.0.0.1:18621/health``), or None/"" to spawn a subprocess.
    If the persistent worker is unreachable, falls back to the subprocess.
    """
    raw_dir = Path(raw_dir)
    manifest_path = raw_dir / "table_manifest.json"
    stats_path = raw_dir / "table_run_stats.json"
    ocr_engine = normalize_ocr_engine(ocr_engine)
    manifest = {
        "tables": manifest_tables,
        "device": device,
        "ocr_engine": ocr_engine,
        "ocr_models": OCR_ENGINE_MODELS.get(ocr_engine),
        "stats_path": str(stats_path.resolve()),
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    resolved_url = resolve_table_worker_url(worker_url, log=log)
    if resolved_url and manifest_tables:
        log(
            f"[paddleocr_ir] table recognition (persistent worker): "
            f"{len(manifest_tables)} table(s) @ {resolved_url} ..."
        )
        try:
            return _run_table_recognition_remote(
                resolved_url, manifest, manifest_tables, stats_path, timeout
            )
        except Exception as exc:  # noqa: BLE001
            log(
                f"[paddleocr_ir] warning: persistent table worker failed ({type(exc).__name__}: {exc}); "
                "falling back to spawning table_worker subprocess"
            )
    worker = Path(__file__).resolve().with_name("table_worker.py")
    cmd = [sys.executable, str(worker), str(manifest_path)]
    log(
        f"[paddleocr_ir] table recognition (subprocess): "
        f"{len(manifest_tables)} table(s) ..."
    )
    t0 = time.time()
    proc = None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"[paddleocr_ir] warning: table worker failed to run: {exc}")
    if proc is not None:
        for line in (proc.stderr or "").splitlines():
            if line.startswith("[table_worker]"):
                log(line)
            elif proc.returncode != 0 and line.strip():
                log(f"[table_worker][stderr] {line}")
        if proc.returncode != 0:
            log(
                f"[paddleocr_ir] warning: table worker exited with code "
                f"{proc.returncode}"
            )
    records: Dict[str, Dict[str, Any]] = {}
    for item in manifest_tables:
        p = Path(item["raw_path"])
        if not p.is_file():
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                records[item["table_id"]] = json.load(f)
        except (OSError, ValueError) as exc:
            log(f"[paddleocr_ir] warning: could not read {p}: {exc}")
    stats: Dict[str, Any] = {}
    if stats_path.is_file():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
        except (OSError, ValueError):
            stats = {}
    stats["wall_seconds"] = round(time.time() - t0, 3)
    stats["worker_mode"] = "subprocess"
    return records, stats


def run_line_recognition(
    page_infos: List[Dict[str, Any]],
    raw_dir: Path,
    *,
    device: Optional[str] = None,
    timeout: int = 3600,
    log=print,
) -> Tuple[Dict[int, Dict[str, Any]], Dict[str, Any]]:
    """Run the PP-StructureV3 line-box worker subprocess; return (records, stats).

    ``page_infos``: ``[{"page_index", "image", "width", "height"}, ...]``.
    Records are keyed by page index (content of ``raw/line_p<idx>.json``).
    """
    raw_dir = Path(raw_dir)
    manifest_path = raw_dir / "line_manifest.json"
    stats_path = raw_dir / "line_run_stats.json"
    manifest = {
        "device": device,
        "out_dir": str(raw_dir.resolve()),
        "stats_path": str(stats_path.resolve()),
        "ocr_det": "PP-OCRv6_medium_det",
        "ocr_rec": "PP-OCRv6_medium_rec",
        "pages": page_infos,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    worker = Path(__file__).resolve().with_name("line_worker.py")
    cmd = [sys.executable, str(worker), str(manifest_path)]
    log(
        f"[paddleocr_ir] line polys (PP-StructureV3 subprocess): "
        f"{len(page_infos)} page(s) ..."
    )
    t0 = time.time()
    proc = None
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"[paddleocr_ir] warning: line worker failed to run: {exc}")
    if proc is not None:
        for line in (proc.stderr or "").splitlines():
            if line.startswith("[line_worker]"):
                log(line)
            elif proc.returncode != 0 and line.strip():
                log(f"[line_worker][stderr] {line}")
        for line in (proc.stdout or "").splitlines():
            if line.startswith("[line_worker]"):
                log(line)
        if proc.returncode != 0:
            log(f"[paddleocr_ir] warning: line worker exited with code {proc.returncode}")
    records: Dict[int, Dict[str, Any]] = {}
    for item in page_infos:
        p = raw_dir / f"line_p{int(item['page_index'])}.json"
        if not p.is_file():
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                rec = json.load(f)
            if isinstance(rec, dict):
                records[int(item["page_index"])] = rec
        except (OSError, ValueError) as exc:
            log(f"[paddleocr_ir] warning: could not read {p}: {exc}")
    stats: Dict[str, Any] = {}
    if stats_path.is_file():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)
        except (OSError, ValueError):
            stats = {}
    stats["wall_seconds"] = round(time.time() - t0, 3)
    return records, stats


def _release_pipeline(pipeline) -> None:
    """Best-effort release of the PaddleOCR-VL pipeline and its GPU memory."""
    try:
        pipeline.close()
    except Exception:
        pass
    del pipeline
    gc.collect()
    try:
        import paddle  # type: ignore

        paddle.device.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# main runner
# ---------------------------------------------------------------------------
def run_pipeline(
    input_path: Path,
    output_dir: Path,
    *,
    pages: Optional[str] = None,
    pipeline_version: str = "v1.8",
    dpi: int = 200,
    postprocess: bool = True,
    chart: Optional[bool] = True,
    seal: Optional[bool] = True,
    deform: Optional[bool] = None,
    device: Optional[str] = None,
    engine: Optional[str] = "paddle",
    vl_backend: Optional[str] = "native",
    vl_server_url: Optional[str] = None,
    vl_api_model_name: Optional[str] = None,
    doc_orientation: Optional[str] = "auto",
    crop_images: bool = True,
    cells: bool = True,
    polygons: bool = True,
    ocr_engine: str = OCR_ENGINE_DEFAULT,
    line_polys: bool = False,
    table_worker_url: Optional[str] = None,
    stats_path: Optional[Path] = None,
    log=print,
) -> Dict[str, Any]:
    """Run PaddleOCR-VL on ``input_path`` and write ocr-ir/1 outputs.

    Returns the IR dict.
    """
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"input file not found: {input_path}")

    # engine / device / VL backend validation (raises ValueError -> CLI exit 1)
    engine_opts = validate_engine_args(engine, vl_backend, vl_server_url, device)
    engine = engine_opts["engine"]
    vl_backend = engine_opts["vl_backend"]
    vl_server_url = engine_opts["vl_server_url"]
    device = engine_opts["device"]
    ocr_engine = normalize_ocr_engine(ocr_engine)
    doc_orientation = normalize_doc_orientation(doc_orientation)
    if chart is None:
        chart = True
    if seal is None:
        seal = True
    if vl_backend != "native":
        log(
            f"[paddleocr_ir] VL recognition backend: {vl_backend} @ {vl_server_url} "
            f"(engine={engine}, device={device or 'default'})"
        )

    t_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. page selection + rendering --------------------------------
    is_pdf = input_path.suffix.lower() in PDF_SUFFIXES
    total_pages = _pdf_page_count(input_path) if is_pdf else 1
    page_indices = parse_pages_arg(pages, total_pages) or list(range(total_pages))
    t_render0 = time.time()
    _, page_infos = render_input_pages(input_path, output_dir, page_indices, dpi=dpi)
    t_render = time.time() - t_render0
    log(
        f"[paddleocr_ir] rendered {len(page_infos)}/{total_pages} page(s) "
        f"at {dpi} dpi in {t_render:.2f}s"
    )

    # ---- 2. pipeline init ---------------------------------------------
    t_init0 = time.time()
    pipeline = _make_pipeline(
        pipeline_version,
        chart=chart,
        seal=seal,
        deform=deform,
        device=device,
        engine=engine,
        vl_backend=vl_backend,
        vl_server_url=vl_server_url,
        vl_api_model_name=vl_api_model_name,
        doc_orientation=doc_orientation,
    )
    t_init = time.time() - t_init0
    backend = _backend_info(
        pipeline,
        pipeline_version,
        engine=engine,
        device=device,
        vl_backend=vl_backend,
    )
    log(
        f"[paddleocr_ir] pipeline ready in {t_init:.2f}s "
        f"(engine={backend['engine']}, device={backend['device']}, "
        f"vl_backend={backend['vl_backend']}, version={backend['version']})"
    )

    # resolved paddlex config for traceability
    try:
        pipeline.export_paddlex_config_to_yaml(str(raw_dir / "pipeline_config_resolved.yaml"))
    except Exception as exc:  # non-fatal
        log(f"[paddleocr_ir] warning: could not dump resolved config: {exc}")

    # ---- 3. per-page prediction ---------------------------------------
    sampler = _GpuSampler(interval=1.0)
    sampler.start()
    results = []
    page_results: List[PageResult] = []
    page_stats: List[Dict[str, Any]] = []
    try:
        for info in page_infos:
            t0 = time.time()
            outs = list(pipeline.predict(str(info["image_abs"])))
            elapsed = time.time() - t0
            if not outs:
                raise RuntimeError(f"pipeline returned no result for page {info['index']}")
            res = outs[0]
            results.append(res)
            raw_json = _result_json(res)
            doc_angle: Optional[int] = None
            if doc_orientation == "auto":
                raw_json, doc_angle = map_doc_preprocessor_result(
                    raw_json, int(info["width"]), int(info["height"])
                )
            md_text = _result_markdown(res, str(info["image_abs"]))
            idx = info["index"]
            with open(raw_dir / f"p{idx}_res.json", "w", encoding="utf-8") as f:
                json.dump(raw_json, f, ensure_ascii=False)
            with open(raw_dir / f"p{idx}_markdown.json", "w", encoding="utf-8") as f:
                json.dump({"markdown_text": md_text}, f, ensure_ascii=False)
            page_results.append(
                PageResult(
                    index=idx,
                    raw=raw_json,
                    width=info["width"],
                    height=info["height"],
                    image=info["image"],
                    image_abs_path=info["image_abs"],
                    markdown_text=md_text,
                )
            )
            page_stats.append(
                {
                    "page_index": idx,
                    "seconds": round(elapsed, 3),
                    "input_px": [info["width"], info["height"]],
                    "doc_angle": doc_angle,
                }
            )
            log(
                f"[paddleocr_ir] page {idx}: {len(raw_json.get('res', raw_json).get('parsing_res_list', []))} blocks "
                f"in {elapsed:.2f}s"
            )
    finally:
        sampler.stop()
        sampler.join(timeout=2)

    # ---- 4. multi-page postprocess ------------------------------------
    # ``restructure_pages`` is called whenever postprocess is enabled (also for
    # a single page: PaddleX then runs the lightweight basic restructuring /
    # title releveling, which still yields a document-level markdown).
    pp_info = PostprocessInfo(applied=False, merge_tables=False, relevel_titles=False)
    if postprocess and len(results) >= 1:
        t0 = time.time()
        try:
            pp_out = list(
                pipeline.restructure_pages(
                    results, merge_tables=True, relevel_titles=True
                )
            )
            pp_md_parts = []
            pp_jsons = []
            for r in pp_out:
                md_text = _result_markdown(r)
                if md_text:
                    pp_md_parts.append(md_text)
                pp_jsons.append(_result_json(r))
            pp_md = "\n\n".join(pp_md_parts).strip()
            if pp_md:
                pp_md += "\n"
            with open(raw_dir / "postprocess_res.json", "w", encoding="utf-8") as f:
                json.dump(pp_jsons, f, ensure_ascii=False)
            with open(raw_dir / "postprocess_markdown.txt", "w", encoding="utf-8") as f:
                f.write(pp_md)
            pp_info = PostprocessInfo(
                applied=True,
                markdown_text=pp_md,
                merge_tables=True,
                relevel_titles=True,
                merged_tables=_extract_merged_tables(pp_jsons),
            )
            log(f"[paddleocr_ir] restructure_pages done in {time.time() - t0:.2f}s")
        except Exception as exc:
            log(f"[paddleocr_ir] warning: restructure_pages failed: {exc}")
    else:
        log("[paddleocr_ir] postprocess disabled (--no-postprocess)")

    # ---- 4b. table recognition (cells) in a separate subprocess --------
    # Run after the 1.8 phase so the two model stacks never coexist on the
    # GPU: release the 1.8 pipeline first, then spawn the worker process.
    table_records: Dict[str, Dict[str, Any]] = {}
    table_stats: Optional[Dict[str, Any]] = None
    if cells:
        manifest_tables = prepare_table_crops(page_results, output_dir, raw_dir, log=log)
        if manifest_tables:
            _release_pipeline(pipeline)
            pipeline = None  # type: ignore[assignment]
            table_records, table_stats = run_table_recognition(
                manifest_tables,
                raw_dir,
                device=device,
                ocr_engine=ocr_engine,
                worker_url=table_worker_url,
                log=log,
            )
            if table_stats:
                log(
                    f"[paddleocr_ir] table recognition done: "
                    f"{len(table_records)}/{len(manifest_tables)} table(s), "
                    f"wall {table_stats.get('wall_seconds')}s, "
                    f"gpu_peak={table_stats.get('gpu_peak_mem_mb')} MB"
                )
        else:
            log("[paddleocr_ir] no table blocks: table recognition skipped")
    else:
        log("[paddleocr_ir] cells disabled (--no-cells): table recognition skipped")

    # ---- 4c. optional line-level boxes (--line-polys, PP-StructureV3) ----
    line_records: Dict[int, Dict[str, Any]] = {}
    line_stats: Optional[Dict[str, Any]] = None
    if line_polys:
        line_pages = [
            {
                "page_index": p.index,
                "image": str(Path(p.image_abs_path).resolve()),
                "width": int(p.width),
                "height": int(p.height),
            }
            for p in page_results
            if p.image_abs_path is not None
        ]
        if line_pages:
            if pipeline is not None:
                _release_pipeline(pipeline)
                pipeline = None  # type: ignore[assignment]
            line_records, line_stats = run_line_recognition(
                line_pages, raw_dir, device=device, log=log
            )
            if line_stats:
                log(
                    f"[paddleocr_ir] line polys done: {len(line_records)}/{len(line_pages)} page(s), "
                    f"wall {line_stats.get('wall_seconds')}s, "
                    f"gpu_peak={line_stats.get('gpu_peak_mem_mb')} MB"
                )

    # ---- 5. build + write IR ------------------------------------------
    # Capabilities reflect what actually ran in this invocation.
    caps = default_capabilities(
        cell_bbox=bool(cells),
        polygon=bool(polygons),
        block_polygon=bool(polygons),
        multi_page_postprocess=(
            ["merge_tables", "relevel_titles"] if pp_info.applied else []
        ),
        chart_seal_default_image=(not bool(chart) and not bool(seal)),
        chart_to_table=bool(chart),
        seal=bool(seal),
        formula=True,
        region_status=True,
        region_score="none",
        streaming=False,
        kie=False,
        rotation_auto=(doc_orientation == "auto"),
        native_text_layer=False,
        language=list(SUPPORTED_LANGUAGES),
    )
    ir = build_ir(
        page_results,
        source_file=str(input_path),
        sha256=sha256_file(input_path),
        total_page_count=total_pages,
        backend=backend,
        capabilities=caps,
        output_dir=output_dir,
        postprocess=pp_info,
        crop_images=crop_images,
        table_records=table_records,
        cells=cells,
        polygons=polygons,
        line_records=line_records,
        line_polys=line_polys,
        options={
            "pages": pages,
            "dpi": dpi,
            "pipeline_version": pipeline_version,
            "engine": engine,
            "device": device,
            "vl_backend": vl_backend,
            "use_chart_recognition": chart,
            "use_seal_recognition": seal,
            "use_layout_deform": deform,
            "postprocess_requested": postprocess,
            "cells_requested": cells,
            "polygons_requested": polygons,
            "ocr_engine": ocr_engine,
            "line_polys": bool(line_polys),
            "table_worker_url": table_worker_url,
            "doc_orientation": doc_orientation,
        },
    )
    write_outputs(ir, output_dir)

    # meta for offline rebuild / traceability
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
        "postprocess": {
            "applied": pp_info.applied,
            "merge_tables": pp_info.merge_tables,
            "relevel_titles": pp_info.relevel_titles,
            "markdown_file": "raw/postprocess_markdown.txt" if pp_info.applied else None,
        },
        "cells": {
            "enabled": bool(cells),
            "polygons_enabled": bool(polygons),
        },
        "table_records": [
            {"table_id": tid, "file": f"raw/table_{tid}.json"}
            for tid in sorted(table_records)
        ],
        "line_polys": {
            "enabled": bool(line_polys),
            "records": [
                {"page": int(pi), "file": f"raw/line_p{int(pi)}.json"}
                for pi in sorted(line_records)
            ],
        },
        "options": ir["doc"].get("options", {}),
    }
    with open(raw_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # ---- 6. stats ------------------------------------------------------
    stats = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "pipeline_version": pipeline_version,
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
        "vl_backend": backend.get("vl_backend"),
        "ocr_engine": ocr_engine,
        "ocr_models": OCR_ENGINE_MODELS.get(ocr_engine) if cells else None,
        "doc_orientation": {
            "mode": doc_orientation,
            "pages": [
                {"page_index": ps["page_index"], "angle": ps.get("doc_angle")}
                for ps in page_stats
            ],
        },
        "line_polys": {
            "enabled": bool(line_polys),
            "summary": ir["doc"].get("line_polys"),
            "worker": line_stats,
        },
        "cells": {
            "enabled": bool(cells),
            "polygons_enabled": bool(polygons),
            "tables_total": len(ir["tables"]),
            "tables_with_cells": ir["doc"].get("cells", {}).get("tables_with_cells"),
            "cell_count": len(ir.get("table_cells") or []),
        },
        "table_recognition": table_stats,
    }
    if stats_path:
        stats_path = Path(stats_path)
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    try:
        with open(raw_dir / "run_stats.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    log(
        f"[paddleocr_ir] done: {len(ir['blocks'])} blocks, {len(ir['tables'])} tables, "
        f"{len(ir.get('table_cells') or [])} cells, "
        f"{stats['total_seconds']}s total, gpu_peak_1.8={stats['gpu_peak_mem_mb']} MB"
    )
    return ir


# ---------------------------------------------------------------------------
# offline rebuild from saved raw results
# ---------------------------------------------------------------------------
def rebuild_from_raw(
    raw_dir: Path,
    output_dir: Path,
    *,
    crop_images: bool = True,
) -> Dict[str, Any]:
    """Rebuild ocr_ir.json from an existing ``raw/`` directory (no PaddleOCR)."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    meta_path = raw_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"meta.json not found in {raw_dir}")
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    source_root = raw_dir.parent  # pages/ live next to raw/
    page_results: List[PageResult] = []
    for p in meta.get("pages", []):
        idx = int(p["index"])
        res_path = raw_dir / f"p{idx}_res.json"
        with open(res_path, "r", encoding="utf-8") as f:
            raw_json = json.load(f)
        md_text = None
        md_path = raw_dir / f"p{idx}_markdown.json"
        if md_path.exists():
            with open(md_path, "r", encoding="utf-8") as f:
                md_text = json.load(f).get("markdown_text")
        img_rel = p.get("image")
        img_abs = (source_root / img_rel) if img_rel else None
        page_results.append(
            PageResult(
                index=idx,
                raw=raw_json,
                width=int(p["width"]),
                height=int(p["height"]),
                image=img_rel,
                image_abs_path=img_abs if (img_abs and img_abs.exists()) else None,
                markdown_text=md_text,
            )
        )

    pp_meta = meta.get("postprocess") or {}
    pp_info = PostprocessInfo(
        applied=bool(pp_meta.get("applied")),
        merge_tables=bool(pp_meta.get("merge_tables")),
        relevel_titles=bool(pp_meta.get("relevel_titles")),
    )
    if pp_info.applied and pp_meta.get("markdown_file"):
        pp_md_path = source_root / pp_meta["markdown_file"]
        if pp_md_path.exists():
            pp_info.markdown_text = pp_md_path.read_text(encoding="utf-8")

    table_records: Dict[str, Dict[str, Any]] = {}
    for entry in meta.get("table_records") or []:
        if not isinstance(entry, dict) or not entry.get("file"):
            continue
        rec_path = source_root / entry["file"]
        if rec_path.is_file():
            try:
                with open(rec_path, "r", encoding="utf-8") as f:
                    table_records[entry.get("table_id")] = json.load(f)
            except (OSError, ValueError):
                pass
    cells_meta = meta.get("cells") if isinstance(meta.get("cells"), dict) else {}
    cells_enabled = bool(cells_meta.get("enabled", bool(table_records)))
    polygons_enabled = bool(cells_meta.get("polygons_enabled", True))
    line_meta = meta.get("line_polys") if isinstance(meta.get("line_polys"), dict) else {}
    line_enabled = bool(line_meta.get("enabled", False))
    line_records: Dict[int, Dict[str, Any]] = {}
    for entry in line_meta.get("records") or []:
        if not isinstance(entry, dict) or not entry.get("file"):
            continue
        lp = source_root / entry["file"]
        if lp.is_file():
            try:
                with open(lp, "r", encoding="utf-8") as f:
                    rec = json.load(f)
                if isinstance(rec, dict):
                    line_records[int(entry.get("page", rec.get("page", 0)))] = rec
            except (OSError, ValueError):
                pass

    ir = build_ir(
        page_results,
        source_file=meta.get("source", {}).get("file", ""),
        sha256=meta.get("source", {}).get("sha256", ""),
        total_page_count=meta.get("source", {}).get("page_count"),
        backend=meta.get("backend"),
        capabilities=meta.get("capabilities"),
        output_dir=output_dir,
        postprocess=pp_info,
        crop_images=crop_images,
        table_records=table_records,
        cells=cells_enabled,
        polygons=polygons_enabled,
        line_records=line_records,
        line_polys=line_enabled,
        cells_source_label=(
            "pp_structurev3_table"
            if (meta.get("options") or {}).get("pipeline") == "structure"
            else "table_recognition_v2"
        ),
        options=(meta.get("options") or {}),
    )
    write_outputs(ir, output_dir)
    return ir
