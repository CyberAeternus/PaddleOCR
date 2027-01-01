"""Subprocess worker: PaddleOCR table recognition for table crops.

Run as a separate process (by :mod:`paddleocr_ir.runner`) after the
PaddleOCR-VL-1.8 phase, so the two model stacks never occupy GPU memory at the
same time (1.8 pipeline is released/closed by the parent before spawning us).

Usage::

    python table_worker.py <manifest.json>

Manifest::

    {"device": "gpu"|null,
     "tables": [{"table_id": "p0-t0", "page": 0, "crop_path": "...png",
                 "raw_path": "...json", "crop_bbox_px": [x0,y0,x1,y1],
                 "table_bbox_px": [...], "block_quad": [[x,y]x4]|null,
                 "page_size": [W, H], "page_image": "..."}]}

Rotation correction (tables printed sideways / tilted on the page):
  1. ``block_quad`` from PaddleOCR-VL layout: if the quad is tilted relative to
     the page axes (``|skew| >= 3 deg``) the crop is de-skewed first
     (``skew_angle_from_quad``).
  2. Orientation: ``PP-LCNet_x1_0_doc_ori`` (``DocImgOrientationClassification``,
     the same model PaddleX uses for table orientation) classifies the (de-skewed)
     crop into 0/90/180/270 degrees CCW; the crop is rotated by that angle and
     table recognition runs once.
  3. Fallback / safety net: when the classifier is unavailable or its score is
     low, or when the chosen orientation's OCR quality is suspect, all four base
     rotations (0/90/180/270) are run and ``choose_best_rotation`` picks the
     winner (0 deg / classifier choice kept unless another angle is clearly
     better by ``CHOOSE_MARGIN``).
  4. ``table_res`` is stored in the **upright (rotated) image coordinate
     space** together with the recorded ``rotation.steps``; the adapter builds
     the cell grid in that upright space (so ``row/col`` follow the reading
     orientation) and inverse-rotates each cell's bbox/polygon back to crop
     pixels (adds the crop offset exactly as for unrotated tables).

For each table a raw JSON record is written to ``raw_path``::

    {"table_id", "page", "crop_bbox_px", "table_bbox_px", "page_size",
     "mode": "cells_trans_to_html", "error": null|str, "seconds": float,
     "rotation": {"angle_ccw", "source", "quad_skew_deg", "orientation",
                  "steps": [{"angle_ccw", "from_size", "to_size", "reason"}],
                  "candidates": [{"base_angle", "quality"}]},
     "table_res": {"cell_box_list": [...], "pred_html": "...",
                   "table_ocr_pred": {"rec_boxes": [...], "rec_texts": [...]}}}

``table_res`` coordinates are in the upright (rotated) image pixel space
(identical to the original crop space when ``rotation.steps`` is empty); the
adapter maps cells back to page coordinates using ``rotation.steps``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

if __package__ in (None, ""):
    # allow `python path/to/paddleocr_ir/table_worker.py manifest.json`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paddleocr_ir.cells import (  # noqa: E402
    choose_best_rotation,
    normalize_angle,
    skew_angle_from_quad,
    text_quality,
)

WHITE = (255, 255, 255)
SKEW_MIN_DEG = 3.0  # ignore quad tilt below this (layout-quad noise)
MIN_ORI_SCORE = 0.5  # orientation classifier confidence floor
SUSPECT_QUALITY = 0.6  # chosen-orientation OCR quality below this triggers fallback
CHOOSE_MARGIN = 0.15  # challenger must beat the incumbent by this much
BASE_ANGLES = (0.0, 90.0, 180.0, 270.0)
OCR_ENGINES = ("ppocrv4", "ppocrv6")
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


DEFAULT_OCR_ENGINE = "ppocrv6"


def normalize_ocr_engine_safe(value: Any) -> str:
    """Normalise a manifest ``ocr_engine`` value (default/unknown -> ppocrv6)."""
    val = str(value or DEFAULT_OCR_ENGINE).strip().lower() or DEFAULT_OCR_ENGINE
    return val if val in OCR_ENGINES else DEFAULT_OCR_ENGINE


def build_pipeline_kwargs(device: Optional[str], ocr_engine: str = DEFAULT_OCR_ENGINE) -> Dict[str, Any]:
    """TableRecognitionPipelineV2 kwargs for the selected cell-text OCR engine.

    ``ppocrv4`` leaves the pipeline defaults untouched (GeneralOCR:
    PP-OCRv4_server_det + PP-OCRv4_server_rec_doc); ``ppocrv6`` passes
    PaddleOCR 3.8's PP-OCRv6_medium_det / PP-OCRv6_medium_rec model names.
    """
    kwargs: Dict[str, Any] = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_layout_detection": False,
    }
    if device:
        kwargs["device"] = device
    eng = normalize_ocr_engine_safe(ocr_engine)
    if eng == "ppocrv6":
        kwargs["text_detection_model_name"] = OCR_ENGINE_MODELS["ppocrv6"]["text_detection"]
        kwargs["text_recognition_model_name"] = OCR_ENGINE_MODELS["ppocrv6"]["text_recognition"]
    return kwargs


def build_slim_pipeline(device: Optional[str], ocr_engine: str = DEFAULT_OCR_ENGINE):
    """Build a TableRecognitionV2-compatible pipeline without unused structure models.

    PaddleX's ``_TableRecognitionPipelineV2`` eagerly loads SLANeXt_wired /
    SLANeXt_wireless (~698 MB) even though the cells->HTML path
    (``use_*_table_cells_trans_to_html=True``) never calls them.  This helper
    instantiates the same internal pipeline class with a copy of the stock
    ``table_recognition_v2`` config (layout detection / doc preprocessor off,
    GeneralOCR det+rec set per ``ocr_engine``) and skips only the two SLANeXt
    structure models.  Everything else (table classification, RT-DETR cell
    detection, OCR, post-processing) runs through the unmodified PaddleX code,
    so results are identical to ``TableRecognitionPipelineV2`` with the same
    model settings.  Raises on any incompatible PaddleX version (caller falls
    back to the public ``TableRecognitionPipelineV2``).
    """
    import copy

    from paddlex.inference import load_pipeline_config
    from paddlex.inference.pipelines.table_recognition.pipeline_v2 import (
        _TableRecognitionPipelineV2,
    )

    eng = normalize_ocr_engine_safe(ocr_engine)
    models = OCR_ENGINE_MODELS[eng]
    cfg = copy.deepcopy(load_pipeline_config("table_recognition_v2"))
    cfg["use_doc_preprocessor"] = False
    cfg["use_layout_detection"] = False
    cfg["use_ocr_model"] = True
    ocr_cfg = cfg["SubPipelines"]["GeneralOCR"]["SubModules"]
    ocr_cfg["TextDetection"]["model_name"] = models["text_detection"]
    ocr_cfg["TextRecognition"]["model_name"] = models["text_recognition"]

    class _SlimTableRecognitionPipeline(_TableRecognitionPipelineV2):
        def create_model(self, config, **kwargs):
            if config.get("model_name") in ("SLANeXt_wired", "SLANeXt_wireless"):
                return None
            return super().create_model(config, **kwargs)

    kwargs: Dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    return _SlimTableRecognitionPipeline(cfg, **kwargs)


def build_table_pipeline(device: Optional[str], ocr_engine: str = DEFAULT_OCR_ENGINE):
    """Return ``(pipeline, impl)``: slim component pipeline if possible, else public V2."""
    eng = normalize_ocr_engine_safe(ocr_engine)
    try:
        pipe = build_slim_pipeline(device, eng)
        return pipe, "slim_components"
    except Exception as exc:  # noqa: BLE001 - fall back to the public pipeline
        print(
            f"[table_worker] warning: slim pipeline unavailable ({type(exc).__name__}: {exc}); "
            "falling back to TableRecognitionPipelineV2",
            file=sys.stderr,
            flush=True,
        )
        from paddleocr import TableRecognitionPipelineV2

        return TableRecognitionPipelineV2(**build_pipeline_kwargs(device, eng)), "table_recognition_v2"


def to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool, int, float)):
        return obj
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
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
        return float(out.stdout.strip().splitlines()[0].strip())
    except Exception:
        return None


class _GpuSampler(threading.Thread):
    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self._stop_evt = threading.Event()
        self.samples: List[float] = []

    def run(self) -> None:  # type: ignore[override]
        while not self._stop_evt.is_set():
            mem = _nvidia_smi_mem_mb()
            if mem is not None:
                self.samples.append(mem)
            self._stop_evt.wait(self.interval)

    def stop(self) -> None:
        self._stop_evt.set()

    def peak_mb(self) -> Optional[float]:
        return max(self.samples) if self.samples else None


def _extract_table_res(res: Any) -> Dict[str, Any]:
    j = getattr(res, "json", None)
    if callable(j):
        j = j()
    j = to_jsonable(j) if j is not None else {}
    inner = j.get("res", j) if isinstance(j, dict) else {}
    trl = inner.get("table_res_list") if isinstance(inner, dict) else None
    if isinstance(trl, list) and trl and isinstance(trl[0], dict):
        t = trl[0]
        return {
            "cell_box_list": t.get("cell_box_list") or [],
            "pred_html": t.get("pred_html") or "",
            "table_ocr_pred": t.get("table_ocr_pred") or {},
        }
    return {"cell_box_list": [], "pred_html": "", "table_ocr_pred": {}}


class _OrientationClassifier:
    """Thin wrapper around PP-LCNet_x1_0_doc_ori (0/90/180/270 CCW correction)."""

    def __init__(self, device: Optional[str] = None) -> None:
        from paddleocr import DocImgOrientationClassification

        kwargs: Dict[str, Any] = {}
        if device:
            kwargs["device"] = device
        self.model = DocImgOrientationClassification(**kwargs)
        self.available = True

    def predict_path(self, path: Path) -> Tuple[Optional[float], Optional[float]]:
        try:
            outs = list(self.model.predict(str(path)))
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
            ang = normalize_angle(float(labels[0]))
            score = float(scores[0]) if scores else None
            return ang, score
        except Exception:  # noqa: BLE001
            return None, None


def _rotate(im, angle_ccw: float):
    if abs(angle_ccw) < 1e-6:
        return im
    return im.rotate(angle_ccw, expand=True, resample=Image.BICUBIC, fillcolor=WHITE)


def _process_table(
    item: Dict[str, Any],
    pipe,
    orient: Optional[_OrientationClassifier],
    tmpdir: Path,
    ocr_engine: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run rotation correction + table recognition for one table crop.

    Returns ``(record, stats_entry)``.
    """
    table_id = str(item.get("table_id"))
    record: Dict[str, Any] = {
        "table_id": table_id,
        "page": item.get("page"),
        "crop_bbox_px": item.get("crop_bbox_px"),
        "table_bbox_px": item.get("table_bbox_px"),
        "page_size": item.get("page_size"),
        "mode": "cells_trans_to_html",
        "ocr_engine": ocr_engine,
        "error": None,
        "seconds": None,
        "rotation": None,
        "table_res": None,
    }
    stats: Dict[str, Any] = {
        "table_id": table_id,
        "seconds": None,
        "n_cell_boxes": 0,
        "rotation_deg": 0.0,
        "rotation_source": None,
        "error": None,
    }
    t0 = time.time()
    try:
        im = Image.open(item["crop_path"]).convert("RGB")
        crop_size = list(im.size)  # (W, H)
        steps: List[Dict[str, Any]] = []
        reasons: List[str] = []

        # 1) de-skew from the layout quad (tilted rectangles only)
        skew = skew_angle_from_quad(item.get("block_quad"))
        skew_used = 0.0
        cur = im
        if skew is not None and abs(skew) >= SKEW_MIN_DEG:
            nxt = _rotate(cur, skew)
            steps.append(
                {
                    "angle_ccw": round(float(skew), 4),
                    "from_size": list(cur.size),
                    "to_size": list(nxt.size),
                    "reason": "block_quad",
                }
            )
            reasons.append("block_quad")
            skew_used = float(skew)
            cur = nxt

        # 2) orientation classifier on the (de-skewed) crop
        ori_angle: Optional[float] = None
        ori_score: Optional[float] = None
        if orient is not None and orient.available:
            ori_path = tmpdir / f"{table_id}_orient.png"
            cur.save(ori_path)
            ori_angle, ori_score = orient.predict_path(ori_path)
        preferred: Optional[float] = None
        if ori_angle is not None and ori_score is not None and ori_score >= MIN_ORI_SCORE:
            preferred = normalize_angle(ori_angle)

        # 3) table recognition at the preferred angle (or 0), then fallback
        tried: Dict[float, Dict[str, Any]] = {}

        def run_base(base_angle: float) -> Dict[str, Any]:
            base_angle = normalize_angle(base_angle)
            if base_angle in tried:
                return tried[base_angle]
            img = _rotate(cur, base_angle)
            p = tmpdir / f"{table_id}_base{int(round(base_angle))}.png"
            img.save(p)
            outs = list(
                pipe.predict(
                    str(p),
                    use_table_orientation_classify=False,
                    use_wired_table_cells_trans_to_html=True,
                    use_wireless_table_cells_trans_to_html=True,
                )
            )
            if not outs:
                raise RuntimeError("table pipeline returned no result")
            tr = _extract_table_res(outs[0])
            entry = {
                "base_angle": base_angle,
                "size": list(img.size),
                "table_res": tr,
                "quality": text_quality(tr),
            }
            tried[base_angle] = entry
            return entry

        first_angle = preferred if preferred is not None else 0.0
        first = run_base(first_angle)
        fallback_used = False
        if preferred is None or first["quality"] < SUSPECT_QUALITY:
            fallback_used = True
            for a in BASE_ANGLES:
                run_base(a)
            best = choose_best_rotation(
                {a: e["quality"] for a, e in tried.items()},
                preferred=first_angle,
                margin=CHOOSE_MARGIN,
            )
        else:
            best = first_angle
        chosen = tried[best]

        # 4) record the applied steps (base rotation appended when non-zero)
        if abs(best) > 1e-6:
            reason = "orientation_classifier"
            if fallback_used and (preferred is None or best != preferred):
                reason = "multi_direction"
            steps.append(
                {
                    "angle_ccw": round(float(best), 4),
                    "from_size": list(cur.size),
                    "to_size": chosen["size"],
                    "reason": reason,
                }
            )
            reasons.append(reason)

        total_angle = normalize_angle(skew_used + best)
        rotation_source = "+".join(dict.fromkeys(reasons)) if reasons else None

        # 5) keep table_res in the upright (rotated) image coordinate space;
        #    the adapter maps the cell grid back to page coordinates through
        #    `rotation.steps` (grid row/col stay in reading orientation).
        record["table_res"] = chosen["table_res"]
        record["rotation"] = {
            "angle_ccw": total_angle,
            "source": rotation_source,
            "quad_skew_deg": round(float(skew), 4) if skew is not None else None,
            "orientation": (
                {"angle": ori_angle, "score": ori_score}
                if ori_angle is not None
                else None
            ),
            "steps": steps,
            "candidates": [
                {"base_angle": a, "quality": e["quality"]}
                for a, e in sorted(tried.items())
            ],
            "crop_size": crop_size,
            "upright_size": list(chosen["size"]),
        }
        stats["rotation_deg"] = total_angle
        stats["rotation_source"] = rotation_source
        stats["candidates"] = {
            str(int(a)): e["quality"] for a, e in sorted(tried.items())
        }
        stats["n_cell_boxes"] = len((chosen["table_res"] or {}).get("cell_box_list") or [])
    except Exception as exc:  # noqa: BLE001
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["table_res"] = None
        stats["error"] = record["error"]
        print(
            f"[table_worker] {table_id} FAILED: {record['error']}",
            file=sys.stderr,
            flush=True,
        )
    record["seconds"] = round(time.time() - t0, 3)
    stats["seconds"] = record["seconds"]
    return record, stats


def _new_stats(ocr_engine: str) -> Dict[str, Any]:
    return {
        "init_seconds": None,
        "orientation_model_init_seconds": None,
        "pipeline_impl": None,
        "ocr_engine": ocr_engine,
        "ocr_models": dict(OCR_ENGINE_MODELS[ocr_engine]),
        "tables": [],
        "gpu_peak_mem_mb": None,
        "error": None,
    }


def _write_json(path: Optional[Any], obj: Any) -> None:
    if not path:
        return
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
    except OSError:
        pass


class _WorkerState:
    """Cached pipelines + orientation classifier (used by --serve and one-shot)."""

    def __init__(self, device: Optional[str] = None) -> None:
        self.device = device
        self.pipelines: Dict[str, Dict[str, Any]] = {}
        self.orient: Optional[_OrientationClassifier] = None
        self.orient_tried = False
        self.orient_init_seconds: Optional[float] = None
        self.orient_note: Optional[str] = None

    def get_pipeline(self, ocr_engine: str) -> Tuple[Any, float, str, bool]:
        """Return ``(pipe, init_seconds, impl, cached)`` for ``ocr_engine``."""
        ent = self.pipelines.get(ocr_engine)
        if ent is not None:
            return ent["pipe"], float(ent["init_seconds"]), ent["impl"], True
        t0 = time.time()
        pipe, impl = build_table_pipeline(self.device, ocr_engine)
        dt = round(time.time() - t0, 3)
        self.pipelines[ocr_engine] = {"pipe": pipe, "init_seconds": dt, "impl": impl}
        return pipe, dt, impl, False

    def get_orient(self) -> Optional[_OrientationClassifier]:
        if not self.orient_tried:
            self.orient_tried = True
            try:
                t0 = time.time()
                self.orient = _OrientationClassifier(device=self.device)
                self.orient_init_seconds = round(time.time() - t0, 3)
            except Exception as exc:  # noqa: BLE001
                self.orient = None
                self.orient_note = f"{type(exc).__name__}: {exc}"
                print(
                    f"[table_worker] warning: orientation classifier unavailable ({self.orient_note}); "
                    "using multi-direction fallback",
                    file=sys.stderr,
                    flush=True,
                )
        return self.orient


def _run_tables(
    manifest: Dict[str, Any],
    state: _WorkerState,
    *,
    log=print,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Process all tables of a manifest; returns ``(records_by_id, stats)``."""
    tables = manifest.get("tables") or []
    stats_path = manifest.get("stats_path")
    raw_ocr_engine = manifest.get("ocr_engine")
    ocr_engine = normalize_ocr_engine_safe(raw_ocr_engine)
    if raw_ocr_engine is not None and str(raw_ocr_engine).strip().lower() not in OCR_ENGINES:
        print(
            f"[table_worker] warning: unknown ocr_engine {raw_ocr_engine!r}, using {ocr_engine}",
            file=sys.stderr,
            flush=True,
        )
    stats = _new_stats(ocr_engine)
    records: Dict[str, Any] = {}
    if not tables:
        _write_json(stats_path, stats)
        return records, stats

    sampler = _GpuSampler(interval=1.0)
    sampler.start()
    tmpdir_obj = tempfile.TemporaryDirectory(prefix="paddleocr_ir_tables_")
    tmpdir = Path(tmpdir_obj.name)
    try:
        pipe, init_s, impl, cached = state.get_pipeline(ocr_engine)
        stats["init_seconds"] = init_s
        stats["pipeline_impl"] = impl
        stats["pipeline_cached"] = cached
        orient = state.get_orient()
        stats["orientation_model_init_seconds"] = state.orient_init_seconds
        if not cached:
            log(
                f"[table_worker] pipeline ready in {init_s}s ({impl}; ocr={ocr_engine}; "
                f"orientation model: {'ok' if orient else 'unavailable'})"
            )
        for item in tables:
            record, entry = _process_table(item, pipe, orient, tmpdir, ocr_engine=ocr_engine)
            records[str(item.get("table_id"))] = record
            raw_path = Path(item["raw_path"])
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False)
            stats["tables"].append(entry)
            print(
                f"[table_worker] {entry['table_id']}: {entry['n_cell_boxes']} cell boxes, "
                f"rotation={entry['rotation_deg']}deg ({entry['rotation_source']}), "
                f"candidates={entry.get('candidates')}, {entry['seconds']}s"
                + (f" (error: {entry['error']})" if entry["error"] else ""),
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - fatal (pipeline init failed)
        stats["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        print(f"[table_worker] FATAL: {stats['error']}", file=sys.stderr, flush=True)
        _write_json(stats_path, {**stats, "gpu_peak_mem_mb": sampler.peak_mb()})
        sampler = None  # type: ignore[assignment]
        raise
    finally:
        if sampler is not None:
            sampler.stop()
            sampler.join(timeout=2)
            stats["gpu_peak_mem_mb"] = sampler.peak_mb()
            _write_json(stats_path, stats)
            try:
                tmpdir_obj.cleanup()
            except Exception:
                pass
    return records, stats


# ---------------------------------------------------------------------------
# persistent worker mode (--serve): POST /run {manifest}; GET /health
# ---------------------------------------------------------------------------
def _serve(host: str, port: int, device: Optional[str], log=print) -> int:
    import uuid
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    state = _WorkerState(device=device)
    lock = threading.Lock()
    log(f"[table_worker] serving on http://{host}:{port} (device={device or 'default'})")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet default access log
            return

        def _send(self, code: int, obj: Dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path.rstrip("/") in ("/health", "/healthz"):
                self._send(
                    200,
                    {
                        "status": "ok",
                        "service": "paddleocr_ir.table_worker",
                        "pid": __import__("os").getpid(),
                        "device": device,
                        "ocr_engines": sorted(OCR_ENGINES),
                        "loaded_engines": sorted(state.pipelines.keys()),
                        "pipeline_impl": {
                            k: v.get("impl") for k, v in state.pipelines.items()
                        },
                    },
                )
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path.rstrip("/") != "/run":
                self._send(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                manifest = json.loads(raw.decode("utf-8"))
                if not isinstance(manifest, dict):
                    raise ValueError("manifest must be a JSON object")
                request_id = str(manifest.get("request_id") or uuid.uuid4().hex[:8])
            except Exception as exc:  # noqa: BLE001
                self._send(400, {"ok": False, "error": f"bad request: {exc}"})
                return
            t0 = time.time()
            with lock:
                try:
                    records, stats = _run_tables(manifest, state, log=log)
                except Exception as exc:  # noqa: BLE001
                    self._send(
                        500,
                        {
                            "ok": False,
                            "request_id": request_id,
                            "error": f"{type(exc).__name__}: {exc}",
                            "stats": {"error": f"{type(exc).__name__}: {exc}"},
                        },
                    )
                    return
            wall = round(time.time() - t0, 3)
            stats["wall_seconds"] = wall
            stats["request_id"] = request_id
            self._send(
                200,
                {
                    "ok": True,
                    "request_id": request_id,
                    "records": records,
                    "stats": stats,
                    "wall_seconds": wall,
                },
            )

    server = ThreadingHTTPServer((host, port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(
            "usage: table_worker.py <manifest.json>\n"
            "       table_worker.py --serve [--host 127.0.0.1] [--port 18621] [--device gpu:0]",
            file=sys.stderr,
        )
        return 2
    if argv[0] in ("--serve", "serve"):
        import argparse

        ap = argparse.ArgumentParser(prog="table_worker.py --serve")
        ap.add_argument("--serve", action="store_true")
        ap.add_argument("--host", default="127.0.0.1")
        ap.add_argument("--port", type=int, default=18621)
        ap.add_argument("--device", default=None)
        args = ap.parse_args(argv)
        return _serve(args.host, args.port, args.device)
    manifest_path = Path(argv[0])
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    state = _WorkerState(device=manifest.get("device"))
    try:
        _run_tables(manifest, state)
    except Exception:  # noqa: BLE001 - already logged/written
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
