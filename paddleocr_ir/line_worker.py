"""Subprocess worker: PP-StructureV3 line-level text boxes (dt_polys) per page.

Run as a separate process (by :mod:`paddleocr_ir.runner`) after the
PaddleOCR-VL-1.8 phase, so the two model stacks never occupy GPU memory at
the same time.

Usage::

    python line_worker.py <manifest.json>

Manifest::

    {"device": "gpu"|null,
     "ocr_det": "PP-OCRv6_medium_det", "ocr_rec": "PP-OCRv6_medium_rec",
     "out_dir": "...",
     "stats_path": "...",
     "pages": [{"page_index": 0, "image": "abs/path/page_0.png",
                "width": 1652, "height": 2341}]}

The worker runs ``PPStructureV3`` with the heavy sub-stages disabled
(no doc orientation / unwarping / textline orientation, no table, formula,
seal, chart or region-detection), keeps the page-level OCR result
(``overall_ocr_res``: ``dt_polys`` / ``rec_texts`` / ``rec_scores``) and
writes one ``line_p<idx>.json`` per page into ``out_dir``:

    {"page": 0, "image_width": 1652, "image_height": 2341,
     "model": "PP-StructureV3",
     "ocr_models": {"text_detection": "PP-OCRv6_medium_det",
                    "text_recognition": "PP-OCRv6_medium_rec"},
     "dt_polys_px": [[[x, y], [x, y], [x, y], [x, y]], ...],
     "rec_texts": [...], "rec_scores": [...],
     "seconds": 0.81, "error": null}

``dt_polys_px`` are the detected text-line quadrilaterals in the page image
pixel frame (same frame as ``pages/<page>.png``); the adapter normalises them
(``/ image_width``, ``/ image_height``) and attributes them to blocks.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    # allow `python path/to/paddleocr_ir/line_worker.py manifest.json`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

DEFAULT_OCR_DET = "PP-OCRv6_medium_det"
DEFAULT_OCR_REC = "PP-OCRv6_medium_rec"


def build_ppstructure_kwargs(
    device: Optional[str], ocr_det: str = DEFAULT_OCR_DET, ocr_rec: str = DEFAULT_OCR_REC
) -> Dict[str, Any]:
    """PPStructureV3 kwargs: line boxes only (all heavy sub-stages disabled)."""
    kwargs: Dict[str, Any] = {
        "use_doc_orientation_classify": False,
        "use_doc_unwarping": False,
        "use_textline_orientation": False,
        "use_seal_recognition": False,
        "use_table_recognition": False,
        "use_formula_recognition": False,
        "use_chart_recognition": False,
        "use_region_detection": False,
        "text_detection_model_name": ocr_det,
        "text_recognition_model_name": ocr_rec,
    }
    if device:
        kwargs["device"] = device
    return kwargs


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


def _extract_ocr_lines(res_json: Dict[str, Any]) -> Dict[str, Any]:
    """Extract page-level OCR line boxes from a PP-StructureV3 result JSON."""
    res = res_json.get("res", res_json) if isinstance(res_json, dict) else {}
    ocr = res.get("overall_ocr_res") if isinstance(res, dict) else None
    if not isinstance(ocr, dict):
        ocr = {}
    dt_polys = to_jsonable(ocr.get("dt_polys") or [])
    rec_texts = to_jsonable(ocr.get("rec_texts") or [])
    rec_scores = to_jsonable(ocr.get("rec_scores") or [])
    polys: List[List[List[float]]] = []
    for poly in dt_polys if isinstance(dt_polys, list) else []:
        if not isinstance(poly, list) or len(poly) < 3:
            continue
        pts: List[List[float]] = []
        for pt in poly:
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([float(pt[0]), float(pt[1])])
        if len(pts) >= 3:
            polys.append(pts)
    return {
        "dt_polys_px": polys,
        "rec_texts": rec_texts if isinstance(rec_texts, list) else [],
        "rec_scores": rec_scores if isinstance(rec_scores, list) else [],
    }


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: line_worker.py <manifest.json>", file=sys.stderr)
        return 2
    manifest_path = Path(argv[0])
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    pages = manifest.get("pages") or []
    out_dir = Path(manifest.get("out_dir") or manifest_path.parent)
    stats_path = manifest.get("stats_path")
    device = manifest.get("device")
    ocr_det = str(manifest.get("ocr_det") or DEFAULT_OCR_DET)
    ocr_rec = str(manifest.get("ocr_rec") or DEFAULT_OCR_REC)

    stats: Dict[str, Any] = {
        "model": "PP-StructureV3",
        "mode": "minimal (no table/formula/chart/seal/region, no orientation/unwarping/textline-ori)",
        "ocr_models": {"text_detection": ocr_det, "text_recognition": ocr_rec},
        "init_seconds": None,
        "pages": [],
        "gpu_peak_mem_mb": None,
        "error": None,
    }

    def write_stats() -> None:
        if stats_path:
            try:
                Path(stats_path).parent.mkdir(parents=True, exist_ok=True)
                with open(stats_path, "w", encoding="utf-8") as f:
                    json.dump(stats, f, ensure_ascii=False, indent=2)
            except OSError:
                pass

    if not pages:
        write_stats()
        return 0

    sampler = _GpuSampler(interval=1.0)
    sampler.start()
    return_code = 0
    try:
        t0 = time.time()
        from paddleocr import PPStructureV3

        kwargs = build_ppstructure_kwargs(device, ocr_det, ocr_rec)
        pipe = PPStructureV3(**kwargs)
        stats["init_seconds"] = round(time.time() - t0, 3)
        print(
            f"[line_worker] PP-StructureV3 ready in {stats['init_seconds']}s "
            f"(det={ocr_det}, rec={ocr_rec})",
            flush=True,
        )

        for item in pages:
            page_index = int(item.get("page_index", 0))
            image = str(item.get("image") or "")
            entry: Dict[str, Any] = {
                "page_index": page_index,
                "seconds": None,
                "n_lines": 0,
                "error": None,
            }
            t0 = time.time()
            try:
                outs = list(pipe.predict(image))
                if not outs:
                    raise RuntimeError("PP-StructureV3 returned no result")
                res = outs[0]
                j = getattr(res, "json", None)
                if callable(j):
                    j = j()
                res_json = to_jsonable(j) if j is not None else {}
                lines = _extract_ocr_lines(res_json)
                inner = res_json.get("res", res_json) if isinstance(res_json, dict) else {}
                width = int(inner.get("width") or item.get("width") or 0)
                height = int(inner.get("height") or item.get("height") or 0)
                rec = {
                    "page": page_index,
                    "image_width": width,
                    "image_height": height,
                    "model": "PP-StructureV3",
                    "ocr_models": stats["ocr_models"],
                    "dt_polys_px": lines["dt_polys_px"],
                    "rec_texts": lines["rec_texts"],
                    "rec_scores": lines["rec_scores"],
                    "seconds": None,
                    "error": None,
                }
                rec["seconds"] = round(time.time() - t0, 3)
                entry["seconds"] = rec["seconds"]
                entry["n_lines"] = len(lines["dt_polys_px"])
            except Exception as exc:  # noqa: BLE001 - per-page, non-fatal
                rec = {
                    "page": page_index,
                    "image_width": int(item.get("width") or 0),
                    "image_height": int(item.get("height") or 0),
                    "model": "PP-StructureV3",
                    "ocr_models": stats["ocr_models"],
                    "dt_polys_px": [],
                    "rec_texts": [],
                    "rec_scores": [],
                    "seconds": round(time.time() - t0, 3),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                entry["seconds"] = rec["seconds"]
                entry["error"] = rec["error"]
                print(
                    f"[line_worker] page {page_index} FAILED: {rec['error']}",
                    file=sys.stderr,
                    flush=True,
                )
            out_path = out_dir / f"line_p{page_index}.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False)
            stats["pages"].append(entry)
            print(
                f"[line_worker] page {page_index}: {entry['n_lines']} lines in {entry['seconds']}s"
                + (f" (error: {entry['error']})" if entry["error"] else ""),
                flush=True,
            )
    except Exception as exc:  # noqa: BLE001 - fatal (pipeline init failed)
        stats["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        print(f"[line_worker] FATAL: {stats['error']}", file=sys.stderr, flush=True)
        return_code = 1
    finally:
        sampler.stop()
        sampler.join(timeout=2)
        stats["gpu_peak_mem_mb"] = sampler.peak_mb()
        write_stats()
    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
