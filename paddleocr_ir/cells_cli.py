"""Standalone CLI: independent table-cells module (schema ``cells-module/1``).

Callable by any backend — the PaddleOCR-VL-1.8 pipeline is never loaded.
It reuses the existing Paddle table-recognition worker (``table_worker.py``:
cell detection + orientation correction + de-skew), ``cells.py`` (logical
grid, same-source HTML, rotation mapping) and ``cells_module.py`` (manifest and
result schema).

Usage::

    <venv python> -m paddleocr_ir.cells_cli \
        --page-image <page_i.png> --manifest <manifest.json> \
        --output-dir <dir> [--json-out <path>] [--device gpu:0|cpu] \
        [--timeout 300] [--crop-pad 8]

Output: ``<output-dir>/cells_result.json`` (schema ``cells-module/1``); when
``--json-out`` is given the same JSON is also written there.  One JSON summary
line is printed on stdout.

Exit codes:
  * ``0`` — the module completed and ``cells_result.json`` was written.  This
    includes partial failures (some tables ``status="error"``) and even all
    tables failing with per-table runtime errors/timeouts (check the table
    statuses; the result is still a complete document).
  * ``1`` — fatal: manifest unreadable/invalid, page image unreadable, bad CLI
    arguments (no result written), OR **all** tables failed because the table
    recognition pipeline could not be initialized at all (worker processes
    failed before producing any result; the result file is still written for
    diagnosis and stderr explains why).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    # Allow `python path/to/paddleocr_ir/cells_cli.py ...` from any cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paddleocr_ir.cells import build_rotated_table_cells, normalize_angle  # noqa: E402
from paddleocr_ir.cells_module import (  # noqa: E402
    DEFAULT_CROP_PAD,
    CellsManifestError,
    build_cells_result,
    cell_res_to_table_entry,
    cells_overflow_px,
    clamp_region_to_page,
    error_table_entry,
    parse_manifest,
    table_bbox_tolerance,
    validate_cells_result,
)
from paddleocr_ir.runner import normalize_device  # noqa: E402

DEFAULT_TABLE_TIMEOUT_S = 300.0
RESULT_FILENAME = "cells_result.json"


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paddleocr_ir.cells_cli",
        description="Independent table-cells module (cells-module/1): table regions -> cell boxes/polygons/HTML",
    )
    p.add_argument("--manifest", required=True, help="manifest.json describing page + tables")
    p.add_argument(
        "--output-dir",
        "--out",
        dest="output_dir",
        required=True,
        help="output directory (writes cells_result.json and raw/ worker artifacts)",
    )
    p.add_argument(
        "--page-image",
        default=None,
        help="page image (page_i.png, page-image pixel frame); overrides manifest.page_image",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="optional extra path to write the same cells-module/1 JSON to",
    )
    p.add_argument(
        "--device",
        default=None,
        help="Paddle device for the table worker: cpu, gpu, gpu:0, ... (default: PaddleOCR choice)",
    )
    p.add_argument(
        "--ocr-engine",
        default="ppocrv6",
        help="cell-text OCR engine for the table worker: ppocrv6 (default) or ppocrv4",
    )
    p.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TABLE_TIMEOUT_S,
        help=f"per-table recognition timeout in seconds (default {DEFAULT_TABLE_TIMEOUT_S:g})",
    )
    p.add_argument(
        "--crop-pad",
        type=int,
        default=DEFAULT_CROP_PAD,
        help=f"padding (px) around each table bbox when cropping (default {DEFAULT_CROP_PAD})",
    )
    return p


def _run_table_worker(item: Dict[str, Any], manifest_path: Path, timeout: float) -> Dict[str, Any]:
    """Run ``table_worker.py`` for one table; returns a result dict (never raises)."""
    worker = Path(__file__).resolve().with_name("table_worker.py")
    cmd = [sys.executable, str(worker), str(manifest_path)]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", errors="replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", errors="replace")
        return {"returncode": None, "stdout": out, "stderr": err, "timed_out": True}
    except OSError as exc:
        return {
            "returncode": None,
            "stdout": "",
            "stderr": f"failed to start table worker: {exc}",
            "timed_out": False,
            "spawn_error": True,
        }
    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout or "",
        "stderr": proc.stderr or "",
        "timed_out": False,
    }


def _stderr_tail(text: str, limit: int = 400) -> str:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    joined = " | ".join(lines[-2:]) if lines else ""
    return joined[-limit:]


def _process_table(
    tbl: Dict[str, Any],
    page_img,
    parsed: Dict[str, Any],
    *,
    output_dir: Path,
    device: Optional[str],
    timeout: float,
    crop_pad: int,
    log,
    ocr_engine: str = "ppocrv6",
) -> Tuple[Dict[str, Any], bool]:
    """Process one manifest table.  Returns ``(table_entry, fatal_init)``."""
    tid = tbl["id"]
    page_w, page_h = page_img.size
    page = parsed["page"]

    if tbl.get("bbox_error"):
        return error_table_entry(tid, f"invalid bbox: {tbl['bbox_error']}"), False

    source_bbox, crop_bbox, err = clamp_region_to_page(tbl["bbox"], page_w, page_h, pad=crop_pad)
    if err:
        return error_table_entry(tid, err), False

    work = output_dir / "raw" / tid
    crop_path = work / "table_crops" / f"{tid}.png"
    raw_path = work / f"table_{tid}.json"
    try:
        crop_path.parent.mkdir(parents=True, exist_ok=True)
        page_img.crop((crop_bbox[0], crop_bbox[1], crop_bbox[2], crop_bbox[3])).save(
            crop_path, format="PNG"
        )
    except Exception as exc:  # noqa: BLE001
        return error_table_entry(
            tid, f"failed to crop table region: {type(exc).__name__}: {exc}", source_bbox_px=source_bbox
        ), False

    stats_path = work / "table_run_stats.json"
    manifest_path = work / "table_manifest.json"
    item = {
        "table_id": tid,
        "page": page,
        "crop_path": str(crop_path.resolve()),
        "raw_path": str(raw_path.resolve()),
        "crop_bbox_px": crop_bbox,
        "table_bbox_px": source_bbox,
        # manifest polygon (page px, optional) doubles as the de-skew hint
        # (same semantics as PaddleOCR-VL block_quad)
        "block_quad": tbl.get("polygon"),
        "page_size": [int(page_w), int(page_h)],
        "page_image": str(parsed["page_image"]),
    }
    try:
        work.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "tables": [item],
                    "device": device,
                    "ocr_engine": ocr_engine,
                    "stats_path": str(stats_path.resolve()),
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
    except OSError as exc:
        return error_table_entry(
            tid, f"failed to write worker manifest: {exc}", source_bbox_px=source_bbox
        ), False

    t0 = time.time()
    res = _run_table_worker(item, manifest_path, timeout)
    elapsed = round(time.time() - t0, 3)
    for line in (res.get("stderr") or "").splitlines():
        if line.startswith("[table_worker]"):
            log(line)

    if res.get("timed_out"):
        return (
            error_table_entry(
                tid,
                f"table recognition timed out after {timeout:g} s",
                source_bbox_px=source_bbox,
            ),
            False,
        )

    record: Optional[Dict[str, Any]] = None
    if raw_path.is_file():
        try:
            with open(raw_path, "r", encoding="utf-8") as f:
                record = json.load(f)
        except (OSError, ValueError) as exc:
            log(f"[cells_cli] warning: could not read {raw_path}: {exc}")
            record = None

    if record is None:
        spawn_error = bool(res.get("spawn_error"))
        rc = res.get("returncode")
        detail = _stderr_tail(res.get("stderr") or "")
        if spawn_error:
            return (
                error_table_entry(
                    tid,
                    f"failed to start table worker: {detail}",
                    source_bbox_px=source_bbox,
                ),
                True,
            )
        return (
            error_table_entry(
                tid,
                f"table worker produced no result (exit {rc}): {detail}",
                source_bbox_px=source_bbox,
            ),
            True,  # missing record means the worker died before processing (init failure)
        )

    rot = record.get("rotation") if isinstance(record.get("rotation"), dict) else {}
    try:
        rotation_deg = normalize_angle(float(rot.get("angle_ccw", 0.0)))
    except (TypeError, ValueError):
        rotation_deg = 0.0
    steps = rot.get("steps") or []
    rotation_source = None
    if rotation_deg != 0.0 or steps:
        src = rot.get("source")
        rotation_source = str(src) if src else None

    if record.get("error"):
        return (
            error_table_entry(
                tid,
                f"table recognition failed: {record['error']}",
                source_bbox_px=source_bbox,
                rotation_deg=rotation_deg,
                rotation_source=rotation_source,
            ),
            False,
        )

    table_res = record.get("table_res") if isinstance(record.get("table_res"), dict) else {}
    cell_res = build_rotated_table_cells(
        tid,
        page,
        table_res,
        steps=steps,
        crop_offset=(crop_bbox[0], crop_bbox[1]),
        page_width=page_w,
        page_height=page_h,
    )
    if not cell_res.get("ok"):
        return (
            error_table_entry(
                tid,
                f"table cells unavailable: {cell_res.get('reason')}",
                source_bbox_px=source_bbox,
                rotation_deg=rotation_deg,
                rotation_source=rotation_source,
            ),
            False,
        )

    overflow = cells_overflow_px(cell_res.get("cells") or [], source_bbox, page_w, page_h)
    tol = table_bbox_tolerance(page_w, page_h)
    if overflow > tol:
        return (
            error_table_entry(
                tid,
                f"cell boxes exceed table bbox by {overflow:.1f}px (tolerance {tol:.1f}px)",
                source_bbox_px=source_bbox,
                rotation_deg=rotation_deg,
                rotation_source=rotation_source,
            ),
            False,
        )

    entry = cell_res_to_table_entry(
        tid,
        cell_res,
        source_bbox_px=source_bbox,
        rotation_deg=rotation_deg,
        rotation_source=rotation_source,
        page_width=page_w,
        page_height=page_h,
    )
    log(
        f"[cells_cli] table {tid}: ok, {len(entry['cells'])} cells, "
        f"grid {entry['n_row']}x{entry['n_col']}, rotation {entry['rotation_deg']}deg "
        f"({entry['rotation_source']}), {elapsed}s"
    )
    return entry, False


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    log = lambda msg: print(msg, file=sys.stderr, flush=True)  # noqa: E731

    try:
        timeout = float(args.timeout)
        if not (timeout > 0):
            raise ValueError(f"--timeout must be > 0, got {args.timeout!r}")
        if int(args.crop_pad) < 0:
            raise ValueError(f"--crop-pad must be >= 0, got {args.crop_pad!r}")
        device = normalize_device(args.device)

        manifest_path = Path(args.manifest)
        if not manifest_path.is_file():
            raise CellsManifestError(f"manifest not found: {manifest_path}")
        try:
            with open(manifest_path, "r", encoding="utf-8-sig") as f:
                manifest_obj = json.load(f)
        except ValueError as exc:
            raise CellsManifestError(f"manifest is not valid JSON: {exc}") from exc
        parsed = parse_manifest(
            manifest_obj,
            manifest_path.resolve().parent,
            Path(args.page_image) if args.page_image else None,
        )
    except (CellsManifestError, ValueError, OSError) as exc:
        print(f"[cells_cli] ERROR: {exc}", file=sys.stderr)
        return 1

    try:
        from PIL import Image

        with Image.open(parsed["page_image"]) as im:
            page_img = im.convert("RGB")
            page_img.load()
    except Exception as exc:  # noqa: BLE001
        print(
            f"[cells_cli] ERROR: cannot read page image {parsed['page_image']}: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    page_w, page_h = page_img.size
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[cells_cli] ERROR: cannot create output dir {output_dir}: {exc}", file=sys.stderr)
        return 1

    log(
        f"[cells_cli] page {parsed['page']} image {parsed['page_image']} "
        f"({page_w}x{page_h}), {len(parsed['tables'])} table(s)"
    )

    entries: List[Dict[str, Any]] = []
    fatal_flags: List[bool] = []
    for tbl in parsed["tables"]:
        try:
            entry, fatal_init = _process_table(
                tbl,
                page_img,
                parsed,
                output_dir=output_dir,
                device=device,
                timeout=timeout,
                crop_pad=int(args.crop_pad),
                log=log,
                ocr_engine=str(args.ocr_engine),
            )
        except Exception as exc:  # noqa: BLE001 - one table must never abort the others
            log(f"[cells_cli] warning: table {tbl.get('id')} raised {type(exc).__name__}: {exc}")
            entry = error_table_entry(str(tbl.get("id")), f"{type(exc).__name__}: {exc}")
            fatal_init = False
        if entry.get("status") != "ok":
            log(f"[cells_cli] table {entry['id']}: error: {entry.get('error')}")
        entries.append(entry)
        fatal_flags.append(bool(fatal_init))

    result = build_cells_result(
        page=parsed["page"],
        page_image=str(parsed["page_image"]),
        page_width=page_w,
        page_height=page_h,
        tables=entries,
        coordinate_frame=parsed["coordinate_frame"],
        page_rotation=parsed["rotation"],
    )
    schema_errors = validate_cells_result(result)
    if schema_errors:
        log(f"[cells_cli] WARNING: cells-module/1 validation reported {len(schema_errors)} issue(s):")
        for e in schema_errors[:20]:
            log(f"  - {e}")

    result_path = output_dir / RESULT_FILENAME
    try:
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            with open(jp, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        print(f"[cells_cli] ERROR: cannot write result: {exc}", file=sys.stderr)
        return 1

    n_tables = len(entries)
    n_ok = sum(1 for e in entries if e.get("status") == "ok")
    n_cells = sum(len(e.get("cells") or []) for e in entries)
    all_fatal_init = bool(entries) and n_ok == 0 and all(fatal_flags)
    rc = 1 if all_fatal_init else 0
    if all_fatal_init:
        print(
            "[cells_cli] ERROR: table recognition pipeline could not be initialized "
            "for any table (see table errors / stderr)",
            file=sys.stderr,
        )

    summary = {
        "ok": rc == 0,
        "result_path": str(result_path.resolve()),
        "schema_valid": not schema_errors,
        "page": parsed["page"],
        "page_image": str(parsed["page_image"]),
        "tables": n_tables,
        "tables_ok": n_ok,
        "tables_error": n_tables - n_ok,
        "cells": n_cells,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
