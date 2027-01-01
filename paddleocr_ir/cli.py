"""CLI entry point for the PaddleOCR-VL -> ocr-ir/1 adapter.

Usage (workspace / MinerU workbench contract):

    python <this file> --input <source file> --output-dir <task output dir>
        [--pages 1-3,5] [--pipeline v1.8|structure] [--pipeline-version v1.8]

    --pipeline structure: VLM-free fast/CPU profile — runs PaddleOCR 3.8's
    PP-StructureV3 directly (layout + OCR + table structure/cells, no 0.9B VLM)
    and writes the same ocr-ir/1 layout (backend.profile="structure").

    python <this file> --probe <source file> [--pages 1-3]
        [--json-out <path>] [--orientation auto|off] [--max-orient-pages N]

Other options (normal parse mode):
    --no-postprocess     skip restructure_pages() multi-page postprocess
    --chart / --seal / --deform
                         enable chart / seal recognition / layout deform
                         (chart and seal recognition are ON by default since
                         issue #8; use --no-chart / --no-seal to disable)
    --no-chart / --no-seal
                         disable chart / seal recognition (blocks become
                         skipped / skipped_seal; chart_to_table / seal=false)
    --doc-orientation auto|off
                         page-level orientation correction via Paddle's doc
                         preprocessor (PP-LCNet_x1_0_doc_ori; default auto,
                         coordinates mapped back to the original page frame);
                         off keeps the previous no-preprocessor behaviour
    --dpi N              PDF render DPI (default 200)
    --device DEV         Paddle device: cpu, gpu, gpu:0, ... (default: PaddleOCR choice)
    --engine E           inference engine: paddle (default), paddle_static,
                         paddle_dynamic, transformers, onnxruntime
    --vl-backend B       VL recognition backend: native (default), vllm-server,
                         sglang-server, fastdeploy-server, mlx-vlm-server,
                         llama-cpp-server; non-native requires --vl-server-url
    --vl-server-url URL  VL inference server URL (e.g. http://127.0.0.1:8118/v1)
    --vl-api-model-name  optional model name sent to a VL inference server
    --from-raw DIR       rebuild ocr_ir.json offline from an existing
                         <output_dir>/raw directory (no PaddleOCR needed)
    --no-crop            do not crop image/chart/seal blocks
    --no-cells           skip table recognition (no table_cells)
    --no-polygons        omit polygons
    --ocr-engine E       table-cell text OCR models: ppocrv6 (default,
                         PP-OCRv6_medium_det + PP-OCRv6_medium_rec) or ppocrv4
                         (fallback, PP-OCRv4_server_det + PP-OCRv4_server_rec_doc)
    --line-polys         POC: run PP-StructureV3 (minimal, PP-OCRv6 det/rec) in a
                         subprocess and attach line-level polygons to text-like
                         blocks as blocks[].line_polygons (optional extension)
    --table-worker-url U persistent table worker base URL (table_worker.py --serve),
                         or 'auto' to probe http://127.0.0.1:18621/health;
                         default: spawn a per-run subprocess

Exit code 0 on success; non-zero with a message on stderr on failure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    # Allow `python path/to/paddleocr_ir/cli.py ...` from any cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paddleocr_ir.schema import validate_ir  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paddleocr_ir",
        description="PaddleOCR-VL -> ocr-ir/1 adapter",
    )
    p.add_argument(
        "--input",
        "--input-file",
        dest="input",
        required=False,
        help="source PDF or image path",
    )
    p.add_argument(
        "--output-dir",
        "--out",
        dest="output_dir",
        required=False,
        help="output directory (ocr_ir.json, pages/, raw/, block_images/)",
    )
    p.add_argument(
        "--pages",
        default=None,
        help="1-based page selection, e.g. '1-3,5' (default: all pages)",
    )
    p.add_argument(
        "--pipeline",
        default="v1.8",
        choices=["v1.8", "structure"],
        help="adapter profile: v1.8 (default, PaddleOCR-VL-1.8 VLM) or structure "
        "(PP-StructureV3, no VLM; ignores --vl-*/--chart/--seal/--line-polys/--no-polygons)",
    )
    p.add_argument(
        "--pipeline-version",
        default="v1.8",
        help="PaddleOCR-VL pipeline version (default: v1.8; v1.8 profile only)",
    )
    p.add_argument("--dpi", type=int, default=200, help="PDF render DPI (default 200)")
    p.add_argument(
        "--no-postprocess",
        action="store_true",
        help="disable restructure_pages() multi-page postprocess",
    )
    p.add_argument(
        "--chart",
        action="store_true",
        help="enable use_chart_recognition (default ON since issue #8; kept for compatibility)",
    )
    p.add_argument(
        "--no-chart",
        action="store_true",
        help="disable use_chart_recognition (chart blocks are image-only, status=skipped)",
    )
    p.add_argument(
        "--seal",
        action="store_true",
        help="enable use_seal_recognition (default ON since issue #8; kept for compatibility)",
    )
    p.add_argument(
        "--no-seal",
        action="store_true",
        help="disable use_seal_recognition (seal blocks are image-only, status=skipped_seal)",
    )
    p.add_argument(
        "--doc-orientation",
        default="auto",
        choices=["auto", "off"],
        help="page-level orientation correction: auto (default; PP-LCNet_x1_0_doc_ori, "
        "coordinates mapped back to the original page) or off",
    )
    p.add_argument(
        "--deform",
        action="store_true",
        help="enable use_layout_deform (needs PP-DocLayoutV4 deform weights)",
    )
    p.add_argument("--device", default=None, help="Paddle device: cpu, gpu, gpu:0, ...")
    p.add_argument(
        "--engine",
        default="paddle",
        help="inference engine: paddle (default), paddle_static, paddle_dynamic, "
        "transformers, onnxruntime",
    )
    p.add_argument(
        "--vl-backend",
        default="native",
        help="VL recognition backend: native (default), vllm-server, sglang-server, "
        "fastdeploy-server, mlx-vlm-server, llama-cpp-server",
    )
    p.add_argument(
        "--vl-server-url",
        default=None,
        help="VL inference server URL (required when --vl-backend is not native)",
    )
    p.add_argument(
        "--vl-api-model-name",
        default=None,
        help="optional model name sent to a VL inference server",
    )
    # ---- lightweight probe mode (ocr-probe/1) --------------------------
    p.add_argument(
        "--probe",
        metavar="INPUT",
        default=None,
        help="lightweight input probe (text layer / scanned / orientation / "
        "table hint / script hint) -> ocr-probe/1 JSON; does not load the "
        "PaddleOCR-VL or table pipelines",
    )
    p.add_argument(
        "--json-out",
        default=None,
        help="probe mode: write the ocr-probe/1 JSON to this path "
        "(default: print to stdout)",
    )
    p.add_argument(
        "--orientation",
        default="auto",
        help="probe mode: orientation detection, 'auto' (default) or 'off'",
    )
    p.add_argument(
        "--max-orient-pages",
        default="5",
        help="probe mode: maximum number of pages to sample for orientation "
        "(default 5)",
    )
    p.add_argument(
        "--from-raw",
        default=None,
        help="offline mode: rebuild IR from an existing <output_dir>/raw directory",
    )
    p.add_argument(
        "--no-crop",
        action="store_true",
        help="skip cropping image/chart/seal blocks",
    )
    p.add_argument(
        "--ocr-engine",
        default="ppocrv6",
        help="OCR engine for table-cell text: ppocrv6 (default; PP-OCRv6_medium_det + "
        "PP-OCRv6_medium_rec) or ppocrv4 (fallback; PP-OCRv4_server_det + rec_doc)",
    )
    p.add_argument(
        "--table-worker-url",
        default=None,
        help="persistent table worker URL (e.g. http://127.0.0.1:18621) or 'auto' "
        "to probe the default port; default spawns a subprocess per run",
    )
    p.add_argument(
        "--line-polys",
        action="store_true",
        help="POC: attach PP-StructureV3 line-level polygons to text-like blocks "
        "(blocks[].line_polygons; runs in a separate subprocess)",
    )
    p.add_argument(
        "--no-cells",
        action="store_true",
        help="skip table recognition (no table_cells; tables[].html comes from "
        "PaddleOCR-VL; capabilities.cell_bbox=false)",
    )
    p.add_argument(
        "--no-polygons",
        action="store_true",
        help="omit polygons (blocks[].polygon / table_cells[].polygon = null; "
        "capabilities.polygon=false)",
    )
    p.add_argument(
        "--stats-json",
        default=None,
        help="optional path to write run statistics (timings, peak GPU memory)",
    )
    return p


def _run_probe_mode(args) -> int:
    """Handle ``--probe``; returns process exit code."""
    from paddleocr_ir.probe import DEFAULT_MAX_ORIENT_PAGES, probe_input

    try:
        orientation = str(args.orientation or "auto").strip().lower()
        if orientation not in ("auto", "off"):
            raise ValueError(
                f"invalid --orientation {args.orientation!r} (expected 'auto' or 'off')"
            )
        raw_max = str(args.max_orient_pages).strip()
        try:
            max_orient = int(raw_max)
        except ValueError:
            raise ValueError(
                f"invalid --max-orient-pages {args.max_orient_pages!r} (expected a non-negative integer)"
            )
        if max_orient < 0:
            raise ValueError(
                f"invalid --max-orient-pages {max_orient} (must be >= 0)"
            )
        if args.json_out and args.output_dir:
            # output-dir is accepted but unused by probe; ignore quietly
            pass
        result = probe_input(
            Path(args.probe),
            pages=args.pages,
            orientation=orientation,
            max_orient_pages=max_orient if args.max_orient_pages is not None else DEFAULT_MAX_ORIENT_PAGES,
            dpi=args.dpi,
            log=lambda msg: print(msg, file=sys.stderr, flush=True),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[paddleocr_ir] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"[paddleocr_ir] probe written: {out_path.resolve()}", file=sys.stderr)
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.probe:
        return _run_probe_mode(args)

    try:
        if args.from_raw:
            if not args.output_dir:
                parser.error("--output-dir is required unless --probe is used")
            from paddleocr_ir.runner import rebuild_from_raw

            ir = rebuild_from_raw(
                Path(args.from_raw),
                Path(args.output_dir),
                crop_images=not args.no_crop,
            )
            source_desc = args.from_raw
        else:
            if not args.input:
                parser.error("--input is required unless --from-raw or --probe is given")
            if not args.output_dir:
                parser.error("--output-dir is required unless --probe is used")
            if getattr(args, "pipeline", "v1.8") == "structure":
                from paddleocr_ir.structure_runner import run_structure_pipeline

                if args.pipeline_version and args.pipeline_version != "v1.8":
                    print(
                        "[paddleocr_ir] note: --pipeline-version is ignored in --pipeline structure",
                        file=sys.stderr,
                        flush=True,
                    )
                if args.vl_backend and args.vl_backend != "native":
                    print(
                        "[paddleocr_ir] note: --vl-backend is ignored in --pipeline structure",
                        file=sys.stderr,
                        flush=True,
                    )
                ir = run_structure_pipeline(
                    Path(args.input),
                    Path(args.output_dir),
                    pages=args.pages,
                    dpi=args.dpi,
                    device=args.device,
                    engine=args.engine,
                    doc_orientation=args.doc_orientation,
                    ocr_engine=args.ocr_engine,
                    cells=not args.no_cells,
                    crop_images=not args.no_crop,
                    stats_path=Path(args.stats_json) if args.stats_json else None,
                    log=lambda msg: print(msg, file=sys.stderr, flush=True),
                )
                source_desc = args.input
            else:
                from paddleocr_ir.runner import run_pipeline

                ir = run_pipeline(
                    Path(args.input),
                    Path(args.output_dir),
                    pages=args.pages,
                    pipeline_version=args.pipeline_version,
                    dpi=args.dpi,
                    postprocess=not args.no_postprocess,
                    chart=not bool(args.no_chart),
                    seal=not bool(args.no_seal),
                    deform=True if args.deform else None,
                    device=args.device,
                    engine=args.engine,
                    vl_backend=args.vl_backend,
                    vl_server_url=args.vl_server_url,
                    vl_api_model_name=args.vl_api_model_name,
                    doc_orientation=args.doc_orientation,
                    crop_images=not args.no_crop,
                    cells=not args.no_cells,
                    polygons=not args.no_polygons,
                    ocr_engine=args.ocr_engine,
                    line_polys=bool(args.line_polys),
                    table_worker_url=args.table_worker_url,
                    stats_path=Path(args.stats_json) if args.stats_json else None,
                    log=lambda msg: print(msg, file=sys.stderr, flush=True),
                )
            source_desc = args.input
    except Exception as exc:  # noqa: BLE001
        print(f"[paddleocr_ir] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    errors = validate_ir(ir)
    if errors:
        print(
            f"[paddleocr_ir] WARNING: IR validation reported {len(errors)} issue(s):",
            file=sys.stderr,
        )
        for e in errors[:20]:
            print(f"  - {e}", file=sys.stderr)

    out_dir = Path(args.output_dir)
    summary = {
        "ok": True,
        "input": source_desc,
        "output_dir": str(out_dir.resolve()),
        "ir_path": str((out_dir / "ocr_ir.json").resolve()),
        "pages": [p["index"] for p in ir.get("pages", [])],
        "block_count": len(ir.get("blocks", [])),
        "table_count": len(ir.get("tables", [])),
        "schema_valid": not errors,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
