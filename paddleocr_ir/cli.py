"""CLI entry point for the PaddleOCR-VL -> ocr-ir/1 adapter.

Usage (workspace / MinerU workbench contract):

    python <this file> --input <source file> --output-dir <task output dir>
        [--pages 1-3,5] [--pipeline-version v1.8]

Other options:
    --no-postprocess     skip restructure_pages() multi-page postprocess
    --chart / --seal / --deform
                         pass use_chart_recognition / use_seal_recognition /
                         use_layout_deform to PaddleOCR-VL
    --dpi N              PDF render DPI (default 200)
    --device gpu|cpu|... PaddlePaddle device (default: PaddleOCR choice)
    --from-raw DIR       rebuild ocr_ir.json offline from an existing
                         <output_dir>/raw directory (no PaddleOCR needed)
    --no-crop            do not crop image/chart/seal blocks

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
        required=True,
        help="output directory (ocr_ir.json, pages/, raw/, block_images/)",
    )
    p.add_argument(
        "--pages",
        default=None,
        help="1-based page selection, e.g. '1-3,5' (default: all pages)",
    )
    p.add_argument(
        "--pipeline-version",
        default="v1.8",
        help="PaddleOCR-VL pipeline version (default: v1.8)",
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
        help="enable use_chart_recognition (charts become markdown tables)",
    )
    p.add_argument(
        "--seal",
        action="store_true",
        help="enable use_seal_recognition (seal blocks carry recognised text)",
    )
    p.add_argument(
        "--deform",
        action="store_true",
        help="enable use_layout_deform (needs PP-DocLayoutV4 deform weights)",
    )
    p.add_argument("--device", default=None, help="Paddle device, e.g. gpu or cpu")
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


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        if args.from_raw:
            from paddleocr_ir.runner import rebuild_from_raw

            ir = rebuild_from_raw(
                Path(args.from_raw),
                Path(args.output_dir),
                crop_images=not args.no_crop,
            )
            source_desc = args.from_raw
        else:
            if not args.input:
                parser.error("--input is required unless --from-raw is given")
            from paddleocr_ir.runner import run_pipeline

            ir = run_pipeline(
                Path(args.input),
                Path(args.output_dir),
                pages=args.pages,
                pipeline_version=args.pipeline_version,
                dpi=args.dpi,
                postprocess=not args.no_postprocess,
                chart=True if args.chart else None,
                seal=True if args.seal else None,
                deform=True if args.deform else None,
                device=args.device,
                crop_images=not args.no_crop,
                cells=not args.no_cells,
                polygons=not args.no_polygons,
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
