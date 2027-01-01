"""Minimal HTTP wrapper for MinerU workbench integration (optional, P1).

Listens on 127.0.0.1:7870 (avoids the 7860/7861 workbench ports).

Endpoints
---------
GET  /health
    -> {"ok": true, "backend": "paddleocr_vl", "profile": "v1.8"}

POST /parse
    JSON body:
        {
          "input":        "C:/path/to/file.pdf",      # required
          "output_dir":   "C:/path/to/output",        # required
          "pages":        "1-3,5",                    # optional, 1-based
          "pipeline_version": "v1.8",                 # optional
          "postprocess":  true,                       # optional, default true
          "chart": false, "seal": false, "deform": false,  # optional
          "dpi": 200,                                 # optional
          "device": null,                             # optional
          "include_ir": false                         # optional, default false
        }
    Runs the CLI as a subprocess (isolates native crashes) and returns:
        {"ok": true, "ir_path": "...", "output_dir": "...",
         "block_count": N, "table_count": N, "schema_valid": true,
         "ir": {...}   # only when include_ir is true}
    On failure: HTTP 400/500 with {"ok": false, "error": "..."}.

Start:
    <python> -m paddleocr_ir.serve --host 127.0.0.1 --port 7870
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

CLI_PATH = Path(__file__).resolve().parent / "cli.py"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 7870


def _run_parse(payload: Dict[str, Any]) -> Dict[str, Any]:
    input_path = payload.get("input")
    output_dir = payload.get("output_dir")
    if not input_path or not output_dir:
        raise ValueError("'input' and 'output_dir' are required")
    cmd = [
        sys.executable,
        str(CLI_PATH),
        "--input",
        str(input_path),
        "--output-dir",
        str(output_dir),
        "--pipeline-version",
        str(payload.get("pipeline_version") or "v1.8"),
    ]
    if payload.get("pages"):
        cmd += ["--pages", str(payload["pages"])]
    if payload.get("postprocess") is False:
        cmd.append("--no-postprocess")
    if payload.get("chart"):
        cmd.append("--chart")
    if payload.get("seal"):
        cmd.append("--seal")
    if payload.get("deform"):
        cmd.append("--deform")
    if payload.get("cells") is False:
        cmd.append("--no-cells")
    if payload.get("polygons") is False:
        cmd.append("--no-polygons")
    if payload.get("dpi"):
        cmd += ["--dpi", str(payload["dpi"])]
    if payload.get("device"):
        cmd += ["--device", str(payload["device"])]
    if payload.get("engine"):
        cmd += ["--engine", str(payload["engine"])]
    if payload.get("vl_backend"):
        cmd += ["--vl-backend", str(payload["vl_backend"])]
    if payload.get("vl_server_url"):
        cmd += ["--vl-server-url", str(payload["vl_server_url"])]
    if payload.get("vl_api_model_name"):
        cmd += ["--vl-api-model-name", str(payload["vl_api_model_name"])]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(
            f"paddleocr_ir CLI exited with {proc.returncode}: {proc.stderr.strip()[-2000:]}"
        )
    summary: Dict[str, Any] = {}
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            summary = json.loads(line)
            break
        except json.JSONDecodeError:
            continue
    out_dir = Path(output_dir)
    ir_path = out_dir / "ocr_ir.json"
    result: Dict[str, Any] = {
        "ok": True,
        "ir_path": str(ir_path.resolve()),
        "output_dir": str(out_dir.resolve()),
        "block_count": summary.get("block_count"),
        "table_count": summary.get("table_count"),
        "schema_valid": summary.get("schema_valid"),
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    if payload.get("include_ir"):
        with open(ir_path, "r", encoding="utf-8") as f:
            result["ir"] = json.load(f)
    return result


class _Handler(BaseHTTPRequestHandler):
    server_version = "paddleocr_ir/0.1"

    def _send(self, status: int, body: Dict[str, Any]) -> None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path.rstrip("/") in ("/health", ""):
            self._send(200, {"ok": True, "backend": "paddleocr_vl", "profile": "v1.8"})
        else:
            self._send(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path.rstrip("/") != "/parse":
            self._send(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
        except Exception as exc:  # noqa: BLE001
            self._send(400, {"ok": False, "error": f"bad request: {exc}"})
            return
        try:
            result = _run_parse(payload)
            self._send(200, result)
        except ValueError as exc:
            self._send(400, {"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    def log_message(self, fmt, *args):  # silence default stderr access log
        sys.stderr.write("[paddleocr_ir.serve] " + (fmt % args) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="paddleocr_ir HTTP wrapper")
    p.add_argument("--host", default=DEFAULT_HOST)
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args(argv)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(f"[paddleocr_ir.serve] listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
