import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import cells_cli
from paddleocr_ir.cells_module import validate_cells_result

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_IR = REPO_ROOT / "samples" / "ir"


def _run(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = cells_cli.main(argv)
    return rc, out.getvalue(), err.getvalue()


class _WorkerMock:
    """Fake table_worker runner: records calls and writes per-table raw records."""

    def __init__(self, records=None, behavior=None):
        self.records = records or {}
        self.behavior = behavior or {}
        self.calls = []

    def __call__(self, item, manifest_path, timeout):
        tid = item["table_id"]
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.calls.append({"item": dict(item), "manifest": manifest, "timeout": timeout})
        mode = self.behavior.get(tid, "ok")
        if mode == "timeout":
            return {"returncode": None, "stdout": "", "stderr": "", "timed_out": True}
        if mode == "fatal":
            return {
                "returncode": 1,
                "stdout": "",
                "stderr": "[table_worker] FATAL: pipeline init failed\n",
                "timed_out": False,
            }
        raw_path = Path(item["raw_path"])
        if mode == "error":
            rec = {
                "table_id": tid,
                "page": item.get("page"),
                "crop_bbox_px": item["crop_bbox_px"],
                "error": "RuntimeError: boom",
                "rotation": None,
                "table_res": None,
            }
        else:
            rec = self.records.get(tid)
            if rec is None:
                rec = _synthetic_record(item)
            else:
                rec = json.loads(json.dumps(rec))
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with open(raw_path, "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False)
        return {"returncode": 0, "stdout": "[table_worker] pipeline ready\n", "stderr": "", "timed_out": False}


def _synthetic_record(item):
    """Upright 1x2 table covering the inner table region (inset 8px from crop)."""
    x0, y0, x1, y1 = item["crop_bbox_px"]
    cw, ch = x1 - x0, y1 - y0
    mid = cw // 2
    return {
        "table_id": item["table_id"],
        "page": item.get("page"),
        "crop_bbox_px": item["crop_bbox_px"],
        "table_bbox_px": item["table_bbox_px"],
        "page_size": item["page_size"],
        "mode": "cells_trans_to_html",
        "error": None,
        "rotation": None,
        "table_res": {
            "cell_box_list": [[8, 8, mid, ch - 8], [mid, 8, cw - 8, ch - 8]],
            "pred_html": "",
            "table_ocr_pred": {
                "rec_boxes": [[10, 10, mid - 4, 30], [mid + 4, 10, cw - 10, 30]],
                "rec_texts": ["A", "B"],
            },
        },
    }


def _make_png(path: Path, size=(300, 200)):
    from PIL import Image

    Image.new("RGB", size, (255, 255, 255)).save(path, format="PNG")
    return path


class TestCellsCliFatalErrors(unittest.TestCase):
    def test_missing_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            rc, out, err = _run(["--manifest", str(Path(td) / "nope.json"), "--output-dir", td])
        self.assertEqual(rc, 1)
        self.assertIn("ERROR", err)
        self.assertNotIn("ok", out)

    def test_invalid_manifest_json_and_schema(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "m.json"
            mp.write_text("{not json", encoding="utf-8")
            rc, _out, err = _run(["--manifest", str(mp), "--output-dir", td])
            self.assertEqual(rc, 1)
            self.assertIn("ERROR", err)

            _make_png(Path(td) / "page.png")
            for bad in (
                {"page_image": "page.png"},  # tables missing
                {"page_image": "page.png", "tables": [], "coordinate_frame": "pdf_pt"},
                {"tables": []},  # no page image (no --page-image)
                {"page_image": "page.png", "tables": [{"id": "a", "bbox": [0, 0, 10, 10]}, {"id": "a", "bbox": [0, 0, 10, 10]}]},
            ):
                mp.write_text(json.dumps(bad), encoding="utf-8")
                rc, _out, err = _run(["--manifest", str(mp), "--output-dir", td])
                self.assertEqual(rc, 1, bad)
                self.assertIn("ERROR", err)

    def test_missing_page_image_file(self):
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "m.json"
            mp.write_text(json.dumps({"page_image": "missing.png", "tables": []}), encoding="utf-8")
            rc, _out, err = _run(["--manifest", str(mp), "--output-dir", td])
        self.assertEqual(rc, 1)
        self.assertIn("cannot read page image", err)

    def test_non_positive_timeout_is_fatal(self):
        with tempfile.TemporaryDirectory() as td:
            _make_png(Path(td) / "page.png")
            mp = Path(td) / "m.json"
            mp.write_text(json.dumps({"page_image": "page.png", "tables": []}), encoding="utf-8")
            rc, _out, err = _run(["--manifest", str(mp), "--output-dir", td, "--timeout", "0"])
        self.assertEqual(rc, 1)
        self.assertIn("--timeout", err)


class TestCellsCliBehaviour(unittest.TestCase):
    def _manifest(self, td: Path, tables, **extra):
        _make_png(Path(td) / "page.png", (300, 200))
        m = {"page": 0, "page_image": "page.png", "coordinate_frame": "page_image_px",
             "rotation": {"total_angle": 0, "applied": False}, "tables": tables}
        m.update(extra)
        mp = Path(td) / "manifest.json"
        mp.write_text(json.dumps(m), encoding="utf-8")
        return mp

    def test_empty_tables_no_worker(self):
        with tempfile.TemporaryDirectory() as td:
            mp = self._manifest(Path(td), [])
            with mock.patch.object(cells_cli, "_run_table_worker", side_effect=AssertionError("worker must not run")):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 0, err)
            res_path = Path(td) / "out" / "cells_result.json"
            self.assertTrue(res_path.is_file())
            res = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertEqual(validate_cells_result(res), [])
            self.assertEqual(res["tables"], [])
            self.assertEqual(res["schema_version"], "cells-module/1")
            self.assertEqual(res["page_image"], str((Path(td) / "page.png").resolve()))
            self.assertEqual(res["page_rotation"], {"total_angle": 0, "applied": False})
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["schema_valid"])
            self.assertEqual(summary["tables"], 0)

    def test_single_ok_table(self):
        with tempfile.TemporaryDirectory() as td:
            mp = self._manifest(Path(td), [{"id": "p0-t0", "bbox": [50, 50, 150, 150]}])
            wm = _WorkerMock()
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 0, err)
            self.assertEqual(len(wm.calls), 1)
            item = wm.calls[0]["item"]
            self.assertEqual(item["crop_bbox_px"], [42, 42, 158, 158])  # 8px padding
            self.assertEqual(item["table_bbox_px"], [50, 50, 150, 150])
            res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_cells_result(res), [])
            t = res["tables"][0]
            self.assertEqual(t["status"], "ok")
            self.assertEqual((t["n_row"], t["n_col"]), (1, 2))
            self.assertEqual(t["rotation_deg"], 0.0)
            self.assertIsNone(t["rotation_source"])
            self.assertEqual([c["cell_id"] for c in t["cells"]], ["p0-t0-r0c0", "p0-t0-r0c1"])
            self.assertEqual([c["text"] for c in t["cells"]], ["A", "B"])
            # cell [8,8,mid,ch-8] in crop (42,42) -> page [50,50,..,142]
            c0 = t["cells"][0]
            self.assertEqual(c0["bbox_px"][0], 50.0)
            self.assertEqual(c0["bbox_px"][1], 50.0)
            self.assertAlmostEqual(c0["bbox"][0], 50.0 / 300.0, places=6)
            self.assertEqual(len(c0["polygon"]), 4)
            self.assertEqual(len(c0["polygon_px"]), 4)
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertEqual((summary["tables_ok"], summary["tables_error"], summary["cells"]), (1, 0, 2))

    def test_partial_failure_and_timeout_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            tables = [
                {"id": "p0-t0", "bbox": [10, 10, 80, 80]},
                {"id": "p0-t1", "bbox": [100, 100, 200, 180]},
                {"id": "p0-t2", "bbox": [210, 20, 290, 90]},
            ]
            mp = self._manifest(Path(td), tables)
            wm = _WorkerMock(behavior={"p0-t1": "timeout", "p0-t2": "error"})
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out"), "--timeout", "7.5"])
            self.assertEqual(rc, 0, err)  # per-table failures do not fail the run
            res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_cells_result(res), [])
            by_id = {t["id"]: t for t in res["tables"]}
            self.assertEqual(by_id["p0-t0"]["status"], "ok")
            self.assertEqual(by_id["p0-t1"]["status"], "error")
            self.assertIn("timed out", by_id["p0-t1"]["error"])
            self.assertIn("7.5", by_id["p0-t1"]["error"])
            self.assertEqual(by_id["p0-t1"]["cells"], [])
            self.assertEqual(by_id["p0-t2"]["status"], "error")
            self.assertIn("boom", by_id["p0-t2"]["error"])
            self.assertEqual(wm.calls[0]["timeout"], 7.5)
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertEqual((summary["tables"], summary["tables_ok"], summary["tables_error"]), (3, 1, 2))

    def test_all_per_table_errors_exit_0(self):
        with tempfile.TemporaryDirectory() as td:
            mp = self._manifest(Path(td), [{"id": "p0-t0", "bbox": [10, 10, 90, 90]}])
            wm = _WorkerMock(behavior={"p0-t0": "timeout"})
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 0, err)  # timeouts are per-table, not fatal-init
            res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
            self.assertEqual(res["tables"][0]["status"], "error")

    def test_all_fatal_init_exits_1_but_writes_result(self):
        with tempfile.TemporaryDirectory() as td:
            mp = self._manifest(Path(td), [{"id": "p0-t0", "bbox": [10, 10, 90, 90]}])
            wm = _WorkerMock(behavior={"p0-t0": "fatal"})
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 1)
            self.assertIn("could not be initialized", err)
            res_path = Path(td) / "out" / "cells_result.json"
            self.assertTrue(res_path.is_file())
            res = json.loads(res_path.read_text(encoding="utf-8"))
            self.assertEqual(res["tables"][0]["status"], "error")
            self.assertIn("no result", res["tables"][0]["error"])
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertFalse(summary["ok"])

    def test_bbox_outside_page_is_table_error(self):
        with tempfile.TemporaryDirectory() as td:
            mp = self._manifest(Path(td), [{"id": "p0-t0", "bbox": [400, 300, 500, 400]}])
            wm = _WorkerMock()
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 0, err)
            self.assertEqual(wm.calls, [])  # no worker for an unusable bbox
            res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
            self.assertEqual(res["tables"][0]["status"], "error")
            self.assertIn("outside", res["tables"][0]["error"])

    def test_polygon_passed_to_worker_and_device_normalised(self):
        with tempfile.TemporaryDirectory() as td:
            poly = [[50, 50], [150, 52], [149, 149], [51, 150]]
            mp = self._manifest(Path(td), [{"id": "p0-t0", "bbox": [50, 50, 150, 150], "polygon": poly}])
            wm = _WorkerMock()
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(
                    ["--manifest", str(mp), "--output-dir", str(Path(td) / "out"), "--device", "gpu", "--crop-pad", "0"]
                )
            self.assertEqual(rc, 0, err)
            call = wm.calls[0]
            self.assertEqual(call["item"]["block_quad"], poly)
            self.assertEqual(call["item"]["crop_bbox_px"], [50, 50, 150, 150])  # pad 0
            self.assertEqual(call["manifest"]["device"], "gpu:0")  # normalised

    def test_json_out_copy_and_page_image_override(self):
        with tempfile.TemporaryDirectory() as td:
            _make_png(Path(td) / "page.png")
            other = _make_png(Path(td) / "override.png", (320, 240))
            mp = Path(td) / "manifest.json"
            mp.write_text(json.dumps({"tables": [], "page_image": "page.png"}), encoding="utf-8")
            jout = Path(td) / "nested" / "copy.json"
            wm = _WorkerMock()
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(
                    ["--manifest", str(mp), "--page-image", str(other), "--output-dir", str(Path(td) / "out"), "--json-out", str(jout)]
                )
            self.assertEqual(rc, 0, err)
            main_res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
            copy_res = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(main_res, copy_res)
            self.assertEqual(main_res["page_image"], str(other.resolve()))
            self.assertEqual((main_res["page_width"], main_res["page_height"]), (320, 240))


_SAMPLES_AVAILABLE = (SAMPLES_IR / "invoice1_cells_rot" / "ocr_ir.json").is_file() and (
    SAMPLES_IR / "waybill1_cells_rot" / "ocr_ir.json"
).is_file()


@unittest.skipUnless(_SAMPLES_AVAILABLE, "requires local samples/ir (not committed to git)")
class TestCellsCliMatchesAdapter(unittest.TestCase):
    """cells_cli on the real sample page images + table bboxes must reproduce ocr_ir table_cells."""

    def _run_sample(self, sample: str, page_index: int):
        sample_dir = SAMPLES_IR / sample
        ir = json.loads((sample_dir / "ocr_ir.json").read_text(encoding="utf-8"))
        page = next(p for p in ir["pages"] if p["index"] == page_index)
        page_img = sample_dir / page["image"]
        tables = [t for t in ir["tables"] if t["page"] == page_index]
        manifest_tables = []
        records = {}
        for t in tables:
            b = t["bbox"]
            px = [
                int(round(b[0] * page["width"])),
                int(round(b[1] * page["height"])),
                int(round(b[2] * page["width"])),
                int(round(b[3] * page["height"])),
            ]
            manifest_tables.append({"id": t["id"], "bbox": px})
            records[t["id"]] = json.loads((sample_dir / "raw" / f"table_{t['id']}.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            mp = Path(td) / "manifest.json"
            mp.write_text(
                json.dumps(
                    {
                        "page": page_index,
                        "page_image": str(page_img),
                        "coordinate_frame": "page_image_px",
                        "rotation": {"total_angle": 0, "applied": False},
                        "tables": manifest_tables,
                    }
                ),
                encoding="utf-8",
            )
            wm = _WorkerMock(records=records)
            with mock.patch.object(cells_cli, "_run_table_worker", wm):
                rc, out, err = _run(["--manifest", str(mp), "--output-dir", str(Path(td) / "out")])
            self.assertEqual(rc, 0, err)
            res = json.loads((Path(td) / "out" / "cells_result.json").read_text(encoding="utf-8"))
        return ir, res

    def _assert_tables_equal(self, ir, res, page_index):
        self.assertEqual(validate_cells_result(res), [])
        self.assertEqual(res["page"], page_index)
        for t in res["tables"]:
            ir_t = next(x for x in ir["tables"] if x["id"] == t["id"])
            self.assertEqual(t["status"], "ok")
            self.assertEqual(t["n_row"], ir_t["n_row"])
            self.assertEqual(t["n_col"], ir_t["n_col"])
            self.assertEqual(t["html"], ir_t["html"])
            self.assertEqual(t["rotation_deg"], ir_t.get("rotation_deg", 0.0))
            self.assertEqual(t["rotation_source"], ir_t.get("rotation_source"))
            self.assertEqual(t["source_bbox_px"], ir_t["source_bbox_px"])
            ir_cells = [c for c in ir["table_cells"] if c["table_id"] == t["id"]]
            self.assertEqual(len(t["cells"]), len(ir_cells))
            for got, exp in zip(t["cells"], ir_cells):
                self.assertEqual(got["cell_id"], exp["id"])
                self.assertEqual(got["row"], exp["row"])
                self.assertEqual(got["col"], exp["col"])
                self.assertEqual(got["row_span"], exp["row_span"])
                self.assertEqual(got["col_span"], exp["col_span"])
                self.assertEqual(got["bbox"], exp["bbox"])
                self.assertEqual(got["polygon"], exp["polygon"])
                self.assertEqual(got["text"], exp["text"])
                self.assertEqual(got["html"], exp["html"])

    def test_invoice_page0_table(self):
        ir, res = self._run_sample("invoice1_cells_rot", 0)
        self._assert_tables_equal(ir, res, 0)
        self.assertEqual(res["tables"][0]["id"], "p0-t0")
        self.assertEqual(len(res["tables"][0]["cells"]), 17)
        self.assertEqual(res["tables"][0]["rotation_deg"], 0.0)

    def test_invoice_page2_rotated_table(self):
        ir, res = self._run_sample("invoice1_cells_rot", 2)
        self._assert_tables_equal(ir, res, 2)
        t = res["tables"][0]
        self.assertEqual(t["id"], "p2-t0")
        self.assertEqual((t["n_row"], t["n_col"]), (4, 9))
        self.assertEqual(len(t["cells"]), 36)
        self.assertEqual(t["rotation_deg"], 270.0)
        self.assertEqual(t["rotation_source"], "orientation_classifier")

    def test_waybill_page0_tables(self):
        ir, res = self._run_sample("waybill1_cells_rot", 0)
        self._assert_tables_equal(ir, res, 0)
        self.assertEqual([t["id"] for t in res["tables"]], ["p0-t0", "p0-t1"])
        self.assertEqual(len(res["tables"][1]["cells"]), 97)


if __name__ == "__main__":
    unittest.main()
