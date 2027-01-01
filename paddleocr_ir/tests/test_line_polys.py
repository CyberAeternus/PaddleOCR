"""Offline tests for the item-25 performance-POC additions:
``--ocr-engine ppocrv4|ppocrv6`` and ``--line-polys`` (blocks[].line_polygons).
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import line_worker, runner, table_worker
from paddleocr_ir.adapter import (
    LINE_POLY_MATCH_MIN_SIM,
    PageResult,
    attribute_line_polys,
    build_ir,
    line_text_match_score,
)
from paddleocr_ir.cli import _build_parser, main
from paddleocr_ir.mapping import default_capabilities
from paddleocr_ir.runner import (
    ALLOWED_OCR_ENGINES,
    OCR_ENGINE_MODELS,
    normalize_ocr_engine,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_raw_page


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _blk(block_id, block_type="text", text="", bbox_px=(0, 0, 10, 10), page=0):
    return {
        "id": block_id,
        "page": page,
        "type": block_type,
        "source_label": "text" if block_type == "text" else block_type,
        "source_bbox_px": list(bbox_px),
        "bbox": None,
        "polygon": None,
        "text": text,
        "html": None,
        "order": 0,
        "parent_table": None,
        "confidence": None,
        "image_path": None,
    }


class TestOcrEngineSwitch(unittest.TestCase):
    def test_allowed_values_and_models(self):
        self.assertEqual(set(ALLOWED_OCR_ENGINES), {"ppocrv4", "ppocrv6"})
        self.assertEqual(normalize_ocr_engine(None), "ppocrv6")  # default switched in item 26
        self.assertEqual(normalize_ocr_engine(""), "ppocrv6")
        self.assertEqual(normalize_ocr_engine("ppocrv4"), "ppocrv4")
        self.assertEqual(normalize_ocr_engine(" PPOCRV6 "), "ppocrv6")
        self.assertEqual(
            OCR_ENGINE_MODELS["ppocrv6"],
            {"text_detection": "PP-OCRv6_medium_det", "text_recognition": "PP-OCRv6_medium_rec"},
        )
        self.assertEqual(
            OCR_ENGINE_MODELS["ppocrv4"],
            {"text_detection": "PP-OCRv4_server_det", "text_recognition": "PP-OCRv4_server_rec_doc"},
        )

    def test_invalid_value_raises(self):
        for bad in ("ppocrv5", "v6", "PP-OCRv6"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError) as cm:
                    normalize_ocr_engine(bad)
                self.assertIn("invalid --ocr-engine", str(cm.exception))

    def test_table_worker_pipeline_kwargs(self):
        k4 = table_worker.build_pipeline_kwargs("gpu:0", "ppocrv4")
        self.assertFalse(k4["use_layout_detection"])
        self.assertEqual(k4["device"], "gpu:0")
        # ppocrv4 keeps pipeline defaults (no text_* model overrides)
        self.assertNotIn("text_detection_model_name", k4)
        self.assertNotIn("text_recognition_model_name", k4)
        k6 = table_worker.build_pipeline_kwargs("gpu:0", "ppocrv6")
        self.assertEqual(k6["text_detection_model_name"], "PP-OCRv6_medium_det")
        self.assertEqual(k6["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        # default / unknown values resolve to ppocrv6 (item 26 default)
        self.assertEqual(table_worker.build_pipeline_kwargs(None, None)["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        kbad = table_worker.build_pipeline_kwargs(None, "bogus")
        self.assertEqual(kbad["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        self.assertEqual(table_worker.normalize_ocr_engine_safe("bogus"), "ppocrv6")
        self.assertEqual(table_worker.normalize_ocr_engine_safe(None), "ppocrv6")
        self.assertEqual(table_worker.normalize_ocr_engine_safe(" PPOCRV6 "), "ppocrv6")

    def test_run_table_recognition_writes_manifest(self):
        # empty table list: the worker exits 0 without importing paddleocr
        with tempfile.TemporaryDirectory() as td:
            records, stats = runner.run_table_recognition(
                [], Path(td), device="gpu:0", ocr_engine="ppocrv6", log=lambda m: None
            )
            manifest = json.loads((Path(td) / "table_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(records, {})
        self.assertEqual(manifest["ocr_engine"], "ppocrv6")
        self.assertEqual(manifest["ocr_models"], OCR_ENGINE_MODELS["ppocrv6"])
        self.assertIn("wall_seconds", stats)

    def test_cli_ocr_engine_invalid_exits_1_without_paddle(self):
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image

            p = Path(td) / "in.png"
            Image.new("RGB", (32, 32), (255, 255, 255)).save(p, format="PNG")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main(
                    ["--input", str(p), "--output-dir", str(Path(td) / "out"), "--ocr-engine", "ppocrv5"]
                )
        self.assertEqual(rc, 1)
        self.assertIn("invalid --ocr-engine", err.getvalue())

    def test_cli_passes_ocr_engine_and_line_polys(self):
        captured = {}

        def fake_run_pipeline(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            from PIL import Image

            p = Path(td) / "in.png"
            Image.new("RGB", (32, 32), (255, 255, 255)).save(p, format="PNG")
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_run_pipeline):
                rc, out, err = self._run_cli(
                    [
                        "--input", str(p),
                        "--output-dir", str(Path(td) / "out"),
                        "--ocr-engine", "ppocrv6",
                        "--line-polys",
                    ]
                )
        self.assertEqual(rc, 0, err)
        self.assertEqual(captured["ocr_engine"], "ppocrv6")
        self.assertTrue(captured["line_polys"])

    @staticmethod
    def _run_cli(argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_defaults_are_ppocrv6_and_no_line_polys(self):
        args = _build_parser().parse_args(["--input", "a.pdf", "--output-dir", "out"])
        self.assertEqual(args.ocr_engine, "ppocrv6")
        self.assertFalse(args.line_polys)
        self.assertIsNone(args.table_worker_url)
        # fallback still selectable
        args4 = _build_parser().parse_args(
            ["--input", "a.pdf", "--output-dir", "out", "--ocr-engine", "ppocrv4"]
        )
        self.assertEqual(args4.ocr_engine, "ppocrv4")
        args_w = _build_parser().parse_args(
            ["--input", "a.pdf", "--output-dir", "out", "--table-worker-url", "auto"]
        )
        self.assertEqual(args_w.table_worker_url, "auto")

    def test_default_run_pipeline_ocr_engine_is_ppocrv6(self):
        import inspect

        self.assertEqual(
            inspect.signature(runner.run_pipeline).parameters["ocr_engine"].default,
            "ppocrv6",
        )
        self.assertEqual(
            runner.OCR_ENGINE_DEFAULT,
            "ppocrv6",
        )


class TestLineWorkerHelpers(unittest.TestCase):
    def test_ppstructure_kwargs_minimal(self):
        kw = line_worker.build_ppstructure_kwargs("gpu:0")
        self.assertEqual(kw["text_detection_model_name"], "PP-OCRv6_medium_det")
        self.assertEqual(kw["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        self.assertEqual(kw["device"], "gpu:0")
        for flag in (
            "use_doc_orientation_classify",
            "use_doc_unwarping",
            "use_textline_orientation",
            "use_seal_recognition",
            "use_table_recognition",
            "use_formula_recognition",
            "use_chart_recognition",
            "use_region_detection",
        ):
            self.assertFalse(kw[flag], flag)
        self.assertNotIn("device", line_worker.build_ppstructure_kwargs(None))

    def test_extract_ocr_lines_from_result_json(self):
        res_json = {
            "res": {
                "overall_ocr_res": {
                    "dt_polys": [_rect(10, 20, 100, 40), [[1, 1], [2, 2]], "bad"],
                    "rec_texts": ["hello", "x"],
                    "rec_scores": [0.9, 0.5],
                }
            }
        }
        out = line_worker._extract_ocr_lines(res_json)
        self.assertEqual(len(out["dt_polys_px"]), 1)
        self.assertEqual(out["dt_polys_px"][0][0], [10.0, 20.0])
        self.assertEqual(out["rec_texts"], ["hello", "x"])
        empty = line_worker._extract_ocr_lines({"res": {}})
        self.assertEqual(empty["dt_polys_px"], [])

    def test_run_line_recognition_empty_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            records, stats = runner.run_line_recognition([], Path(td), device="gpu:0", log=lambda m: None)
            manifest = json.loads((Path(td) / "line_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(records, {})
        self.assertEqual(manifest["ocr_det"], "PP-OCRv6_medium_det")
        self.assertEqual(manifest["ocr_rec"], "PP-OCRv6_medium_rec")
        self.assertEqual(manifest["pages"], [])
        self.assertIn("wall_seconds", stats)


class TestTableWorkerPersistent(unittest.TestCase):
    def test_resolve_worker_url_off_values(self):
        for val in (None, "", "  ", "spawn", "subprocess", "off", "0", "false"):
            with self.subTest(val=val):
                self.assertIsNone(runner.resolve_table_worker_url(val, log=lambda m: None))

    def test_resolve_worker_url_auto_and_explicit(self):
        with mock.patch.object(runner, "table_worker_health", return_value=True):
            self.assertEqual(
                runner.resolve_table_worker_url("auto", log=lambda m: None),
                runner.TABLE_WORKER_DEFAULT_URL,
            )
            self.assertEqual(
                runner.resolve_table_worker_url("http://127.0.0.1:18621/", log=lambda m: None),
                "http://127.0.0.1:18621",
            )
            self.assertEqual(
                runner.resolve_table_worker_url("127.0.0.1:18621", log=lambda m: None),
                "http://127.0.0.1:18621",
            )
        with mock.patch.object(runner, "table_worker_health", return_value=False):
            self.assertIsNone(runner.resolve_table_worker_url("auto", log=lambda m: None))
        msgs = []
        with mock.patch.object(runner, "table_worker_health", return_value=False):
            self.assertIsNone(
                runner.resolve_table_worker_url("http://127.0.0.1:18699", log=msgs.append)
            )
        self.assertTrue(any("falling back to spawning" in m for m in msgs))

    def test_remote_runner_parses_response(self):
        import io as _io

        records = {"p0-t0": {"table_id": "p0-t0", "error": None, "table_res": {}}}
        body = json.dumps(
            {
                "ok": True,
                "request_id": "abc",
                "records": records,
                "stats": {"init_seconds": 0.0, "pipeline_impl": "slim_components", "tables": []},
                "wall_seconds": 0.12,
            }
        ).encode("utf-8")

        class _Resp:
            status = 200

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return body

        captured = {}

        def fake_urlopen(req, timeout=None):
            captured["url"] = req.full_url
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Resp()

        manifest = {"tables": [{"table_id": "p0-t0", "raw_path": "x.json"}], "ocr_engine": "ppocrv6"}
        with mock.patch.object(runner.urllib.request, "urlopen", fake_urlopen):
            recs, stats = runner._run_table_recognition_remote(
                "http://127.0.0.1:18621", manifest, manifest["tables"], Path("unused.json"), 60
            )
        self.assertEqual(captured["url"], "http://127.0.0.1:18621/run")
        self.assertEqual(captured["body"]["ocr_engine"], "ppocrv6")
        self.assertEqual(recs, records)
        self.assertEqual(stats["worker_mode"], "persistent_http")
        self.assertEqual(stats["worker_url"], "http://127.0.0.1:18621")
        self.assertEqual(stats["pipeline_impl"], "slim_components")
        self.assertIn("wall_seconds", stats)

    def test_remote_failure_falls_back_to_subprocess(self):
        import subprocess as _sp

        with tempfile.TemporaryDirectory() as td:
            tables = [{"table_id": "p0-t0", "raw_path": str(Path(td) / "table_p0-t0.json")}]
            with mock.patch.object(runner, "resolve_table_worker_url", return_value="http://127.0.0.1:1"), \
                 mock.patch.object(runner, "_run_table_recognition_remote", side_effect=RuntimeError("down")), \
                 mock.patch.object(
                     runner.subprocess,
                     "run",
                     return_value=_sp.CompletedProcess(args=[], returncode=0, stdout="", stderr=""),
                 ) as mrun:
                recs, stats = runner.run_table_recognition(
                    tables, Path(td), worker_url="http://127.0.0.1:1", log=lambda m: None
                )
        self.assertTrue(mrun.called)
        self.assertEqual(stats["worker_mode"], "subprocess")
        self.assertEqual(recs, {})

    def test_build_pipeline_kwargs_default_engine_ppocrv6(self):
        kw = table_worker.build_pipeline_kwargs("gpu:0")
        self.assertEqual(kw["text_detection_model_name"], "PP-OCRv6_medium_det")
        self.assertEqual(kw["text_recognition_model_name"], "PP-OCRv6_medium_rec")
        self.assertEqual(table_worker.DEFAULT_OCR_ENGINE, "ppocrv6")


class TestLinePolyAttribution(unittest.TestCase):
    def test_match_score(self):
        self.assertEqual(line_text_match_score("FCA La Wantzenau", "FCA La Wantzenau"), 1.0)
        self.assertGreaterEqual(
            line_text_match_score("TEL: +886-2-2581-7111 FAX:+886-2-2567-1907", "TEL:+886-2-2581-7111 FAX:+886-2-2567-1907"),
            LINE_POLY_MATCH_MIN_SIM,
        )
        self.assertLess(line_text_match_score("Payment", "Condition of delivery"), LINE_POLY_MATCH_MIN_SIM)
        self.assertEqual(line_text_match_score("", "x"), 0.0)

    def test_stacked_lines_inside_bbox_pass1(self):
        blocks = [_blk("p0-b0", text="A/C No.: 27108000004897\nSWIFT : SCSBTWTP", bbox_px=(100, 100, 300, 150))]
        rec = {
            "image_width": 1000,
            "image_height": 1000,
            "dt_polys_px": [_rect(105, 102, 280, 122), _rect(105, 126, 280, 146)],
            "rec_texts": ["A/C No.: 27108000004897", "SWIFT:SCSBTWTP"],
        }
        res = attribute_line_polys(blocks, rec, 1000, 1000)
        info = res["blocks"]["p0-b0"]
        self.assertEqual(len(info["line_indices"]), 2)
        self.assertEqual(res["stats"]["lines_assigned_pass1"], 2)
        self.assertEqual(res["stats"]["lines_assigned_pass2"], 0)
        self.assertEqual(res["stats"]["blocks_with_lines"], 1)

    def test_second_line_outside_bbox_same_row_pass2(self):
        # like invoice p0-b11: label inside bbox, value to the right outside it
        blocks = [
            _blk("p0-b11", text="Condition of delivery\nFCA La Wantzenau", bbox_px=(230, 1933, 432, 1963)),
            _blk("p0-b12", text="", bbox_px=(491, 1933, 693, 1963)),
        ]
        rec = {
            "image_width": 1652,
            "image_height": 2341,
            "dt_polys_px": [_rect(232, 1934, 431, 1961), _rect(492, 1933, 689, 1962)],
            "rec_texts": ["Condition of delivery", "FCA La Wantzenau"],
        }
        res = attribute_line_polys(blocks, rec, 1652, 2341)
        info = res["blocks"]["p0-b11"]
        self.assertEqual(len(info["line_indices"]), 2)
        self.assertEqual(info["line_texts"], ["Condition of delivery", "FCA La Wantzenau"])
        self.assertEqual(res["stats"]["lines_assigned_pass2"], 1)
        self.assertEqual(res["stats"]["lines_reassigned_pass2"], 1)
        # the empty-text neighbour (which spatially contained the line) lost it
        self.assertEqual(res["blocks"]["p0-b12"]["line_indices"], [])
        # normalised polygons in page frame
        self.assertAlmostEqual(info["polygons"][1][0][0], 492 / 1652.0, places=5)
        self.assertAlmostEqual(info["polygons"][1][0][1], 1933 / 2341.0, places=5)

    def test_reassign_from_empty_block_stacked(self):
        blocks = [
            _blk("p1-b11", text="ATTN: X\nTEL: 123\nSWIFT : SCSBTWTP", bbox_px=(225, 1187, 632, 1215), page=1),
            _blk("p1-b12", text="", bbox_px=(226, 1212, 691, 1240), page=1),
            _blk("p1-b13", text="", bbox_px=(226, 1237, 490, 1265), page=1),
        ]
        rec = {
            "image_width": 1650,
            "image_height": 2350,
            "dt_polys_px": [
                _rect(230, 1189, 627, 1212),
                _rect(229, 1212, 686, 1237),
                _rect(230, 1263, 433, 1284),
            ],
            "rec_texts": ["ATTN: X", "TEL:123", "SWIFT:SCSBTWTP"],
        }
        res = attribute_line_polys(blocks, rec, 1650, 2350)
        info = res["blocks"]["p1-b11"]
        self.assertEqual(len(info["line_indices"]), 3)
        self.assertEqual(info["line_texts"], ["ATTN: X", "TEL:123", "SWIFT:SCSBTWTP"])
        self.assertEqual(res["stats"]["lines_reassigned_pass2"], 1)
        self.assertEqual(res["stats"]["lines_assigned_pass2"], 2)
        union = info["union_bbox_px"]
        self.assertEqual(union, [229, 1189, 686, 1284])

    def test_line_owned_by_block_with_claiming_text_is_not_stolen(self):
        blocks = [
            _blk("p0-b0", text="Another block\nLine that does not match", bbox_px=(10, 10, 200, 60)),
            _blk("p0-b1", text="TEL: 123", bbox_px=(10, 65, 200, 90)),
        ]
        rec = {
            "image_width": 1000,
            "image_height": 1000,
            "dt_polys_px": [_rect(12, 12, 190, 30), _rect(12, 32, 190, 50), _rect(12, 66, 190, 84)],
            "rec_texts": ["Another block", "Some other text", "TEL: 123"],
        }
        res = attribute_line_polys(blocks, rec, 1000, 1000)
        self.assertEqual(len(res["blocks"]["p0-b0"]["line_indices"]), 2)
        self.assertEqual(len(res["blocks"]["p0-b1"]["line_indices"]), 1)

    def test_unrelated_text_not_attributed(self):
        blocks = [_blk("p0-b0", text="Condition of delivery\nFCA La Wantzenau", bbox_px=(230, 1933, 432, 1963))]
        rec = {
            "image_width": 1652,
            "image_height": 2341,
            "dt_polys_px": [
                _rect(232, 1934, 431, 1961),
                _rect(492, 1993, 660, 2021),  # nearby but different text
            ],
            "rec_texts": ["Condition of delivery", "Cash in Advance"],
        }
        res = attribute_line_polys(blocks, rec, 1652, 2341)
        self.assertEqual(len(res["blocks"]["p0-b0"]["line_indices"]), 1)
        self.assertEqual(res["stats"]["lines_assigned_pass2"], 0)

    def test_non_text_blocks_excluded(self):
        blocks = [
            _blk("p0-b0", block_type="table", text="x", bbox_px=(0, 0, 500, 500)),
            _blk("p0-b1", text="hello", bbox_px=(10, 10, 100, 40)),
        ]
        rec = {
            "image_width": 1000,
            "image_height": 1000,
            "dt_polys_px": [_rect(12, 12, 90, 38)],
            "rec_texts": ["hello"],
        }
        res = attribute_line_polys(blocks, rec, 1000, 1000)
        self.assertNotIn("p0-b0", res["blocks"])
        self.assertEqual(len(res["blocks"]["p0-b1"]["line_indices"]), 1)
        self.assertEqual(res["stats"]["blocks_text_like"], 1)

    def test_scale_mismatch_normalizes_to_page_frame(self):
        blocks = [_blk("p0-b0", text="hello", bbox_px=(10, 10, 100, 40))]
        rec = {
            "image_width": 500,
            "image_height": 500,
            "dt_polys_px": [_rect(6, 6, 45, 19)],
            "rec_texts": ["hello"],
        }
        res = attribute_line_polys(blocks, rec, 1000, 1000)
        info = res["blocks"]["p0-b0"]
        self.assertEqual(len(info["line_indices"]), 1)
        # scaled by 2x -> [12, 12, 90, 38]
        self.assertEqual(info["union_bbox_px"], [12.0, 12.0, 90.0, 38.0])
        self.assertAlmostEqual(info["polygons"][0][0][0], 0.012, places=6)
        self.assertAlmostEqual(info["polygons"][0][2][1], 0.038, places=6)


class TestLinePolyBuildIr(unittest.TestCase):
    def _page(self):
        parsing = [
            make_block("text", [230, 1933, 432, 1963], "Condition of delivery\nFCA La Wantzenau", block_order=0),
            make_block("table", [0, 0, 100, 100], "<table></table>", block_order=1),
        ]
        return PageResult(index=0, raw=make_raw_page(parsing, [], page_index=0), width=1652, height=2341)

    def _rec(self):
        return {
            "page": 0,
            "image_width": 1652,
            "image_height": 2341,
            "dt_polys_px": [_rect(232, 1934, 431, 1961), _rect(492, 1933, 689, 1962)],
            "rec_texts": ["Condition of delivery", "FCA La Wantzenau"],
        }

    def test_line_polygons_emitted_and_valid(self):
        ir = build_ir(
            [self._page()],
            source_file="x.pdf",
            sha256="a" * 64,
            cells=False,
            line_records={0: self._rec()},
            line_polys=True,
        )
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(len(by_id["p0-b0"]["line_polygons"]), 2)
        self.assertIsNone(by_id["p0-b1"]["line_polygons"])
        # existing geometry flag still present; bbox untouched
        self.assertEqual(by_id["p0-b0"]["geometry_flags"], ["bbox_shorter_than_content"])
        self.assertEqual(by_id["p0-b0"]["source_bbox_px"], [230, 1933, 432, 1963])
        self.assertEqual(ir["doc"]["line_polys"]["enabled"], True)
        self.assertEqual(ir["doc"]["line_polys"]["lines_assigned_pass2"], 1)
        self.assertEqual(ir["doc"]["line_polys"]["blocks_with_lines"], 1)

    def test_disabled_by_default_no_field(self):
        ir = build_ir([self._page()], source_file="x.pdf", sha256="a" * 64, cells=False)
        self.assertEqual(validate_ir(ir), [])
        self.assertNotIn("line_polygons", ir["blocks"][0])
        self.assertNotIn("line_polys", ir["doc"])

    def test_enabled_without_record_gives_empty_lists(self):
        ir = build_ir(
            [self._page()], source_file="x.pdf", sha256="a" * 64, cells=False, line_polys=True
        )
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(by_id["p0-b0"]["line_polygons"], [])
        self.assertIsNone(by_id["p0-b1"]["line_polygons"])
        self.assertEqual(ir["doc"]["line_polys"]["pages_with_lines"], 0)

    def test_schema_rejects_bad_line_polygons(self):
        ir = build_ir(
            [self._page()],
            source_file="x.pdf",
            sha256="a" * 64,
            cells=False,
            line_records={0: self._rec()},
            line_polys=True,
        )
        self.assertEqual(validate_ir(ir), [])

        bad = json.loads(json.dumps(ir))
        bad["blocks"][0]["line_polygons"] = "not-a-list"
        self.assertTrue(any("line_polygons" in e for e in validate_ir(bad)))

        bad2 = json.loads(json.dumps(ir))
        bad2["blocks"][0]["line_polygons"] = [[[0.1, 0.1], [0.1, 0.1], [0.1, 0.1]]]
        self.assertTrue(any("line_polygons" in e for e in validate_ir(bad2)))

        bad3 = json.loads(json.dumps(ir))
        bad3["blocks"][1]["line_polygons"] = [[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]]]
        self.assertTrue(any("non-text" in e for e in validate_ir(bad3)))

        old = json.loads(json.dumps(ir))
        del old["blocks"][0]["line_polygons"]
        old["blocks"][1]["line_polygons"] = None
        self.assertEqual(validate_ir(old), [])

    def test_rebuild_from_raw_restores_line_polygons(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            raw = out / "raw"
            raw.mkdir(parents=True)
            page = self._page()
            meta = {
                "source": {"file": "x.pdf", "sha256": "a" * 64, "page_count": 1},
                "backend": {"id": "paddleocr_vl", "profile": "v1.8", "engine": "paddle", "device": "gpu:0", "vl_backend": "native", "version": "paddleocr 3.8.0", "models": {}},
                "capabilities": default_capabilities(cell_bbox=False, polygon=True),
                "pages": [{"index": 0, "width": 1652, "height": 2341, "image": None}],
                "postprocess": {"applied": False},
                "cells": {"enabled": False, "polygons_enabled": True},
                "table_records": [],
                "line_polys": {"enabled": True, "records": [{"page": 0, "file": "raw/line_p0.json"}]},
                "options": {},
            }
            (raw / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            (raw / "p0_res.json").write_text(json.dumps(page.raw), encoding="utf-8")
            (raw / "line_p0.json").write_text(json.dumps(self._rec()), encoding="utf-8")
            ir = runner.rebuild_from_raw(raw, out, crop_images=False)
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(len(by_id["p0-b0"]["line_polygons"]), 2)
        self.assertIsNone(by_id["p0-b1"]["line_polygons"])


if __name__ == "__main__":
    unittest.main()
