"""Offline tests for issue #8 (item 28): language, formula/chart/seal
capabilities, block/page status, cell confidence and doc-orientation mapping.
"""

from __future__ import annotations

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import runner
from paddleocr_ir.adapter import (
    BLOCK_STATUSES,
    PageResult,
    block_status_for,
    build_ir,
    page_status_from_block_statuses,
)
from paddleocr_ir.cells import build_rotated_table_cells, build_table_cells
from paddleocr_ir.cli import _build_parser, main
from paddleocr_ir.mapping import (
    LABEL_TO_TYPE,
    PPOCRV6_CORE_LANG_CODES,
    PPOCRV6_LATIN_LANG_CODES,
    SUPPORTED_LANGUAGES,
    VL18_MINORITY_LANG_CODES,
    default_capabilities,
    normalize_label,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_layout_box, make_raw_page


class TestLanguageDeclaration(unittest.TestCase):
    def test_language_list_shape_and_sources(self):
        self.assertEqual(len(PPOCRV6_CORE_LANG_CODES), 4)
        self.assertEqual(len(PPOCRV6_LATIN_LANG_CODES), 46)  # PP-OCRv6 doc: 46 Latin languages
        self.assertEqual(len(VL18_MINORITY_LANG_CODES), 8)  # CMLOCRBench 8 minority scripts
        self.assertEqual(len(SUPPORTED_LANGUAGES), 58)
        self.assertEqual(len(set(SUPPORTED_LANGUAGES)), 58)
        for code in ("zh", "zh-Hant", "en", "ja", "fr", "de", "pl", "vi", "sr-Latn", "bo", "mn-Mong", "ug", "kk", "ii", "ko", "za", "bca"):
            self.assertIn(code, SUPPORTED_LANGUAGES)

    def test_default_capabilities_conservative(self):
        caps = default_capabilities()
        self.assertEqual(caps["language"], [])
        self.assertEqual(caps["region_score"], "none")
        self.assertFalse(caps["region_status"])
        self.assertFalse(caps["streaming"])
        self.assertFalse(caps["kie"])
        self.assertFalse(caps["rotation_auto"])
        self.assertFalse(caps["native_text_layer"])
        self.assertFalse(caps["chart_to_table"])
        self.assertFalse(caps["seal"])
        self.assertFalse(caps["formula"])
        self.assertTrue(caps["block_polygon"])

    def test_formula_labels_map_to_formula(self):
        for label in ("formula", "display_formula", "inline_formula", "formula_number"):
            self.assertEqual(LABEL_TO_TYPE[label], "formula")
            self.assertEqual(normalize_label(label)[0], "formula")


class TestBlockPageStatus(unittest.TestCase):
    def test_block_status_mapping(self):
        ok = block_status_for("seal", "seal", chart_enabled=True, seal_enabled=True)
        self.assertEqual(ok, "ok")
        self.assertEqual(
            block_status_for("seal", "seal", chart_enabled=True, seal_enabled=False),
            "skipped_seal",
        )
        self.assertEqual(
            block_status_for("chart", "chart", chart_enabled=False, seal_enabled=True),
            "skipped",
        )
        self.assertEqual(
            block_status_for("chart", "chart", chart_enabled=True, seal_enabled=False),
            "ok",
        )
        for btype, label in (("image", "image"), ("header", "header_image"), ("footer", "footer_image")):
            self.assertEqual(
                block_status_for(btype, label, chart_enabled=True, seal_enabled=True),
                "skipped_no_vlm",
            )
        for btype in ("text", "table", "doc_title", "formula", "table_footnote"):
            self.assertEqual(
                block_status_for(btype, btype, chart_enabled=True, seal_enabled=True),
                "ok",
            )

    def test_page_status_aggregation(self):
        self.assertEqual(page_status_from_block_statuses([]), "ok")
        self.assertEqual(page_status_from_block_statuses(["ok", "skipped_no_vlm"]), "ok")
        self.assertEqual(page_status_from_block_statuses(["ok", "failed"]), "partial_failed")
        self.assertEqual(page_status_from_block_statuses(["failed"]), "failed")
        self.assertEqual(page_status_from_block_statuses(["failed", "failed"]), "failed")

    def _page(self):
        parsing = [
            make_block("text", [10, 10, 100, 40], "hello", block_order=0),
            make_block("seal", [110, 10, 160, 60], "stamp", block_order=1),
            make_block("chart", [10, 70, 100, 140], "chart", block_order=2),
            make_block("image", [110, 70, 190, 140], "", block_order=3),
            make_block("header_image", [10, 1, 50, 8], "", block_order=4),
            make_block("footer_image", [60, 1, 90, 8], "", block_order=5),
        ]
        return PageResult(index=0, raw=make_raw_page(parsing, [], page_index=0), width=200, height=150)

    def test_build_ir_status_counts_defaults(self):
        # chart/seal capabilities on -> seal/chart ok, image-only skipped_no_vlm
        caps = default_capabilities(chart_to_table=True, seal=True, region_status=True, formula=True)
        ir = build_ir([self._page()], source_file="x.pdf", sha256="a" * 64, cells=False, capabilities=caps)
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual([by_id[f"p0-b{i}"]["status"] for i in range(6)], ["ok", "ok", "ok", "skipped_no_vlm", "skipped_no_vlm", "skipped_no_vlm"])
        self.assertEqual(ir["doc"]["status_counts"]["blocks"], {"ok": 3, "skipped_no_vlm": 3})
        self.assertEqual(ir["doc"]["status_counts"]["pages"], {"ok": 1})
        self.assertEqual(ir["pages"][0]["status"], "ok")
        self.assertTrue(ir["capabilities"]["region_status"])
        self.assertTrue(ir["capabilities"]["formula"])

    def test_build_ir_status_chart_seal_disabled(self):
        caps = default_capabilities(chart_to_table=False, seal=False, region_status=True, formula=True)
        ir = build_ir([self._page()], source_file="x.pdf", sha256="a" * 64, cells=False, capabilities=caps)
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(by_id["p0-b1"]["status"], "skipped_seal")
        self.assertEqual(by_id["p0-b2"]["status"], "skipped")
        self.assertEqual(ir["doc"]["status_counts"]["blocks"], {"ok": 1, "skipped": 1, "skipped_no_vlm": 3, "skipped_seal": 1})
        self.assertFalse(ir["capabilities"]["chart_to_table"])
        self.assertFalse(ir["capabilities"]["seal"])

    def test_block_statuses_enum_matches_kunocr(self):
        self.assertEqual(set(BLOCK_STATUSES), {"ok", "failed", "skipped_no_vlm", "skipped_seal", "skipped"})


class TestCellConfidence(unittest.TestCase):
    def _table_res(self, scores):
        return {
            "cell_box_list": [[0, 0, 100, 40], [0, 40, 50, 80], [50, 40, 100, 80]],
            "pred_html": "",
            "table_ocr_pred": {
                "rec_boxes": [[5, 5, 50, 20], [5, 10, 20, 18], [5, 45, 40, 60], [55, 45, 90, 60]],
                "rec_texts": ["Hello", "World", "a", ""],
                "rec_scores": scores,
            },
        }

    def test_cell_confidence_mean_and_source(self):
        res = build_table_cells(
            "p0-t0", 0, self._table_res([0.9, 0.5, 0.8, 0.99]), page_width=200, page_height=100,
            confidence_source="ppocrv6_rec",
        )
        self.assertTrue(res["ok"])
        by_id = {c["id"]: c for c in res["cells"]}
        # cell 0 has two OCR boxes -> mean(0.9, 0.5) = 0.7
        self.assertAlmostEqual(by_id["p0-t0-r0c0"]["confidence"], 0.7)
        self.assertEqual(by_id["p0-t0-r0c0"]["confidence_source"], "ppocrv6_rec")
        # cell (row 1, col 0): one OCR box -> 0.8
        self.assertAlmostEqual(by_id["p0-t0-r1c0"]["confidence"], 0.8)
        self.assertEqual(by_id["p0-t0-r1c0"]["confidence_source"], "ppocrv6_rec")
        # cell (row 1, col 1): no non-empty OCR text -> null confidence and null source
        self.assertIsNone(by_id["p0-t0-r1c1"]["confidence"])
        self.assertIsNone(by_id["p0-t0-r1c1"]["confidence_source"])

    def test_missing_or_bad_scores_are_null(self):
        res = build_table_cells(
            "p0-t0", 0, self._table_res([None, "x", 0.7]), page_width=200, page_height=100,
            confidence_source="ppocrv4_rec",
        )
        by_id = {c["id"]: c for c in res["cells"]}
        self.assertIsNone(by_id["p0-t0-r0c0"]["confidence"])
        self.assertIsNone(by_id["p0-t0-r0c0"]["confidence_source"])
        self.assertAlmostEqual(by_id["p0-t0-r1c0"]["confidence"], 0.7)
        self.assertEqual(by_id["p0-t0-r1c0"]["confidence_source"], "ppocrv4_rec")

    def test_rotated_cells_keep_confidence(self):
        table_res = self._table_res([0.9, 0.5, 0.8, 0.99])
        steps = [{"angle_ccw": 270.0, "from_size": [200, 100], "to_size": [100, 200], "reason": "orientation_classifier"}]
        res = build_rotated_table_cells(
            "p0-t0", 0, table_res, steps=steps, crop_offset=(0, 0),
            page_width=200, page_height=100, confidence_source="ppocrv6_rec",
        )
        self.assertTrue(res["ok"])
        confs = {c["id"]: c for c in res["cells"]}
        self.assertEqual(len(confs), 3)
        self.assertAlmostEqual(confs["p0-t0-r0c0"]["confidence"], 0.7)
        self.assertEqual(confs["p0-t0-r0c0"]["confidence_source"], "ppocrv6_rec")

    def test_build_ir_cell_confidence_with_engine(self):
        parsing = [make_block("table", [0, 0, 100, 80], "<table><tr><td>vl</td></tr></table>", block_order=0)]
        raw = make_raw_page(parsing, [make_layout_box("table", [0, 0, 100, 80], 0.9)], page_index=0)
        page = PageResult(index=0, raw=raw, width=200, height=100)
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0, 100, 80],
            "ocr_engine": "ppocrv6",
            "error": None,
            "table_res": self._table_res([0.9, 0.5, 0.8, 0.99]),
        }
        ir = build_ir([page], source_file="x.pdf", sha256="b" * 64, table_records={"p0-t0": rec})
        self.assertEqual(validate_ir(ir), [])
        by_id = {c["id"]: c for c in ir["table_cells"]}
        self.assertAlmostEqual(by_id["p0-t0-r0c0"]["confidence"], 0.7)
        self.assertEqual(by_id["p0-t0-r0c0"]["confidence_source"], "ppocrv6_rec")
        self.assertIsNone(by_id["p0-t0-r1c1"]["confidence"])
        self.assertIsNone(by_id["p0-t0-r1c1"]["confidence_source"])
        # blocks[].confidence stays the layout score (not OCR confidence)
        self.assertAlmostEqual(ir["blocks"][0]["confidence"], 0.9, places=4)
        self.assertEqual(ir["capabilities"]["confidence"], "layout_only")

    def test_confidence_source_from_options_fallback(self):
        parsing = [make_block("table", [0, 0, 100, 80], "<table><tr><td>vl</td></tr></table>", block_order=0)]
        raw = make_raw_page(parsing, [make_layout_box("table", [0, 0, 100, 80], 0.9)], page_index=0)
        page = PageResult(index=0, raw=raw, width=200, height=100)
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0, 100, 80],
            "error": None,
            "table_res": self._table_res([0.9, 0.5, 0.8, 0.99]),
        }
        ir = build_ir(
            [page], source_file="x.pdf", sha256="c" * 64,
            table_records={"p0-t0": rec}, options={"ocr_engine": "ppocrv4"},
        )
        self.assertEqual(ir["table_cells"][0]["confidence_source"], "ppocrv4_rec")


class TestDocOrientationMapping(unittest.TestCase):
    def _raw(self, angle):
        res = {
            "width": 2355 if angle in (90, 270) else 1652,
            "height": 1652 if angle in (90, 270) else 2355,
            "doc_preprocessor_res": {"angle": angle, "model_settings": {"use_doc_orientation_classify": True}},
            "parsing_res_list": [
                {
                    "block_label": "table",
                    "block_content": "<table></table>",
                    "block_bbox": [190, 521, 2077, 733],
                    "block_quad": [[190, 521], [2077, 521], [2077, 733], [190, 733]],
                }
            ],
            "layout_det_res": {
                "boxes": [
                    {"label": "table", "score": 0.9, "coordinate": [190, 521, 2077, 733], "quad": [[190, 521], [2077, 521], [2077, 733], [190, 733]]}
                ]
            },
        }
        return {"res": res}

    def test_angle_270_maps_processed_bbox_to_original_page(self):
        orig = self._raw(90)
        mapped, angle = runner.map_doc_preprocessor_result(orig, 1652, 2355)
        self.assertEqual(angle, 90)
        # input untouched
        self.assertEqual(orig["res"]["parsing_res_list"][0]["block_bbox"], [190, 521, 2077, 733])
        # inverse of cv2 rotate (angle=270 in the real run is the same affine as
        # rotating processed back): for the real invoice p2 (angle=270,
        # bbox [190,521,2077,733]) -> [521,278,733,2165] normalised matches the
        # observed p2 table bbox [0.315375,0.118047,0.443705,0.919321].
        # Here the synthetic raw carries angle=90; check consistency both ways.
        res = mapped["res"]
        self.assertEqual(res["width"], 1652)
        self.assertEqual(res["height"], 2355)
        self.assertEqual(res["doc_preprocessor_res"]["processed_width"], 2355)
        self.assertEqual(res["doc_preprocessor_res"]["processed_height"], 1652)
        self.assertTrue(res["doc_preprocessor_res"]["mapped_to_original"])
        # angle 90 inverse: (x, y) -> (W - y, x) = (1652 - y, x)
        # corners (190,521)/(2077,733) -> (1131, 190)/(919, 2077) -> bbox [919,190,1131,2077]
        self.assertEqual(res["parsing_res_list"][0]["block_bbox"], [919, 190, 1131, 2077])
        self.assertEqual(res["layout_det_res"]["boxes"][0]["coordinate"], [919, 190, 1131, 2077])

    def test_angle_270_real_invoice_vector(self):
        raw = self._raw(270)
        raw["res"]["parsing_res_list"][0]["block_bbox"] = [190, 521, 2077, 733]
        mapped, angle = runner.map_doc_preprocessor_result(raw, 1652, 2355)
        self.assertEqual(angle, 270)
        # angle 270 inverse: (x, y) -> (y, H - x)
        bb = mapped["res"]["parsing_res_list"][0]["block_bbox"]
        self.assertEqual([round(v) for v in bb], [521, 278, 733, 2165])
        self.assertAlmostEqual(bb[0] / 1652, 0.315375, places=5)
        self.assertAlmostEqual(bb[1] / 2355, 0.118047, places=5)
        self.assertAlmostEqual(bb[2] / 1652, 0.443705, places=5)
        self.assertAlmostEqual(bb[3] / 2355, 0.919321, places=5)
        quad = mapped["res"]["parsing_res_list"][0]["block_quad"]
        self.assertEqual([round(v) for v in quad[0]], [521, 2165])

    def test_angle_180_and_0_accounting(self):
        raw = self._raw(180)
        raw["res"]["parsing_res_list"][0]["block_bbox"] = [10, 20, 110, 60]
        mapped, angle = runner.map_doc_preprocessor_result(raw, 200, 100)
        self.assertEqual(angle, 180)
        self.assertEqual(mapped["res"]["parsing_res_list"][0]["block_bbox"], [90, 40, 190, 80])
        self.assertEqual(mapped["res"]["width"], 200)
        self.assertEqual(mapped["res"]["height"], 100)
        raw0 = self._raw(0)
        mapped0, angle0 = runner.map_doc_preprocessor_result(raw0, 1652, 2355)
        self.assertEqual(angle0, 0)
        self.assertEqual(mapped0["res"]["parsing_res_list"][0]["block_bbox"], [190, 521, 2077, 733])

    def test_no_doc_preprocessor_returns_unchanged(self):
        raw = {"res": {"width": 100, "height": 200, "parsing_res_list": []}}
        mapped, angle = runner.map_doc_preprocessor_result(raw, 100, 200)
        self.assertIsNone(angle)
        self.assertEqual(mapped["res"]["width"], 100)
        self.assertNotIn("doc_preprocessor_res", mapped["res"])


class TestCliAndPipelineFlags(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def _png(self, td):
        from PIL import Image

        p = Path(td) / "in.png"
        Image.new("RGB", (32, 32), (255, 255, 255)).save(p, format="PNG")
        return p

    def test_defaults_chart_seal_on_doc_orientation_auto(self):
        args = _build_parser().parse_args(["--input", "a.pdf", "--output-dir", "out"])
        self.assertFalse(args.no_chart)
        self.assertFalse(args.no_seal)
        self.assertEqual(args.doc_orientation, "auto")

    def test_cli_forwards_no_chart_no_seal_and_doc_orientation(self):
        captured = {}

        def fake_run_pipeline(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_run_pipeline):
                rc, out, err = self._run(
                    [
                        "--input", str(p), "--output-dir", str(Path(td) / "out"),
                        "--no-chart", "--no-seal", "--doc-orientation", "off",
                    ]
                )
        self.assertEqual(rc, 0, err)
        self.assertFalse(captured["chart"])
        self.assertFalse(captured["seal"])
        self.assertEqual(captured["doc_orientation"], "off")

    def test_cli_defaults_forward_chart_seal_true(self):
        captured = {}

        def fake_run_pipeline(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            p = self._png(td)
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_run_pipeline):
                rc, out, err = self._run(["--input", str(p), "--output-dir", str(Path(td) / "out")])
        self.assertEqual(rc, 0, err)
        self.assertTrue(captured["chart"])
        self.assertTrue(captured["seal"])
        self.assertEqual(captured["doc_orientation"], "auto")

    def test_invalid_doc_orientation_rejected(self):
        # argparse choices reject unknown values (SystemExit 2)
        with self.assertRaises(SystemExit):
            self._run(["--input", "a.pdf", "--output-dir", "out", "--doc-orientation", "bogus"])
        with self.assertRaises(ValueError):
            runner.normalize_doc_orientation("bogus")

    def test_normalize_doc_orientation(self):
        self.assertEqual(runner.normalize_doc_orientation(None), "auto")
        self.assertEqual(runner.normalize_doc_orientation(" AUTO "), "auto")
        self.assertEqual(runner.normalize_doc_orientation(" OFF "), "off")
        with self.assertRaises(ValueError):
            runner.normalize_doc_orientation("left")

    def test_make_pipeline_doc_orientation(self):
        from paddleocr_ir.tests.test_engine_args import _fake_paddleocr

        fake = _fake_paddleocr()
        with mock.patch.dict("sys.modules", {"paddleocr": fake}):
            pipe = runner._make_pipeline("v1.8", chart=True, seal=True, doc_orientation="auto")
        self.assertTrue(pipe.kwargs["use_doc_orientation_classify"])
        self.assertFalse(pipe.kwargs["use_doc_unwarping"])
        self.assertTrue(pipe.kwargs["use_chart_recognition"])
        self.assertTrue(pipe.kwargs["use_seal_recognition"])
        with mock.patch.dict("sys.modules", {"paddleocr": fake}):
            pipe_off = runner._make_pipeline("v1.8", chart=False, seal=False, doc_orientation="off")
        self.assertNotIn("use_doc_orientation_classify", pipe_off.kwargs)
        self.assertFalse(pipe_off.kwargs["use_chart_recognition"])
        self.assertFalse(pipe_off.kwargs["use_seal_recognition"])


class TestSchemaIssue8(unittest.TestCase):
    def _valid_ir(self):
        caps = default_capabilities(
            chart_to_table=True,
            seal=True,
            formula=True,
            region_status=True,
            rotation_auto=True,
            language=list(SUPPORTED_LANGUAGES),
            block_polygon=True,
        )
        parsing = [
            make_block("text", [10, 10, 100, 40], "hello", block_order=0),
            make_block("seal", [110, 10, 160, 60], "stamp", block_order=1),
        ]
        raw = make_raw_page(parsing, [], page_index=0)
        page = PageResult(index=0, raw=raw, width=200, height=100)
        return build_ir([page], source_file="x.pdf", sha256="d" * 64, cells=False, capabilities=caps)

    def test_valid_and_new_capability_types(self):
        ir = self._valid_ir()
        self.assertEqual(validate_ir(ir), [])
        for key in ("region_status", "rotation_auto", "native_text_layer", "chart_to_table", "seal", "formula", "streaming", "kie", "block_polygon"):
            bad = copy.deepcopy(ir)
            bad["capabilities"][key] = "yes"
            self.assertTrue(any(key in e for e in validate_ir(bad)), key)
        bad = copy.deepcopy(ir)
        bad["capabilities"]["region_score"] = "full"
        self.assertTrue(any("region_score" in e for e in validate_ir(bad)))
        bad = copy.deepcopy(ir)
        bad["capabilities"]["language"] = "zh"
        self.assertTrue(any("language" in e for e in validate_ir(bad)))

    def test_status_enums(self):
        ir = self._valid_ir()
        self.assertEqual(validate_ir(ir), [])
        bad = copy.deepcopy(ir)
        bad["blocks"][0]["status"] = "skip"
        self.assertTrue(any("status" in e for e in validate_ir(bad)))
        bad2 = copy.deepcopy(ir)
        bad2["pages"][0]["status"] = "partial"
        self.assertTrue(any("status" in e for e in validate_ir(bad2)))
        ok = copy.deepcopy(ir)
        ok["blocks"][0]["status"] = "failed"
        ok["pages"][0]["status"] = "partial_failed"
        self.assertEqual(validate_ir(ok), [])
        old = copy.deepcopy(ir)
        del old["blocks"][0]["status"]
        del old["pages"][0]["status"]
        self.assertEqual(validate_ir(old), [])

    def test_cell_confidence_validation(self):
        parsing = [make_block("table", [0, 0, 100, 80], "<table><tr><td>vl</td></tr></table>", block_order=0)]
        raw = make_raw_page(parsing, [make_layout_box("table", [0, 0, 100, 80], 0.9)], page_index=0)
        page = PageResult(index=0, raw=raw, width=200, height=100)
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0, 100, 80],
            "ocr_engine": "ppocrv6",
            "error": None,
            "table_res": {
                "cell_box_list": [[0, 0, 100, 80]],
                "pred_html": "",
                "table_ocr_pred": {"rec_boxes": [[5, 5, 50, 20]], "rec_texts": ["T"], "rec_scores": [0.9]},
            },
        }
        ir = build_ir([page], source_file="x.pdf", sha256="e" * 64, table_records={"p0-t0": rec})
        self.assertEqual(validate_ir(ir), [])
        bad = copy.deepcopy(ir)
        bad["table_cells"][0]["confidence"] = 1.5
        self.assertTrue(any("confidence" in e for e in validate_ir(bad)))
        bad2 = copy.deepcopy(ir)
        bad2["table_cells"][0]["confidence"] = True
        self.assertTrue(any("confidence" in e for e in validate_ir(bad2)))
        bad3 = copy.deepcopy(ir)
        bad3["table_cells"][0]["confidence_source"] = 123
        self.assertTrue(any("confidence_source" in e for e in validate_ir(bad3)))


if __name__ == "__main__":
    unittest.main()
