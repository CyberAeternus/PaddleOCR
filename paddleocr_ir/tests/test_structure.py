"""Offline tests for the PP-StructureV3 "structure" profile (issue #8 item 29)."""

from __future__ import annotations

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import runner, structure_runner
from paddleocr_ir.adapter import PageResult, build_ir
from paddleocr_ir.cli import _build_parser, main
from paddleocr_ir.mapping import (
    PPOCRV6_CORE_LANG_CODES,
    PPOCRV6_LATIN_LANG_CODES,
    default_capabilities,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_layout_box, make_raw_page


class _FakeOut:
    def __init__(self, payload, markdown):
        self._payload = payload
        self.markdown = markdown

    @property
    def json(self):
        return self._payload


class _FakePipe:
    def __init__(self, results, on_predict=None):
        self.results = list(results)
        self.calls = []
        self.closed = False
        self.on_predict = on_predict

    def predict(self, path):
        self.calls.append(path)
        if self.on_predict:
            self.on_predict(path)
        if not self.results:
            raise AssertionError("fake pipeline ran out of results")
        return [self.results.pop(0)]

    def close(self):
        self.closed = True


def _png(path: Path, size=(200, 100)) -> Path:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (255, 255, 255)).save(path, format="PNG")
    return path


class TestStructureCapabilitiesAndBackend(unittest.TestCase):
    def test_capabilities_auto_cells_v6(self):
        caps = structure_runner.build_structure_capabilities(
            cells=True, doc_orientation="auto", ocr_engine="ppocrv6"
        )
        self.assertTrue(caps["block_bbox"])
        self.assertTrue(caps["cell_bbox"])
        self.assertTrue(caps["reading_order"])
        self.assertTrue(caps["html_tables"])
        self.assertEqual(caps["confidence"], "layout_only")
        self.assertFalse(caps["polygon"])
        self.assertFalse(caps["block_polygon"])
        self.assertEqual(caps["multi_page_postprocess"], [])
        self.assertTrue(caps["chart_seal_default_image"])
        self.assertTrue(caps["region_status"])
        self.assertEqual(caps["region_score"], "none")
        self.assertFalse(caps["streaming"])
        self.assertFalse(caps["kie"])
        self.assertTrue(caps["rotation_auto"])
        self.assertFalse(caps["native_text_layer"])
        self.assertFalse(caps["chart_to_table"])
        self.assertFalse(caps["seal"])
        self.assertFalse(caps["formula"])
        self.assertEqual(
            caps["language"],
            list(PPOCRV6_CORE_LANG_CODES) + list(PPOCRV6_LATIN_LANG_CODES),
        )
        self.assertEqual(len(caps["language"]), 50)

    def test_capabilities_off_nocells_v4(self):
        caps = structure_runner.build_structure_capabilities(
            cells=False, doc_orientation="off", ocr_engine="ppocrv4"
        )
        self.assertFalse(caps["cell_bbox"])
        self.assertFalse(caps["rotation_auto"])
        self.assertEqual(caps["language"], ["zh", "en"])

    def test_backend_block(self):
        b = structure_runner.build_structure_backend(
            engine="paddle", device="gpu", ocr_engine="ppocrv6", version="paddleocr 3.8.0"
        )
        self.assertEqual(b["id"], "paddleocr_vl")
        self.assertEqual(b["profile"], "structure")
        self.assertEqual(b["engine"], "paddle")
        self.assertEqual(b["device"], "gpu:0")
        self.assertEqual(b["vl_backend"], "none")
        self.assertEqual(b["models"]["layout_detection"], "PP-DocLayout_plus-L")
        self.assertEqual(b["models"]["text_detection"], "PP-OCRv6_medium_det")
        self.assertEqual(b["models"]["text_recognition"], "PP-OCRv6_medium_rec")
        self.assertIn("SLANeXt_wired", b["models"]["table_structure"])
        b2 = structure_runner.build_structure_backend(device=None, ocr_engine="ppocrv4")
        self.assertEqual(b2["device"], "auto")
        self.assertEqual(b2["models"]["text_detection"], "PP-OCRv4_server_det")
        self.assertEqual(b2["models"]["text_recognition"], "PP-OCRv4_server_rec_doc")


class TestStructureTableMatching(unittest.TestCase):
    def _tr(self, html, cells):
        return {
            "cell_box_list": cells,
            "pred_html": html,
            "table_ocr_pred": {"rec_boxes": [], "rec_texts": []},
        }

    def test_match_exact_html_and_order(self):
        parsing = [
            make_block("text", [0, 0, 100, 20], "hello"),
            make_block("table", [10, 30, 190, 90], "<table>A</table>"),
            make_block("table", [20, 30, 180, 90], "<table>B</table>"),
        ]
        trs = [
            self._tr("<table>B</table>", [[30, 40, 60, 80], [70, 40, 90, 80]]),
            self._tr("<table>A</table>", [[20, 40, 80, 80]]),
        ]
        recs = structure_runner.build_structure_table_records(
            0, parsing, trs, ocr_engine="ppocrv6"
        )
        self.assertEqual(sorted(recs), ["p0-t0", "p0-t1"])
        self.assertEqual(recs["p0-t0"]["table_res"]["pred_html"], "<table>A</table>")
        self.assertEqual(recs["p0-t1"]["table_res"]["pred_html"], "<table>B</table>")
        self.assertEqual(recs["p0-t0"]["ocr_engine"], "ppocrv6")
        self.assertEqual(recs["p0-t0"]["crop_bbox_px"], [0, 0])
        self.assertEqual(recs["p0-t0"]["rotation"], None)

    def test_match_by_containment_when_html_differs(self):
        parsing = [make_block("table", [10, 30, 190, 90], "<html>wrapped</html>")]
        trs = [self._tr("<table>native</table>", [[20, 40, 80, 80], [100, 40, 160, 80]])]
        recs = structure_runner.build_structure_table_records(0, parsing, trs)
        self.assertIn("p0-t0", recs)
        self.assertEqual(recs["p0-t0"]["table_res"]["pred_html"], "<table>native</table>")

    def test_unmatched_table_not_created(self):
        parsing = [make_block("table", [10, 30, 190, 90], "<table>X</table>")]
        trs = [self._tr("<table>Y</table>", [[900, 900, 950, 950]])]
        recs = structure_runner.build_structure_table_records(0, parsing, trs)
        self.assertEqual(recs, {})

    def test_processed_table_res_and_rotation_passthrough(self):
        parsing = [make_block("table", [20, 10, 180, 90], "<table>A</table>")]
        mapped_trs = [self._tr("<table>A</table>", [[24, 12, 80, 88]])]
        processed_trs = [self._tr("<table>A</table>", [[12, 24, 88, 80]])]
        rot = {
            "angle_ccw": 270.0,
            "source": "doc_orientation",
            "steps": [{"angle_ccw": 270.0, "from_size": [200, 100], "to_size": [100, 200], "reason": "doc_orientation"}],
        }
        recs = structure_runner.build_structure_table_records(
            0, parsing, mapped_trs, processed_table_res_list=processed_trs, rotation=rot
        )
        rec = recs["p0-t0"]
        # the record keeps the processed-frame cell boxes + rotation metadata so
        # the adapter can build the grid upright and map it back
        self.assertEqual(rec["table_res"]["cell_box_list"], [[12, 24, 88, 80]])
        self.assertEqual(rec["rotation"]["angle_ccw"], 270.0)
        self.assertEqual(rec["rotation"]["source"], "doc_orientation")


class TestStructureRunnerEndToEnd(unittest.TestCase):
    def _raw_res_angle0(self):
        html = "<table><tbody><tr><td>A</td><td>B</td></tr></tbody></table>"
        return {
            "width": 200,
            "height": 100,
            "doc_preprocessor_res": {"angle": 0, "model_settings": {"use_doc_orientation_classify": True}},
            "parsing_res_list": [
                make_block("text", [10, 10, 90, 30], "hello", block_order=0),
                make_block("table", [10, 40, 190, 95], html, block_order=1),
                make_block("image", [0, 0, 5, 5], "", block_order=2),
                make_block("seal", [100, 1, 120, 9], "", block_order=3),
            ],
            "layout_det_res": {
                "boxes": [
                    {"label": "text", "score": 0.9, "coordinate": [10, 10, 90, 30]},
                    {"label": "table", "score": 0.95, "coordinate": [10, 40, 190, 95]},
                    {"label": "image", "score": 0.8, "coordinate": [0, 0, 5, 5]},
                    {"label": "seal", "score": 0.7, "coordinate": [100, 1, 120, 9]},
                ]
            },
            "table_res_list": [
                {
                    "cell_box_list": [[15, 45, 100, 90], [105, 45, 185, 90]],
                    "pred_html": html,
                    "table_ocr_pred": {
                        "rec_boxes": [[20, 50, 90, 70], [110, 50, 180, 70]],
                        "rec_texts": ["A", "B"],
                        "rec_scores": [0.9, 0.8],
                    },
                }
            ],
            "overall_ocr_res": {"dt_polys": [], "rec_texts": [], "rec_scores": [], "rec_boxes": []},
        }

    def test_run_structure_pipeline_fake_gpu_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            png = _png(Path(td) / "in.png")
            out = Path(td) / "out"
            fake = _FakePipe([_FakeOut({"res": self._raw_res_angle0()}, {"markdown_texts": "# hello\n"})])
            captured = {}

            def factory(**kw):
                captured.update(kw)
                return fake

            ir = structure_runner.run_structure_pipeline(
                png, out, device="gpu", engine="paddle",
                doc_orientation="auto", ocr_engine="ppocrv6", cells=True,
                pipeline_factory=factory, log=lambda m: None,
            )
            self.assertEqual(captured, {"device": "gpu:0", "engine": "paddle", "doc_orientation": "auto", "ocr_engine": "ppocrv6"})
            self.assertTrue(fake.closed)
            self.assertEqual(len(fake.calls), 1)
            self.assertEqual(validate_ir(ir), [])
            ir2 = json.loads((out / "ocr_ir.json").read_text(encoding="utf-8"))
            self.assertEqual(ir2["schema_version"], "ocr-ir/1")
            self.assertEqual(ir2["backend"]["profile"], "structure")
            self.assertEqual(ir2["backend"]["device"], "gpu:0")
            self.assertEqual(ir2["backend"]["vl_backend"], "none")
            self.assertFalse(ir2["capabilities"]["polygon"])
            self.assertTrue(ir2["capabilities"]["cell_bbox"])
            self.assertTrue(ir2["capabilities"]["rotation_auto"])
            self.assertFalse(ir2["capabilities"]["formula"])
            by_id = {b["id"]: b for b in ir2["blocks"]}
            self.assertEqual(by_id["p0-b0"]["status"], "ok")
            self.assertEqual(by_id["p0-b1"]["type"], "table")
            self.assertEqual(by_id["p0-b1"]["status"], "ok")
            self.assertEqual(by_id["p0-b2"]["status"], "skipped_no_vlm")
            self.assertEqual(by_id["p0-b3"]["status"], "skipped_seal")
            self.assertEqual(ir2["doc"]["options"]["pipeline"], "structure")
            self.assertIsNone(ir2["doc"]["postprocess_markdown"])
            self.assertEqual(ir2["pages"][0]["status"], "ok")
            t = ir2["tables"][0]
            self.assertEqual((t["n_row"], t["n_col"]), (1, 2))
            self.assertEqual(t["cells_source"], "pp_structurev3_table")
            self.assertEqual(t["rotation_deg"], 0.0)
            self.assertIn("<table>", t["html"])
            self.assertEqual(t["html_vl18"], "<table><tbody><tr><td>A</td><td>B</td></tr></tbody></table>")
            cells = {c["id"]: c for c in ir2["table_cells"]}
            self.assertEqual(cells["p0-t0-r0c0"]["text"], "A")
            self.assertEqual(cells["p0-t0-r0c1"]["text"], "B")
            self.assertAlmostEqual(cells["p0-t0-r0c0"]["confidence"], 0.9)
            self.assertEqual(cells["p0-t0-r0c0"]["confidence_source"], "ppocrv6_rec")
            self.assertIsNone(cells["p0-t0-r0c0"]["polygon"])
            # artifacts
            self.assertTrue((out / "markdown.md").is_file())
            self.assertTrue((out / "pages" / "page_0.png").is_file())
            self.assertTrue((out / "raw" / "p0_res.json").is_file())
            self.assertTrue((out / "raw" / "meta.json").is_file())
            self.assertTrue((out / "raw" / "table_p0-t0.json").is_file())
            meta = json.loads((out / "raw" / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["backend"]["profile"], "structure")
            self.assertEqual(meta["cells"], {"enabled": True, "polygons_enabled": False})
            # from-raw rebuild keeps the structure label and cells
            rebuilt = runner.rebuild_from_raw(out / "raw", Path(td) / "rebuilt", crop_images=False)
            self.assertEqual(validate_ir(rebuilt), [])
            self.assertEqual(rebuilt["tables"][0]["cells_source"], "pp_structurev3_table")
            self.assertEqual(rebuilt["table_cells"], ir2["table_cells"])

    def test_run_structure_pipeline_no_cells(self):
        with tempfile.TemporaryDirectory() as td:
            png = _png(Path(td) / "in.png")
            out = Path(td) / "out"
            fake = _FakePipe([_FakeOut({"res": self._raw_res_angle0()}, {"markdown_texts": "x"})])
            ir = structure_runner.run_structure_pipeline(
                png, out, doc_orientation="off", ocr_engine="ppocrv6", cells=False,
                pipeline_factory=lambda **kw: fake, log=lambda m: None,
            )
            self.assertEqual(validate_ir(ir), [])
            self.assertFalse(ir["capabilities"]["cell_bbox"])
            self.assertFalse(ir["capabilities"]["rotation_auto"])
            self.assertEqual(ir["table_cells"], [])
            t = ir["tables"][0]
            self.assertEqual(t["html"], t["html_vl18"])  # native PP-StructureV3 HTML
            self.assertIsNone(t["cells_source"])

    def test_run_structure_pipeline_angle_270_rotated_table(self):
        # original page 200x100 -> processed (rotated 270) 100x200
        html = "<table>rot</table>"
        res = {
            "width": 100,
            "height": 200,
            "doc_preprocessor_res": {"angle": 270, "model_settings": {"use_doc_orientation_classify": True}},
            "parsing_res_list": [
                make_block("table", [10, 20, 90, 180], html, block_order=0),
            ],
            "layout_det_res": {
                "boxes": [{"label": "table", "score": 0.95, "coordinate": [10, 20, 90, 180]}]
            },
            "table_res_list": [
                {
                    "cell_box_list": [[12, 24, 88, 80], [12, 104, 88, 176]],
                    "pred_html": html,
                    "table_ocr_pred": {
                        "rec_boxes": [[20, 30, 80, 60], [20, 110, 80, 140]],
                        "rec_texts": ["A", "B"],
                        "rec_scores": [0.9, 0.8],
                    },
                }
            ],
            "overall_ocr_res": {"dt_polys": [], "rec_texts": [], "rec_scores": [], "rec_boxes": []},
        }
        with tempfile.TemporaryDirectory() as td:
            png = _png(Path(td) / "in.png")
            out = Path(td) / "out"
            fake = _FakePipe([_FakeOut({"res": res}, {"markdown_texts": "rot"})])
            ir = structure_runner.run_structure_pipeline(
                png, out, doc_orientation="auto", ocr_engine="ppocrv6", cells=True,
                pipeline_factory=lambda **kw: fake, log=lambda m: None,
            )
            self.assertEqual(validate_ir(ir), [])
            blk = ir["blocks"][0]
            # processed table bbox [10,20,90,180] -> original [20,10,180,90] (x=y', y=H-x')
            self.assertAlmostEqual(blk["source_bbox_px"][0], 20, places=3)
            self.assertAlmostEqual(blk["source_bbox_px"][1], 10, places=3)
            self.assertAlmostEqual(blk["source_bbox_px"][2], 180, places=3)
            self.assertAlmostEqual(blk["source_bbox_px"][3], 90, places=3)
            t = ir["tables"][0]
            # grid is built in the processed (upright) frame: 2 rows x 1 col
            self.assertEqual((t["n_row"], t["n_col"]), (2, 1))
            self.assertEqual(t["rotation_deg"], 270.0)
            self.assertEqual(t["rotation_source"], "doc_orientation")
            cells = {c["id"]: c for c in ir["table_cells"]}
            self.assertEqual(cells["p0-t0-r0c0"]["text"], "A")
            self.assertEqual(cells["p0-t0-r1c0"]["text"], "B")
            # mapped back to original page frame: cell A [24,12,80,88] / 200x100
            self.assertAlmostEqual(cells["p0-t0-r0c0"]["bbox"][0], 0.12, places=4)
            self.assertAlmostEqual(cells["p0-t0-r0c0"]["bbox"][1], 0.12, places=4)
            self.assertAlmostEqual(cells["p0-t0-r0c0"]["bbox"][2], 0.40, places=4)
            self.assertAlmostEqual(cells["p0-t0-r0c0"]["bbox"][3], 0.88, places=4)


class TestStructureCli(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_parser_pipeline_flag(self):
        parser = _build_parser()
        self.assertEqual(parser.parse_args(["--input", "a.pdf", "--output-dir", "o"]).pipeline, "v1.8")
        self.assertEqual(
            parser.parse_args(["--input", "a.pdf", "--output-dir", "o", "--pipeline", "structure"]).pipeline,
            "structure",
        )
        with self.assertRaises(SystemExit):
            parser.parse_args(["--input", "a.pdf", "--output-dir", "o", "--pipeline", "bogus"])

    def test_cli_dispatches_structure(self):
        captured = {}

        def fake_structure(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            captured["input"] = str(input_path)
            captured["output_dir"] = str(output_dir)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            p = _png(Path(td) / "in.png", size=(32, 32))
            with mock.patch("paddleocr_ir.runner.run_pipeline") as m_v18, \
                 mock.patch("paddleocr_ir.structure_runner.run_structure_pipeline", fake_structure):
                rc, out, err = self._run(
                    [
                        "--input", str(p), "--output-dir", str(Path(td) / "out"),
                        "--pipeline", "structure", "--device", "gpu:0",
                        "--ocr-engine", "ppocrv4", "--doc-orientation", "off",
                        "--no-cells", "--no-crop",
                    ]
                )
        self.assertEqual(rc, 0, err)
        self.assertFalse(m_v18.called)
        self.assertEqual(captured["device"], "gpu:0")
        self.assertEqual(captured["engine"], "paddle")
        self.assertEqual(captured["ocr_engine"], "ppocrv4")
        self.assertEqual(captured["doc_orientation"], "off")
        self.assertFalse(captured["cells"])
        self.assertFalse(captured["crop_images"])

    def test_cli_default_pipeline_is_v18(self):
        captured = {}

        def fake_v18(input_path, output_dir, **kwargs):
            captured.update(kwargs)
            return {"pages": [{"index": 0}], "blocks": [], "tables": [], "table_cells": []}

        with tempfile.TemporaryDirectory() as td:
            p = _png(Path(td) / "in.png", size=(32, 32))
            with mock.patch("paddleocr_ir.runner.run_pipeline", fake_v18), \
                 mock.patch("paddleocr_ir.structure_runner.run_structure_pipeline") as m_st:
                rc, out, err = self._run(["--input", str(p), "--output-dir", str(Path(td) / "out")])
        self.assertEqual(rc, 0, err)
        self.assertFalse(m_st.called)
        self.assertEqual(captured["engine"], "paddle")
        self.assertNotIn("pipeline", captured)


if __name__ == "__main__":
    unittest.main()
