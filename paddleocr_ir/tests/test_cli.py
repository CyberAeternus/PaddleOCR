import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from paddleocr_ir.cli import main
from paddleocr_ir.runner import parse_pages_arg
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_raw_page, write_raw_fixture


class TestParsePages(unittest.TestCase):
    def test_ranges_and_singles(self):
        self.assertEqual(parse_pages_arg("1-3,5"), [0, 1, 2, 4])
        self.assertEqual(parse_pages_arg("2"), [1])
        self.assertEqual(parse_pages_arg(" 3 , 1 "), [2, 0])
        self.assertEqual(parse_pages_arg("1-1"), [0])
        self.assertEqual(parse_pages_arg("2,2,2"), [1])
        self.assertEqual(parse_pages_arg(""), [])
        self.assertEqual(parse_pages_arg(None), [])

    def test_out_of_range(self):
        with self.assertRaises(ValueError):
            parse_pages_arg("1-5", total_pages=3)
        with self.assertRaises(ValueError):
            parse_pages_arg("0")

    def test_malformed(self):
        for bad in ("a", "1-", "-2", "1-2-3", "1,,2", "1.5"):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_pages_arg(bad)


class TestCliOfflineRebuild(unittest.TestCase):
    def _fixture(self, tmp: Path, with_postprocess: bool = True):
        raw0 = make_raw_page(
            [
                make_block("doc_title", [0, 0, 100, 20], "发票", block_order=0),
                make_block("table", [0, 20, 100, 80], "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>", block_order=1),
            ],
            [{"label": "doc_title", "score": 0.95, "coordinate": [0, 0, 100, 20]}],
            page_index=0,
        )
        raw1 = make_raw_page(
            [make_block("text", [0, 0, 100, 30], "第二页", block_order=0)],
            [{"label": "text", "score": 0.90, "coordinate": [0, 0, 100, 30]}],
            page_index=1,
        )
        table_records = {
            "p0-t0": {
                "table_id": "p0-t0",
                "page": 0,
                "crop_bbox_px": [0, 20, 100, 80],
                "error": None,
                "table_res": {
                    "cell_box_list": [[0, 0, 100, 30], [0, 30, 50, 60], [50, 30, 100, 60]],
                    "pred_html": "<table><tr><td>a</td><td>b</td></tr></table>",
                    "table_ocr_pred": {
                        "rec_boxes": [[5, 5, 40, 20], [5, 35, 40, 50], [55, 35, 90, 50]],
                        "rec_texts": ["a", "c", "d"],
                    },
                },
            }
        }
        return write_raw_fixture(
            tmp,
            [raw0, raw1],
            postprocess_markdown="# 发票\n\n合并后 markdown" if with_postprocess else None,
            table_records=table_records,
        )

    def test_rebuild_from_raw_creates_full_layout(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._fixture(tmp)
            out = io.StringIO()
            err = io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                rc = main(["--from-raw", str(tmp / "raw"), "--output-dir", str(tmp)])
            self.assertEqual(rc, 0, err.getvalue())
            ir_path = tmp / "ocr_ir.json"
            self.assertTrue(ir_path.exists())
            self.assertTrue((tmp / "markdown.md").exists())
            self.assertTrue((tmp / "postprocess_markdown.md").exists())
            ir = json.loads(ir_path.read_text(encoding="utf-8"))
            self.assertEqual(validate_ir(ir), [])
            self.assertEqual(len(ir["pages"]), 2)
            self.assertEqual(ir["pages"][0]["image"], "pages/page_0.png")
            self.assertEqual(ir["pages"][1]["image"], "pages/page_1.png")
            self.assertEqual(ir["doc"]["postprocess_markdown"], "# 发票\n\n合并后 markdown\n")
            self.assertEqual(ir["tables"][0]["n_row"], 2)
            self.assertEqual(ir["tables"][0]["n_col"], 2)
            self.assertEqual(len(ir["table_cells"]), 3)
            self.assertEqual(
                [c["id"] for c in ir["table_cells"]],
                ["p0-t0-r0c0", "p0-t0-r1c0", "p0-t0-r1c1"],
            )
            self.assertTrue(ir["capabilities"]["cell_bbox"])
            self.assertTrue(ir["capabilities"]["polygon"])
            for c in ir["table_cells"]:
                self.assertEqual(len(c["polygon"]), 4)
            summary = json.loads(out.getvalue().strip().splitlines()[-1])
            self.assertTrue(summary["ok"])
            self.assertTrue(summary["schema_valid"])
            self.assertEqual(summary["pages"], [0, 1])

    def test_rebuild_without_postprocess(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            self._fixture(tmp, with_postprocess=False)
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = main(["--from-raw", str(tmp / "raw"), "--output-dir", str(tmp)])
            self.assertEqual(rc, 0)
            self.assertFalse((tmp / "postprocess_markdown.md").exists())
            ir = json.loads((tmp / "ocr_ir.json").read_text(encoding="utf-8"))
            self.assertIsNone(ir["doc"]["postprocess_markdown"])
            self.assertFalse(ir["doc"]["postprocess"]["applied"])
            self.assertEqual(validate_ir(ir), [])

    def test_missing_raw_dir_fails_nonzero(self):
        with tempfile.TemporaryDirectory() as td:
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = main(["--from-raw", str(Path(td) / "nope"), "--output-dir", td])
            self.assertNotEqual(rc, 0)
            self.assertIn("ERROR", err.getvalue())

    def test_missing_input_fails(self):
        with tempfile.TemporaryDirectory() as td:
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                try:
                    rc = main(["--input", str(Path(td) / "missing.pdf"), "--output-dir", td])
                except SystemExit as exc:  # argparse error path
                    rc = exc.code
            self.assertNotEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
