import json
import tempfile
import unittest
from pathlib import Path

from paddleocr_ir.adapter import (
    PageResult,
    build_ir,
    compute_geometry_flags,
    is_text_like_for_geometry,
    page_bbox_height_median,
)
from paddleocr_ir.mapping import (
    ALLOWED_GEOMETRY_FLAGS,
    GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_raw_page, write_raw_fixture


def _blk(
    block_id="p0-b0",
    block_type="text",
    text="line one\nline two",
    bbox_px=(10, 10, 200, 40),
    source_label=None,
    page=0,
):
    if source_label is None:
        source_label = "text" if block_type == "text" else block_type
    return {
        "id": block_id,
        "page": page,
        "type": block_type,
        "source_label": source_label,
        "source_bbox_px": list(bbox_px) if bbox_px is not None else None,
        "bbox": None,
        "polygon": None,
        "text": text,
        "html": None,
        "order": 0,
        "parent_table": None,
        "confidence": None,
        "image_path": None,
    }


class TestGeometryFlagsPure(unittest.TestCase):
    def test_multiline_short_bbox_is_flagged(self):
        blocks = [_blk(text="Condition of delivery\nFCA La Wantzenau", bbox_px=(230, 1933, 432, 1963))]  # h=30
        compute_geometry_flags(blocks)
        self.assertEqual(blocks[0]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])

    def test_single_line_not_flagged(self):
        blocks = [_blk(text="Just one line of text", bbox_px=(10, 10, 200, 30))]  # h=20
        compute_geometry_flags(blocks)
        self.assertEqual(blocks[0]["geometry_flags"], [])

    def test_multiline_tall_bbox_not_flagged(self):
        # page median 100 -> 1.3*median = 130; h=150 passes both rules
        blocks = [
            _blk("b0", text="line one\nline two", bbox_px=(0, 0, 100, 150)),
            _blk("b1", text="x", bbox_px=(0, 200, 100, 300)),
            _blk("b2", text="x", bbox_px=(0, 400, 100, 500)),
        ]
        compute_geometry_flags(blocks)
        self.assertEqual([b["geometry_flags"] for b in blocks], [[], [], []])

    def test_blank_lines_do_not_count_as_lines(self):
        blocks = [_blk(text="only one real line\n   \n\t\n", bbox_px=(0, 0, 100, 20))]
        compute_geometry_flags(blocks)
        self.assertEqual(blocks[0]["geometry_flags"], [])
        blocks2 = [_blk(text="first\n\nsecond", bbox_px=(0, 0, 100, 20))]
        compute_geometry_flags(blocks2)
        self.assertEqual(blocks2[0]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])

    def test_non_text_blocks_never_flagged(self):
        for btype in ("formula", "table", "image", "seal", "chart", "header", "footer", "page_number", "list", "table_caption", "table_footnote", "doc_title", "paragraph_title"):
            with self.subTest(type=btype):
                blocks = [_blk(block_type=btype, text="line one\nline two", bbox_px=(0, 0, 100, 20))]
                compute_geometry_flags(blocks)
                self.assertEqual(blocks[0]["geometry_flags"], [])

    def test_text_like_detection(self):
        self.assertTrue(is_text_like_for_geometry("text", "text"))
        self.assertTrue(is_text_like_for_geometry("text", "vertical_text"))
        self.assertTrue(is_text_like_for_geometry("text", None))
        self.assertTrue(is_text_like_for_geometry("other", "vertical_text"))
        self.assertFalse(is_text_like_for_geometry("formula", "formula"))
        self.assertFalse(is_text_like_for_geometry("table", "table"))
        self.assertFalse(is_text_like_for_geometry("other", "unknown_label"))

    def test_absolute_threshold_45px(self):
        # page median 10 px -> 1.3*median = 13 px, so only the absolute h < 45 rule can fire
        blocks = [
            _blk("s1", text="x", bbox_px=(0, 0, 100, 10)),
            _blk("s2", text="x", bbox_px=(0, 0, 100, 10)),
            _blk("s3", text="x", bbox_px=(0, 0, 100, 10)),
            _blk("b0", text="a\nb", bbox_px=(0, 0, 100, 45)),    # h=45 -> not flagged (45 < 45 false, 45 < 13 false)
            _blk("b1", text="a\nb", bbox_px=(0, 0, 100, 44)),    # h=44 -> flagged (abs rule)
        ]
        compute_geometry_flags(blocks)
        by_id = {b["id"]: b for b in blocks}
        self.assertEqual(by_id["b0"]["geometry_flags"], [])
        self.assertEqual(by_id["b1"]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(by_id["s1"]["geometry_flags"], [])

    def test_median_ratio_boundary(self):
        # heights: 10 (single line), 100, 100, 100 -> median = 100 -> 1.3*median = 130
        base = [
            _blk("s", text="single", bbox_px=(0, 0, 100, 10)),
            _blk("m1", text="x", bbox_px=(0, 0, 100, 100)),
            _blk("m2", text="x", bbox_px=(0, 0, 100, 100)),
            _blk("m3", text="x", bbox_px=(0, 0, 100, 100)),
        ]
        at_bound = base + [_blk("t", text="a\nb", bbox_px=(0, 0, 100, 130))]  # h=130, not < 130
        compute_geometry_flags(at_bound)
        self.assertEqual(at_bound[-1]["geometry_flags"], [])
        below = base + [_blk("t", text="a\nb", bbox_px=(0, 0, 100, 129))]  # 129 < 130 and >= 45
        compute_geometry_flags(below)
        self.assertEqual(below[-1]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])

    def test_page_median_odd_even_and_missing_bbox(self):
        blocks = [
            _blk("a", bbox_px=(0, 0, 10, 10)),
            _blk("b", bbox_px=(0, 0, 10, 20)),
            _blk("c", bbox_px=(0, 0, 10, 30)),
            _blk("d", bbox_px=(0, 0, 10, 40)),
            _blk("nobbox", bbox_px=None),
        ]
        self.assertEqual(page_bbox_height_median(blocks), 25.0)
        self.assertEqual(page_bbox_height_median([_blk("x", bbox_px=(0, 0, 10, 12))]), 12.0)
        self.assertIsNone(page_bbox_height_median([_blk("n", bbox_px=None)]))
        self.assertIsNone(page_bbox_height_median([]))

    def test_missing_bbox_not_flagged(self):
        blocks = [_blk(text="line one\nline two", bbox_px=None)]
        compute_geometry_flags(blocks)
        self.assertEqual(blocks[0]["geometry_flags"], [])

    def test_all_blocks_get_geometry_flags_list(self):
        blocks = [
            _blk("t", text="a\nb", bbox_px=(0, 0, 100, 20)),
            _blk("f", block_type="formula", text="a\nb", bbox_px=(0, 0, 100, 20)),
        ]
        compute_geometry_flags(blocks)
        self.assertEqual(blocks[0]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(blocks[1]["geometry_flags"], [])


class TestGeometryFlagsAdapter(unittest.TestCase):
    def _page(self, parsing):
        return PageResult(index=0, raw=make_raw_page(parsing, []), width=1000, height=1000)

    def test_build_ir_marks_only_text_like_multiline_short_blocks(self):
        parsing = [
            make_block("text", [10, 10, 300, 40], "line one\nline two", block_order=0),   # h=30 -> flagged
            make_block("text", [10, 100, 300, 130], "single line", block_order=1),         # single -> not
            make_block("table", [10, 200, 300, 230], "a\nb", block_order=None),            # non-text -> not
            make_block("formula", [10, 300, 300, 330], "a\nb", block_order=None),          # non-text -> not
            make_block("vertical_text", [10, 400, 300, 430], "a\nb", block_order=None),    # text-like -> flagged
            make_block("text", [10, 500, 300, 700], "line one\nline two", block_order=None),  # h=200, tall -> not
        ]
        ir = build_ir([self._page(parsing)], source_file="x.pdf", sha256="a" * 64)
        self.assertEqual(validate_ir(ir), [])
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(by_id["p0-b0"]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(by_id["p0-b1"]["geometry_flags"], [])
        self.assertEqual(by_id["p0-b2"]["geometry_flags"], [])
        self.assertEqual(by_id["p0-b3"]["geometry_flags"], [])
        self.assertEqual(by_id["p0-b4"]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(by_id["p0-b5"]["geometry_flags"], [])
        # marker only: bbox/polygon untouched
        self.assertEqual(by_id["p0-b0"]["bbox"], [0.01, 0.01, 0.3, 0.04])
        self.assertEqual(by_id["p0-b0"]["source_bbox_px"], [10, 10, 300, 40])
        self.assertIsNone(by_id["p0-b0"]["polygon"])

    def test_median_is_per_page(self):
        raw0 = make_raw_page(
            [
                make_block("text", [0, 0, 100, 100], "x", block_order=0),      # h=100 (sets page-0 median)
                make_block("text", [0, 200, 100, 300], "y", block_order=1),    # h=100
                make_block("text", [0, 400, 100, 520], "a\nb", block_order=2), # h=120 < 130 -> flagged
            ],
            [],
            page_index=0,
        )
        raw1 = make_raw_page(
            [
                make_block("text", [0, 0, 100, 20], "x", block_order=0),       # page-1 median = 20
                make_block("text", [0, 100, 100, 160], "a\nb", block_order=1), # h=60 >= 45 and >= 26 -> not
            ],
            [],
            page_index=1,
        )
        ir = build_ir(
            [
                PageResult(index=0, raw=raw0, width=1000, height=1000),
                PageResult(index=1, raw=raw1, width=1000, height=1000),
            ],
            source_file="x.pdf",
            sha256="b" * 64,
        )
        by_id = {b["id"]: b for b in ir["blocks"]}
        self.assertEqual(by_id["p0-b2"]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(by_id["p1-b1"]["geometry_flags"], [])


class TestGeometryFlagsSchema(unittest.TestCase):
    def _ir(self):
        parsing = [make_block("text", [10, 10, 300, 40], "a\nb", block_order=0)]
        page = PageResult(index=0, raw=make_raw_page(parsing, []), width=1000, height=1000)
        return build_ir([page], source_file="x.pdf", sha256="c" * 64)

    def test_valid_and_null_and_missing(self):
        ir = self._ir()
        self.assertEqual(ir["blocks"][0]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
        self.assertEqual(validate_ir(ir), [])
        ir2 = self._ir()
        ir2["blocks"][0]["geometry_flags"] = []
        self.assertEqual(validate_ir(ir2), [])
        ir3 = self._ir()
        ir3["blocks"][0]["geometry_flags"] = None
        self.assertEqual(validate_ir(ir3), [])
        ir4 = self._ir()
        del ir4["blocks"][0]["geometry_flags"]
        self.assertEqual(validate_ir(ir4), [])  # old IR without the field stays valid

    def test_invalid_values_rejected(self):
        ir = self._ir()
        ir["blocks"][0]["geometry_flags"] = ["some_unknown_flag"]
        errs = validate_ir(ir)
        self.assertTrue(any("geometry_flags" in e and "unsupported" in e for e in errs), errs)
        ir = self._ir()
        ir["blocks"][0]["geometry_flags"] = "bbox_shorter_than_content"
        self.assertTrue(any("geometry_flags" in e for e in validate_ir(ir)))
        ir = self._ir()
        ir["blocks"][0]["geometry_flags"] = [123]
        self.assertTrue(any("geometry_flags" in e for e in validate_ir(ir)))
        ir = self._ir()
        ir["blocks"][0]["geometry_flags"] = [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT, GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT]
        self.assertTrue(any("duplicate" in e for e in validate_ir(ir)))

    def test_allowed_enum_registry(self):
        self.assertEqual(ALLOWED_GEOMETRY_FLAGS, ("bbox_shorter_than_content",))


class TestGeometryFlagsFromRaw(unittest.TestCase):
    def test_from_raw_rebuild_consistent(self):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from paddleocr_ir.cli import main

        parsing = [
            make_block("text", [10, 10, 300, 40], "line one\nline two", block_order=0),
            make_block("text", [10, 100, 300, 130], "single line", block_order=1),
            make_block("table", [10, 200, 300, 230], "<table><tr><td>a</td></tr></table>", block_order=None),
        ]
        raw = make_raw_page(parsing, [], page_index=0)
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw_dir = write_raw_fixture(tmp, [raw])
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = main(["--from-raw", str(raw_dir), "--output-dir", str(tmp)])
            self.assertEqual(rc, 0)
            ir1 = json.loads((tmp / "ocr_ir.json").read_text(encoding="utf-8"))
            self.assertEqual(validate_ir(ir1), [])
            by_id = {b["id"]: b for b in ir1["blocks"]}
            self.assertEqual(by_id["p0-b0"]["geometry_flags"], [GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT])
            self.assertEqual(by_id["p0-b1"]["geometry_flags"], [])
            self.assertEqual(by_id["p0-b2"]["geometry_flags"], [])
            # second rebuild is byte-identical
            out2 = io.StringIO()
            with redirect_stdout(out2), redirect_stderr(io.StringIO()):
                rc2 = main(["--from-raw", str(raw_dir), "--output-dir", str(tmp)])
            self.assertEqual(rc2, 0)
            ir2 = json.loads((tmp / "ocr_ir.json").read_text(encoding="utf-8"))
            self.assertEqual(ir1, ir2)


if __name__ == "__main__":
    unittest.main()
