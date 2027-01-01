import json
import tempfile
import unittest
from pathlib import Path

from paddleocr_ir.adapter import (
    PageResult,
    PostprocessInfo,
    build_ir,
    unwrap_result,
    write_outputs,
)
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import (
    make_block,
    make_layout_box,
    make_page_png,
    make_raw_page,
)

PAGE_W, PAGE_H = 200, 100


def _page(
    idx: int,
    raw: dict,
    tmp: Path,
    markdown_text=None,
    with_image: bool = True,
) -> PageResult:
    img_abs = None
    image_rel = None
    if with_image:
        img_abs = make_page_png(tmp / "pages" / f"page_{idx}.png", PAGE_W, PAGE_H)
        image_rel = f"pages/page_{idx}.png"
    return PageResult(
        index=idx,
        raw=raw,
        width=PAGE_W,
        height=PAGE_H,
        image=image_rel,
        image_abs_path=img_abs,
        markdown_text=markdown_text,
    )


class TestBuildIR(unittest.TestCase):
    def _sample_raw(self, page_index=0):
        parsing = [
            make_block("doc_title", [10, 5, 190, 20], "发票", block_order=0),
            make_block("text", [10, 25, 100, 40], "购买方", block_order=None),
            make_block("table", [10, 45, 190, 80], "<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td>d</td></tr></table>", block_order=2),
            make_block("image", [120, 25, 190, 40], "", block_order=None),
            make_block("figure_title", [10, 82, 190, 90], "表1 明细", block_order=4),
            make_block("seal", [150, 82, 190, 98], "", block_order=5),
            make_block("unknown_label_xyz", [0, 90, 10, 98], "misc", block_order=6),
        ]
        layout = [
            make_layout_box("doc_title", [10, 5, 190, 20], 0.96),
            make_layout_box("text", [10, 25, 100, 40], 0.92),
            make_layout_box("table", [10, 45, 190, 80], 0.89),
            make_layout_box("image", [120, 25, 190, 40], 0.87),
            make_layout_box("figure_title", [10, 82, 190, 90], 0.81),
            make_layout_box("seal", [150, 82, 190, 98], 0.78),
        ]
        return make_raw_page(parsing, layout, page_index=page_index)

    def test_ids_types_order_bboxes_confidence(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            page = _page(0, self._sample_raw(), tmp)
            ir = build_ir(
                [page],
                source_file="C:/data/invoice.pdf",
                sha256="a" * 64,
                total_page_count=1,
                output_dir=tmp,
            )
            self.assertEqual(validate_ir(ir), [])
            self.assertEqual(ir["schema_version"], "ocr-ir/1")
            self.assertNotIn("schema", ir)
            self.assertEqual(ir["source"]["file"], "C:/data/invoice.pdf")
            self.assertEqual(ir["source"]["page_count"], 1)
            self.assertEqual(ir["backend"]["id"], "paddleocr_vl")
            self.assertEqual(ir["pages"][0], {"index": 0, "width": PAGE_W, "height": PAGE_H, "image": "pages/page_0.png", "status": "ok"})

            blocks = ir["blocks"]
            self.assertEqual([b["id"] for b in blocks], [f"p0-b{i}" for i in range(7)])
            self.assertEqual(
                [b["type"] for b in blocks],
                ["doc_title", "text", "table", "image", "table_caption", "seal", "other"],
            )
            self.assertEqual(blocks[0]["source_label"], "doc_title")
            self.assertIsNone(blocks[0]["sub_type"])
            self.assertEqual(blocks[4]["source_label"], "figure_title")
            self.assertEqual(blocks[4]["sub_type"], "figure_title")
            self.assertEqual(blocks[6]["source_label"], "unknown_label_xyz")
            self.assertEqual(blocks[6]["sub_type"], "unknown_label_xyz")

            # block_order present / null -> array index
            self.assertEqual([b["order"] for b in blocks], [0, 1, 2, 3, 4, 5, 6])

            # bbox normalized + pixel source bbox
            self.assertEqual(blocks[0]["bbox"], [0.05, 0.05, 0.95, 0.2])
            self.assertEqual(blocks[0]["source_bbox_px"], [10, 5, 190, 20])
            self.assertIsNone(blocks[0]["polygon"])

            # table block carries html
            self.assertEqual(blocks[2]["html"], blocks[2]["text"])
            self.assertIsNone(blocks[1]["html"])

            # confidence == layout score, not recognition confidence
            self.assertEqual(
                [b["confidence"] for b in blocks[:6]],
                [0.96, 0.92, 0.89, 0.87, 0.81, 0.78],
            )
            self.assertIsNone(blocks[6]["confidence"])  # no layout box

            # tables[]
            self.assertEqual(len(ir["tables"]), 1)
            t = ir["tables"][0]
            self.assertEqual(t["id"], "p0-t0")
            self.assertEqual(t["block_id"], "p0-b2")
            self.assertEqual(t["page"], 0)
            self.assertEqual(t["bbox"], blocks[2]["bbox"])
            self.assertEqual((t["n_row"], t["n_col"]), (2, 2))
            self.assertFalse(t["merged_across_pages"])
            self.assertIsNone(t["continued_from"])
            self.assertEqual(ir["table_cells"], [])

            # capabilities
            self.assertTrue(ir["capabilities"]["cell_bbox"])
            self.assertTrue(ir["capabilities"]["polygon"])
            self.assertEqual(ir["capabilities"]["confidence"], "layout_only")

    def test_image_crops_written(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            page = _page(0, self._sample_raw(), tmp)
            ir = build_ir(
                [page], source_file="x.pdf", sha256="b" * 64, output_dir=tmp
            )
            blocks = ir["blocks"]
            # image block p0-b3 and seal block p0-b5 are cropped
            self.assertEqual(blocks[3]["image_path"], "block_images/p0-b3.png")
            self.assertEqual(blocks[5]["image_path"], "block_images/p0-b5.png")
            self.assertTrue((tmp / "block_images" / "p0-b3.png").exists())
            self.assertTrue((tmp / "block_images" / "p0-b5.png").exists())
            for b in (blocks[0], blocks[1], blocks[2], blocks[4], blocks[6]):
                self.assertIsNone(b["image_path"])
            from PIL import Image

            with Image.open(tmp / "block_images" / "p0-b3.png") as im:
                # [120,25,190,40] on a 200x100 page -> 70x15
                self.assertEqual(im.size, (70, 15))

    def test_crop_skipped_when_no_bbox(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            raw = make_raw_page([make_block("image", None, "")], [], page_index=0)
            page = _page(0, raw, tmp)
            ir = build_ir([page], source_file="x.pdf", sha256="c" * 64, output_dir=tmp)
            self.assertIsNone(ir["blocks"][0]["image_path"])
            self.assertIsNone(ir["blocks"][0]["bbox"])
            self.assertIsNone(ir["blocks"][0]["source_bbox_px"])
            self.assertTrue(any("no bbox" in w for w in ir["doc"]["warnings"]))

    def test_missing_layout_det_res(self):
        raw = make_raw_page(
            [make_block("text", [0, 0, 50, 20], "hello", block_order=0)],
            layout_present=False,
            page_index=0,
        )
        page = PageResult(index=0, raw=raw, width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="d" * 64)
        self.assertEqual(validate_ir(ir), [])
        self.assertIsNone(ir["blocks"][0]["confidence"])
        # no page image -> no crop for text anyway; page image null tolerated
        self.assertIsNone(ir["pages"][0]["image"])

    def test_layout_det_res_null_boxes(self):
        raw = make_raw_page([make_block("text", [0, 0, 50, 20], "hello", block_order=0)], [])
        raw["res"]["layout_det_res"] = {"boxes": None}
        page = PageResult(index=0, raw=raw, width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="e" * 64)
        self.assertIsNone(ir["blocks"][0]["confidence"])

    def test_block_order_null_uses_index(self):
        parsing = [
            make_block("text", [0, 0, 50, 20], "a", block_order=None),
            make_block("text", [50, 0, 100, 20], "b", block_order=None),
            make_block("text", [0, 20, 50, 40], "c", block_order=None),
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="f" * 64)
        self.assertEqual([b["order"] for b in ir["blocks"]], [0, 1, 2])

    def test_order_unique_and_monotonic_when_block_order_mixed_with_null(self):
        # PaddleOCR gives block_order only to ordered labels (1-based dense);
        # table/header/image get None and fall back to the array index.  The
        # fallback collides with a later block's block_order -> shift subsequent
        # orders so (page, order) stays unique and reading-order monotonic.
        parsing = [
            make_block("header_image", [0, 0, 50, 5], "", block_order=None),   # idx 0 -> 0
            make_block("text", [0, 10, 50, 20], "t1", block_order=1),          # -> 1
            make_block("text", [0, 20, 50, 30], "t2", block_order=2),          # -> 2
            make_block("table", [0, 30, 100, 60], "<table><tr><td>x</td></tr></table>", block_order=None),  # idx 3 -> 3
            make_block("text", [0, 60, 50, 70], "t3", block_order=3),          # 3 collides -> 4
            make_block("text", [0, 70, 50, 80], "t4", block_order=4),          # 4 collides -> 5
            make_block("number", [0, 90, 50, 100], "", block_order=None),      # idx 6 -> 6
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="f" * 64)
        orders = [b["order"] for b in ir["blocks"]]
        self.assertEqual(orders, [0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(len(set(orders)), len(orders))
        self.assertEqual(validate_ir(ir), [])

    def test_order_preserved_when_unique(self):
        parsing = [
            make_block("text", [0, 0, 50, 20], "a", block_order=5),
            make_block("text", [50, 0, 100, 20], "b", block_order=9),
            make_block("text", [0, 20, 50, 40], "c", block_order=12),
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="f" * 64)
        self.assertEqual([b["order"] for b in ir["blocks"]], [5, 9, 12])

    def test_block_order_kept_when_present(self):
        parsing = [
            make_block("text", [0, 0, 50, 20], "a", block_order=5),
            make_block("text", [50, 0, 100, 20], "b", block_order=3),
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="f" * 64)
        # Partial block_order values are kept; a non-monotonic value is bumped so
        # reading order (array order) and uniqueness still hold.
        self.assertEqual([b["order"] for b in ir["blocks"]], [5, 6])
        self.assertEqual([b["id"] for b in ir["blocks"]], ["p0-b0", "p0-b1"])

    def test_multi_page_postprocess_off_and_on(self):
        raw0 = make_raw_page(
            [make_block("text", [0, 0, 100, 20], "p0 text", block_order=0)], page_index=0
        )
        raw1 = make_raw_page(
            [make_block("text", [0, 0, 100, 20], "p1 text", block_order=0)], page_index=1
        )
        p0 = PageResult(index=0, raw=raw0, width=PAGE_W, height=PAGE_H, markdown_text="page zero")
        p1 = PageResult(index=1, raw=raw1, width=PAGE_W, height=PAGE_H, markdown_text="page one")

        ir_off = build_ir(
            [p0, p1], source_file="x.pdf", sha256="1" * 64, postprocess=None
        )
        self.assertIsNone(ir_off["doc"]["postprocess_markdown"])
        self.assertFalse(ir_off["doc"]["postprocess"]["applied"])
        self.assertEqual(ir_off["markdown"], "page zero\n\npage one\n")
        self.assertEqual(validate_ir(ir_off), [])

        ir_on = build_ir(
            [p0, p1],
            source_file="x.pdf",
            sha256="1" * 64,
            postprocess=PostprocessInfo(
                applied=True,
                markdown_text="# Merged\n\npage zero\n\npage one",
                merge_tables=True,
                relevel_titles=True,
            ),
        )
        self.assertEqual(ir_on["doc"]["postprocess_markdown"], "# Merged\n\npage zero\n\npage one\n")
        self.assertTrue(ir_on["doc"]["postprocess"]["applied"])
        self.assertTrue(ir_on["doc"]["postprocess"]["merge_tables"])
        self.assertTrue(ir_on["doc"]["postprocess"]["relevel_titles"])
        # single-page blocks untouched
        self.assertEqual(len(ir_on["blocks"]), 2)
        self.assertEqual(ir_on["blocks"][0]["text"], "p0 text")
        self.assertEqual(validate_ir(ir_on), [])

        with tempfile.TemporaryDirectory() as td:
            paths = write_outputs(ir_on, Path(td))
            self.assertTrue(paths["ir"].exists())
            self.assertTrue(Path(td, "markdown.md").exists())
            self.assertTrue(Path(td, "postprocess_markdown.md").exists())
            data = json.loads(Path(td, "ocr_ir.json").read_text(encoding="utf-8"))
            self.assertEqual(data["doc"]["postprocess_markdown"], ir_on["doc"]["postprocess_markdown"])

    def test_single_page_markdown_fallback(self):
        raw = make_raw_page(
            [
                make_block("doc_title", [0, 0, 100, 20], "标题", block_order=0),
                make_block("paragraph_title", [0, 20, 100, 30], "小节", block_order=1),
                make_block("text", [0, 30, 100, 50], "正文", block_order=2),
                make_block("table", [0, 50, 100, 80], "<table><tr><td>1</td></tr></table>", block_order=3),
            ]
        )
        page = PageResult(index=0, raw=raw, width=PAGE_W, height=PAGE_H)
        ir = build_ir([page], source_file="x.pdf", sha256="2" * 64)
        md = ir["markdown"]
        self.assertIn("# 标题", md)
        self.assertIn("## 小节", md)
        self.assertIn("正文", md)
        self.assertIn("<table><tr><td>1</td></tr></table>", md)

    def test_bare_result_without_res_wrapper(self):
        raw = {"parsing_res_list": [make_block("text", [0, 0, 10, 10], "x")], "layout_det_res": {"boxes": []}}
        self.assertEqual(unwrap_result(raw), raw)
        wrapped = {"res": raw}
        self.assertEqual(unwrap_result(wrapped), raw)

    def test_postprocess_merged_table_flags(self):
        parsing0 = [
            make_block("table", [0, 0, 100, 40], "<table><tr><td>head</td></tr></table>"),
        ]
        parsing1 = [
            make_block("table", [0, 0, 100, 40], "<table><tr><td>cont</td></tr></table>"),
        ]
        p0 = PageResult(index=0, raw=make_raw_page(parsing0, page_index=0), width=PAGE_W, height=PAGE_H)
        p1 = PageResult(index=1, raw=make_raw_page(parsing1, page_index=1), width=PAGE_W, height=PAGE_H)
        ir = build_ir(
            [p0, p1],
            source_file="x.pdf",
            sha256="4" * 64,
            postprocess=PostprocessInfo(
                applied=True,
                markdown_text="merged md",
                merged_tables=[
                    {"page": 0, "bbox": [0, 0, 100, 40], "merged_across_pages": True, "continued_from": None},
                    {"page": 1, "bbox": [0, 0, 100, 40], "merged_across_pages": True, "continued_from": "p0-b0"},
                ],
            ),
        )
        self.assertEqual(validate_ir(ir), [])
        t0, t1 = ir["tables"]
        self.assertTrue(t0["merged_across_pages"])
        self.assertIsNone(t0["continued_from"])
        self.assertTrue(t1["merged_across_pages"])
        self.assertEqual(t1["continued_from"], "p0-b0")
        # single-page blocks unchanged
        self.assertEqual(ir["blocks"][1]["html"], "<table><tr><td>cont</td></tr></table>")
        self.assertEqual(ir["blocks"][1]["text"], "<table><tr><td>cont</td></tr></table>")

    def test_multi_page_ids_and_table_numbering(self):
        parsing0 = [
            make_block("table", [0, 0, 100, 40], "<table><tr><td>a</td></tr></table>"),
            make_block("table", [0, 40, 100, 80], "<table><tr><td>b</td><td>c</td></tr></table>"),
        ]
        parsing1 = [
            make_block("table", [0, 0, 100, 40], "<table><tr><td>d</td></tr></table>"),
        ]
        p0 = PageResult(index=0, raw=make_raw_page(parsing0, page_index=0), width=PAGE_W, height=PAGE_H)
        p1 = PageResult(index=1, raw=make_raw_page(parsing1, page_index=1), width=PAGE_W, height=PAGE_H)
        ir = build_ir([p1, p0], source_file="x.pdf", sha256="3" * 64)  # unsorted input
        self.assertEqual([p["index"] for p in ir["pages"]], [0, 1])
        self.assertEqual([t["id"] for t in ir["tables"]], ["p0-t0", "p0-t1", "p1-t0"])
        self.assertEqual([b["id"] for b in ir["blocks"]], ["p0-b0", "p0-b1", "p1-b0"])
        self.assertEqual([b["page"] for b in ir["blocks"]], [0, 0, 1])
        self.assertEqual(validate_ir(ir), [])


    def test_block_polygon_from_quad(self):
        parsing = [
            dict(
                make_block("text", [10, 10, 110, 40], "hello", block_order=0),
                block_quad=[[10, 10], [109, 11], [111, 39], [9, 40]],
            ),
            make_block("text", [0, 50, 50, 80], "no quad", block_order=1),
            dict(
                make_block("text", [0, 80, 50, 95], "degenerate", block_order=2),
                block_quad=[[0, 80], [10, 80], [20, 80]],
            ),
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=200, height=100)
        ir = build_ir([page], source_file="x.pdf", sha256="5" * 64)
        self.assertEqual(validate_ir(ir), [])
        b = ir["blocks"]
        self.assertEqual(
            b[0]["polygon"],
            [[0.05, 0.1], [0.545, 0.11], [0.555, 0.39], [0.045, 0.4]],
        )
        self.assertEqual(b[0]["bbox"], [0.05, 0.1, 0.55, 0.4])  # bbox stays the rectangle
        self.assertIsNone(b[1]["polygon"])
        self.assertIsNone(b[2]["polygon"])  # collinear -> null

    def test_polygons_disabled(self):
        parsing = [
            dict(
                make_block("text", [10, 10, 110, 40], "hello", block_order=0),
                block_quad=[[10, 10], [110, 10], [110, 40], [10, 40]],
            )
        ]
        page = PageResult(index=0, raw=make_raw_page(parsing), width=200, height=100)
        ir = build_ir([page], source_file="x.pdf", sha256="5" * 64, polygons=False)
        self.assertIsNone(ir["blocks"][0]["polygon"])
        self.assertFalse(ir["capabilities"]["polygon"])
        self.assertEqual(validate_ir(ir), [])

    def _table_raw(self):
        parsing = [
            make_block("table", [0, 0, 100, 80], "<table><tr><td>vl-only</td></tr></table>", block_order=0),
        ]
        return make_raw_page(parsing, [make_layout_box("table", [0, 0, 100, 80], 0.9)], page_index=0)

    def _table_record(self):
        return {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0, 100, 80],
            "error": None,
            "table_res": {
                "cell_box_list": [[0, 0, 100, 40], [0, 40, 50, 80], [50, 40, 100, 80]],
                "pred_html": "<table><tr><td>T</td></tr></table>",
                "table_ocr_pred": {
                    "rec_boxes": [[5, 5, 50, 20], [5, 45, 40, 60], [55, 45, 90, 60]],
                    "rec_texts": ["T", "a", "b"],
                },
            },
        }

    def test_table_cells_from_record_and_html_consistency(self):
        page = PageResult(index=0, raw=self._table_raw(), width=200, height=100)
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="6" * 64,
            table_records={"p0-t0": self._table_record()},
        )
        self.assertEqual(validate_ir(ir), [])
        self.assertTrue(ir["capabilities"]["cell_bbox"])
        self.assertTrue(ir["capabilities"]["polygon"])
        t = ir["tables"][0]
        self.assertEqual((t["n_row"], t["n_col"]), (2, 2))
        self.assertEqual(t["cells_source"], "table_recognition_v2")
        # 1.8 HTML kept separately
        self.assertEqual(t["html_vl18"], "<table><tr><td>vl-only</td></tr></table>")
        self.assertIn("<table>", t["html"])
        self.assertNotEqual(t["html"], t["html_vl18"])
        cells = ir["table_cells"]
        self.assertEqual(len(cells), 3)
        self.assertEqual(
            [(c["id"], c["row"], c["col"], c["row_span"], c["col_span"], c["text"]) for c in cells],
            [
                ("p0-t0-r0c0", 0, 0, 1, 2, "T"),
                ("p0-t0-r1c0", 1, 0, 1, 1, "a"),
                ("p0-t0-r1c1", 1, 1, 1, 1, "b"),
            ],
        )
        for c in cells:
            self.assertEqual(c["table_id"], "p0-t0")
            self.assertEqual(c["page"], 0)
            self.assertEqual(len(c["polygon"]), 4)
            self.assertEqual(c["html"], c["text"])
        # r1c0 box [0,40,50,80] on 200x100 -> [0,0.4,0.25,0.8]
        self.assertEqual(cells[1]["bbox"], [0.0, 0.4, 0.25, 0.8])
        self.assertEqual(
            cells[1]["polygon"], [[0.0, 0.4], [0.25, 0.4], [0.25, 0.8], [0.0, 0.8]]
        )
        # doc stats
        self.assertEqual(
            ir["doc"]["cells"],
            {"enabled": True, "polygons_enabled": True, "tables_total": 1, "tables_with_cells": 1, "cell_count": 3},
        )
        # no rotation metadata recorded -> default extension fields
        self.assertEqual(t["rotation_deg"], 0.0)
        self.assertIsNone(t["rotation_source"])

    def test_table_rotation_metadata(self):
        # Crop is 100x80, rotated 270 CCW -> upright 80x100; upright has 1 row x 2 cols.
        parsing = [
            make_block("table", [0, 0, 100, 80], "<table><tr><td>vl-only</td></tr></table>", block_order=0),
        ]
        raw = make_raw_page(parsing, [make_layout_box("table", [0, 0, 100, 80], 0.9)], page_index=0)
        page = PageResult(index=0, raw=raw, width=200, height=100)
        step = {
            "angle_ccw": 270.0,
            "from_size": [100, 80],
            "to_size": [80, 100],
            "reason": "orientation_classifier",
        }
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0],
            "error": None,
            "rotation": {
                "angle_ccw": 270.0,
                "source": "orientation_classifier",
                "steps": [step],
                "crop_size": [100, 80],
                "upright_size": [80, 100],
            },
            "table_res": {
                "cell_box_list": [[0, 0, 40, 100], [40, 0, 80, 100]],
                "pred_html": "",
                "table_ocr_pred": {
                    "rec_boxes": [[5, 5, 35, 40], [45, 5, 75, 40]],
                    "rec_texts": ["L", "R"],
                },
            },
        }
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="a" * 64,
            table_records={"p0-t0": rec},
        )
        self.assertEqual(validate_ir(ir), [])
        t = ir["tables"][0]
        self.assertEqual(t["rotation_deg"], 270.0)
        self.assertEqual(t["rotation_source"], "orientation_classifier")
        # grid row/col follow the upright reading orientation (1 row x 2 cols)
        self.assertEqual((t["n_row"], t["n_col"]), (1, 2))
        cells = ir["table_cells"]
        self.assertEqual([c["id"] for c in cells], ["p0-t0-r0c0", "p0-t0-r0c1"])
        self.assertEqual([c["text"] for c in cells], ["L", "R"])
        # upright cell [0,0,40,100] maps to crop [0,40,100,80] -> page norm [0,0.4,0.5,0.8]
        self.assertEqual(cells[0]["bbox"], [0.0, 0.4, 0.5, 0.8])
        # upright cell [40,0,80,100] maps to crop [0,0,100,40] -> page norm [0,0,0.5,0.4]
        self.assertEqual(cells[1]["bbox"], [0.0, 0.0, 0.5, 0.4])
        for c in cells:
            self.assertEqual(len(c["polygon"]), 4)
            xs = [p[0] for p in c["polygon"]]
            ys = [p[1] for p in c["polygon"]]
            self.assertEqual(c["bbox"], [min(xs), min(ys), max(xs), max(ys)])

    def test_cells_disabled_falls_back_to_vl18_html(self):
        page = PageResult(index=0, raw=self._table_raw(), width=200, height=100)
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="7" * 64,
            table_records={"p0-t0": self._table_record()},
            cells=False,
        )
        self.assertEqual(validate_ir(ir), [])
        self.assertEqual(ir["table_cells"], [])
        self.assertFalse(ir["capabilities"]["cell_bbox"])
        t = ir["tables"][0]
        self.assertEqual(t["html"], t["html_vl18"])
        self.assertEqual((t["n_row"], t["n_col"]), (1, 1))
        self.assertIsNone(t["cells_source"])

    def test_cells_polygons_disabled_nulls_cell_polygons(self):
        page = PageResult(index=0, raw=self._table_raw(), width=200, height=100)
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="8" * 64,
            table_records={"p0-t0": self._table_record()},
            polygons=False,
        )
        self.assertEqual(validate_ir(ir), [])
        self.assertFalse(ir["capabilities"]["polygon"])
        self.assertEqual(len(ir["table_cells"]), 3)
        for c in ir["table_cells"]:
            self.assertIsNone(c["polygon"])
            self.assertIsNotNone(c["bbox"])

    def test_failed_table_record_falls_back(self):
        page = PageResult(index=0, raw=self._table_raw(), width=200, height=100)
        ir = build_ir(
            [page],
            source_file="x.pdf",
            sha256="9" * 64,
            table_records={"p0-t0": {"error": "boom", "table_res": None}},
        )
        self.assertEqual(validate_ir(ir), [])
        self.assertEqual(ir["table_cells"], [])
        self.assertEqual(ir["tables"][0]["html"], ir["tables"][0]["html_vl18"])
        self.assertTrue(any("table recognition failed" in w for w in ir["doc"]["warnings"]))


if __name__ == "__main__":
    unittest.main()
