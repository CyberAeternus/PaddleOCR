import unittest

from paddleocr_ir.cells import (
    build_table_cells,
    cluster_positions,
    polygon_from_quad,
    rect_polygon_from_bbox,
)
from paddleocr_ir.tables import parse_table_grid


class TestPolygons(unittest.TestCase):
    def test_quad_normalized_preserves_order(self):
        # Raw block_quad from PaddleOCR-VL is TL, TR, BR, BL (clockwise here).
        quad = [[100, 50], [300, 40], [310, 150], [90, 160]]
        poly = polygon_from_quad(quad, 1000, 500)
        self.assertEqual(len(poly), 4)
        self.assertEqual(
            poly,
            [[0.1, 0.1], [0.3, 0.08], [0.31, 0.3], [0.09, 0.32]],
        )

    def test_quad_point_order_not_reordered(self):
        # A rotated quad whose order is not sorted: output must keep it verbatim.
        quad = [[50, 100], [150, 50], [200, 150], [100, 200]]
        poly = polygon_from_quad(quad, 400, 400)
        self.assertEqual(
            poly,
            [[0.125, 0.25], [0.375, 0.125], [0.5, 0.375], [0.25, 0.5]],
        )

    def test_quad_clamped_to_unit_range(self):
        quad = [[-5, -5], [1005, 0], [1000, 500], [0, 510]]
        poly = polygon_from_quad(quad, 1000, 500)
        self.assertEqual(poly[0], [0.0, 0.0])
        self.assertEqual(poly[1], [1.0, 0.0])
        self.assertEqual(poly[3], [0.0, 1.0])

    def test_quad_invalid_returns_none(self):
        self.assertIsNone(polygon_from_quad(None, 100, 100))
        self.assertIsNone(polygon_from_quad([[0, 0], [10, 0]], 100, 100))  # 2 points
        self.assertIsNone(polygon_from_quad([[0, 0], [10, 0], [20, 0]], 100, 100))  # collinear
        self.assertIsNone(polygon_from_quad([[0, 0], [10, 0], [10, 10]], 0, 100))  # bad size
        self.assertIsNone(polygon_from_quad([[0, 0], [10, "x"], [10, 10]], 100, 100))
        self.assertIsNone(polygon_from_quad("bad", 100, 100))

    def test_rect_polygon_from_bbox(self):
        bbox = [0.1, 0.2, 0.5, 0.6]
        self.assertEqual(
            rect_polygon_from_bbox(bbox),
            [[0.1, 0.2], [0.5, 0.2], [0.5, 0.6], [0.1, 0.6]],
        )
        self.assertIsNone(rect_polygon_from_bbox([0.1, 0.1, 0.1, 0.5]))  # degenerate
        self.assertIsNone(rect_polygon_from_bbox(None))


class TestClusterPositions(unittest.TestCase):
    def test_clusters_within_tolerance(self):
        self.assertEqual(cluster_positions([0, 1, 2, 10, 11, 20], 2), [1.0, 10.5, 20.0])
        self.assertEqual(cluster_positions([], 5), [])
        # Same convention as PaddleX: sorted unique, merge consecutive <= tol
        self.assertEqual(cluster_positions([10, 10, 8], 2), [9.0])


class TestBuildTableCells(unittest.TestCase):
    PAGE_W, PAGE_H = 1000, 1000

    def _boxes(self):
        # 2 rows x 3 cols grid inside a crop at offset (100, 200)
        return [
            [0, 0, 100, 50], [100, 0, 200, 50], [200, 0, 300, 50],
            [0, 50, 100, 100], [100, 50, 200, 100], [200, 50, 300, 100],
        ]

    def _ocr(self):
        return {
            "rec_boxes": [
                [5, 5, 50, 20], [105, 5, 160, 20], [205, 5, 260, 20],
                [5, 55, 50, 70], [105, 55, 160, 70], [205, 55, 260, 70],
            ],
            "rec_texts": ["A", "B", "C", "1", "2", "3"],
        }

    def test_simple_grid_cells_html_consistent(self):
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": self._boxes(), "table_ocr_pred": self._ocr()},
            crop_offset=(100, 200), page_width=self.PAGE_W, page_height=self.PAGE_H,
        )
        self.assertTrue(res["ok"], res["reason"])
        self.assertEqual((res["n_row"], res["n_col"]), (2, 3))
        cells = res["cells"]
        self.assertEqual(len(cells), 6)
        self.assertEqual([c["id"] for c in cells], [
            "p0-t0-r0c0", "p0-t0-r0c1", "p0-t0-r0c2",
            "p0-t0-r1c0", "p0-t0-r1c1", "p0-t0-r1c2",
        ])
        self.assertEqual([c["text"] for c in cells], ["A", "B", "C", "1", "2", "3"])
        self.assertEqual([c["html"] for c in cells], ["A", "B", "C", "1", "2", "3"])
        for c in cells:
            self.assertEqual(len(c["polygon"]), 4)
            xs = [p[0] for p in c["polygon"]]
            ys = [p[1] for p in c["polygon"]]
            self.assertEqual(
                c["bbox"],
                [min(xs), min(ys), max(xs), max(ys)],
            )
        # first cell: page px [100,200,200,250] on 1000x1000
        self.assertEqual(cells[0]["bbox"], [0.1, 0.2, 0.2, 0.25])
        self.assertEqual(cells[0]["polygon"], [[0.1, 0.2], [0.2, 0.2], [0.2, 0.25], [0.1, 0.25]])
        self.assertEqual(cells[5]["bbox"], [0.3, 0.25, 0.4, 0.3])
        # HTML round-trip: parsed grid == cells grid
        grid = parse_table_grid(res["html"])
        self.assertEqual((grid["n_row"], grid["n_col"]), (2, 3))
        self.assertEqual(len(grid["cells"]), 6)
        for gc, c in zip(grid["cells"], cells):
            self.assertEqual(
                (gc["row"], gc["col"], gc["row_span"], gc["col_span"]),
                (c["row"], c["col"], c["row_span"], c["col_span"]),
            )
            self.assertEqual(gc["inner_html"], c["text"])

    def test_rowspan_colspan_cells(self):
        # 2 rows x 3 cols; cell (0,0) spans 2 rows; cell (0,1) spans 2 cols.
        boxes = [
            [0, 0, 100, 100],    # r0c0 rs2 cs1
            [100, 0, 300, 50],   # r0c1 cs2
            [100, 50, 200, 100], # r1c1
            [200, 50, 300, 100], # r1c2
        ]
        res = build_table_cells(
            "p1-t2", 1,
            {"cell_box_list": boxes, "table_ocr_pred": {"rec_boxes": [], "rec_texts": []}},
            crop_offset=(0, 0), page_width=300, page_height=100,
        )
        self.assertTrue(res["ok"], res["reason"])
        self.assertEqual((res["n_row"], res["n_col"]), (2, 3))
        spans = {(c["row"], c["col"]): (c["row_span"], c["col_span"]) for c in res["cells"]}
        self.assertEqual(spans[(0, 0)], (2, 1))
        self.assertEqual(spans[(0, 1)], (1, 2))
        self.assertEqual(spans[(1, 1)], (1, 1))
        self.assertEqual(spans[(1, 2)], (1, 1))
        grid = parse_table_grid(res["html"])
        self.assertEqual((grid["n_row"], grid["n_col"]), (2, 3))
        self.assertEqual(len(grid["cells"]), 4)
        for gc, c in zip(grid["cells"], res["cells"]):
            self.assertEqual(
                (gc["row"], gc["col"], gc["row_span"], gc["col_span"]),
                (c["row"], c["col"], c["row_span"], c["col_span"]),
            )
        self.assertIn('rowspan="2"', res["html"])
        self.assertIn('colspan="2"', res["html"])

    def test_overlapping_boxes_larger_wins(self):
        # A big container and an inner box start at the same slot.
        boxes = [
            [500, 500, 600, 600],  # inner (smaller) — listed first
            [0, 0, 100, 100],      # big container starting at another slot
            [0, 0, 50, 100],       # also at (0,0): smaller than the 100x100 one
        ]
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": boxes, "table_ocr_pred": {"rec_boxes": [], "rec_texts": []}},
            crop_offset=(0, 0), page_width=1000, page_height=1000,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["n_boxes"], 3)
        self.assertEqual(res["n_accepted"], 2)
        self.assertEqual(res["n_rejected"], 1)
        # The 100x100 container wins the (0,0) slot; the inner one is kept.
        by_bbox = sorted(tuple(c["bbox"]) for c in res["cells"])
        self.assertIn((0.0, 0.0, 0.1, 0.1), by_bbox)
        self.assertIn((0.5, 0.5, 0.6, 0.6), by_bbox)
        self.assertNotIn((0.0, 0.0, 0.05, 0.1), by_bbox)
        # ids unique
        ids = [c["id"] for c in res["cells"]]
        self.assertEqual(len(ids), len(set(ids)))

    def test_html_escaping_and_multi_text_per_cell(self):
        boxes = [[0, 0, 100, 100], [100, 0, 200, 100]]
        ocr = {
            "rec_boxes": [[5, 50, 50, 70], [5, 5, 50, 20], [105, 5, 150, 20]],
            "rec_texts": ["<b>B</b>", "A & C", "x"],
        }
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": boxes, "table_ocr_pred": ocr},
            crop_offset=(0, 0), page_width=200, page_height=100,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["cells"][0]["text"], "A & C <b>B</b>")
        self.assertEqual(res["cells"][0]["html"], "A &amp; C &lt;b&gt;B&lt;/b&gt;")
        grid = parse_table_grid(res["html"])
        self.assertEqual(grid["cells"][0]["inner_html"], "A & C <b>B</b>")

    def test_grid_compaction_drops_phantom_rows_cols(self):
        # A rejected overlapping box contributes an edge (x=250) that no
        # accepted cell uses -> the phantom column is compacted away.
        boxes = [
            [0, 0, 200, 100],     # big box: spans grid cols 0-1
            [150, 0, 250, 100],   # overlaps big box -> rejected (smaller)
        ]
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": boxes, "table_ocr_pred": {"rec_boxes": [], "rec_texts": []}},
            crop_offset=(0, 0), page_width=1000, page_height=1000,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["n_boxes"], 2)
        self.assertEqual(res["n_accepted"], 1)
        self.assertEqual(res["n_rejected"], 1)
        self.assertEqual((res["n_row"], res["n_col"]), (1, 2))
        grid = parse_table_grid(res["html"])
        self.assertEqual((grid["n_row"], grid["n_col"]), (1, 2))

    def test_no_boxes_not_ok(self):
        res = build_table_cells("p0-t0", 0, {"cell_box_list": []}, crop_offset=(0, 0), page_width=100, page_height=100)
        self.assertFalse(res["ok"])
        self.assertEqual(res["cells"], [])
        self.assertIsNone(res["html"])

    def test_missing_table_res_not_ok(self):
        res = build_table_cells("p0-t0", 0, {}, crop_offset=(0, 0), page_width=100, page_height=100)
        self.assertFalse(res["ok"])

    def test_degenerate_box_dropped(self):
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": [[0, 0, 0, 10], [0, 0, 100, 100]], "table_ocr_pred": {}},
            crop_offset=(0, 0), page_width=100, page_height=100,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["n_boxes"], 1)
        self.assertEqual(len(res["cells"]), 1)

    def test_n_row_n_col_match_cells_and_html(self):
        boxes = self._boxes()
        res = build_table_cells(
            "p0-t0", 0,
            {"cell_box_list": boxes, "table_ocr_pred": self._ocr()},
            crop_offset=(0, 0), page_width=300, page_height=100,
        )
        grid = parse_table_grid(res["html"])
        self.assertEqual(max(c["row"] + c["row_span"] for c in res["cells"]), res["n_row"])
        self.assertEqual(max(c["col"] + c["col_span"] for c in res["cells"]), res["n_col"])
        self.assertEqual((grid["n_row"], grid["n_col"]), (res["n_row"], res["n_col"]))


if __name__ == "__main__":
    unittest.main()
