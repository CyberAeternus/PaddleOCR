import math
import unittest

from paddleocr_ir.cells import (
    choose_best_rotation,
    inverse_rotate_point,
    map_box_to_original,
    map_point_to_original,
    map_table_res_to_original,
    normalize_angle,
    skew_angle_from_quad,
    text_quality,
)


def _forward_rotate(x, y, from_size, to_size, angle_ccw):
    """Forward (source -> rotated) mapping of PIL Image.rotate(angle, expand=True)."""
    W, H = float(from_size[0]), float(from_size[1])
    W2, H2 = float(to_size[0]), float(to_size[1])
    th = math.radians(angle_ccw)
    c, s = math.cos(th), math.sin(th)
    return (
        c * (x - W / 2.0) + s * (y - H / 2.0) + W2 / 2.0,
        -s * (x - W / 2.0) + c * (y - H / 2.0) + H2 / 2.0,
    )


def _tilt_quad(quad, angle_ccw):
    """Apply the PIL-equivalent rotation about the quad centroid to its points."""
    cx = sum(p[0] for p in quad) / len(quad)
    cy = sum(p[1] for p in quad) / len(quad)
    th = math.radians(angle_ccw)
    c, s = math.cos(th), math.sin(th)
    out = []
    for x, y in quad:
        dx, dy = x - cx, y - cy
        out.append([c * dx + s * dy + cx, -s * dx + c * dy + cy])
    return out


class TestAngleHelpers(unittest.TestCase):
    def test_normalize_angle(self):
        self.assertEqual(normalize_angle(0), 0.0)
        self.assertEqual(normalize_angle(270), 270.0)
        self.assertEqual(normalize_angle(-90), 270.0)
        self.assertEqual(normalize_angle(360), 0.0)
        self.assertEqual(normalize_angle(-0.0000001), 0.0)
        self.assertEqual(normalize_angle(450), 90.0)


class TestSkewFromQuad(unittest.TestCase):
    def test_axis_aligned_tall_quad_returns_zero(self):
        # Real p2-t0 quad from 发票1 (tall narrow, axis-aligned strip)
        quad = [
            [520.0782, 281.3441],
            [734.5416, 279.6910],
            [735.5779, 2162.5745],
            [520.9634, 2163.8003],
        ]
        skew = skew_angle_from_quad(quad)
        self.assertIsNotNone(skew)
        self.assertLess(abs(skew), 0.5)  # effectively axis-aligned

    def test_real_slightly_tilted_quad(self):
        # p0-t0 quad from 发票1 is a hair tilted (~ -0.2 deg)
        quad = [
            [219.9, 1216.4],
            [1538.0, 1216.9],
            [1539.2, 1857.0],
            [219.4, 1856.8],
        ]
        skew = skew_angle_from_quad(quad)
        self.assertIsNotNone(skew)
        self.assertLess(abs(skew), 1.0)

    def test_tilted_rectangle_returns_correction_angle(self):
        rect = [[0, 0], [100, 0], [100, 50], [0, 50]]
        for applied in (10.0, -7.0, 25.0, -30.0):
            tilted = _tilt_quad(rect, applied)
            skew = skew_angle_from_quad(tilted)
            # skew is the PIL-CCW rotation that undoes the applied rotation
            self.assertAlmostEqual(skew, -applied, delta=0.5)

    def test_quad_rotation_by_90_is_still_axis_aligned(self):
        # A rectangle rotated by exactly 90 deg has axis-aligned edges -> 0 skew;
        # the 90/180/270 orientation must come from the orientation classifier.
        rot90 = [[100, 0], [100, 50], [0, 50], [0, 0]]
        self.assertAlmostEqual(skew_angle_from_quad(rot90), 0.0, delta=0.5)

    def test_invalid_quads_return_none(self):
        self.assertIsNone(skew_angle_from_quad(None))
        self.assertIsNone(skew_angle_from_quad([]))
        self.assertIsNone(skew_angle_from_quad([[0, 0], [10, 0]]))
        self.assertIsNone(skew_angle_from_quad([[0, 0], [10, "x"], [10, 10], [0, 10]]))
        self.assertIsNone(skew_angle_from_quad([[5, 5], [5, 5], [5, 5], [5, 5]]))


class TestInverseMapping(unittest.TestCase):
    def test_inverse_rotate_point_roundtrip(self):
        for from_size, to_size, angle in (
            ((232, 1900), (1900, 232), 270.0),
            ((232, 1900), (1900, 232), 90.0),
            ((200, 100), (200, 100), 180.0),
            ((200, 100), (200, 100), 0.0),
            ((200, 100), (130, 137), 12.5),
            ((200, 100), (160, 180), -37.0),
        ):
            for x, y in ((0, 0), (from_size[0], from_size[1]), (17.5, 63.2)):
                xp, yp = _forward_rotate(x, y, from_size, to_size, angle)
                bx, by = inverse_rotate_point(xp, yp, from_size, to_size, angle)
                self.assertAlmostEqual(bx, x, places=6)
                self.assertAlmostEqual(by, y, places=6)

    def test_map_box_90_180_270(self):
        def assert_box(got, exp):
            for g, e in zip(got, exp):
                self.assertAlmostEqual(g, e, places=6)

        # 90 CCW: from (200,100) -> (100,200)
        step90 = {"angle_ccw": 90.0, "from_size": [200, 100], "to_size": [100, 200]}
        assert_box(map_box_to_original([10, 20, 30, 40], [step90])[0], [160.0, 10.0, 180.0, 30.0])
        # 180: from (200,100) -> (200,100)
        step180 = {"angle_ccw": 180.0, "from_size": [200, 100], "to_size": [200, 100]}
        assert_box(map_box_to_original([10, 20, 30, 40], [step180])[0], [170.0, 60.0, 190.0, 80.0])
        # 270 CCW (= 90 CW): from (200,100) -> (100,200)
        step270 = {"angle_ccw": 270.0, "from_size": [200, 100], "to_size": [100, 200]}
        assert_box(map_box_to_original([10, 20, 30, 40], [step270])[0], [20.0, 70.0, 40.0, 90.0])

    def test_map_real_p2_cell_back_to_page(self):
        # Real 发票1 p2-t0 cell r0c0 ("发票号") detected in the 270-rotated crop:
        # crop is 232x1900 -> rotated 1900x232; cell box in rotated px:
        # [4.7, 13.9, 224.1, 102.4]
        step = {"angle_ccw": 270.0, "from_size": [232, 1900], "to_size": [1900, 232]}
        aabb, corners = map_box_to_original([4.7, 13.9, 224.1, 102.4], [step])
        # expected crop-pixel box: x=[13.9, 102.4], y=[1900-224.1, 1900-4.7]
        for got, exp in zip(aabb, [13.9, 1675.9, 102.4, 1895.3]):
            self.assertAlmostEqual(got, exp, delta=0.05)
        # corners stay axis-aligned for 90-degree multiples
        self.assertEqual(len(corners), 4)
        xs = sorted({round(p[0], 3) for p in corners})
        ys = sorted({round(p[1], 3) for p in corners})
        self.assertEqual(len(xs), 2)
        self.assertEqual(len(ys), 2)
        # + crop offset (512, 272) -> page coords inside block bbox [520,280,736,2164]
        page = [aabb[0] + 512, aabb[1] + 272, aabb[2] + 512, aabb[3] + 272]
        self.assertGreaterEqual(page[0], 520 - 12)
        self.assertGreaterEqual(page[1], 280 - 12)
        self.assertLessEqual(page[2], 736 + 12)
        self.assertLessEqual(page[3], 2164 + 12)

    def test_map_box_two_steps_roundtrip(self):
        # skew (10 deg) then 90 deg: forward-compose then inverse-map corners
        from_size = (200, 100)
        W2, H2 = 214, 137  # rotated-by-10 size (approx, exactness not required)
        step1 = {"angle_ccw": 10.0, "from_size": list(from_size), "to_size": [W2, H2]}
        step2 = {"angle_ccw": 90.0, "from_size": [W2, H2], "to_size": [H2, W2]}
        x, y = 40.0, 30.0
        xp, yp = _forward_rotate(x, y, from_size, [W2, H2], 10.0)
        xpp, ypp = _forward_rotate(xp, yp, [W2, H2], [H2, W2], 90.0)
        bx, by = map_point_to_original(xpp, ypp, [step1, step2])
        self.assertAlmostEqual(bx, x, places=6)
        self.assertAlmostEqual(by, y, places=6)

    def test_map_box_arbitrary_angle_gives_rotated_corners(self):
        step = {"angle_ccw": 20.0, "from_size": [200, 100], "to_size": [150, 140]}
        aabb, corners = map_box_to_original([30, 40, 80, 70], [step])
        # corners are a rotated quad (not axis-aligned)
        xs = sorted({round(p[0], 3) for p in corners})
        self.assertGreater(len(xs), 2)
        self.assertEqual(aabb[0], min(p[0] for p in corners))
        self.assertEqual(aabb[2], max(p[0] for p in corners))


class TestMapTableRes(unittest.TestCase):
    def test_empty_steps_keeps_coordinates(self):
        tr = {
            "cell_box_list": [[1, 2, 3, 4]],
            "pred_html": "<table></table>",
            "table_ocr_pred": {"rec_boxes": [[5, 6, 7, 8]], "rec_texts": ["a"], "rec_polys": [[[5, 6], [7, 6], [7, 8], [5, 8]]]},
        }
        out = map_table_res_to_original(tr, [])
        self.assertEqual(out["cell_box_list"], [[1, 2, 3, 4]])
        self.assertEqual(out["table_ocr_pred"]["rec_boxes"], [[5, 6, 7, 8]])
        self.assertEqual(out["table_ocr_pred"]["rec_texts"], ["a"])
        self.assertEqual(out["table_ocr_pred"]["rec_polys"], [[[5, 6], [7, 6], [7, 8], [5, 8]]])

    def test_rotated_res_maps_boxes_and_polys(self):
        step = {"angle_ccw": 270.0, "from_size": [232, 1900], "to_size": [1900, 232]}
        tr = {
            "cell_box_list": [[4.7, 13.9, 224.1, 102.4]],
            "pred_html": "<table></table>",
            "table_ocr_pred": {
                "rec_boxes": [[10.0, 20.0, 30.0, 40.0]],
                "rec_texts": ["发票号"],
                "rec_polys": [[[10.0, 20.0], [30.0, 20.0], [30.0, 40.0], [10.0, 40.0]]],
            },
        }
        out = map_table_res_to_original(tr, [step])
        self.assertAlmostEqual(out["cell_box_list"][0][0], 13.9, delta=0.05)
        self.assertAlmostEqual(out["cell_box_list"][0][1], 1675.9, delta=0.05)
        # rec box [10,20,30,40] -> crop x=[20,40], y=[1870,1890]
        self.assertAlmostEqual(out["table_ocr_pred"]["rec_boxes"][0][0], 20.0, delta=0.05)
        self.assertAlmostEqual(out["table_ocr_pred"]["rec_boxes"][0][1], 1870.0, delta=0.05)
        self.assertAlmostEqual(out["table_ocr_pred"]["rec_boxes"][0][2], 40.0, delta=0.05)
        self.assertAlmostEqual(out["table_ocr_pred"]["rec_boxes"][0][3], 1890.0, delta=0.05)
        poly = out["table_ocr_pred"]["rec_polys"][0]
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        self.assertAlmostEqual(min(xs), 20.0, delta=0.05)
        self.assertAlmostEqual(max(xs), 40.0, delta=0.05)
        self.assertAlmostEqual(min(ys), 1870.0, delta=0.05)
        self.assertAlmostEqual(max(ys), 1890.0, delta=0.05)
        self.assertEqual(out["table_ocr_pred"]["rec_texts"], ["发票号"])
        # original input is not mutated
        self.assertEqual(tr["cell_box_list"], [[4.7, 13.9, 224.1, 102.4]])


class TestQualityAndSelection(unittest.TestCase):
    def test_text_quality(self):
        good = {"table_ocr_pred": {"rec_texts": ["a", "b"], "rec_scores": [0.9, 0.9]}}
        self.assertAlmostEqual(text_quality(good), 0.9)
        garbled = {"table_ocr_pred": {"rec_texts": ["a", "b", ""], "rec_scores": [0.45, 0.45, 0.45]}}
        self.assertAlmostEqual(text_quality(garbled), 0.45 * (0.5 + 0.5 * 2 / 3))
        self.assertEqual(text_quality({"table_ocr_pred": {}}), 0.0)
        self.assertEqual(text_quality({"table_ocr_pred": {"rec_texts": [""], "rec_scores": [0.9]}}), 0.0)
        self.assertEqual(text_quality({}), 0.0)

    def test_choose_p2_rotated_table(self):
        # Quality from the real probe (invoice p2-t0): 0/90 garbled, 180/270 readable
        q = {0.0: 0.43, 90.0: 0.47, 180.0: 0.958, 270.0: 0.966}
        self.assertEqual(choose_best_rotation(q, preferred=270.0), 270.0)
        self.assertEqual(choose_best_rotation(q, preferred=None), 270.0)
        self.assertEqual(choose_best_rotation(q, preferred=180.0), 180.0)  # 0.966 < 0.958+0.15
        self.assertEqual(choose_best_rotation(q, preferred=0.0), 270.0)  # 0.966 > 0.43+0.15

    def test_choose_small_crop_keeps_upright(self):
        # waybill p0-t0 (1x1): OCR reads rotated text nearly as well -> margin keeps 0
        q = {0.0: 0.838, 90.0: 0.40, 180.0: 0.45, 270.0: 0.908}
        self.assertEqual(choose_best_rotation(q, preferred=0.0), 0.0)
        self.assertEqual(choose_best_rotation(q, preferred=None), 0.0)

    def test_choose_upright_table_stays(self):
        # invoice p0-t0: 0 is best, 270 is close
        q = {0.0: 0.977, 90.0: 0.436, 180.0: 0.45, 270.0: 0.927}
        self.assertEqual(choose_best_rotation(q, preferred=0.0), 0.0)
        self.assertEqual(choose_best_rotation(q, preferred=None), 0.0)

    def test_choose_without_zero_prefers_best(self):
        q = {90.0: 0.5, 180.0: 0.4, 270.0: 0.9}
        self.assertEqual(choose_best_rotation(q, preferred=None), 270.0)
        with self.assertRaises(ValueError):
            choose_best_rotation({})


class TestBuildRotatedTableCells(unittest.TestCase):
    def _table_res(self):
        return {
            "cell_box_list": [[0, 0, 40, 100], [40, 0, 80, 100]],
            "pred_html": "",
            "table_ocr_pred": {
                "rec_boxes": [[5, 5, 35, 40], [45, 5, 75, 40]],
                "rec_texts": ["L", "R"],
            },
        }

    def test_grid_built_upright_then_mapped_to_page(self):
        from paddleocr_ir.cells import build_rotated_table_cells

        # crop 100x80, rotated 270 CCW -> upright 80x100 (1 row x 2 cols)
        step = {"angle_ccw": 270.0, "from_size": [100, 80], "to_size": [80, 100]}
        res = build_rotated_table_cells(
            "p0-t0", 0, self._table_res(),
            steps=[step], crop_offset=(10, 20), page_width=200, page_height=100,
        )
        self.assertTrue(res["ok"], res["reason"])
        self.assertEqual((res["n_row"], res["n_col"]), (1, 2))
        cells = res["cells"]
        self.assertEqual([c["id"] for c in cells], ["p0-t0-r0c0", "p0-t0-r0c1"])
        self.assertEqual([c["text"] for c in cells], ["L", "R"])
        # upright [0,0,40,100] -> crop [0,40,100,80] + (10,20) -> page [10,60,110,100]
        self.assertEqual(cells[0]["bbox"], [0.05, 0.6, 0.55, 1.0])
        # upright [40,0,80,100] -> crop [0,0,100,40] + (10,20) -> page [10,20,110,60]
        self.assertEqual(cells[1]["bbox"], [0.05, 0.2, 0.55, 0.6])
        for c in cells:
            self.assertEqual(len(c["polygon"]), 4)
            xs = [p[0] for p in c["polygon"]]
            ys = [p[1] for p in c["polygon"]]
            self.assertEqual(c["bbox"], [min(xs), min(ys), max(xs), max(ys)])
        # HTML consistent with mapped cells
        from paddleocr_ir.tables import parse_table_grid

        grid = parse_table_grid(res["html"])
        self.assertEqual((grid["n_row"], grid["n_col"]), (1, 2))
        self.assertEqual([gc["inner_html"] for gc in grid["cells"]], ["L", "R"])

    def test_empty_steps_matches_build_table_cells(self):
        from paddleocr_ir.cells import build_rotated_table_cells, build_table_cells

        a = build_rotated_table_cells(
            "p0-t0", 0, self._table_res(), steps=[], crop_offset=(0, 0),
            page_width=200, page_height=100,
        )
        b = build_table_cells(
            "p0-t0", 0, self._table_res(), crop_offset=(0, 0),
            page_width=200, page_height=100,
        )
        self.assertEqual(a, b)

    def test_invalid_steps_reports_not_ok(self):
        from paddleocr_ir.cells import build_rotated_table_cells

        res = build_rotated_table_cells(
            "p0-t0", 0, self._table_res(),
            steps=[{"angle_ccw": 90.0, "from_size": [100, 80], "to_size": [0, 0]}],
            crop_offset=(0, 0), page_width=200, page_height=100,
        )
        self.assertFalse(res["ok"])
        self.assertEqual(res["cells"], [])


if __name__ == "__main__":
    unittest.main()
