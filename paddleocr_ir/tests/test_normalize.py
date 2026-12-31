import unittest

from paddleocr_ir.normalize import (
    containment,
    iou,
    match_layout_scores,
    normalize_bbox,
    to_int_bbox,
)


class TestBBoxNormalize(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(normalize_bbox([0, 0, 100, 50], 200, 100), [0.0, 0.0, 0.5, 0.5])
        self.assertEqual(
            normalize_bbox([20, 10, 120, 60], 200, 100), [0.1, 0.1, 0.6, 0.6]
        )

    def test_clamped_to_unit_range(self):
        self.assertEqual(normalize_bbox([-10, -5, 250, 150], 200, 100), [0.0, 0.0, 1.0, 1.0])

    def test_invalid_inputs_return_none(self):
        self.assertIsNone(normalize_bbox(None, 200, 100))
        self.assertIsNone(normalize_bbox([1, 2, 3], 200, 100))
        self.assertIsNone(normalize_bbox([1, 2, 3, 4], 0, 100))
        self.assertIsNone(normalize_bbox([1, 2, 3, 4], 200, -1))
        self.assertIsNone(normalize_bbox([1, 2, 3, 4], None, None))

    def test_to_int_bbox(self):
        self.assertEqual(to_int_bbox([1.2, 2.6, 10.5, 20.4]), [1, 3, 10, 20])
        self.assertEqual(to_int_bbox([10, 20, 5, 6]), [5, 6, 10, 20])  # reordered
        self.assertIsNone(to_int_bbox(None))
        self.assertIsNone(to_int_bbox([1, 2, 3]))
        self.assertIsNone(to_int_bbox(["a", 2, 3, 4]))


class TestIoUAndMatching(unittest.TestCase):
    def test_iou(self):
        self.assertAlmostEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [10, 0, 20, 10]), 0.0)
        self.assertAlmostEqual(iou([0, 0, 10, 10], [5, 0, 15, 10]), 5.0 / 15.0)

    def test_match_by_iou_prefers_same_label(self):
        block_bboxes = [[0, 0, 100, 50], [0, 60, 100, 100]]
        labels = ["text", "table"]
        layout = [
            {"label": "table", "score": 0.91, "coordinate": [0, 60, 100, 100]},
            {"label": "text", "score": 0.88, "coordinate": [0, 0, 100, 50]},
        ]
        self.assertEqual(match_layout_scores(block_bboxes, labels, layout), [0.88, 0.91])

    def test_unmatched_block_gets_none(self):
        block_bboxes = [[0, 0, 10, 10], [80, 80, 100, 100]]
        labels = ["text", "text"]
        layout = [{"label": "text", "score": 0.9, "coordinate": [0, 0, 10, 10]}]
        self.assertEqual(match_layout_scores(block_bboxes, labels, layout), [0.9, None])

    def test_missing_layout_returns_all_none(self):
        self.assertEqual(match_layout_scores([[0, 0, 10, 10]], ["text"], []), [None])
        self.assertEqual(match_layout_scores([None], [None], []), [None])

    def test_one_to_one_assignment(self):
        # Two blocks overlapping the same layout box: only one may claim it.
        block_bboxes = [[0, 0, 100, 100], [0, 0, 100, 100]]
        labels = ["text", "text"]
        layout = [{"label": "text", "score": 0.77, "coordinate": [0, 0, 100, 100]}]
        scores = match_layout_scores(block_bboxes, labels, layout)
        self.assertEqual(sorted(s for s in scores if s is not None), [0.77])
        self.assertEqual(scores.count(None), 1)

    def test_merged_block_matches_contained_layout_box(self):
        # PaddleOCR merges several layout regions into one big block: IoU with
        # each layout box is small but containment is ~1.
        block_bboxes = [[0, 0, 100, 200]]
        labels = ["table"]
        layout = [
            {"label": "table", "score": 0.41, "coordinate": [0, 0, 100, 80]},
            {"label": "table", "score": 0.35, "coordinate": [0, 80, 100, 150]},
            {"label": "text", "score": 0.99, "coordinate": [0, 150, 100, 200]},
        ]
        # Same-label contained boxes win; the largest contained table box
        # (0.41, area 8000) has the larger IoU.
        self.assertEqual(match_layout_scores(block_bboxes, labels, layout), [0.41])
        self.assertAlmostEqual(containment([0, 0, 100, 200], [0, 0, 100, 80]), 1.0)

    def test_unrelated_small_box_does_not_match(self):
        block_bboxes = [[0, 0, 100, 50]]
        labels = ["text"]
        layout = [{"label": "text", "score": 0.9, "coordinate": [200, 200, 220, 220]}]
        self.assertEqual(match_layout_scores(block_bboxes, labels, layout), [None])


if __name__ == "__main__":
    unittest.main()
