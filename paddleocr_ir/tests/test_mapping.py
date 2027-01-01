import unittest

from paddleocr_ir.mapping import (
    COMMON_TYPES,
    default_capabilities,
    is_crop_block,
    normalize_label,
)


class TestLabelMapping(unittest.TestCase):
    def test_contract_examples(self):
        cases = {
            "doc_title": ("doc_title", None),
            "paragraph_title": ("paragraph_title", None),
            "text": ("text", None),
            "vertical_text": ("text", "vertical_text"),
            "table": ("table", None),
            "image": ("image", None),
            "figure_title": ("table_caption", "figure_title"),
            "footnote": ("table_footnote", "footnote"),
            "vision_footnote": ("table_footnote", "vision_footnote"),
            "header": ("header", None),
            "header_image": ("header", "header_image"),
            "footer": ("footer", None),
            "footer_image": ("footer", "footer_image"),
            "page_number": ("page_number", None),
            "number": ("page_number", "number"),
            "formula": ("formula", None),
            "display_formula": ("formula", "display_formula"),
            "inline_formula": ("formula", "inline_formula"),
            "seal": ("seal", None),
            "chart": ("chart", None),
            "list": ("list", None),
        }
        for label, expected in cases.items():
            with self.subTest(label=label):
                t, sub = normalize_label(label)
                self.assertEqual((t, sub), expected)
                self.assertIn(t, COMMON_TYPES)

    def test_ppdoclayoutv4_labels(self):
        # Labels seen in PP-DocLayoutV4 config: abstract/algorithm/aside_text/
        # content/reference/reference_content/formula_number -> text/formula.
        for label in ("abstract", "algorithm", "aside_text", "content", "reference", "reference_content"):
            self.assertEqual(normalize_label(label)[0], "text", label)
        self.assertEqual(normalize_label("formula_number")[0], "formula")

    def test_unknown_and_empty_fall_back_to_other(self):
        self.assertEqual(normalize_label("some_new_label"), ("other", "some_new_label"))
        self.assertEqual(normalize_label(""), ("other", None))
        self.assertEqual(normalize_label(None), ("other", None))
        self.assertEqual(normalize_label("  TEXT "), ("text", None))

    def test_all_types_in_contract_vocabulary(self):
        self.assertEqual(
            set(COMMON_TYPES),
            {
                "text",
                "doc_title",
                "paragraph_title",
                "header",
                "footer",
                "page_number",
                "list",
                "image",
                "seal",
                "chart",
                "table",
                "table_caption",
                "table_footnote",
                "formula",
                "other",
            },
        )

    def test_crop_block_detection(self):
        self.assertTrue(is_crop_block("image", "image"))
        self.assertTrue(is_crop_block("chart", "chart"))
        self.assertTrue(is_crop_block("seal", "seal"))
        self.assertTrue(is_crop_block("header", "header_image"))
        self.assertTrue(is_crop_block("footer", "footer_image"))
        self.assertFalse(is_crop_block("text", "text"))
        self.assertFalse(is_crop_block("table", "table"))

    def test_capability_matrix(self):
        caps = default_capabilities()
        self.assertEqual(
            caps,
            {
                "block_bbox": True,
                "cell_bbox": True,
                "reading_order": True,
                "html_tables": True,
                "confidence": "layout_only",
                "polygon": True,
                "block_polygon": True,
                "page_image": True,
                "image_crops": True,
                "multi_page_postprocess": ["merge_tables", "relevel_titles"],
                "chart_seal_default_image": True,
                "region_status": False,
                "region_score": "none",
                "streaming": False,
                "kie": False,
                "rotation_auto": False,
                "native_text_layer": False,
                "language": [],
                "chart_to_table": False,
                "seal": False,
                "formula": False,
            },
        )
        self.assertIsInstance(caps["block_bbox"], bool)
        self.assertIsInstance(caps["multi_page_postprocess"], list)


if __name__ == "__main__":
    unittest.main()
