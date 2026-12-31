import copy
import unittest

from paddleocr_ir.adapter import PageResult, build_ir
from paddleocr_ir.mapping import default_capabilities
from paddleocr_ir.schema import validate_ir
from paddleocr_ir.tests.helpers import make_block, make_raw_page


def _valid_ir():
    parsing = [
        make_block("text", [0, 0, 50, 20], "hello", block_order=0),
        make_block("table", [0, 20, 100, 60], "<table><tr><td>a</td><td>b</td></tr></table>", block_order=1),
    ]
    raw = make_raw_page(parsing, [], page_index=0)
    page = PageResult(index=0, raw=raw, width=100, height=100, image="pages/page_0.png")
    return build_ir([page], source_file="x.pdf", sha256="a" * 64)


class TestSchemaValidation(unittest.TestCase):
    def test_valid_document_passes(self):
        self.assertEqual(validate_ir(_valid_ir()), [])

    def test_missing_top_level_keys(self):
        ir = _valid_ir()
        for key in ("schema_version", "source", "backend", "capabilities", "pages", "blocks", "tables", "table_cells", "markdown", "doc"):
            mutated = copy.deepcopy(ir)
            del mutated[key]
            errs = validate_ir(mutated)
            self.assertTrue(any(key in e for e in errs), f"{key}: {errs}")

    def test_wrong_schema_id(self):
        ir = _valid_ir()
        ir["schema_version"] = "ocr-ir/2"
        self.assertTrue(any("schema_version" in e for e in validate_ir(ir)))

    def test_duplicate_page_order_rejected(self):
        ir = _valid_ir()
        ir["blocks"][1]["order"] = ir["blocks"][0]["order"]
        self.assertTrue(any("duplicate" in e for e in validate_ir(ir)))

    def test_source_sha256_required_hex(self):
        ir = _valid_ir()
        ir["source"]["sha256"] = "not-a-sha"
        self.assertTrue(any("sha256" in e for e in validate_ir(ir)))
        ir["source"]["sha256"] = "A" * 64
        self.assertTrue(any("sha256" in e for e in validate_ir(ir)))

    def test_backend_required_fields(self):
        ir = _valid_ir()
        for key in ("id", "profile", "engine", "version"):
            mutated = copy.deepcopy(ir)
            del mutated["backend"][key]
            self.assertTrue(any(key in e for e in validate_ir(mutated)), key)

    def test_capability_keys_and_types(self):
        ir = _valid_ir()
        for key in ("block_bbox", "cell_bbox", "reading_order", "html_tables", "confidence", "polygon", "page_image", "image_crops", "multi_page_postprocess", "chart_seal_default_image"):
            mutated = copy.deepcopy(ir)
            del mutated["capabilities"][key]
            self.assertTrue(any(key in e for e in validate_ir(mutated)), key)
        ir["capabilities"]["block_bbox"] = "yes"
        self.assertTrue(any("block_bbox" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["capabilities"]["confidence"] = "maybe"
        self.assertTrue(any("confidence" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["capabilities"]["multi_page_postprocess"] = "merge_tables"
        self.assertTrue(any("multi_page_postprocess" in e for e in validate_ir(ir)))

    def test_block_field_types(self):
        ir = _valid_ir()
        ir["blocks"][0]["type"] = "nonsense"
        self.assertTrue(any("type" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["bbox"] = [0.1, 0.2]
        self.assertTrue(any("bbox" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["bbox"] = [0.1, 0.2, 1.5, 0.4]
        self.assertTrue(any("bbox" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["source_bbox_px"] = [0.5, 1, 2, 3]
        self.assertTrue(any("source_bbox_px" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["polygon"] = [[0, 0], [1, 0], [1, 1]]
        self.assertEqual(validate_ir(ir), [])
        ir = _valid_ir()
        ir["blocks"][0]["polygon"] = [[0, 0], [0.5, 0.5]]  # < 3 points
        self.assertTrue(any("polygon" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["polygon"] = [[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]]  # collinear
        self.assertTrue(any("polygon" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["polygon"] = [[0, 0], [1.2, 0], [1, 1]]  # out of range
        self.assertTrue(any("polygon" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["capabilities"]["polygon"] = False
        ir["blocks"][0]["polygon"] = [[0, 0], [1, 0], [1, 1]]
        self.assertTrue(any("polygon" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["order"] = None
        self.assertTrue(any("order" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["confidence"] = 1.5
        self.assertTrue(any("confidence" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["blocks"][0]["id"] = "b0"
        self.assertTrue(any("id" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        del ir["blocks"][0]["sub_type"]
        self.assertTrue(any("sub_type" in e for e in validate_ir(ir)))

    def test_table_consistency(self):
        ir = _valid_ir()
        del ir["tables"][0]["n_row"]
        self.assertTrue(any("n_row" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["block_id"] = "p0-b99"
        self.assertTrue(any("block_id" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["n_row"] = -1
        self.assertTrue(any("n_row" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["id"] = "t0"
        self.assertTrue(any("tables[0].id" in e for e in validate_ir(ir)))

    def test_table_cells_nonempty_rejected_when_cell_bbox_false(self):
        ir = _valid_ir()
        ir["table_cells"] = [{"id": "p0-t0-r0c0"}]
        self.assertTrue(any("table_cells" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["table_cells"] = [{"id": "bad"}]
        self.assertTrue(any("table_cells" in e for e in validate_ir(ir)))

    def test_capabilities_matrix_documented_values(self):
        caps = _valid_ir()["capabilities"]
        expected = default_capabilities()
        self.assertEqual(caps, expected)

    def test_rotation_extension_fields(self):
        ir = _valid_ir()
        ir["tables"][0]["rotation_deg"] = 270.0
        ir["tables"][0]["rotation_source"] = "orientation_classifier"
        self.assertEqual(validate_ir(ir), [])
        ir = _valid_ir()
        ir["tables"][0]["rotation_deg"] = 0
        self.assertEqual(validate_ir(ir), [])
        ir = _valid_ir()
        ir["tables"][0]["rotation_deg"] = 360.0
        self.assertTrue(any("rotation_deg" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["rotation_deg"] = -90
        self.assertTrue(any("rotation_deg" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["rotation_deg"] = "90"
        self.assertTrue(any("rotation_deg" in e for e in validate_ir(ir)))
        ir = _valid_ir()
        ir["tables"][0]["rotation_source"] = 123
        self.assertTrue(any("rotation_source" in e for e in validate_ir(ir)))

    def _ir_with_one_table_cell(self, cell_box):
        from paddleocr_ir.adapter import PageResult, build_ir
        from paddleocr_ir.tests.helpers import make_block, make_raw_page

        parsing = [
            make_block("table", [20, 20, 80, 80], "<table><tr><td>vl</td></tr></table>", block_order=0),
        ]
        raw = make_raw_page(parsing, [], page_index=0)
        page = PageResult(index=0, raw=raw, width=100, height=100, image="pages/page_0.png")
        rec = {
            "table_id": "p0-t0",
            "page": 0,
            "crop_bbox_px": [0, 0],
            "error": None,
            "table_res": {
                "cell_box_list": [cell_box],
                "pred_html": "",
                "table_ocr_pred": {"rec_boxes": [], "rec_texts": []},
            },
        }
        return build_ir([page], source_file="x.pdf", sha256="b" * 64, table_records={"p0-t0": rec})

    def test_cell_inside_table_bbox_within_tolerance_passes(self):
        # table block bbox [20,20,80,80] on a 100x100 page; tol = max(12, 1) = 12px
        ir = self._ir_with_one_table_cell([15, 25, 60, 70])  # 5px overflow left/top
        self.assertEqual(validate_ir(ir), [])

    def test_cell_outside_table_bbox_rejected(self):
        # 20px overflow (e.g. a mirrored / wrongly-rotated mapping) must fail
        ir = self._ir_with_one_table_cell([0, 0, 50, 50])
        errs = validate_ir(ir)
        self.assertTrue(any("exceeds table" in e for e in errs), errs)
        # also a cell on the opposite side
        ir2 = self._ir_with_one_table_cell([60, 60, 99, 99])
        self.assertTrue(any("exceeds table" in e for e in validate_ir(ir2)))


if __name__ == "__main__":
    unittest.main()
