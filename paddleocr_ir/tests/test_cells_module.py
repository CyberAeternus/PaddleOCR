import json
import tempfile
import unittest
from pathlib import Path

from paddleocr_ir.cells_module import (
    CELLS_MODULE_SCHEMA,
    CellsManifestError,
    build_cells_result,
    cell_res_to_table_entry,
    cells_overflow_px,
    clamp_region_to_page,
    error_table_entry,
    parse_bbox,
    parse_manifest,
    parse_polygon,
    table_bbox_tolerance,
    validate_cells_result,
)


class TestParseManifest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.dir = Path(self.td.name)
        self.img = self.dir / "page_0.png"
        self.img.write_bytes(b"png-placeholder")

    def tearDown(self):
        self.td.cleanup()

    def test_minimal_manifest_relative_page_image(self):
        parsed = parse_manifest(
            {"page_image": "page_0.png", "tables": [{"id": "p0-t0", "bbox": [10, 20, 100, 80]}]},
            self.dir,
        )
        self.assertEqual(parsed["page"], 0)
        self.assertEqual(parsed["page_image"], self.img.resolve())
        self.assertEqual(parsed["coordinate_frame"], "page_image_px")
        self.assertIsNone(parsed["rotation"])
        self.assertEqual(len(parsed["tables"]), 1)
        t = parsed["tables"][0]
        self.assertEqual(t["id"], "p0-t0")
        self.assertEqual(t["bbox"], [10.0, 20.0, 100.0, 80.0])
        self.assertIsNone(t["bbox_error"])
        self.assertIsNone(t["polygon"])

    def test_page_image_cli_override_and_absolute(self):
        other = self.dir / "other.png"
        other.write_bytes(b"x")
        parsed = parse_manifest({"page_image": "page_0.png", "tables": []}, self.dir, page_image_arg=other)
        self.assertEqual(parsed["page_image"], other.resolve())
        parsed2 = parse_manifest({"page_image": str(other), "tables": []}, self.dir)
        self.assertEqual(parsed2["page_image"], other.resolve())

    def test_page_and_rotation_and_polygon(self):
        manifest = {
            "page": 2,
            "page_image": "page_0.png",
            "coordinate_frame": "page_image_px",
            "rotation": {"total_angle": 0, "applied": False},
            "tables": [
                {
                    "id": "p2-t0",
                    "bbox": [10, 20, 100, 80],
                    "polygon": [[10, 20], [100, 21], [99, 80], [11, 79]],
                }
            ],
        }
        parsed = parse_manifest(manifest, self.dir)
        self.assertEqual(parsed["page"], 2)
        self.assertEqual(parsed["rotation"], {"total_angle": 0, "applied": False})
        self.assertEqual(len(parsed["tables"][0]["polygon"]), 4)

    def test_reversed_bbox_is_normalised(self):
        parsed = parse_manifest(
            {"page_image": "page_0.png", "tables": [{"id": "t", "bbox": [100, 80, 10, 20]}]},
            self.dir,
        )
        self.assertEqual(parsed["tables"][0]["bbox"], [10.0, 20.0, 100.0, 80.0])

    def test_bad_bbox_is_per_table_error_not_fatal(self):
        parsed = parse_manifest(
            {
                "page_image": "page_0.png",
                "tables": [
                    {"id": "ok", "bbox": [10, 20, 100, 80]},
                    {"id": "bad", "bbox": [10, 20, 10, 80]},
                    {"id": "missing"},
                ],
            },
            self.dir,
        )
        self.assertIsNone(parsed["tables"][0]["bbox_error"])
        self.assertIsNotNone(parsed["tables"][1]["bbox_error"])
        self.assertIsNotNone(parsed["tables"][2]["bbox_error"])

    def test_invalid_polygon_is_ignored(self):
        parsed = parse_manifest(
            {
                "page_image": "page_0.png",
                "tables": [{"id": "t", "bbox": [0, 0, 10, 10], "polygon": [[0, 0], [1, 1]]}],
            },
            self.dir,
        )
        self.assertIsNone(parsed["tables"][0]["polygon"])

    def test_fatal_errors(self):
        cases = [
            ("not a dict", self.dir),
            ({"page_image": "page_0.png"}, self.dir),  # tables missing
            ({"page_image": "page_0.png", "tables": "x"}, self.dir),
            ({"page_image": "page_0.png", "tables": [], "coordinate_frame": "pdf_pt"}, self.dir),
            ({"tables": []}, self.dir),  # no page image
            ({"page_image": "page_0.png", "tables": [{}]}, self.dir),  # missing id
            (
                {"page_image": "page_0.png", "tables": [{"id": "a", "bbox": [0, 0, 1, 1]}, {"id": "a", "bbox": [0, 0, 1, 1]}]},
                self.dir,
            ),  # duplicate id
            ({"page_image": "page_0.png", "tables": [{"id": "a", "bbox": [0, 0, 1, 1]}], "page": -1}, self.dir),
            ({"page_image": "page_0.png", "tables": [{"id": "a", "bbox": [0, 0, 1, 1]}], "page": "1"}, self.dir),
        ]
        for manifest, d in cases:
            with self.subTest(manifest=manifest):
                with self.assertRaises(CellsManifestError):
                    parse_manifest(manifest, d)


class TestBboxHelpers(unittest.TestCase):
    def test_parse_bbox(self):
        self.assertEqual(parse_bbox([1, 2, 3, 4]), ([1.0, 2.0, 3.0, 4.0], None))
        self.assertIsNone(parse_bbox([1, 2, 3])[0])
        self.assertIsNone(parse_bbox([1, 2, 3, "x"])[0])
        self.assertIsNotNone(parse_bbox([5, 5, 5, 10])[1])
        self.assertIsNotNone(parse_bbox([True, 0, 1, 1])[1])

    def test_parse_polygon(self):
        self.assertEqual(parse_polygon([[0, 0], [1, 0], [1, 1]]), [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        self.assertIsNone(parse_polygon([[0, 0], [1, 0]]))
        self.assertIsNone(parse_polygon(None))
        self.assertIsNone(parse_polygon([[0, 0], [1, "x"], [1, 1]]))


class TestClampRegion(unittest.TestCase):
    def test_inside_with_padding(self):
        src, crop, err = clamp_region_to_page([100, 200, 300, 400], 1000, 800, pad=8)
        self.assertIsNone(err)
        self.assertEqual(src, [100, 200, 300, 400])
        self.assertEqual(crop, [92, 192, 308, 408])

    def test_padding_clamped_at_page_edges(self):
        src, crop, err = clamp_region_to_page([2, 3, 50, 60], 100, 100, pad=8)
        self.assertIsNone(err)
        self.assertEqual(src, [2, 3, 50, 60])
        self.assertEqual(crop, [0, 0, 58, 68])

    def test_partial_overlap_clamped_to_page(self):
        src, crop, err = clamp_region_to_page([-20, 50, 60, 150], 100, 100, pad=8)
        self.assertIsNone(err)
        self.assertEqual(src, [0, 50, 60, 100])
        self.assertEqual(crop, [0, 42, 68, 100])

    def test_outside_page_is_error(self):
        for bbox in ([200, 110, 300, 200], [150, 0, 160, 10], [-50, -50, -10, -10]):
            with self.subTest(bbox=bbox):
                src, crop, err = clamp_region_to_page(bbox, 100, 100, pad=8)
                self.assertIsNone(src)
                self.assertIsNone(crop)
                self.assertIn("outside", err)

    def test_too_small_after_clamp_is_error(self):
        src, crop, err = clamp_region_to_page([99.6, 10, 120, 50], 100, 100, pad=8)
        # rounds to [100,10,100,50] -> degenerate
        self.assertIsNone(src)
        self.assertIsNotNone(err)

    def test_invalid_page_size(self):
        self.assertIsNotNone(clamp_region_to_page([0, 0, 10, 10], 0, 100)[2])


class TestOverflowAndTolerance(unittest.TestCase):
    def test_tolerance(self):
        self.assertEqual(table_bbox_tolerance(100, 100), 12.0)
        self.assertAlmostEqual(table_bbox_tolerance(1652, 2355), 23.55)

    def test_overflow(self):
        table = [100, 100, 300, 300]
        inside = [{"bbox": [0.15, 0.15, 0.25, 0.25]}]  # page 1000x1000 -> [150..250]
        self.assertEqual(cells_overflow_px(inside, table, 1000, 1000), 0.0)
        out = [{"bbox": [0.05, 0.15, 0.25, 0.25]}]  # x0=50 -> 50px overflow left
        self.assertAlmostEqual(cells_overflow_px(out, table, 1000, 1000), 50.0)
        self.assertEqual(cells_overflow_px([], table, 1000, 1000), 0.0)


class TestResultAssembly(unittest.TestCase):
    def _cell_res(self):
        return {
            "ok": True,
            "reason": "",
            "n_row": 1,
            "n_col": 2,
            "html": "<table><tbody><tr><td>a</td><td>b</td></tr></tbody></table>",
            "cells": [
                {
                    "id": "p0-t0-r0c0",
                    "row": 0,
                    "col": 0,
                    "row_span": 1,
                    "col_span": 1,
                    "bbox": [0.1, 0.2, 0.3, 0.4],
                    "polygon": [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]],
                    "text": "a",
                    "html": "a",
                },
                {
                    "id": "p0-t0-r0c1",
                    "row": 0,
                    "col": 1,
                    "row_span": 1,
                    "col_span": 1,
                    "bbox": [0.3, 0.2, 0.5, 0.4],
                    "polygon": [[0.3, 0.2], [0.5, 0.2], [0.5, 0.4], [0.3, 0.4]],
                    "text": "b",
                    "html": "b",
                },
            ],
        }

    def test_cell_res_to_table_entry_ok(self):
        entry = cell_res_to_table_entry(
            "p0-t0",
            self._cell_res(),
            source_bbox_px=[100, 200, 500, 400],
            rotation_deg=270.0,
            rotation_source="orientation_classifier",
            page_width=1000,
            page_height=1000,
        )
        self.assertEqual(entry["status"], "ok")
        self.assertIsNone(entry["error"])
        self.assertEqual((entry["n_row"], entry["n_col"]), (1, 2))
        self.assertEqual(entry["rotation_deg"], 270.0)
        self.assertEqual(entry["rotation_source"], "orientation_classifier")
        self.assertEqual(entry["source_bbox_px"], [100, 200, 500, 400])
        c = entry["cells"][0]
        self.assertEqual(c["cell_id"], "p0-t0-r0c0")
        self.assertEqual(c["bbox"], [0.1, 0.2, 0.3, 0.4])
        self.assertEqual(c["bbox_px"], [100.0, 200.0, 300.0, 400.0])
        self.assertEqual(c["polygon_px"], [[100.0, 200.0], [300.0, 200.0], [300.0, 400.0], [100.0, 400.0]])
        self.assertEqual(c["polygon"], [[0.1, 0.2], [0.3, 0.2], [0.3, 0.4], [0.1, 0.4]])
        self.assertEqual(c["text"], "a")
        self.assertEqual(c["html"], "a")

    def test_cell_res_failure_becomes_error_entry(self):
        entry = cell_res_to_table_entry(
            "p0-t0",
            {"ok": False, "reason": "no cell boxes", "cells": []},
            source_bbox_px=[1, 2, 3, 4],
            rotation_deg=90.0,
            rotation_source="orientation_classifier",
            page_width=100,
            page_height=100,
        )
        self.assertEqual(entry["status"], "error")
        self.assertIn("no cell boxes", entry["error"])
        self.assertEqual(entry["cells"], [])
        self.assertEqual(entry["rotation_deg"], 90.0)

    def test_error_entry_shape(self):
        e = error_table_entry("t", "boom", source_bbox_px=[0, 0, 10, 10])
        self.assertEqual(
            (e["id"], e["status"], e["error"], e["n_row"], e["n_col"], e["html"], e["cells"]),
            ("t", "error", "boom", None, None, None, []),
        )

    def test_build_result_and_validate(self):
        entry = cell_res_to_table_entry(
            "p0-t0", self._cell_res(), source_bbox_px=[100, 200, 500, 400],
            rotation_deg=0.0, rotation_source=None, page_width=1000, page_height=1000,
        )
        res = build_cells_result(
            page=0, page_image="C:/x/page_0.png", page_width=1000, page_height=1000,
            tables=[entry, error_table_entry("p0-t1", "timeout")],
            page_rotation={"total_angle": 0, "applied": False},
        )
        self.assertEqual(res["schema_version"], CELLS_MODULE_SCHEMA)
        self.assertEqual(res["coordinate_frame"], "page_image_px")
        self.assertEqual(res["cell_bbox_source"], "paddle_table_module")
        self.assertEqual(res["page_rotation"], {"total_angle": 0, "applied": False})
        self.assertEqual(validate_cells_result(res), [])
        res_no_rot = build_cells_result(
            page=0, page_image="x.png", page_width=10, page_height=10, tables=[]
        )
        self.assertNotIn("page_rotation", res_no_rot)
        self.assertEqual(validate_cells_result(res_no_rot), [])

    def test_validate_rejects_bad_documents(self):
        entry = cell_res_to_table_entry(
            "p0-t0", self._cell_res(), source_bbox_px=[100, 200, 500, 400],
            rotation_deg=0.0, rotation_source=None, page_width=1000, page_height=1000,
        )
        base = build_cells_result(page=0, page_image="x.png", page_width=1000, page_height=1000, tables=[entry])
        import copy

        def mutated(fn):
            d = copy.deepcopy(base)
            fn(d)
            return validate_cells_result(d)

        self.assertTrue(mutated(lambda d: d.update(schema_version="cells-module/2")))
        self.assertTrue(mutated(lambda d: d.update(coordinate_frame="pdf_pt")))
        self.assertTrue(mutated(lambda d: d.update(page_width=0)))
        self.assertTrue(mutated(lambda d: d["tables"][0].update(status="weird")))
        self.assertTrue(mutated(lambda d: d["tables"][0].update(error="x")))  # ok must have error=null
        self.assertTrue(mutated(lambda d: d["tables"][0].update(cells=[])))  # ok requires cells
        self.assertTrue(mutated(lambda d: d["tables"][0]["cells"][0].update(bbox=[0.5, 0.2, 0.3, 0.4])))
        self.assertTrue(mutated(lambda d: d["tables"][0]["cells"][0].update(bbox=[0.1, 0.2, 1.2, 0.4])))
        self.assertTrue(mutated(lambda d: d["tables"][0]["cells"][0].update(row_span=0)))
        self.assertTrue(mutated(lambda d: d["tables"][0]["cells"][1].update(cell_id=d["tables"][0]["cells"][0]["cell_id"])))
        self.assertTrue(mutated(lambda d: d["tables"][0].update(rotation_deg=360.0)))
        self.assertTrue(mutated(lambda d: d["tables"][0].update(cells=[{"cell_id": "x"}])))
        self.assertTrue(mutated(lambda d: d["tables"].append({"id": "p0-t0", "status": "error", "error": "dup"})))
        self.assertEqual(validate_cells_result("nope"), ["top-level must be a JSON object"])


if __name__ == "__main__":
    unittest.main()
