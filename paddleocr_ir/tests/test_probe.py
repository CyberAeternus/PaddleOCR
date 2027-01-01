import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from paddleocr_ir import probe
from paddleocr_ir.probe import (
    PROBE_SCHEMA,
    garbled_ratio,
    is_scanned,
    probe_input,
    sample_page_indices,
    script_hint,
    summarize_orientation,
    table_hint_from_char_boxes,
    text_layer_metrics,
)


def _seg(text, x, y, char_w=6.0, char_h=8.0):
    """Char boxes (ch, x0, y0, x1, y1) for a horizontal text segment."""
    return [
        (ch, x + i * char_w, y, x + (i + 1) * char_w, y + char_h)
        for i, ch in enumerate(text)
    ]


def _make_text_pdf(path: Path, pages_lines, media_box=(595, 842)) -> Path:
    """Write a minimal PDF with a real text layer (Helvetica, one text run per line)."""
    def esc(s):
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    n = len(pages_lines)
    page_ids = []
    content_ids = []
    nxt = 3
    for _ in range(n):
        page_ids.append(nxt)
        content_ids.append(nxt + 1)
        nxt += 2
    font_id = nxt
    objs = {}
    for i, lines in enumerate(pages_lines):
        ops = "\n".join(
            f"BT /F1 12 Tf 1 0 0 1 {x} {y} Tm ({esc(t)}) Tj ET" for x, y, t in lines
        ).encode("latin-1")
        objs[page_ids[i]] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {media_box[0]} {media_box[1]}] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_ids[i]} 0 R >>"
        ).encode()
        objs[content_ids[i]] = (
            b"<< /Length " + str(len(ops)).encode() + b" >>\nstream\n" + ops + b"\nendstream"
        )
    objs[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[2] = (
        "<< /Type /Pages /Kids [" + " ".join(f"{pid} 0 R" for pid in page_ids) + f"] /Count {n} >>"
    ).encode()
    objs[font_id] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    out = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for oid in sorted(objs):
        offsets[oid] = len(out)
        out += f"{oid} 0 obj\n".encode() + objs[oid] + b"\nendobj\n"
    xref = len(out)
    max_id = max(objs)
    out += f"xref\n0 {max_id + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for oid in range(1, max_id + 1):
        if oid in offsets:
            out += f"{offsets[oid]:010d} 00000 n \n".encode()
        else:
            out += b"0000000000 65535 f \n"
    out += f"trailer\n<< /Size {max_id + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))
    return path


class TestTextLayerMetrics(unittest.TestCase):
    def test_empty_and_scanned(self):
        m = text_layer_metrics(["", ""])
        self.assertEqual(m["pages_with_text"], 0)
        self.assertEqual(m["ratio"], 0.0)
        self.assertEqual(m["chars_total"], 0)
        self.assertEqual(m["chars_per_page_avg"], 0.0)
        self.assertTrue(is_scanned(m["ratio"]))

    def test_ratio_and_threshold(self):
        # 20 non-ws chars -> text-bearing; 19 -> not
        page_ok = "a" * 19 + "b"
        page_short = "a" * 19
        m = text_layer_metrics([page_ok, page_short])
        self.assertEqual(m["pages_with_text"], 1)
        self.assertEqual(m["ratio"], 0.5)
        self.assertEqual(m["chars_total"], 39)
        self.assertEqual(m["chars_per_page_avg"], 19.5)
        self.assertFalse(is_scanned(m["ratio"]))
        m2 = text_layer_metrics([page_short, page_short])
        self.assertEqual(m2["ratio"], 0.0)
        self.assertTrue(is_scanned(m2["ratio"]))

    def test_whitespace_not_counted(self):
        m = text_layer_metrics(["  a \n\t b  "])
        self.assertEqual(m["chars_total"], 2)
        self.assertEqual(m["pages_with_text"], 0)

    def test_scanned_threshold(self):
        self.assertTrue(is_scanned(0.0999))
        self.assertFalse(is_scanned(0.1))
        self.assertFalse(is_scanned(1.0))


class TestGarbledRatio(unittest.TestCase):
    def test_garbled(self):
        self.assertEqual(garbled_ratio("hello world 123"), 0.0)
        self.assertEqual(garbled_ratio(""), 0.0)
        # replacement char + control + private use
        text = "ab\ufffd\x01\ue000cd"  # 7 non-ws chars, 3 bad
        self.assertAlmostEqual(garbled_ratio(text), round(3 / 7, 6))
        self.assertEqual(garbled_ratio("\ufffd\ufffd"), 1.0)
        # normal CJK / Cyrillic are not garbled
        self.assertEqual(garbled_ratio("发票号 Привет"), 0.0)


class TestScriptHint(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(
            script_hint(""),
            {"cjk_ratio": 0.0, "latin_ratio": 0.0, "rare_char_ratio": 0.0, "scripts": []},
        )
        self.assertEqual(script_hint("   \n\t")["scripts"], [])

    def test_latin(self):
        h = script_hint("Hello World 123")
        self.assertEqual(h["scripts"], ["latin"])
        self.assertAlmostEqual(h["latin_ratio"], round(10 / 13, 4))
        self.assertEqual(h["cjk_ratio"], 0.0)
        self.assertEqual(h["rare_char_ratio"], 0.0)

    def test_cjk_and_rare(self):
        # 发票号 = common CJK; U+20000 (𠀀, CJK Ext B) = rare; 'A' = latin
        text = "发票号\U00020000A"
        h = script_hint(text)
        self.assertEqual(h["scripts"], ["han", "latin"])
        self.assertAlmostEqual(h["cjk_ratio"], round(4 / 5, 4))  # 3 common + 1 rare
        self.assertAlmostEqual(h["rare_char_ratio"], round(1 / 5, 4))
        self.assertAlmostEqual(h["latin_ratio"], round(1 / 5, 4))

    def test_cyrillic_and_mixed(self):
        h = script_hint("Привет 发票 A")
        self.assertIn("cyrillic", h["scripts"])
        self.assertIn("han", h["scripts"])
        self.assertIn("latin", h["scripts"])
        # 9 non-ws chars: 6 cyrillic + 2 han + 1 latin
        self.assertAlmostEqual(
            h["cjk_ratio"] + h["latin_ratio"] + round(6 / 9, 4), 1.0
        )


class TestTableHint(unittest.TestCase):
    def test_aligned_table_is_likely(self):
        boxes = []
        rows = [["Item", "Qty", "Price"], ["Apple", "10", "1.50"], ["Banana", "25", "0.75"], ["Cherry", "7", "3.20"]]
        for r, row in enumerate(rows):
            y = 100 + r * 22
            for x, cell in zip((10, 120, 220), row):
                boxes += _seg(cell, x, y)
        self.assertEqual(table_hint_from_char_boxes(boxes), "likely")

    def test_prose_is_unknown(self):
        boxes = []
        for r, line in enumerate(
            [
                "This is a simple line of prose text without any columns",
                "Second line of the paragraph, ordinary prose without columns",
                "Third line also ordinary prose with small word gaps only",
            ]
        ):
            boxes += _seg(line, 10, 300 + r * 22)
        self.assertEqual(table_hint_from_char_boxes(boxes), "unknown")

    def test_too_few_rows_unknown(self):
        boxes = []
        for r in range(2):
            for x, cell in zip((10, 120, 220), ("A", "B", "C")):
                boxes += _seg(cell, x, 100 + r * 22)
        self.assertEqual(table_hint_from_char_boxes(boxes), "unknown")

    def test_empty_and_malformed_unknown(self):
        self.assertEqual(table_hint_from_char_boxes([]), "unknown")
        self.assertEqual(table_hint_from_char_boxes([("a", 1, 1, 0, 0), None, ("b",)]), "unknown")


class TestOrientationHelpers(unittest.TestCase):
    def test_sample_page_indices(self):
        self.assertEqual(sample_page_indices([0, 1, 2], 5), [0, 1, 2])
        self.assertEqual(sample_page_indices([0, 1, 2], 2), [0, 2])
        self.assertEqual(sample_page_indices(list(range(10)), 5), [0, 2, 4, 7, 9])
        self.assertEqual(sample_page_indices([3, 4, 5], 1), [3])
        self.assertEqual(sample_page_indices([0, 1], 0), [])
        self.assertEqual(sample_page_indices([], 5), [])

    def test_summarize_orientation(self):
        preds = [(0, 0.0, 0.92), (1, 0.0, 0.88), (2, 270.0, 0.90)]
        s = summarize_orientation(preds)
        self.assertEqual(s["dist"], {"0": 2, "90": 0, "180": 0, "270": 1})
        self.assertEqual(s["sampled_pages"], 3)
        self.assertEqual(s["notes"], [])

    def test_low_confidence_and_failures_go_to_notes(self):
        preds = [
            (0, 0.0, 0.95),
            (1, 90.0, 0.3),  # low confidence
            (2, None, None),  # failure
            (3, 45.0, 0.99),  # non-canonical
            (4, 180.0, None),  # missing score
        ]
        s = summarize_orientation(preds)
        self.assertEqual(s["dist"], {"0": 1, "90": 0, "180": 0, "270": 0})
        self.assertEqual(s["sampled_pages"], 1)
        self.assertEqual(len(s["notes"]), 4)
        self.assertTrue(any("low confidence" in n and "page 1" in n for n in s["notes"]))
        self.assertTrue(any("no result" in n and "page 2" in n for n in s["notes"]))
        self.assertTrue(any("non-canonical" in n and "page 3" in n for n in s["notes"]))


class _FakeClassifier:
    """Deterministic CPU-classifier stand-in (no paddle import)."""

    calls = []
    mapping = {}

    def __init__(self):
        pass

    def predict_path(self, png_path):
        _FakeClassifier.calls.append(str(png_path))
        return _FakeClassifier.mapping.get(Path(png_path).stem, (0.0, 0.9))


class TestProbeInput(unittest.TestCase):
    def _png(self, path: Path, size=(300, 200), color=(255, 255, 255)):
        from PIL import Image

        Image.new("RGB", size, color).save(path, format="PNG")
        return path

    def test_image_input_orientation_off(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            res = probe_input(p, orientation="off")
            self.assertEqual(res["schema_version"], PROBE_SCHEMA)
            self.assertEqual(res["native_format"], "image")
            self.assertEqual(res["source"]["page_count"], 1)
            self.assertEqual(res["source"]["page_sizes"], [[300, 200]])
            self.assertEqual(len(res["source"]["sha256"]), 64)
            self.assertEqual(res["text_layer"]["ratio"], 0.0)
            self.assertTrue(res["scanned"])
            self.assertEqual(res["table_hint"], "unknown")
            self.assertEqual(res["script_hint"]["scripts"], [])
            self.assertEqual(res["orientation_source"], "skipped")
            self.assertEqual(res["orientation_sampled_pages"], 0)
            self.assertEqual(
                res["doc_orientation_dist"], {"0": 0, "90": 0, "180": 0, "270": 0}
            )
            self.assertIsInstance(res["elapsed_ms"], int)
            # required schema fields
            for key in (
                "schema_version", "source", "native_format", "text_layer", "scanned",
                "doc_orientation_dist", "orientation_source", "orientation_sampled_pages",
                "table_hint", "script_hint", "notes", "elapsed_ms",
            ):
                self.assertIn(key, res)

    def test_image_input_orientation_auto_with_mock_classifier(self):
        _FakeClassifier.calls = []
        _FakeClassifier.mapping = {}
        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            with mock.patch.object(probe, "_CpuOrientationClassifier", _FakeClassifier):
                res = probe_input(p, orientation="auto")
            self.assertEqual(res["orientation_source"], "PP-LCNet_x1_0_doc_ori")
            self.assertEqual(res["orientation_sampled_pages"], 1)
            self.assertEqual(res["doc_orientation_dist"]["0"], 1)
            self.assertEqual(len(_FakeClassifier.calls), 1)

    def test_image_input_pages_out_of_range_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            with self.assertRaises(ValueError):
                probe_input(p, pages="2", orientation="off")

    def test_text_pdf_two_pages_with_selection(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "doc.pdf"
            table_lines = []
            for r, row in enumerate(
                [["Item", "Qty", "Price"], ["Apple", "10", "1.50"], ["Banana", "25", "0.75"]]
            ):
                y = 700 - r * 22
                for x, cell in zip((10, 120, 220), row):
                    table_lines.append((x, y, cell))
            prose = [
                (10, 500, "This is a paragraph line with latin prose text and words."),
                (10, 484, "Another prose line with a few more words for the page."),
            ]
            _make_text_pdf(pdf, [table_lines, prose])
            res = probe_input(pdf, orientation="off")
            self.assertEqual(res["native_format"], "pdf")
            self.assertEqual(res["source"]["page_count"], 2)
            # MediaBox 595x842 pt -> ceil(595*200/72)=1653, ceil(842*200/72)=2339
            self.assertEqual(res["source"]["page_sizes"], [[1653, 2339], [1653, 2339]])
            self.assertEqual(res["text_layer"]["pages_with_text"], 2)
            self.assertEqual(res["text_layer"]["ratio"], 1.0)
            self.assertFalse(res["scanned"])
            self.assertGreater(res["text_layer"]["chars_total"], 50)
            self.assertEqual(res["text_layer"]["garbled_ratio"], 0.0)
            self.assertEqual(res["table_hint"], "likely")
            self.assertEqual(res["script_hint"]["scripts"], ["latin"])
            self.assertGreater(res["script_hint"]["latin_ratio"], 0.5)

            # page selection: only page 2 (prose) -> ratio over selected pages
            res2 = probe_input(pdf, pages="2", orientation="off")
            self.assertEqual(res2["source"]["page_count"], 2)
            self.assertEqual(len(res2["source"]["page_sizes"]), 2)
            self.assertEqual(res2["text_layer"]["pages_with_text"], 1)
            self.assertEqual(res2["text_layer"]["ratio"], 1.0)
            self.assertEqual(res2["table_hint"], "unknown")  # prose page only
            self.assertTrue(any("page selection" in n for n in res2["notes"]))

            # page 2 of a 2-page PDF, selected as page 1 only -> table page -> likely
            res3 = probe_input(pdf, pages="1", orientation="off")
            self.assertEqual(res3["table_hint"], "likely")

    def test_pdf_orientation_auto_mocked(self):
        with tempfile.TemporaryDirectory() as td:
            pdf = Path(td) / "doc.pdf"
            _make_text_pdf(
                pdf,
                [
                    [(10, 700, "Page one text with enough characters to count.")],
                    [(10, 700, "Page two text with enough characters to count.")],
                    [(10, 700, "Page three text with enough characters to count.")],
                ],
            )
            _FakeClassifier.calls = []
            _FakeClassifier.mapping = {"page_0": (0.0, 0.9), "page_1": (0.0, 0.8), "page_2": (270.0, 0.91)}
            with mock.patch.object(probe, "_CpuOrientationClassifier", _FakeClassifier):
                res = probe_input(pdf, orientation="auto")
            self.assertEqual(res["orientation_sampled_pages"], 3)
            self.assertEqual(res["doc_orientation_dist"], {"0": 2, "90": 0, "180": 0, "270": 1})
            self.assertEqual(len(_FakeClassifier.calls), 3)

            # max_orient_pages=2 samples evenly -> pages 0 and 2
            _FakeClassifier.calls = []
            _FakeClassifier.mapping = {"page_0": (0.0, 0.9), "page_2": (270.0, 0.9)}
            with mock.patch.object(probe, "_CpuOrientationClassifier", _FakeClassifier):
                res2 = probe_input(pdf, orientation="auto", max_orient_pages=2)
            self.assertEqual(res2["orientation_sampled_pages"], 2)
            self.assertEqual(res2["doc_orientation_dist"], {"0": 1, "90": 0, "180": 0, "270": 1})
            self.assertEqual([Path(c).stem for c in _FakeClassifier.calls], ["page_0", "page_2"])

    def test_model_unavailable_reported(self):
        class Broken:
            def __init__(self):
                raise RuntimeError("no model")

        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            with mock.patch.object(probe, "_CpuOrientationClassifier", Broken):
                res = probe_input(p, orientation="auto")
            self.assertEqual(res["orientation_source"], "unavailable")
            self.assertEqual(res["orientation_sampled_pages"], 0)
            self.assertTrue(any("unavailable" in n for n in res["notes"]))

    def test_unsupported_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "report.docx"
            p.write_bytes(b"PK\x03\x04 not really a docx")
            res = probe_input(p, orientation="auto")
            self.assertEqual(res["native_format"], "docx")
            self.assertEqual(res["source"]["page_count"], 0)
            self.assertEqual(res["source"]["page_sizes"], [])
            self.assertFalse(res["scanned"])
            self.assertEqual(res["table_hint"], "unknown")
            self.assertEqual(res["script_hint"]["scripts"], [])
            self.assertEqual(res["orientation_source"], "skipped")
            self.assertEqual(len(res["source"]["sha256"]), 64)
            self.assertTrue(any("unsupported native format" in n for n in res["notes"]))

    def test_invalid_args(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            with self.assertRaises(FileNotFoundError):
                probe_input(Path(td) / "missing.pdf", orientation="off")
            with self.assertRaises(ValueError):
                probe_input(p, orientation="bogus")
            with self.assertRaises(ValueError):
                probe_input(p, orientation="auto", max_orient_pages=-1)

    def test_orientation_off_does_not_import_paddle(self):
        with tempfile.TemporaryDirectory() as td:
            p = self._png(Path(td) / "scan.png")
            probe_input(p, orientation="off")
        # probe module itself must not import paddleocr at module import time
        # (the test process may already have it only if another test imported it;
        #  this test runs standalone in a fresh process for the strongest check)
        self.assertNotIn("paddleocr", sys.modules)


class TestProbeCli(unittest.TestCase):
    def _run(self, argv):
        import io
        from contextlib import redirect_stderr, redirect_stdout

        from paddleocr_ir.cli import main

        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_probe_cli_stdout_and_json_out(self):
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image

            p = Path(td) / "scan.png"
            Image.new("RGB", (200, 100), (255, 255, 255)).save(p, format="PNG")
            rc, out, err = self._run(["--probe", str(p), "--orientation", "off"])
            self.assertEqual(rc, 0, err)
            data = json.loads(out)
            self.assertEqual(data["schema_version"], "ocr-probe/1")
            self.assertEqual(data["native_format"], "image")
            self.assertEqual(data["orientation_source"], "skipped")

            jout = Path(td) / "probe.json"
            rc2, out2, err2 = self._run(
                ["--probe", str(p), "--orientation", "off", "--json-out", str(jout)]
            )
            self.assertEqual(rc2, 0, err2)
            self.assertEqual(out2.strip(), "")
            written = json.loads(jout.read_text(encoding="utf-8"))
            self.assertEqual(written["schema_version"], "ocr-probe/1")
            self.assertEqual(written["native_format"], "image")

    def test_probe_cli_accepts_ignored_parse_flags(self):
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image

            p = Path(td) / "scan.png"
            Image.new("RGB", (200, 100), (255, 255, 255)).save(p, format="PNG")
            rc, out, err = self._run(
                [
                    "--probe", str(p), "--orientation", "off",
                    "--pages", "1", "--max-orient-pages", "3",
                    "--device", "cpu", "--no-cells", "--no-polygons",
                    "--engine", "paddle", "--vl-backend", "native",
                ]
            )
            self.assertEqual(rc, 0, err)
            self.assertEqual(json.loads(out)["schema_version"], "ocr-probe/1")

    def test_probe_cli_invalid_values_exit_1(self):
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image

            p = Path(td) / "scan.png"
            Image.new("RGB", (200, 100)).save(p, format="PNG")
            cases = [
                ["--probe", str(p), "--orientation", "bogus"],
                ["--probe", str(p), "--orientation", "off", "--max-orient-pages", "abc"],
                ["--probe", str(p), "--orientation", "off", "--max-orient-pages", "-2"],
                ["--probe", str(Path(td) / "missing.pdf")],
            ]
            for argv in cases:
                rc, _out, err = self._run(argv)
                self.assertEqual(rc, 1, (argv, err))
                self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()
