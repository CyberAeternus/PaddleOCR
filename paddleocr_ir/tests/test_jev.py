import base64
import io
import json
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from paddleocr_ir import jev_prepare, jev_rank, jev_render, jev_score


class TestJevPrepareClassify(unittest.TestCase):
    def test_text_formula_table_and_skips(self):
        tables = {"p0-b9": {"id": "p0-t0", "block_id": "p0-b9",
                             "html": "<table><tr><td>x</td></tr></table>",
                             "html_vl18": "<table><tr><td>vl18-x</td></tr></table>"}}
        self.assertEqual(
            jev_prepare.classify_block({"id": "p0-b1", "type": "text", "text": "hello"}, tables),
            ("text", "hello", "text", None),
        )
        self.assertEqual(
            jev_prepare.classify_block({"id": "p0-b2", "type": "formula", "text": "$$x^2$$"}, tables),
            ("formula", "$$x^2$$", "text", None),
        )
        self.assertEqual(
            jev_prepare.classify_block({"id": "p0-b9", "type": "table", "text": "vl html"}, tables),
            ("table", "<table><tr><td>x</td></tr></table>", "tables[].html", None),
        )
        # empty / non-text / missing table -> skipped with reason
        cat, cand, field, reason = jev_prepare.classify_block({"id": "p0-b3", "type": "text", "text": "  "}, tables)
        self.assertIsNone(cat)
        self.assertEqual(reason, "empty text")
        cat, _, _, reason = jev_prepare.classify_block({"id": "p0-b4", "type": "image", "text": "ignored"}, tables)
        self.assertIsNone(cat)
        self.assertIn("non_text_type:image", reason)
        cat, _, _, reason = jev_prepare.classify_block({"id": "p0-b5", "type": "table"}, tables)
        self.assertIsNone(cat)
        self.assertIn("no matching tables", reason)
        cat, _, _, reason = jev_prepare.classify_block(
            {"id": "p0-b6", "type": "table"}, {"p0-b6": {"id": "t", "html": "  "}}
        )
        self.assertEqual(reason, "empty table html")

    def test_table_html_vl18_option(self):
        tables = {"p0-b9": {"id": "p0-t0", "block_id": "p0-b9",
                             "html": "<table><tr><td>grid</td></tr></table>",
                             "html_vl18": "<table><tr><td>vl18</td></tr></table>"}}
        self.assertEqual(
            jev_prepare.classify_block({"id": "p0-b9", "type": "table"}, tables, table_html="vl18"),
            ("table", "<table><tr><td>vl18</td></tr></table>", "tables[].html_vl18", None),
        )
        # default stays grid (same-source)
        self.assertEqual(
            jev_prepare.classify_block({"id": "p0-b9", "type": "table"}, tables),
            ("table", "<table><tr><td>grid</td></tr></table>", "tables[].html", None),
        )
        # vl18 missing -> skipped (reason names html_vl18)
        cat, _, _, reason = jev_prepare.classify_block(
            {"id": "p0-b9", "type": "table"},
            {"p0-b9": {"id": "t", "html": "<table></table>", "html_vl18": ""}},
            table_html="vl18",
        )
        self.assertIsNone(cat)
        self.assertEqual(reason, "empty table html_vl18")
        with self.assertRaises(ValueError):
            jev_prepare.classify_block({"id": "p0-b9", "type": "table"}, tables, table_html="bogus")

    def test_full_candidate_not_truncated(self):
        long_text = "A" * 5000 + " tail"
        cat, cand, _, _ = jev_prepare.classify_block({"id": "b", "type": "text", "text": long_text}, {})
        self.assertEqual(cat, "text")
        self.assertEqual(cand, long_text)


class TestJevPrepareInputs(unittest.TestCase):
    def _ir(self, td: Path):
        from PIL import Image

        pages = td / "pages"
        pages.mkdir()
        Image.new("RGB", (200, 100), (240, 240, 240)).save(pages / "page_0.png", format="PNG")
        ir = {
            "schema_version": "ocr-ir/1",
            "pages": [{"index": 0, "width": 200, "height": 100, "image": "pages/page_0.png"}],
            "blocks": [
                {"id": "p0-b0", "page": 0, "type": "text", "bbox": [0.1, 0.1, 0.4, 0.3], "text": "hello", "order": 0},
                {"id": "p0-b1", "page": 0, "type": "table", "bbox": [0.5, 0.1, 0.9, 0.8], "text": "<table>vl</table>", "order": 1},
                {"id": "p0-b2", "page": 0, "type": "formula", "bbox": [0.1, 0.4, 0.3, 0.6], "text": "$$a+b$$", "order": 2},
                {"id": "p0-b3", "page": 0, "type": "seal", "bbox": [0.6, 0.85, 0.8, 0.95], "text": "", "order": 3},
                {"id": "p0-b4", "page": 0, "type": "text", "bbox": [0.1, 0.7, 0.3, 0.9], "text": "", "order": 4},
                {"id": "p0-b5", "page": 0, "type": "text", "bbox": None, "text": "no bbox", "order": 5},
            ],
            "tables": [
                {"id": "p0-t0", "page": 0, "block_id": "p0-b1", "bbox": [0.5, 0.1, 0.9, 0.8],
                 "html": "<table><tbody><tr><td>same-source</td></tr></tbody></table>",
                 "html_vl18": "<table><tr><td>vl18-vlm</td></tr></table>"}
            ],
        }
        (td / "ocr_ir.json").write_text(json.dumps(ir), encoding="utf-8")
        return td / "ocr_ir.json"

    def test_prepare_inputs(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as td:
            ir_path = self._ir(Path(td))
            out = Path(td) / "inputs"
            payload = jev_prepare.prepare_inputs(ir_path, out, doc="doc1")
            self.assertEqual(payload["schema_version"], "jev-payloads/1")
            self.assertEqual(payload["doc"], "doc1")
            self.assertEqual([it["block_id"] for it in payload["items"]], ["p0-b0", "p0-b1", "p0-b2"])
            self.assertEqual([it["category"] for it in payload["items"]], ["text", "table", "formula"])
            self.assertEqual(payload["items"][1]["text_field"], "tables[].html")
            self.assertEqual(payload["items"][1]["candidate"], "<table><tbody><tr><td>same-source</td></tr></tbody></table>")
            # crop PNG exists & decodes, base64 matches file bytes
            for it in payload["items"]:
                png = out / it["image_file"]
                self.assertTrue(png.is_file())
                raw = base64.b64decode(it["image_base64"])
                self.assertEqual(raw, png.read_bytes())
                with Image.open(io.BytesIO(raw)) as im:
                    self.assertEqual(im.size, (it["region_bbox_px"][2] - it["region_bbox_px"][0], it["region_bbox_px"][3] - it["region_bbox_px"][1]))
            # b0 crop: [0.1,0.1,0.4,0.3] on 200x100 -> [20,10,80,30] -> 60x20
            self.assertEqual(payload["items"][0]["region_bbox_px"], [20, 10, 80, 30])
            skipped = {s["block_id"]: s["reason"] for s in payload["skipped"]}
            self.assertIn("non_text_type:seal", skipped["p0-b3"])
            self.assertEqual(skipped["p0-b4"], "empty text")
            self.assertEqual(skipped["p0-b5"], "no bbox")
            # payloads.json written
            written = json.loads((out / "payloads.json").read_text(encoding="utf-8"))
            self.assertEqual(len(written["items"]), 3)

    def test_prepare_inputs_table_html_vl18(self):
        with tempfile.TemporaryDirectory() as td:
            ir_path = self._ir(Path(td))
            out = Path(td) / "inputs_vl18"
            payload = jev_prepare.prepare_inputs(ir_path, out, doc="doc1", table_html="vl18")
            self.assertEqual(payload["table_html"], "vl18")
            self.assertIn("table_html=vl18", payload["candidate_policy"])
            items = {it["block_id"]: it for it in payload["items"]}
            self.assertEqual(items["p0-b1"]["candidate"], "<table><tr><td>vl18-vlm</td></tr></table>")
            self.assertEqual(items["p0-b1"]["text_field"], "tables[].html_vl18")
            # non-table candidates unchanged
            self.assertEqual(items["p0-b0"]["candidate"], "hello")
            self.assertEqual(items["p0-b2"]["candidate"], "$$a+b$$")
            # default (grid) unchanged and has table_html=grid
            payload_grid = jev_prepare.prepare_inputs(ir_path, Path(td) / "inputs_grid", doc="doc1")
            self.assertEqual(payload_grid["table_html"], "grid")
            self.assertEqual(
                {it["block_id"]: it for it in payload_grid["items"]}["p0-b1"]["candidate"],
                "<table><tbody><tr><td>same-source</td></tr></tbody></table>",
            )
            with self.assertRaises(ValueError):
                jev_prepare.prepare_inputs(ir_path, Path(td) / "bad", table_html="bogus")

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            ir_path = self._ir(Path(td))
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = jev_prepare.main(["--ir", str(ir_path), "--out-dir", str(Path(td) / "o")])
            self.assertEqual(rc, 0)
            summary = json.loads(out.getvalue().strip().splitlines()[-1])
            self.assertEqual(summary["items"], 3)
            self.assertEqual(summary["by_category"], {"text": 1, "table": 1, "formula": 1})
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = jev_prepare.main(["--ir", str(Path(td) / "missing.json"), "--out-dir", str(Path(td) / "o")])
            self.assertEqual(rc, 1)
            self.assertIn("ERROR", err.getvalue())


def _items():
    return [
        {"block_id": "p0-b0", "category": "text", "candidate": "hello world", "image_base64": "AAAA"},
        {"block_id": "p0-b1", "category": "table", "candidate": "<table><tr><td>a</td></tr></table>", "image_base64": "BBBB"},
        {"block_id": "p0-b2", "category": "formula", "candidate": "$$a+b$$", "image_base64": "CCCC"},
    ]


class TestJevScoreHelpers(unittest.TestCase):
    def test_validate_payload_items(self):
        self.assertEqual(jev_score.validate_payload_items(_items()), [])
        self.assertTrue(jev_score.validate_payload_items("x"))
        bad = [{"block_id": "", "category": "weird", "candidate": "", "image_base64": ""}]
        errs = jev_score.validate_payload_items(bad)
        self.assertTrue(any("block_id" in e for e in errs))
        self.assertTrue(any("category" in e for e in errs))
        self.assertTrue(any("image_base64" in e for e in errs))
        self.assertTrue(any("candidate" in e for e in errs))
        dup = [_items()[0], dict(_items()[0])]
        self.assertTrue(any("duplicate" in e for e in jev_score.validate_payload_items(dup)))

    def test_chunk_items(self):
        items = [{"block_id": str(i)} for i in range(130)]
        chunks = jev_score.chunk_items(items, batch_size=64)
        self.assertEqual([len(c) for c in chunks], [64, 64, 2])
        chunks2 = jev_score.chunk_items(items, batch_size=200)  # clamped to 64
        self.assertEqual([len(c) for c in chunks2], [64, 64, 2])
        self.assertEqual(jev_score.chunk_items([], 64), [])

    def test_request_builders(self):
        req = jev_score.build_rm_score_request(_items()[:2])
        self.assertEqual(req["input_form"], "ternary")
        self.assertEqual(
            req["items"][0],
            {"case_id": "p0-b0", "image": "AAAA", "ocr_text": "hello world", "category": "text"},
        )
        self.assertEqual(len(req["items"]), 2)

        oa = jev_score.build_openai_chat_request(_items()[:1], model="MiniCPM-OCR-Jev")
        self.assertEqual(oa["model"], "MiniCPM-OCR-Jev")
        self.assertFalse(oa["stream"])
        self.assertEqual(oa["minicpm_ocr_jev"]["mode"], "score")
        self.assertEqual(oa["minicpm_ocr_jev"]["items"][0]["case_id"], "p0-b0")
        self.assertEqual(oa["minicpm_ocr_jev"]["items"][0]["image"], "data:image/png;base64,AAAA")
        content = oa["messages"][0]["content"]
        self.assertEqual(content[0]["image_url"]["url"], "data:image/png;base64,AAAA")
        self.assertEqual(content[1]["text"], "hello world")

    def test_parse_responses(self):
        rm = {"results": [{"case_id": "a", "verdict": "scored", "prob_yes": 0.9}]}
        res, model = jev_score.parse_response_results(rm, "rm_score")
        self.assertEqual(len(res), 1)
        self.assertIsNone(model)
        content = json.dumps(rm)
        oa = {"model": "minicpm-ocr-jev", "choices": [{"message": {"content": content}}]}
        res2, model2 = jev_score.parse_response_results(oa, "openai_chat")
        self.assertEqual(res2[0]["case_id"], "a")
        self.assertEqual(model2, "minicpm-ocr-jev")
        with self.assertRaises(ValueError):
            jev_score.parse_response_results({"nope": 1}, "rm_score")
        with self.assertRaises(ValueError):
            jev_score.parse_response_results({"choices": []}, "openai_chat")

    def test_classify_results_only_scored(self):
        items = _items()
        results = [
            {"case_id": "p0-b0", "verdict": "scored", "prob_yes": 0.93, "prob_no": 0.07, "detail": ""},
            {"case_id": "p0-b1", "verdict": "scored", "prob_yes": 0.04, "prob_no": 0.96, "detail": ""},
            {"case_id": "p0-b2", "verdict": "render_error", "prob_yes": 0.0, "detail": "render failed"},
        ]
        scored, failed = jev_score.classify_results(items, results, "m")
        self.assertEqual([s["block_id"] for s in scored], ["p0-b0", "p0-b1"])
        self.assertEqual(scored[1]["region_score"], 0.04)  # low but real score is kept
        self.assertEqual(scored[0]["candidate_digest"]["chars"], len("hello world"))
        self.assertEqual(scored[0]["verdict"], "scored")
        self.assertEqual(len(scored[0]["candidate_digest"]["sha256_12"]), 12)
        self.assertEqual([f["block_id"] for f in failed], ["p0-b2"])
        self.assertEqual(failed[0]["verdict"], "render_error")

    def test_classify_drops_zero_and_minus_one(self):
        items = _items()
        results = [
            {"case_id": "p0-b0", "verdict": "scored", "prob_yes": 0.0, "detail": ""},
            {"case_id": "p0-b1", "verdict": "scored", "prob_yes": -1.0, "detail": ""},
            {"case_id": "p0-b2", "verdict": "scored", "prob_yes": 1.5, "detail": ""},
        ]
        scored, failed = jev_score.classify_results(items, results, "m")
        self.assertEqual(scored, [])
        self.assertEqual([f["block_id"] for f in failed], ["p0-b0", "p0-b1", "p0-b2"])
        # missing result row -> failed missing_result
        scored2, failed2 = jev_score.classify_results(items, [{"case_id": "p0-b0", "verdict": "scored", "prob_yes": 0.5}], "m")
        self.assertEqual([s["block_id"] for s in scored2], ["p0-b0"])
        self.assertEqual({f["verdict"] for f in failed2}, {"missing_result"})
        self.assertEqual(len(failed2), 2)

    def test_classify_without_case_id_uses_order(self):
        items = _items()
        results = [{"verdict": "scored", "prob_yes": 0.5}, {"verdict": "scored", "prob_yes": 0.6}, {"verdict": "scored", "prob_yes": 0.7}]
        scored, failed = jev_score.classify_results(items, results, "m")
        self.assertEqual([s["block_id"] for s in scored], ["p0-b0", "p0-b1", "p0-b2"])
        self.assertEqual(failed, [])

    def test_verdict_case_insensitive_and_other_verdicts_failed(self):
        items = _items()
        results = [
            {"case_id": "p0-b0", "verdict": "SCORED", "prob_yes": 0.8, "detail": ""},
            {"case_id": "p0-b1", "verdict": " Scored ", "prob_yes": 0.6, "detail": ""},
            {"case_id": "p0-b2", "verdict": "NOT_SCORED", "prob_yes": 0.0, "detail": "x"},
        ]
        scored, failed = jev_score.classify_results(items, results, "m")
        self.assertEqual([s["block_id"] for s in scored], ["p0-b0", "p0-b1"])
        self.assertEqual([f["block_id"] for f in failed], ["p0-b2"])
        self.assertEqual(failed[0]["verdict"], "NOT_SCORED")
        # 18500 SDK verdicts: precheck_reject / encode_error / render_error all fail
        results2 = [
            {"case_id": "p0-b0", "verdict": "precheck_reject", "prob_yes": 0.0, "prob_no": None, "detail": "katex"},
            {"case_id": "p0-b1", "verdict": "encode_error", "prob_yes": -1.0, "prob_no": None, "detail": "bad base64"},
            {"case_id": "p0-b2", "verdict": "render_error", "prob_yes": 0.0, "prob_no": None, "detail": "render_failed"},
        ]
        scored2, failed2 = jev_score.classify_results(items, results2, "m")
        self.assertEqual(scored2, [])
        self.assertEqual([f["verdict"] for f in failed2], ["precheck_reject", "encode_error", "render_error"])

    def test_score_field_fallback_when_prob_yes_absent(self):
        items = _items()[:1]
        results = [{"case_id": "p0-b0", "verdict": "scored", "score": 0.77, "detail": ""}]
        scored, failed = jev_score.classify_results(items, results, "m")
        self.assertEqual(scored[0]["region_score"], 0.77)
        self.assertEqual(failed, [])

    def test_summary(self):
        scored = [
            {"category": "text", "region_score": 0.9},
            {"category": "text", "region_score": 0.7},
            {"category": "table", "region_score": 0.04},
        ]
        failed = [{"category": "formula", "verdict": "render_error"}]
        s = jev_score.summarize_scores(scored, failed)
        self.assertEqual(s["total_items"], 4)
        self.assertEqual(s["scored"], 3)
        self.assertEqual(s["failed"], 1)
        self.assertEqual(s["by_category"]["text"], {"total": 2, "scored": 2, "mean_region_score": 0.8})
        self.assertEqual(s["by_category"]["table"], {"total": 1, "scored": 1, "mean_region_score": 0.04})
        self.assertEqual(s["by_category"]["formula"], {"total": 1, "scored": 0, "mean_region_score": None})
        self.assertIn("Relative ranking only", s["note"])

    def test_url_helpers(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(jev_score.resolve_rm_score_url(), "http://127.0.0.1:8030/v1/rm/score")
            self.assertEqual(jev_score.resolve_rm_score_url("http://127.0.0.1:8030"), "http://127.0.0.1:8030/v1/rm/score")
            self.assertEqual(jev_score.resolve_rm_score_url("http://127.0.0.1:8030/v1"), "http://127.0.0.1:8030/v1/rm/score")
            self.assertEqual(
                jev_score.resolve_rm_score_url("http://host:9000/v1/rm/score"), "http://host:9000/v1/rm/score"
            )
            self.assertEqual(jev_score.healthz_url_for("http://127.0.0.1:8030/v1/rm/score"), "http://127.0.0.1:8030/healthz")
            with self.assertRaises(ValueError):
                jev_score.resolve_openai_url()
            self.assertEqual(jev_score.resolve_openai_url("http://x/v1/chat/completions"), "http://x/v1/chat/completions")
        with mock.patch.dict("os.environ", {"JEV_URL": "http://127.0.0.1:9030/v1/rm/score"}, clear=True):
            self.assertEqual(jev_score.resolve_rm_score_url(), "http://127.0.0.1:9030/v1/rm/score")
        with mock.patch.dict("os.environ", {"JEV_BASE_URL": "https://api.modelbest.cn/v1"}, clear=True):
            self.assertEqual(jev_score.resolve_openai_url(), "https://api.modelbest.cn/v1/chat/completions")
        with mock.patch.dict("os.environ", {"JEV_OPENAI_URL": "http://local/v1/chat/completions"}, clear=True):
            self.assertEqual(jev_score.resolve_openai_url(), "http://local/v1/chat/completions")


class TestJevScoreFlow(unittest.TestCase):
    def _payload(self):
        return {"doc": "doc1", "source_ir": "ir.json", "items": _items()}

    def test_score_payloads_rm_score_with_mock(self):
        posted = []

        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append({"url": url, "body": body, "api_key": api_key})
            return {
                "results": [
                    {"case_id": "p0-b0", "category": "text", "verdict": "scored", "prob_yes": 0.91, "prob_no": 0.09, "detail": ""},
                    {"case_id": "p0-b1", "category": "table", "verdict": "scored", "prob_yes": 0.04, "prob_no": 0.96, "detail": ""},
                    {"case_id": "p0-b2", "category": "formula", "verdict": "precheck_reject", "prob_yes": 0.0, "detail": "bad latex"},
                ],
                "summary": {"total": 3},
            }

        hz = {"status": "ok", "scorer": {"model": "minicpm-ocr-jev", "backend": "vllm-serve-classify"}, "render": {"enabled": True, "mode": "persistent"}, "settings": {"threshold": 0.5, "max_items": 64}}
        with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
            jev_score, "http_get_json", lambda url, timeout=5.0: (hz, None)
        ), mock.patch.dict("os.environ", {}, clear=True):
            doc = jev_score.score_payloads(self._payload(), payloads_path="p.json", url="http://127.0.0.1:8030")
        self.assertEqual(doc["schema_version"], "jev-scores/1")
        self.assertEqual(doc["doc"], "doc1")
        self.assertEqual(doc["api_mode"], "rm_score")
        self.assertEqual(doc["endpoint"], "http://127.0.0.1:8030/v1/rm/score")
        self.assertEqual(doc["model"], "minicpm-ocr-jev")
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0]["body"]["input_form"], "ternary")
        self.assertEqual(posted[0]["body"]["items"][0]["case_id"], "p0-b0")
        self.assertEqual([s["block_id"] for s in doc["scores"]], ["p0-b0", "p0-b1"])
        self.assertEqual(doc["scores"][0]["region_score"], 0.91)
        self.assertEqual(doc["scores"][0]["model"], "minicpm-ocr-jev")
        self.assertEqual([f["block_id"] for f in doc["failed"]], ["p0-b2"])
        self.assertEqual(doc["summary"]["scored"], 2)
        self.assertEqual(doc["summary"]["failed"], 1)
        self.assertEqual(doc["render_env"]["render"], {"enabled": True, "mode": "persistent"})
        self.assertEqual(doc["render_env"]["healthz"]["status"], "ok")
        self.assertEqual(doc["render_env"]["healthz_url"], "http://127.0.0.1:8030/healthz")
        self.assertEqual(doc["render_env"]["api_mode"], "rm_score")

    def test_score_payloads_openai_chat_with_mock(self):
        posted = []

        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append({"url": url, "body": body, "api_key": api_key})
            content = json.dumps(
                {
                    "results": [
                        {"case_id": it["case_id"], "category": it["category"], "verdict": "scored", "prob_yes": 0.8, "detail": ""}
                        for it in body["minicpm_ocr_jev"]["items"]
                    ]
                }
            )
            return {"model": "minicpm-ocr-jev", "choices": [{"message": {"content": content}}]}

        with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
            jev_score, "http_get_json", lambda url, timeout=5.0: (None, "ConnectionRefusedError: x")
        ):
            doc = jev_score.score_payloads(
                self._payload(),
                api_mode="openai_chat",
                openai_url="https://api.modelbest.cn/v1/chat/completions",
                api_key="KEY",
                model="MiniCPM-OCR-Jev",
            )
        self.assertEqual(doc["api_mode"], "openai_chat")
        self.assertEqual(doc["model"], "minicpm-ocr-jev")
        self.assertEqual(posted[0]["api_key"], "KEY")
        self.assertEqual(posted[0]["url"], "https://api.modelbest.cn/v1/chat/completions")
        self.assertEqual(posted[0]["body"]["model"], "MiniCPM-OCR-Jev")
        self.assertIn("minicpm_ocr_jev", posted[0]["body"])
        self.assertEqual(doc["summary"]["scored"], 3)
        self.assertIsNone(doc["render_env"]["healthz"])
        self.assertIn("ConnectionRefusedError", doc["render_env"]["healthz_error"])

    def test_batching_multiple_requests(self):
        posted = []

        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append(len(body["items"]))
            return {
                "results": [
                    {"case_id": it["case_id"], "verdict": "scored", "prob_yes": 0.5, "detail": ""}
                    for it in body["items"]
                ]
            }

        items = [{"block_id": f"b{i}", "category": "text", "candidate": f"c{i}", "image_base64": "AA"} for i in range(5)]
        with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
            jev_score, "http_get_json", lambda url, timeout=5.0: (None, "err")
        ):
            doc = jev_score.score_payloads({"items": items}, batch_size=2)
        self.assertEqual(posted, [2, 2, 1])
        self.assertEqual(doc["summary"]["scored"], 5)
        self.assertEqual(len(doc["batches"]), 3)

    def test_connection_error_propagates(self):
        def boom(url, body, *, api_key=None, timeout=120.0):
            raise ConnectionError("cannot reach Jev service at x: refused")

        with mock.patch.object(jev_score, "http_post_json", boom), mock.patch.object(
            jev_score, "http_get_json", lambda url, timeout=5.0: (None, "err")
        ):
            with self.assertRaises(ConnectionError):
                jev_score.score_payloads(self._payload())

    def test_invalid_payload_raises_value_error(self):
        with self.assertRaises(ValueError):
            jev_score.score_payloads({"items": [{"block_id": ""}]})


class TestJevScoreCli(unittest.TestCase):
    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = jev_score.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_check_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"doc": "d", "items": _items()}), encoding="utf-8")
            rc, out, err = self._run(["--payloads", str(p), "--check-only"])
            self.assertEqual(rc, 0, err)
            plan = json.loads(out)
            self.assertTrue(plan["ok"])
            self.assertEqual(plan["items"], 3)
            self.assertEqual(plan["batch_count"], 1)
            self.assertEqual(plan["by_category"], {"text": 1, "table": 1, "formula": 1})
            self.assertIn("Relative ranking only", plan["note"])
            # invalid payload -> rc 1
            p.write_text(json.dumps({"items": [{"block_id": "x"}]}), encoding="utf-8")
            rc, out, err = self._run(["--payloads", str(p), "--check-only"])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["ok"])

    def test_check_service_mock(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"items": _items()}), encoding="utf-8")
            with mock.patch.object(jev_score, "http_get_json", lambda url, timeout=5.0: ({"status": "ok"}, None)):
                rc, out, err = self._run(["--payloads", str(p), "--check-service"])
            self.assertEqual(rc, 0)
            self.assertTrue(json.loads(out)["ok"])
            with mock.patch.object(jev_score, "http_get_json", lambda url, timeout=5.0: (None, "ConnectionRefusedError")):
                rc, out, err = self._run(["--payloads", str(p), "--check-service"])
            self.assertEqual(rc, 1)
            self.assertFalse(json.loads(out)["ok"])

    def test_score_cli_writes_output_and_reports_unreachable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"doc": "d", "items": _items()}), encoding="utf-8")
            out_path = Path(td) / "scores.json"
            # unreachable service -> rc 1 + hint, no output file
            def boom(url, body, *, api_key=None, timeout=120.0):
                raise ConnectionError("cannot reach Jev service at x: refused")

            with mock.patch.object(jev_score, "http_post_json", boom), mock.patch.object(
                jev_score, "http_get_json", lambda url, timeout=5.0: (None, "err")
            ):
                rc, out, err = self._run(["--payloads", str(p), "--out", str(out_path)])
            self.assertEqual(rc, 1)
            self.assertIn("not reachable", err)
            self.assertFalse(out_path.exists())
            # mocked service -> rc 0 + output
            def ok_post(url, body, *, api_key=None, timeout=120.0):
                return {"results": [{"case_id": it["case_id"], "verdict": "scored", "prob_yes": 0.5, "detail": ""} for it in body["items"]]}

            with mock.patch.object(jev_score, "http_post_json", ok_post), mock.patch.object(
                jev_score, "http_get_json", lambda url, timeout=5.0: ({"status": "ok", "scorer": {"model": "m"}}, None)
            ):
                rc, out, err = self._run(["--payloads", str(p), "--out", str(out_path), "--url", "http://127.0.0.1:8030"])
            self.assertEqual(rc, 0, err)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(doc["scores"]), 3)
            summary = json.loads(out.strip().splitlines()[-1])
            self.assertEqual(summary["scored"], 3)

    def test_missing_payloads_file(self):
        rc, out, err = self._run(["--payloads", "does-not-exist.json", "--check-only"])
        self.assertEqual(rc, 1)
        self.assertIn("ERROR", err)


class TestJevRank(unittest.TestCase):
    def test_normalize_and_similarity(self):
        self.assertEqual(jev_rank.normalize_text("<td>Hello</td>  <b>World</b>"), "hello world")
        self.assertEqual(jev_rank.text_similarity("Hello  World", "hello world"), 1.0)
        self.assertEqual(jev_rank.text_similarity("abc", "xyz"), 0.0)
        self.assertEqual(jev_rank.text_similarity("", "xyz"), 0.0)
        self.assertGreater(jev_rank.text_similarity("发票号 CTUS26030003", "发票号 CTUS26030003"), 0.99)

    def test_spearman(self):
        self.assertEqual(jev_rank.average_ranks([10, 20, 20, 30]), [1.0, 2.5, 2.5, 4.0])
        self.assertEqual(jev_rank.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertEqual(jev_rank.spearman([1, 2, 3, 4], [40, 30, 20, 10]), -1.0)
        self.assertIsNone(jev_rank.spearman([1], [2]))
        self.assertIsNone(jev_rank.spearman([1, 1, 1], [1, 2, 3]))
        self.assertIsNotNone(jev_rank.spearman([0.1, 0.9, 0.5], [0.2, 0.8, 0.4]))

    def test_pair_blocks_by_iou(self):
        paddle = [
            {"block_id": "p0-b0", "page": 0, "bbox": [0.1, 0.1, 0.5, 0.2]},
            {"block_id": "p0-b1", "page": 0, "bbox": [0.5, 0.5, 0.9, 0.9]},
            {"block_id": "p1-b0", "page": 1, "bbox": [0.1, 0.1, 0.5, 0.2]},
        ]
        ref = [
            {"id": "r0", "page": 0, "bbox": [0.11, 0.1, 0.51, 0.2], "text": "x"},
            {"id": "r1", "page": 0, "bbox": [0.0, 0.0, 0.05, 0.05], "text": "y"},  # no overlap
            {"id": "r2", "page": 1, "bbox": [0.1, 0.1, 0.5, 0.2], "text": "z"},
        ]
        paired = jev_rank.pair_blocks(paddle, ref, min_iou=0.3)
        self.assertEqual(len(paired), 3)
        self.assertEqual(paired[0][1]["id"], "r0")
        self.assertGreater(paired[0][2], 0.5)
        self.assertIsNone(paired[1][1])
        self.assertEqual(paired[2][1]["id"], "r2")

    def test_paddle_candidate_map_and_ref_items(self):
        paddle_ir = {
            "blocks": [
                {"id": "p0-b0", "page": 0, "type": "text", "bbox": [0, 0, 0.5, 0.1], "text": "hello"},
                {"id": "p0-b1", "page": 0, "type": "table", "bbox": [0, 0.2, 1, 0.8], "text": "1.8 html"},
                {"id": "p0-b2", "page": 0, "type": "image", "bbox": [0, 0.8, 1, 1], "text": ""},
            ],
            "tables": [{"id": "p0-t0", "page": 0, "block_id": "p0-b1", "bbox": [0, 0.2, 1, 0.8], "html": "<table>src</table>"}],
        }
        cands = jev_rank.paddle_candidate_map(paddle_ir)
        self.assertEqual(cands, {"p0-b0": "hello", "p0-b1": "<table>src</table>"})

        mineru_ir = {
            "blocks": [{"id": "m0", "page": 0, "type": "text", "bbox": [0, 0, 0.5, 0.1], "text": "hello"}],
            "tables": [{"id": "mt0", "page": 0, "bbox": [0, 0.2, 1, 0.8], "html": "<table>ref</table>"}],
        }
        ref_items = jev_rank.ref_items_from_document(mineru_ir)
        self.assertEqual({r["id"] for r in ref_items}, {"m0", "mt0"})
        # workbench document_blocks.json shape (page_idx / block_id)
        wb = {"blocks": [{"block_id": "w0", "page_idx": 1, "bbox": [0, 0, 0.2, 0.2], "text": "hi"}]}
        ref_items2 = jev_rank.ref_items_from_document(wb)
        self.assertEqual(ref_items2[0]["page"], 1)
        self.assertEqual(ref_items2[0]["id"], "w0")

    def test_run_rank_check(self):
        paddle_ir = {
            "blocks": [
                {"id": "p0-b0", "page": 0, "type": "text", "bbox": [0, 0, 0.5, 0.2], "text": "alpha beta"},
                {"id": "p0-b1", "page": 0, "type": "text", "bbox": [0, 0.3, 0.5, 0.5], "text": "gamma delta"},
                {"id": "p0-b2", "page": 0, "type": "text", "bbox": [0, 0.6, 0.5, 0.8], "text": "foo bar"},
            ]
        }
        ref = {
            "blocks": [
                {"id": "r0", "page": 0, "type": "text", "bbox": [0, 0, 0.5, 0.2], "text": "alpha beta"},
                {"id": "r1", "page": 0, "type": "text", "bbox": [0, 0.3, 0.5, 0.5], "text": "completely different"},
                {"id": "r2", "page": 0, "type": "text", "bbox": [0, 0.6, 0.5, 0.8], "text": "foo bar"},
            ]
        }
        scores_doc = {
            "doc": "d",
            "scores": [
                {"block_id": "p0-b0", "category": "text", "region_score": 0.95},
                {"block_id": "p0-b1", "category": "text", "region_score": 0.20},
                {"block_id": "p0-b2", "category": "text", "region_score": 0.70},
            ],
        }
        out = jev_rank.run_rank_check(scores_doc, paddle_ir, ref)
        self.assertEqual(out["schema_version"], "jev-rank-check/1")
        self.assertEqual(out["n_pairs"], 3)
        # scores [0.95, 0.20, 0.70] vs similarities [1.0, low, 1.0] (tie at 1.0) -> rho 0.866
        self.assertAlmostEqual(out["spearman"]["all"], 0.866, places=3)
        sims = {r["block_id"]: r["text_similarity"] for r in out["pairs"]}
        self.assertEqual(sims["p0-b0"], 1.0)
        self.assertLess(sims["p0-b1"], 0.5)
        self.assertEqual(sims["p0-b2"], 1.0)
        # ordering consistency: the mismatched block has the lowest score
        self.assertLess(
            next(r["region_score"] for r in out["pairs"] if r["block_id"] == "p0-b1"),
            next(r["region_score"] for r in out["pairs"] if r["block_id"] == "p0-b0"),
        )
        self.assertIn("Preliminary observation only", out["note"])

    def test_cli(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            (td / "scores.json").write_text(json.dumps({"scores": []}), encoding="utf-8")
            (td / "paddle.json").write_text(json.dumps({"blocks": []}), encoding="utf-8")
            (td / "ref.json").write_text(json.dumps({"blocks": []}), encoding="utf-8")
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                rc = jev_rank.main(
                    ["--scores", str(td / "scores.json"), "--paddle-ir", str(td / "paddle.json"),
                     "--reference", str(td / "ref.json"), "--out", str(td / "rank.json")]
                )
            self.assertEqual(rc, 0)
            self.assertTrue((td / "rank.json").is_file())
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = jev_rank.main(
                    ["--scores", str(td / "missing.json"), "--paddle-ir", str(td / "paddle.json"),
                     "--reference", str(td / "ref.json"), "--out", str(td / "rank.json")]
                )
            self.assertEqual(rc, 1)
            self.assertIn("ERROR", err.getvalue())


class TestJevRender(unittest.TestCase):
    def test_pil_render_produces_trimmed_png(self):
        from PIL import Image

        png = jev_render.render_text_pil("发票号 CTUS26030003\nCONTAINER NO: CICU8733994")
        self.assertTrue(png.startswith(b"\x89PNG"))
        with Image.open(io.BytesIO(png)) as im:
            self.assertGreater(im.width, 10)
            self.assertGreater(im.height, 10)
            # trimmed: no huge white margin beyond the 16px padding + content
            self.assertLess(im.width, jev_render.MAX_TEXT_WIDTH + 1)

    def test_pil_render_empty_and_long_text(self):
        png = jev_render.render_text_pil("")
        self.assertTrue(png.startswith(b"\x89PNG"))
        long_png = jev_render.render_text_pil("A" * 400)
        self.assertTrue(long_png.startswith(b"\x89PNG"))

    def test_resolve_renderer_pil_forced(self):
        fn, backend = jev_render.resolve_renderer("pil")
        self.assertEqual(backend, "pil_fallback")
        self.assertTrue(fn("x").startswith(b"\x89PNG"))

    def test_resolve_renderer_prefers_tracecell_when_importable(self):
        fake_pkg = types.ModuleType("tracecell")
        fake_mod = types.ModuleType("tracecell.render")
        fake_mod.render_text = lambda text: b"FAKE-TC-PNG:" + text.encode("utf-8")
        fake_pkg.render = fake_mod
        with mock.patch.dict(sys.modules, {"tracecell": fake_pkg, "tracecell.render": fake_mod}), mock.patch.object(
            jev_render, "playwright_available", lambda: True
        ):
            fn, backend = jev_render.resolve_renderer("auto")
            self.assertEqual(backend, "tracecell")
            self.assertEqual(fn("abc"), b"FAKE-TC-PNG:abc")
            fn2, backend2 = jev_render.resolve_renderer("tracecell")
            self.assertEqual(backend2, "tracecell")

    def test_auto_uses_pil_when_tracecell_importable_but_no_playwright(self):
        fake_pkg = types.ModuleType("tracecell")
        fake_mod = types.ModuleType("tracecell.render")
        fake_mod.render_text = lambda text: b"FAKE-TC-PNG"
        fake_pkg.render = fake_mod
        with mock.patch.dict(sys.modules, {"tracecell": fake_pkg, "tracecell.render": fake_mod}), mock.patch.object(
            jev_render, "playwright_available", lambda: False
        ):
            fn, backend = jev_render.resolve_renderer("auto")
            self.assertEqual(backend, "pil_fallback")
            self.assertTrue(fn("x").startswith(b"\x89PNG"))
            # explicit tracecell still forces the TraceCell renderer
            fn2, backend2 = jev_render.resolve_renderer("tracecell")
            self.assertEqual(backend2, "tracecell")
            self.assertEqual(fn2("x"), b"FAKE-TC-PNG")

    def test_resolve_renderer_tracecell_forced_missing_raises(self):
        with mock.patch.dict(sys.modules, {"tracecell": None, "tracecell.render": None}):
            with self.assertRaises(RuntimeError):
                jev_render.resolve_renderer("tracecell")
            fn, backend = jev_render.resolve_renderer("auto")
            self.assertEqual(backend, "pil_fallback")

    def test_degraded_categories(self):
        self.assertTrue(jev_render.render_degraded("table"))
        self.assertTrue(jev_render.render_degraded("formula"))
        self.assertFalse(jev_render.render_degraded("text"))


class TestJevSystemone(unittest.TestCase):
    def _payload(self):
        return {"doc": "doc1", "source_ir": "ir.json", "items": _items()}

    def test_api_mode_aliases(self):
        self.assertEqual(jev_score.normalize_api_mode("llama_cpp"), "systemone")
        self.assertEqual(jev_score.normalize_api_mode("systemone"), "systemone")
        self.assertEqual(jev_score.normalize_api_mode(None), "rm_score")
        with self.assertRaises(ValueError):
            jev_score.normalize_api_mode("bogus")

    def test_resolve_systemone_url(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            self.assertEqual(jev_score.resolve_systemone_url(), "http://127.0.0.1:18499/v1/systemone")
            self.assertEqual(
                jev_score.resolve_systemone_url("http://127.0.0.1:18499"), "http://127.0.0.1:18499/v1/systemone"
            )
            self.assertEqual(
                jev_score.resolve_systemone_url("http://127.0.0.1:18499/v1"), "http://127.0.0.1:18499/v1/systemone"
            )
            self.assertEqual(
                jev_score.resolve_systemone_url("http://127.0.0.1:18499/v1/systemone"),
                "http://127.0.0.1:18499/v1/systemone",
            )
            self.assertEqual(jev_score.llama_base_url("http://127.0.0.1:18499/v1/systemone"), "http://127.0.0.1:18499")
            self.assertEqual(
                jev_score.healthz_url_for("http://127.0.0.1:18499/v1/systemone"), "http://127.0.0.1:18499/healthz"
            )
        with mock.patch.dict("os.environ", {"JEV_SYSTEMONE_URL": "http://127.0.0.1:19999/v1/systemone"}, clear=True):
            self.assertEqual(jev_score.resolve_systemone_url(), "http://127.0.0.1:19999/v1/systemone")

    def test_build_systemone_request_image_order(self):
        item = {
            "block_id": "p0-b0",
            "category": "text",
            "candidate": "hello",
            "image_base64": "T1JJRw==",
        }
        body = jev_score.build_systemone_request(item, b"\x89PNG-RENDER")
        self.assertEqual(body["state"], "hello")
        self.assertEqual(len(body["files"]), 2)
        # original crop FIRST, rendered candidate SECOND
        self.assertEqual(body["files"][0], "data:image/png;base64,T1JJRw==")
        self.assertTrue(body["files"][1].startswith("data:image/png;base64,"))
        self.assertNotEqual(body["files"][0], body["files"][1])
        self.assertEqual(
            body["questions"], {"consistency": {"type": "choice", "criteria": {"0": None, "1": None}}}
        )

    def test_parse_systemone_response(self):
        ok = {"answers": {"consistency": {"probabilities": {"0": 0.05, "1": 0.95}}}}
        self.assertAlmostEqual(jev_score.parse_systemone_response(ok), 0.95)
        with self.assertRaises(ValueError):
            jev_score.parse_systemone_response({"answers": {}})
        with self.assertRaises(ValueError):
            jev_score.parse_systemone_response({"answers": {"consistency": {"probabilities": {"1": 1.5}}}})
        with self.assertRaises(ValueError):
            jev_score.parse_systemone_response("nope")

    def _fake_env(self, posted, *, response=None, render_backend="pil_fallback"):
        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append({"url": url, "body": body, "timeout": timeout})
            if callable(response):
                return response(body)
            return response or {"answers": {"consistency": {"probabilities": {"0": 0.1, "1": 0.9}}}}

        def fake_get(url, timeout=5.0):
            if url.endswith("/health"):
                return {"status": "ok"}, None
            if url.endswith("/v1/models"):
                return {"data": [{"id": "MiniCPM-OCR-Jev-Q4_K_M.gguf"}]}, None
            return None, "err"

        def fake_resolve_renderer(mode="auto", tracecell_src=None):
            return (lambda text: b"R:" + text.encode("utf-8")), render_backend

        return (
            mock.patch.object(jev_score, "http_post_json", fake_post),
            mock.patch.object(jev_score, "http_get_json", fake_get),
            mock.patch.object(jev_render, "resolve_renderer", fake_resolve_renderer),
        )

    def test_score_payloads_systemone(self):
        posted = []
        p1, p2, p3 = self._fake_env(posted)
        with p1, p2, p3, mock.patch.dict("os.environ", {}, clear=True):
            doc = jev_score.score_payloads(self._payload(), api_mode="systemone", jobs=1)
        self.assertEqual(doc["api_mode"], "systemone")
        self.assertEqual(doc["endpoint"], "http://127.0.0.1:18499/v1/systemone")
        self.assertEqual(doc["model"], "MiniCPM-OCR-Jev-Q4_K_M.gguf")
        self.assertEqual(len(posted), 3)
        # request bodies: image order original->rendered, state=candidate
        b0 = posted[0]["body"]
        self.assertEqual(b0["state"], "hello world")
        self.assertEqual(b0["files"][0], "data:image/png;base64,AAAA")
        self.assertTrue(b0["files"][1].startswith("data:image/png;base64,"))
        self.assertEqual(doc["summary"]["scored"], 3)
        by_id = {s["block_id"]: s for s in doc["scores"]}
        self.assertTrue(by_id["p0-b0"]["render_degraded"] is False)
        self.assertTrue(by_id["p0-b1"]["render_degraded"] is True)  # table -> degraded
        self.assertTrue(by_id["p0-b2"]["render_degraded"] is True)  # formula -> degraded
        self.assertEqual(by_id["p0-b0"]["render_backend"], "pil_fallback")
        self.assertEqual(by_id["p0-b0"]["region_score"], 0.9)
        self.assertEqual(by_id["p0-b0"]["verdict"], "scored")
        re_ = doc["render_env"]
        self.assertEqual(re_["image_order"], ["original_block_crop", "rendered_candidate_text"])
        self.assertEqual(re_["render_backend"], "pil_fallback")
        self.assertEqual(re_["health"]["status"], "ok")
        self.assertEqual(re_["render_params"]["font_size"], 18)
        self.assertIn("systemone", doc["summary"]["note"])
        self.assertIn("degraded", doc["summary"]["note"])

    def test_systemone_failures_and_zero_probability(self):
        posted = []

        def response(body):
            if body["state"] == "hello world":
                return {"answers": {"consistency": {"probabilities": {"1": 0.0}}}}  # 0.0 -> failed
            if body["state"].startswith("<table"):
                return {"wrong": "shape"}  # parse error
            raise RuntimeError("HTTP 500: forward_error")

        p1, p2, p3 = self._fake_env(posted, response=response)
        with p1, p2, p3:
            doc = jev_score.score_payloads(self._payload(), api_mode="systemone", jobs=1)
        self.assertEqual(doc["scores"], [])
        self.assertEqual(len(doc["failed"]), 3)
        verdicts = {f["block_id"]: f["verdict"] for f in doc["failed"]}
        self.assertEqual(verdicts["p0-b0"], "scored")  # 0.0 probability dropped
        self.assertEqual(verdicts["p0-b1"], "parse_error")
        self.assertEqual(verdicts["p0-b2"], "systemone_error")

    def test_systemone_resume_skips_scored_items(self):
        posted = []
        existing = {
            "scores": [
                {"block_id": "p0-b0", "category": "text", "candidate_digest": {}, "candidate_chars": 11,
                 "region_score": 0.42, "verdict": "scored", "detail": "", "model": "m",
                 "render_backend": "pil_fallback", "render_degraded": False}
            ],
            "failed": [],
        }
        p1, p2, p3 = self._fake_env(posted)
        with p1, p2, p3:
            doc = jev_score.score_payloads(
                self._payload(), api_mode="systemone", jobs=1, existing_doc=existing
            )
        self.assertEqual(len(posted), 2)  # p0-b0 skipped
        scored_ids = [s["block_id"] for s in doc["scores"]]
        self.assertEqual(scored_ids, ["p0-b0", "p0-b1", "p0-b2"])
        self.assertEqual(doc["scores"][0]["region_score"], 0.42)  # prior score kept
        self.assertEqual(doc["summary"]["total_items"], 3)

    def test_systemone_on_progress_and_concurrency(self):
        posted = []
        progress = []
        lock = __import__("threading").Lock()

        def response(body):
            return {"answers": {"consistency": {"probabilities": {"1": 0.5}}}}

        p1, p2, p3 = self._fake_env(posted, response=response)
        with p1, p2, p3:
            doc = jev_score.score_payloads(
                self._payload(), api_mode="systemone", jobs=3, on_progress=lambda d: progress.append(len(d["scores"]))
            )
        self.assertEqual(len(posted), 3)
        self.assertEqual(len(doc["scores"]), 3)
        self.assertEqual(sorted(progress), [1, 2, 3])

    def test_systemone_connection_error_with_partial_flush(self):
        posted = []
        calls = {"n": 0}

        def response(body):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"answers": {"consistency": {"probabilities": {"1": 0.7}}}}
            raise ConnectionError("cannot reach Jev service at x: refused")

        progress = []
        p1, p2, p3 = self._fake_env(posted, response=response)
        with p1, p2, p3:
            with self.assertRaises(ConnectionError):
                jev_score.score_payloads(
                    self._payload(), api_mode="systemone", jobs=1,
                    on_progress=lambda d: progress.append([s["block_id"] for s in d["scores"]]),
                )
        self.assertTrue(progress)  # the completed item was flushed before aborting
        self.assertEqual(progress[-1], ["p0-b0"])

    def test_systemone_check_only_and_cli(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"doc": "d", "items": _items()}), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(jev_render, "resolve_renderer", lambda mode="auto", tracecell_src=None: (lambda t: b"x", "pil_fallback")):
                with redirect_stdout(out), redirect_stderr(err):
                    rc = jev_score.main(["--payloads", str(p), "--api", "systemone", "--check-only"])
            self.assertEqual(rc, 0, err.getvalue())
            plan = json.loads(out.getvalue())
            self.assertEqual(plan["api_mode"], "systemone")
            self.assertEqual(plan["request_mode"], "one_request_per_item")
            self.assertEqual(plan["jobs"], 4)
            self.assertEqual(plan["render_backend"], "pil_fallback")
            self.assertEqual(plan["degraded_items"], 2)  # table + formula
            self.assertEqual(plan["image_order"], ["original_block_crop", "rendered_candidate_text"])
            self.assertIn("systemone", plan["note"])

            # normal run mocked -> writes output
            posted = []

            def fake_post(url, body, *, api_key=None, timeout=120.0):
                posted.append(url)
                return {"answers": {"consistency": {"probabilities": {"1": 0.8}}}}

            out_path = Path(td) / "scores.json"
            out = io.StringIO()
            with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
                jev_score, "http_get_json", lambda url, timeout=5.0: (None, "err")
            ), mock.patch.object(jev_render, "resolve_renderer", lambda mode="auto", tracecell_src=None: (lambda t: b"x", "pil_fallback")):
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    rc = jev_score.main(
                        ["--payloads", str(p), "--api", "systemone", "--out", str(out_path), "--jobs", "1", "--timeout", "5"]
                    )
            self.assertEqual(rc, 0)
            self.assertEqual(posted, ["http://127.0.0.1:18499/v1/systemone"] * 3)
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["summary"]["scored"], 3)
            self.assertEqual(doc["render_env"]["render_backend"], "pil_fallback")

            # unreachable service -> rc 1 + llama-server hint
            def conn_boom(url, body, *, api_key=None, timeout=120.0):
                raise ConnectionError("cannot reach Jev service at x: refused")

            err = io.StringIO()
            with mock.patch.object(jev_score, "http_post_json", conn_boom), mock.patch.object(
                jev_score, "http_get_json", lambda url, timeout=5.0: (None, "err")
            ), mock.patch.object(jev_render, "resolve_renderer", lambda mode="auto", tracecell_src=None: (lambda t: b"x", "pil_fallback")):
                with redirect_stdout(io.StringIO()), redirect_stderr(err):
                    rc = jev_score.main(["--payloads", str(p), "--api", "systemone", "--out", str(Path(td) / "x.json"), "--jobs", "1"])
            self.assertEqual(rc, 1)
            self.assertIn("llama-server", err.getvalue())

    def test_systemone_check_service_mock(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"items": _items()}), encoding="utf-8")
            with mock.patch.object(jev_score, "http_get_json", lambda url, timeout=5.0: ({"status": "ok"}, None)):
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    rc = jev_score.main(["--payloads", str(p), "--api", "systemone", "--check-service"])
            self.assertEqual(rc, 0)
            res = json.loads(out.getvalue())
            self.assertTrue(res["ok"])
            self.assertEqual(res["url"], "http://127.0.0.1:18499/health")


class TestJevSdkService18500(unittest.TestCase):
    """SDK scoring service on 18500: same flat /v1/rm/score contract, different /healthz shape."""

    SDK_HEALTHZ = {
        "status": "ok",
        "served_model": "C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf",
        "render": {"mode": "persistent", "browsers": 1, "pipeline": "v8.5", "katex": "0.16.47"},
        "input_forms": {"supported": ["ternary"], "template_md5": "9aab68e8ba8ab4da17ba9752bddb199c"},
        "prompt_selfcheck": {"passed": True, "source": "server_template"},
        "threshold_default": 0.5,
    }

    def test_rm_score_against_sdk_healthz_shape(self):
        posted = []

        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append({"url": url, "body": body})
            return {
                "results": [
                    {"case_id": "p0-b0", "category": "text", "verdict": "scored", "prob_yes": 0.78, "prob_no": 0.22, "detail": ""},
                    {"case_id": "p0-b1", "category": "table", "verdict": "scored", "prob_yes": 0.39, "prob_no": 0.61, "detail": ""},
                    {"case_id": "p0-b2", "category": "formula", "verdict": "precheck_reject", "prob_yes": 0.0, "prob_no": None, "detail": "katex"},
                ],
                "summary": {"total": 3, "scored": 2, "precheck_reject": 1, "render_error": 0, "pass_rate": 2 / 3, "throughput_rate": 2 / 3, "threshold_used": 0.5},
            }

        with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
            jev_score, "http_get_json", lambda url, timeout=5.0: (self.SDK_HEALTHZ, None)
        ), mock.patch.dict("os.environ", {}, clear=True):
            doc = jev_score.score_payloads(
                {"doc": "doc1", "items": _items()},
                api_mode="rm_score",
                url="http://127.0.0.1:18500",
            )
        self.assertEqual(doc["api_mode"], "rm_score")
        self.assertEqual(doc["endpoint"], "http://127.0.0.1:18500/v1/rm/score")  # base URL auto-completed
        self.assertEqual(doc["model"], "C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf")
        # request body shape unchanged (flat input_form + items, base64 without data: prefix)
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0]["url"], "http://127.0.0.1:18500/v1/rm/score")
        self.assertEqual(posted[0]["body"]["input_form"], "ternary")
        self.assertEqual(posted[0]["body"]["items"][0], {"case_id": "p0-b0", "image": "AAAA", "ocr_text": "hello world", "category": "text"})
        # healthz shape from the SDK service preserved in render_env
        re_ = doc["render_env"]
        self.assertEqual(re_["served_model"], "C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf")
        self.assertEqual(re_["render"]["pipeline"], "v8.5")
        self.assertEqual(re_["render"]["katex"], "0.16.47")
        self.assertEqual(re_["prompt_selfcheck"]["passed"], True)
        self.assertEqual(re_["threshold_default"], 0.5)
        self.assertEqual(re_["healthz"]["input_forms"]["template_md5"], "9aab68e8ba8ab4da17ba9752bddb199c")
        self.assertEqual(doc["summary"]["scored"], 2)
        self.assertEqual(doc["summary"]["failed"], 1)
        self.assertEqual([s["block_id"] for s in doc["scores"]], ["p0-b0", "p0-b1"])
        self.assertEqual(doc["scores"][1]["region_score"], 0.39)
        self.assertEqual(doc["scores"][1]["model"], "C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf")
        self.assertEqual(doc["failed"][0]["verdict"], "precheck_reject")

    def test_cli_rm_score_with_sdk_url(self):
        posted = []

        def fake_post(url, body, *, api_key=None, timeout=120.0):
            posted.append(url)
            return {"results": [{"case_id": it["case_id"], "verdict": "scored", "prob_yes": 0.5, "detail": ""} for it in body["items"]]}

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "payloads.json"
            p.write_text(json.dumps({"doc": "d", "items": _items()}), encoding="utf-8")
            out_path = Path(td) / "scores.json"
            with mock.patch.object(jev_score, "http_post_json", fake_post), mock.patch.object(
                jev_score, "http_get_json", lambda url, timeout=5.0: (self.SDK_HEALTHZ, None)
            ):
                out, err = io.StringIO(), io.StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    rc = jev_score.main(["--payloads", str(p), "--api", "rm_score", "--url", "http://127.0.0.1:18500", "--out", str(out_path)])
            self.assertEqual(rc, 0, err.getvalue())
            self.assertEqual(posted, ["http://127.0.0.1:18500/v1/rm/score"])
            doc = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(doc["summary"]["scored"], 3)
            self.assertEqual(doc["model"], "C:/models/minicpm-ocr/jev/MiniCPM-OCR-Jev-Q8_0.gguf")


if __name__ == "__main__":
    unittest.main()
