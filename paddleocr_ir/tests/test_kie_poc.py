"""Offline tests for the PP-ChatOCRv4 KIE feasibility POC (issue #8 item 31)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from paddleocr_ir import kie_poc


def _ir():
    return {
        "blocks": [
            {"id": "p0-b0", "type": "doc_title", "source_label": "doc_title", "text": "Proforma Invoice\nNo.4200027963"},
            {"id": "p0-b1", "type": "text", "source_label": "text", "text": "Date 12/03/2026"},
            {"id": "p0-b2", "type": "text", "source_label": "text", "text": "Date 12/03/2026"},
            {"id": "p0-b3", "type": "table", "source_label": "table", "text": "<table>x</table>"},
            {"id": "p0-b4", "type": "formula", "source_label": "display_formula", "text": "$$x$$"},
            {"id": "p0-b5", "type": "seal", "source_label": "seal", "text": "业务专用章"},
            {"id": "p0-b6", "type": "text", "source_label": "text", "text": "   "},
        ],
        "tables": [
            {"id": "p0-t0", "html": "<table>grid</table>", "html_vl18": "<table>native</table>"},
            {"id": "p1-t0", "html": "<table>second</table>", "html_vl18": "<table>second_native</table>"},
        ],
        "table_cells": [
            {"id": "p0-t0-r0c0", "table_id": "p0-t0", "text": "Total"},
            {"id": "p0-t0-r0c1", "table_id": "p0-t0", "text": "105,802.60"},
            {"id": "p0-t0-r1c0", "table_id": "p0-t0", "text": " "},
            {"id": "p1-t0-r0c0", "table_id": "p1-t0", "text": "Other"},
        ],
    }


class TestKieHelpers(unittest.TestCase):
    def test_format_key(self):
        self.assertEqual(kie_poc.format_key("a,b"), ["a", "b"])
        self.assertEqual(kie_poc.format_key("a，b, c"), ["a", "b", " c"])  # mirrors PP_ChatOCRv4 (no strip)
        self.assertEqual(kie_poc.format_key(["x", "y\xa0z"]), ["x", "y z"])
        self.assertEqual(kie_poc.format_key(""), [])
        self.assertEqual(kie_poc.format_key(None), [])

    def test_build_visual_info_from_ir(self):
        vi = kie_poc.build_visual_info_from_ir(_ir())
        ntd = vi["normal_text_dict"]
        # table/formula skipped; empty text skipped; same-label blocks merged
        self.assertEqual(sorted(ntd), ["words in doc_title", "words in seal", "words in text"])
        self.assertEqual(ntd["words in doc_title"], "Proforma Invoice\nNo.4200027963")
        self.assertEqual(ntd["words in text"], "Date 12/03/2026\n Date 12/03/2026")
        self.assertEqual(ntd["words in seal"], "业务专用章")
        self.assertEqual(vi["table_html_list"], ["<table>grid</table>", "<table>second</table>"])
        self.assertEqual(vi["table_text_list"], ["Total 105,802.60", "Other"])
        self.assertEqual(vi["table_nei_text_list"], ["", ""])
        vi2 = kie_poc.build_visual_info_from_ir(_ir(), table_html="html_vl18")
        self.assertEqual(vi2["table_html_list"], ["<table>native</table>", "<table>second_native</table>"])

    def test_related_text_format(self):
        vi = kie_poc.build_visual_info_from_ir(_ir())
        txt = kie_poc.related_text_from_visual_info(vi)
        self.assertIn("words in doc_title：Proforma Invoice", txt)
        self.assertTrue(txt.endswith("\n"))

    def test_merge_parsed_results(self):
        remaining = ["a", "b", "c"]
        final = {}
        consumed = kie_poc.merge_parsed_results(
            {"a": "1", "b": "未知", "c": "3", "zzz": "9", "x": "未找到关键信息"}, remaining, final
        )
        self.assertEqual(consumed, ["a", "c"])
        self.assertEqual(final, {"a": "1", "c": "3"})
        self.assertEqual(remaining, ["b"])


class _FakeBot:
    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def generate_chat_results(self, prompt, **kw):
        self.prompts.append(prompt)
        ans = self.answers.pop(0)
        if isinstance(ans, Exception):
            raise ans
        if isinstance(ans, dict):
            return ans
        return {"content": ans, "reasoning_content": None}

    def fix_llm_result_format(self, content):
        try:
            return json.loads(content)
        except Exception:
            return {}


class _FakePE:
    def __init__(self, prefix):
        self.prefix = prefix
        self.calls = []

    def generate_prompt(self, text_content, key_list):
        self.calls.append((text_content, list(key_list)))
        return f"{self.prefix}|{text_content}|{list(key_list)}"


class TestRunKie(unittest.TestCase):
    def _factory(self, bot, tpe, tabpe, captured):
        def factory(*, model, base_url, api_key):
            captured.update(model=model, base_url=base_url, api_key=api_key)
            return bot, tpe, tabpe

        return factory

    def test_text_and_table_merge(self):
        bot = _FakeBot([
            '{"发票号码": "4200027963", "开票日期": "未知"}',
            '{"开票日期": "12/03/2026", "价税合计": "105,802.60 USD"}',
        ])
        tpe, tabpe = _FakePE("TEXT"), _FakePE("TABLE")
        captured = {}
        res = kie_poc.run_kie(
            _ir(), ["发票号码", "开票日期", "价税合计"],
            model="m", base_url="http://127.0.0.1:8080/v1", api_key="local",
            components_factory=self._factory(bot, tpe, tabpe, captured),
            log=lambda m: None,
        )
        self.assertEqual(captured, {"model": "m", "base_url": "http://127.0.0.1:8080/v1", "api_key": "local"})
        self.assertTrue(res["ok"])
        self.assertEqual(res["chat_res"], {"发票号码": "4200027963", "开票日期": "12/03/2026", "价税合计": "105,802.60 USD"})
        self.assertEqual(res["missing_keys"], [])
        # text stage asked all 3 keys; table stage only the remaining 2
        self.assertEqual(tpe.calls[0][1], ["发票号码", "开票日期", "价税合计"])
        self.assertEqual(tabpe.calls[0][1], ["开票日期", "价税合计"])
        self.assertEqual(len(res["stages"]["tables"]), 1)  # second table stops once all keys found
        self.assertIn("raw_content", res["stages"]["text"])
        self.assertIn("seconds", res["stages"]["text"])

    def test_full_length_table_skipped_and_missing_keys(self):
        ir = _ir()
        ir["tables"][0]["html"] = "<table>" + "x" * 4000 + "</table>"
        bot = _FakeBot(['{"发票号码": "4200027963"}', '{"发票号码": "dup"}'])
        tpe, tabpe = _FakePE("TEXT"), _FakePE("TABLE")
        res = kie_poc.run_kie(
            ir, ["发票号码", "开票日期"],
            model="m", base_url="http://x/v1",
            min_characters=3500,
            components_factory=self._factory(bot, tpe, tabpe, {}),
            log=lambda m: None,
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["chat_res"], {"发票号码": "4200027963"})
        self.assertEqual(res["missing_keys"], ["开票日期"])
        stages = res["stages"]["tables"]
        self.assertEqual(len(stages), 2)
        self.assertIn("skipped", stages[0])
        # second (short) table gets only the remaining key
        self.assertEqual(tabpe.calls[0][1], ["开票日期"])
        self.assertEqual(tpe.calls[0][1], ["发票号码", "开票日期"])

    def test_empty_keys_and_llm_failure(self):
        res = kie_poc.run_kie(_ir(), "", model="m", base_url="http://x/v1", log=lambda m: None)
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "empty key_list")
        bot = _FakeBot([RuntimeError("boom"), _FakeBot.__init__ and {"content": None, "reasoning_content": None}])
        tpe, tabpe = _FakePE("TEXT"), _FakePE("TABLE")
        res2 = kie_poc.run_kie(
            _ir(), ["k"],
            model="m", base_url="http://x/v1",
            components_factory=self._factory(bot, tpe, tabpe, {}),
            log=lambda m: None,
        )
        self.assertFalse(res2["ok"])
        self.assertIn("boom", res2["stages"]["text"]["error"])
        self.assertEqual(res2["missing_keys"], ["k"])

    def test_main_cli_unreachable_returns_2(self):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            rc = kie_poc.main(["--list-models", "--base-url", "http://127.0.0.1:1/v1"])
        self.assertEqual(rc, 2)
        self.assertIn("ERROR", out.getvalue())

    def test_main_cli_with_mocked_components(self):
        with tempfile.TemporaryDirectory() as td:
            irp = Path(td) / "ocr_ir.json"
            irp.write_text(json.dumps(_ir()), encoding="utf-8")
            outp = Path(td) / "out" / "res.json"
            bot = _FakeBot(['{"发票号码": "4200027963"}'])
            tpe, tabpe = _FakePE("TEXT"), _FakePE("TABLE")

            def fake_load(**kw):
                return bot, tpe, tabpe

            orig = kie_poc._load_paddlex_kie_components
            kie_poc._load_paddlex_kie_components = fake_load
            try:
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    rc = kie_poc.main([
                        "--ir", str(irp), "--keys", "发票号码,开票日期",
                        "--base-url", "http://127.0.0.1:8080/v1", "--model", "local-model",
                        "--out", str(outp), "--drop-prompts",
                    ])
            finally:
                kie_poc._load_paddlex_kie_components = orig
            self.assertEqual(rc, 0)
            data = json.loads(outp.read_text(encoding="utf-8"))
            self.assertEqual(data["chat_res"], {"发票号码": "4200027963"})
            self.assertEqual(data["missing_keys"], ["开票日期"])
            self.assertNotIn("prompt", data["stages"]["text"])


if __name__ == "__main__":
    unittest.main()
