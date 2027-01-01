"""PP-ChatOCRv4-style KIE POC against a local OpenAI-compatible LLM.

Issue #8 item 31 (evaluation POC; **not** wired into the main CLI and does not
change any existing profile/capabilities).

What it does
------------
Replicates ``PP_ChatOCRv4_Pipeline.chat()`` (the text + table KIE part) using
PaddleX's own ``OpenAIBotChat`` and ``GenerateKIEPrompt`` components, without
needing the ``paddlex[ie]`` extras, the PP-DocBee MLLM, the vector retriever or
the ChatOCRv4 layout parser:

  * OCR text and table HTML are taken from an existing ``ocr_ir.json``
    (:func:`build_visual_info_from_ir`, equivalent to ChatOCRv4's
    ``decode_visual_result``: table/formula blocks are skipped for the text
    prompt, tables use the HTML list);
  * the same two prompts as PP-ChatOCRv4 (``text_kie_prompt_v2`` over the
    joined "words in <label>" text, ``table_kie_prompt_v2`` per table HTML
    whose length fits ``min_characters - 500``) are sent to the chat model via
    ``openai`` (installed in the venv);
  * the LLM answers are parsed with ``OpenAIBotChat.fix_llm_result_format`` and
    merged exactly like the pipeline (values in FAILED_RESULTS are ignored,
    found keys are removed before the next stage).

The official ``PPChatOCRv4Doc`` pipeline class requires the ``paddlex[ie]``
extra (langchain / langchain-openai / qianfan / ...) which is not installed in
this venv; this POC only relies on ``openai`` + the prompt engineering
components, all of which are already present.

Usage::

    python -m paddleocr_ir.kie_poc \
        --ir samples/ir/invoice1_cells_rot/ocr_ir.json \
        --keys "发票号码,开票日期,价税合计" \
        --base-url http://127.0.0.1:8080/v1 \
        [--model <model-id>] [--api-key local] \
        [--table-html html|html_vl18] [--min-characters 3500] \
        [--out samples/kie_poc/invoice1_kie.json]

If ``--model`` is omitted the first model id from ``GET {base_url}/models`` is
used (``--list-models`` prints the available ids and exits).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Mirror PP_ChatOCRv4_Pipeline.chat(): values treated as failed answers are not
# merged; keys with these values may be retried by the next (table) stage.
FAILED_RESULTS = ("大模型调用失败", "未知", "未找到关键信息", "None", "")
TABLE_STRUCTURE_LEN_MAX = 500
DEFAULT_MIN_CHARACTERS = 3500
KIE_SKIP_BLOCK_TYPES = ("table", "formula")


def format_key(key_list: Any) -> List[str]:
    """Same key normalisation as ``PP_ChatOCRv4_Pipeline.format_key``."""
    if key_list == "" or key_list is None:
        return []
    if isinstance(key_list, list):
        return [str(k).replace("\xa0", " ") for k in key_list]
    if isinstance(key_list, str):
        import re

        text = re.sub(r"[\t\n\r\f\v]", "", key_list)
        text = text.replace("，", ",")
        return text.split(",")
    return []


def build_visual_info_from_ir(
    ir: Dict[str, Any], *, table_html: str = "html"
) -> Dict[str, Any]:
    """Build ChatOCRv4 ``visual_info`` from an ocr-ir/1 document.

    ``normal_text_dict`` mirrors ``decode_visual_result``: blocks labelled
    table/formula are skipped; everything else is grouped under
    ``"words in <label>"`` in reading order (label = ``source_label`` or
    ``type``).  Tables are exposed as ``table_html_list`` (``tables[].html`` or
    ``tables[].html_vl18``) and ``table_text_list`` (joined cell texts);
    ``table_nei_text_list`` is empty (the IR does not carry table-neighbour
    text; ChatOCRv4 only appends it as extra context).
    """
    html_key = "html_vl18" if table_html == "html_vl18" else "html"
    normal_text_dict: Dict[str, str] = {}
    for blk in ir.get("blocks") or []:
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "")
        if btype in KIE_SKIP_BLOCK_TYPES:
            continue
        text = blk.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        label = str(blk.get("source_label") or btype or "unknown")
        key = f"words in {label}"
        if key not in normal_text_dict:
            normal_text_dict[key] = text
        else:
            normal_text_dict[key] += f"\n {text}"

    tables = [t for t in (ir.get("tables") or []) if isinstance(t, dict)]
    cells_by_table: Dict[str, List[str]] = {}
    for c in ir.get("table_cells") or []:
        if not isinstance(c, dict):
            continue
        tid = c.get("table_id")
        text = c.get("text")
        if isinstance(tid, str) and isinstance(text, str) and text.strip():
            cells_by_table.setdefault(tid, []).append(text.strip())

    table_html_list: List[str] = []
    table_text_list: List[str] = []
    table_nei_text_list: List[str] = []
    for t in tables:
        html = t.get(html_key)
        if not isinstance(html, str):
            html = ""
        table_html_list.append(html)
        table_text_list.append(" ".join(cells_by_table.get(str(t.get("id")), [])))
        table_nei_text_list.append("")
    return {
        "normal_text_dict": normal_text_dict,
        "table_text_list": table_text_list,
        "table_html_list": table_html_list,
        "table_nei_text_list": table_nei_text_list,
    }


def related_text_from_visual_info(visual_info: Dict[str, Any]) -> str:
    """Join normal text exactly like ``get_related_normal_text(use_vector_retrieval=False)``."""
    parts: List[str] = []
    for key, text in (visual_info.get("normal_text_dict") or {}).items():
        parts.append(f"{key}：{text}\n")
    return "".join(parts)


def merge_parsed_results(
    parsed: Dict[str, Any], key_list: List[str], final_results: Dict[str, Any]
) -> List[str]:
    """Merge parsed answers like ``generate_and_merge_chat_results``.

    Returns the keys that were consumed (removed from the remaining key list).
    ``key_list`` is mutated in place (remaining keys only).
    """
    consumed: List[str] = []
    if not isinstance(parsed, dict):
        return consumed
    for key, value in parsed.items():
        if value not in FAILED_RESULTS and key in key_list:
            key_list.remove(key)
            final_results[key] = value
            consumed.append(key)
    return consumed


def list_models(base_url: str, *, api_key: str = "local", timeout: float = 10.0) -> List[str]:
    """GET ``{base_url}/models`` and return the model ids (empty on failure)."""
    url = base_url.rstrip("/") + "/models"
    req = urllib.request.Request(
        url, headers={"Authorization": f"Bearer {api_key}"}, method="GET"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    ids: List[str] = []
    for item in (data.get("data") or []) if isinstance(data, dict) else []:
        if isinstance(item, dict) and isinstance(item.get("id"), str):
            ids.append(item["id"])
    return ids


def _load_paddlex_kie_components(
    *, model: str, base_url: str, api_key: str
) -> Tuple[Any, Any, Any]:
    """Create (chat_bot, text_prompt, table_prompt) via PaddleX components."""
    from paddlex.inference import load_pipeline_config
    from paddlex.inference.pipelines import create_chat_bot, create_prompt_engineering

    cfg = load_pipeline_config("PP-ChatOCRv4-doc")
    sub = cfg.get("SubModules", {})
    prompts = sub.get("PromptEngneering", {})
    text_pe = create_prompt_engineering(prompts["KIE_CommonText"])
    table_pe = create_prompt_engineering(prompts["KIE_Table"])
    chat_bot = create_chat_bot(
        {
            "module_name": "chat_bot",
            "model_name": model,
            "base_url": base_url,
            "api_type": "openai",
            "api_key": api_key,
        }
    )
    return chat_bot, text_pe, table_pe


def run_kie(
    ir: Dict[str, Any],
    key_list: Any,
    *,
    model: str,
    base_url: str,
    api_key: str = "local",
    table_html: str = "html",
    min_characters: int = DEFAULT_MIN_CHARACTERS,
    components_factory=None,
    log=print,
) -> Dict[str, Any]:
    """Run the PP-ChatOCRv4 text + table KIE prompt loop on an ocr-ir/1 document.

    ``components_factory(model=..., base_url=..., api_key=...)`` returns
    ``(chat_bot, text_pe, table_pe)``; tests may inject a fake.
    """
    keys = format_key(key_list)
    result: Dict[str, Any] = {
        "ok": False,
        "error": None,
        "llm": {"base_url": base_url, "model": model},
        "keys_requested": list(keys),
        "chat_res": {},
        "missing_keys": [],
        "stages": {"text": None, "tables": []},
        "timing": {},
    }
    if not keys:
        result["error"] = "empty key_list"
        return result

    t0 = time.time()
    factory = components_factory or _load_paddlex_kie_components
    chat_bot, text_pe, table_pe = factory(
        model=model, base_url=base_url, api_key=api_key
    )
    result["timing"]["init_seconds"] = round(time.time() - t0, 3)

    visual_info = build_visual_info_from_ir(ir, table_html=table_html)
    related_text = related_text_from_visual_info(visual_info)
    if len(related_text) > min_characters:
        log(
            f"[kie_poc] warning: OCR text length {len(related_text)} > min_characters "
            f"{min_characters}; the LLM may truncate it (same warning as PP-ChatOCRv4)"
        )
    remaining = list(keys)
    final_results: Dict[str, Any] = {}

    def _ask(stage: str, prompt: str, stage_rec: Dict[str, Any]) -> None:
        t1 = time.time()
        stage_rec["prompt_chars"] = len(prompt)
        try:
            llm_out = chat_bot.generate_chat_results(prompt)
        except Exception as exc:  # noqa: BLE001
            stage_rec["error"] = f"{type(exc).__name__}: {exc}"
            stage_rec["seconds"] = round(time.time() - t1, 3)
            return
        content = llm_out.get("content") if isinstance(llm_out, dict) else None
        reasoning = llm_out.get("reasoning_content") if isinstance(llm_out, dict) else None
        stage_rec["raw_content"] = content
        if reasoning is not None:
            stage_rec["reasoning_content"] = reasoning
        if content is None:
            stage_rec["error"] = "LLM returned no content"
            stage_rec["seconds"] = round(time.time() - t1, 3)
            return
        parsed = chat_bot.fix_llm_result_format(content)
        stage_rec["parsed"] = parsed
        stage_rec["consumed_keys"] = merge_parsed_results(parsed, remaining, final_results)
        stage_rec["remaining_keys"] = list(remaining)
        stage_rec["seconds"] = round(time.time() - t1, 3)

    # 1) text prompt (same condition as PP_ChatOCRv4: related_text non-empty)
    if related_text:
        text_stage: Dict[str, Any] = {"stage": "text", "prompt": None}
        prompt = text_pe.generate_prompt(related_text, remaining)
        # store the prompt only when requested via dumping; keep size in result
        text_stage["prompt"] = prompt
        _ask("text", prompt, text_stage)
        result["stages"]["text"] = text_stage

    # 2) table prompts (only for tables whose HTML fits min_characters - 500)
    for idx, table_html_str in enumerate(visual_info.get("table_html_list") or []):
        if not remaining:
            break
        if len(table_html_str) <= min_characters - TABLE_STRUCTURE_LEN_MAX:
            table_info = table_html_str
            nei = (visual_info.get("table_nei_text_list") or [""] * (idx + 1))[idx]
            if nei:
                table_info = table_info + "\n 表格周围文字：" + nei
            table_stage: Dict[str, Any] = {"stage": f"table[{idx}]", "prompt": None}
            prompt = table_pe.generate_prompt(table_info, remaining)
            table_stage["prompt"] = prompt
            _ask("table", prompt, table_stage)
            result["stages"]["tables"].append(table_stage)
        else:
            result["stages"]["tables"].append(
                {
                    "stage": f"table[{idx}]",
                    "skipped": "table html longer than min_characters - 500",
                    "table_html_chars": len(table_html_str),
                }
            )

    result["chat_res"] = final_results
    result["missing_keys"] = list(remaining)
    result["timing"]["total_seconds"] = round(time.time() - t0, 3)
    result["ok"] = bool(final_results)
    return result


def _run_single(
    ir: Dict[str, Any],
    key_list: Any,
    *,
    model: str,
    base_url: str,
    api_key: str,
    table_html: str,
    min_characters: int,
) -> Dict[str, Any]:
    keys = format_key(key_list)
    if not keys:
        return {"ok": False, "error": "empty --keys", "chat_res": {}, "missing_keys": []}
    # ChatOCRv4 passes the remaining keys to the first prompt as a Python list
    # repr (``['k1', 'k2']``); GenerateKIEPrompt formats key_list verbatim.
    return run_kie(
        ir,
        keys,
        model=model,
        base_url=base_url,
        api_key=api_key,
        table_html=table_html,
        min_characters=min_characters,
        log=lambda m: print(m),
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="paddleocr_ir.kie_poc",
        description="PP-ChatOCRv4 text+table KIE prompt loop against an OpenAI-compatible LLM "
        "(POC; reads an ocr-ir/1 ocr_ir.json; not part of the main CLI)",
    )
    p.add_argument("--ir", required=False, help="path to ocr_ir.json")
    p.add_argument("--keys", default="", help="comma-separated extraction keys (e.g. '发票号码,开票日期')")
    p.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    p.add_argument("--model", default=None, help="model id (default: first id from GET /models)")
    p.add_argument("--api-key", default="local", help="API key (default: local)")
    p.add_argument("--table-html", choices=["html", "html_vl18"], default="html")
    p.add_argument("--min-characters", type=int, default=DEFAULT_MIN_CHARACTERS)
    p.add_argument("--out", default=None, help="write the result JSON to this path")
    p.add_argument("--list-models", action="store_true", help="list models from GET /models and exit")
    p.add_argument("--drop-prompts", action="store_true", help="omit full prompt texts from the output JSON")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.list_models:
        try:
            ids = list_models(args.base_url, api_key=args.api_key)
        except Exception as exc:  # noqa: BLE001
            print(f"[kie_poc] ERROR: cannot list models at {args.base_url}: {type(exc).__name__}: {exc}")
            return 2
        print(json.dumps({"base_url": args.base_url, "models": ids}, ensure_ascii=False, indent=2))
        return 0
    if not args.ir:
        print("[kie_poc] ERROR: --ir is required (or use --list-models)")
        return 2
    ir_path = Path(args.ir)
    if not ir_path.is_file():
        print(f"[kie_poc] ERROR: IR file not found: {ir_path}")
        return 2
    ir = json.loads(ir_path.read_text(encoding="utf-8"))
    model = args.model
    if not model:
        try:
            ids = list_models(args.base_url, api_key=args.api_key)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[kie_poc] ERROR: LLM not reachable at {args.base_url}: {type(exc).__name__}: {exc}; "
                "pass --model or start the service"
            )
            return 2
        if not ids:
            print(f"[kie_poc] ERROR: no models reported by {args.base_url}/models")
            return 2
        model = ids[0]
    result = _run_single(
        ir,
        args.keys,
        model=model,
        base_url=args.base_url,
        api_key=args.api_key,
        table_html=args.table_html,
        min_characters=int(args.min_characters),
    )
    if args.drop_prompts:
        def _strip(stage: Optional[Dict[str, Any]]) -> None:
            if isinstance(stage, dict):
                stage.pop("prompt", None)

        _strip(result.get("stages", {}).get("text"))
        for st in result.get("stages", {}).get("tables", []):
            _strip(st)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
        print(f"[kie_poc] result written: {out_path.resolve()}")
    try:
        print(text)
    except UnicodeEncodeError:
        # e.g. Windows console in GBK cannot print some OCR characters
        enc = sys.stdout.encoding or "utf-8"
        print(text.encode(enc, errors="replace").decode(enc, errors="replace"))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
