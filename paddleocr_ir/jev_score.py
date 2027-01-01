"""Score prepared Jev payloads (Jev region quality scores).

Three API shapes are supported (``--api``):

1. **Local Docker Jev service** (``--api rm_score``, default)::

       POST ${JEV_URL:-http://127.0.0.1:8030/v1/rm/score}
       {"input_form": "ternary",
        "items": [{"case_id", "image": "<base64, no data: prefix>",
                   "ocr_text", "category"}]}
       -> {"results": [{"case_id", "category", "verdict", "prob_yes",
                        "prob_no", "detail"}], "summary": {...}}
       Also probes ``GET <base>/healthz`` for the ``render_env`` record.

2. **OpenAI-compatible Chat Completions** (``--api openai_chat``)::

       POST <openai-url | $JEV_OPENAI_URL | $JEV_BASE_URL + "/chat/completions">
       {"model": <--model | $JEV_MODEL | "MiniCPM-OCR-Jev">,
        "messages": [{"role": "user", "content": [image_url data URI, text]}],
        "minicpm_ocr_jev": {"mode": "score", "threshold": 0.5,
                            "items": [{"case_id", "image": "data:image/png;base64,...",
                                       "ocr_text", "category"}]},
        "stream": false}
       -> score JSON (``results``/``summary``) is in ``choices[0].message.content``.

3. **llama.cpp GGUF Jev** (``--api systemone``, alias ``llama_cpp``)::

       llama-server -m MiniCPM-OCR-Jev-Q4_K_M.gguf \\
                    --mmproj mmproj-model-f16.gguf -c 8192 --port 18499
       POST ${JEV_SYSTEMONE_URL:-http://127.0.0.1:18499/v1/systemone}
       {"state": "<candidate text>",
        "files": ["data:image/png;base64,<original block crop>",      # FIRST
                  "data:image/png;base64,<rendered candidate text>"], # SECOND
        "questions": {"consistency": {"type": "choice",
                                      "criteria": {"0": null, "1": null}}}}
       -> score = answers.consistency.probabilities["1"]
       Image order is critical (original first, rendered candidate second).
       Rendered candidates come from :mod:`paddleocr_ir.jev_render`
       (tracecell.render when importable, else PIL fallback); formula/table
       candidates are rendered as plain text only -> degraded scores.
       Runs one request per item with concurrency (``--jobs``, default 4) and
       writes results incrementally (resume-friendly).

Scoring rules:
  * only ``verdict == "scored"`` results with a real score count (for the
    systemone route a valid probability in (0, 1] is treated as ``scored``);
  * ``0.0`` / ``-1.0`` returned by a failed item are treated as failures and
    dropped (listed under ``failed``);
  * **relative ranking only** — Jev absolute scores are not calibrated
    (a correct table transcription can score ~0.04), so no absolute threshold
    is applied here and the default API ``threshold`` only affects the
    service's own summary.

Usage::

    python -m paddleocr_ir.jev_score --payloads samples/jev/inputs/invoice1/payloads.json \
        --out samples/jev/scores_paddleocr_vl_invoice1.json
    python -m paddleocr_ir.jev_score --payloads ... --check-only
    python -m paddleocr_ir.jev_score --payloads ... --check-service
    python -m paddleocr_ir.jev_score --payloads ... --api openai_chat \
        --openai-url https://api.modelbest.cn/v1/chat/completions --api-key ... --out ...
    python -m paddleocr_ir.jev_score --payloads ... --api systemone \
        --url http://127.0.0.1:18499 --jobs 4 --render auto --out ...
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    # allow `python path/to/paddleocr_ir/jev_score.py ...`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from paddleocr_ir import jev_render  # noqa: E402

SCORES_SCHEMA = "jev-scores/1"
DEFAULT_RM_SCORE_URL = "http://127.0.0.1:8030/v1/rm/score"
DEFAULT_SYSTEMONE_URL = "http://127.0.0.1:18499/v1/systemone"
DEFAULT_OPENAI_MODEL = "MiniCPM-OCR-Jev"
MAX_ITEMS_PER_REQUEST = 64
VALID_CATEGORIES = ("text", "formula", "table")
VALID_API_MODES = ("rm_score", "openai_chat", "systemone")
API_MODE_ALIASES = {"llama_cpp": "systemone", "llama-cpp": "systemone", "systemone": "systemone"}
DEFAULT_SYSTEMONE_JOBS = 4
RELATIVE_ONLY_NOTE = (
    "Relative ranking only: Jev absolute scores are not calibrated (a correct table "
    "transcription may score ~0.04); no absolute threshold is applied and 0.0/-1.0 "
    "failures are dropped."
)
SYSTEMONE_DEGRADED_NOTE = (
    "llama.cpp /v1/systemone route: formula/table candidates are rendered as plain text "
    "(official KaTeX/HTML-table rendering is not implemented), so their scores are "
    "degraded and usable for relative reference only."
)


def normalize_api_mode(api_mode: Optional[str]) -> str:
    m = str(api_mode or "rm_score").strip().lower()
    m = API_MODE_ALIASES.get(m, m)
    if m not in VALID_API_MODES:
        raise ValueError(f"invalid api_mode {api_mode!r}; supported: {', '.join(VALID_API_MODES)} (+ alias llama_cpp)")
    return m


# ---------------------------------------------------------------------------
# URL helpers
# ---------------------------------------------------------------------------
def resolve_rm_score_url(url: Optional[str] = None) -> str:
    """Resolve the /v1/rm/score endpoint from arg / $JEV_URL / default."""
    raw = (url or os.environ.get("JEV_URL") or DEFAULT_RM_SCORE_URL).strip()
    if not raw:
        raw = DEFAULT_RM_SCORE_URL
    parts = urllib.parse.urlsplit(raw)
    path = parts.path.rstrip("/")
    if path in ("", "/v1"):
        path = path + "/rm/score" if path.endswith("/v1") else "/v1/rm/score"
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
    return raw


def resolve_openai_url(openai_url: Optional[str] = None) -> str:
    """Resolve the OpenAI-compatible chat/completions endpoint."""
    if openai_url and openai_url.strip():
        return openai_url.strip()
    env_url = (os.environ.get("JEV_OPENAI_URL") or "").strip()
    if env_url:
        return env_url
    base = (os.environ.get("JEV_BASE_URL") or "").strip()
    if base:
        b = base.rstrip("/")
        if b.endswith("/chat/completions"):
            return b
        return b + "/chat/completions"
    raise ValueError(
        "--api openai_chat requires --openai-url, JEV_OPENAI_URL, or JEV_BASE_URL (e.g. https://api.modelbest.cn/v1)"
    )


def resolve_systemone_url(url: Optional[str] = None) -> str:
    """Resolve the llama.cpp Jev ``/v1/systemone`` endpoint.

    Accepts a base URL (``http://127.0.0.1:18499`` or ``.../v1``) or the full
    endpoint; default ``$JEV_SYSTEMONE_URL`` / ``$JEV_LLAMACPP_URL`` /
    ``http://127.0.0.1:18499/v1/systemone``.
    """
    raw = (
        url
        or os.environ.get("JEV_SYSTEMONE_URL")
        or os.environ.get("JEV_LLAMACPP_URL")
        or DEFAULT_SYSTEMONE_URL
    ).strip()
    if not raw:
        raw = DEFAULT_SYSTEMONE_URL
    parts = urllib.parse.urlsplit(raw)
    path = parts.path.rstrip("/")
    if path in ("", "/v1"):
        path = path + "/systemone" if path.endswith("/v1") else "/v1/systemone"
        return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))
    return raw


def llama_base_url(endpoint: str) -> str:
    """Base URL (scheme://netloc) of a llama.cpp /v1/systemone endpoint."""
    parts = urllib.parse.urlsplit(endpoint)
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, "", "", ""))


def healthz_url_for(endpoint: str) -> str:
    parts = urllib.parse.urlsplit(endpoint)
    path = parts.path.rstrip("/")
    for suffix in (
        "/v1/rm/score",
        "/v1/rm/score_best",
        "/v1/rm/score_best_batch",
        "/v1/systemone",
        "/chat/completions",
        "/v1",
    ):
        if path.endswith(suffix):
            path = path[: -len(suffix)]
            break
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path.rstrip("/") + "/healthz", "", ""))


# ---------------------------------------------------------------------------
# pure request/response helpers
# ---------------------------------------------------------------------------
def chunk_items(items: List[Dict[str, Any]], batch_size: int = MAX_ITEMS_PER_REQUEST) -> List[List[Dict[str, Any]]]:
    size = max(1, min(int(batch_size), MAX_ITEMS_PER_REQUEST))
    return [items[i : i + size] for i in range(0, len(items), size)]


def validate_payload_items(items: Any) -> List[str]:
    errors: List[str] = []
    if not isinstance(items, list):
        return ["payloads.items must be a list"]
    seen = set()
    for i, it in enumerate(items):
        p = f"items[{i}]"
        if not isinstance(it, dict):
            errors.append(f"{p}: expected object")
            continue
        bid = it.get("block_id")
        if not isinstance(bid, str) or not bid:
            errors.append(f"{p}.block_id: expected non-empty string")
        elif bid in seen:
            errors.append(f"{p}.block_id: duplicate {bid!r}")
        else:
            seen.add(bid)
        if it.get("category") not in VALID_CATEGORIES:
            errors.append(f"{p}.category: expected one of {VALID_CATEGORIES}, got {it.get('category')!r}")
        if not isinstance(it.get("image_base64"), str) or not it.get("image_base64"):
            errors.append(f"{p}.image_base64: expected non-empty base64 string")
        cand = it.get("candidate")
        if not isinstance(cand, str) or not cand.strip():
            errors.append(f"{p}.candidate: expected non-empty candidate text")
    return errors


def build_rm_score_request(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "input_form": "ternary",
        "items": [
            {
                "case_id": it["block_id"],
                "image": it["image_base64"],
                "ocr_text": it["candidate"],
                "category": it["category"],
            }
            for it in items
        ],
    }


def build_openai_chat_request(items: List[Dict[str, Any]], model: str = DEFAULT_OPENAI_MODEL) -> Dict[str, Any]:
    content: List[Dict[str, Any]] = []
    for it in items:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{it['image_base64']}"},
            }
        )
        content.append({"type": "text", "text": it["candidate"]})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "minicpm_ocr_jev": {
            "mode": "score",
            "threshold": 0.5,
            "items": [
                {
                    "case_id": it["block_id"],
                    "image": f"data:image/png;base64,{it['image_base64']}",
                    "ocr_text": it["candidate"],
                    "category": it["category"],
                }
                for it in items
            ],
        },
        "stream": False,
    }


def parse_response_results(data: Any, api_mode: str) -> Tuple[List[Dict[str, Any]], Optional[str]]:
    """Extract ``results`` (and response model) from a Jev response."""
    if not isinstance(data, dict):
        raise ValueError("Jev response is not a JSON object")
    resp_model = data.get("model") if isinstance(data.get("model"), str) else None
    if api_mode == "openai_chat":
        choices = data.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            content = msg.get("content") if isinstance(msg, dict) else None
            if isinstance(content, str) and content.strip():
                parsed = json.loads(content)
                results = parsed.get("results") if isinstance(parsed, dict) else None
                if isinstance(results, list):
                    return results, resp_model
        results = data.get("results")
        if isinstance(results, list):
            return results, resp_model
        raise ValueError("OpenAI-mode response has no results in choices[0].message.content or top level")
    results = data.get("results")
    if not isinstance(results, list):
        raise ValueError("rm_score response has no 'results' list")
    return results, resp_model


def _b64_data_url(b64: str) -> str:
    s = str(b64 or "")
    if s.startswith("data:"):
        return s
    return "data:image/png;base64," + s


def build_systemone_request(item: Dict[str, Any], render_png: bytes) -> Dict[str, Any]:
    """Build a llama.cpp Jev ``/v1/systemone`` body.

    ``files`` order is **[original block crop, rendered candidate text]** —
    swapping them gives wrong scores silently.
    """
    return {
        "state": item["candidate"],
        "files": [
            _b64_data_url(item["image_base64"]),
            "data:image/png;base64," + base64.b64encode(render_png).decode("ascii"),
        ],
        "questions": {"consistency": {"type": "choice", "criteria": {"0": None, "1": None}}},
    }


def parse_systemone_response(data: Any) -> float:
    """Extract ``answers.consistency.probabilities["1"]`` from a systemone response."""
    if not isinstance(data, dict):
        raise ValueError("systemone response is not a JSON object")
    answers = data.get("answers")
    cons = answers.get("consistency") if isinstance(answers, dict) else None
    probs = cons.get("probabilities") if isinstance(cons, dict) else None
    if not isinstance(probs, dict) or "1" not in probs:
        raise ValueError("systemone response has no answers.consistency.probabilities['1']")
    try:
        val = float(probs["1"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"systemone probability '1' is not numeric: {probs['1']!r}") from exc
    if val != val or val < 0.0 or val > 1.0:
        raise ValueError(f"systemone probability '1' out of range: {val!r}")
    return val


def candidate_digest(candidate: str) -> Dict[str, Any]:
    return {
        "chars": len(candidate),
        "sha256_12": hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:12],
        "preview": candidate[:120],
    }


def _is_scored_verdict(verdict: Any) -> bool:
    """Verdict counts as scored only for ``scored`` (case/whitespace tolerant)."""
    return str(verdict or "").strip().lower() == "scored"


def _service_model_from_healthz(healthz: Any) -> Optional[str]:
    """Best-effort model id from a /healthz payload (Docker / SDK-on-llama.cpp shapes)."""
    if not isinstance(healthz, dict):
        return None
    scorer = healthz.get("scorer")
    if isinstance(scorer, dict) and isinstance(scorer.get("model"), str) and scorer["model"]:
        return scorer["model"]
    for key in ("served_model", "model"):
        v = healthz.get(key)
        if isinstance(v, str) and v.strip():
            return v
    backend = healthz.get("backend")
    if isinstance(backend, dict) and isinstance(backend.get("model"), str) and backend["model"]:
        return backend["model"]
    return None


def classify_results(
    batch_items: List[Dict[str, Any]],
    results: List[Dict[str, Any]],
    model: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split Jev results into scored entries and failed entries.

    Only ``verdict == "scored"`` (case-insensitive; Docker 8030 and SDK 18500
    both return lowercase ``scored`` / ``precheck_reject`` / ``render_error`` /
    ``encode_error`` / ``forward_error`` / ``not_scored``) with a real score
    counts; 0.0 / -1.0 are treated as failures and dropped.
    """
    scored: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []
    by_case = {it["block_id"]: it for it in batch_items}
    used = set()
    for idx, r in enumerate(results):
        if not isinstance(r, dict):
            continue
        cid = r.get("case_id")
        it = by_case.get(cid) if isinstance(cid, str) and cid in by_case else None
        if it is None and idx < len(batch_items) and batch_items[idx]["block_id"] not in used:
            it = batch_items[idx]
        if it is None:
            continue
        used.add(it["block_id"])
        verdict = r.get("verdict")
        raw_score = r.get("prob_yes")
        if raw_score is None:
            raw_score = r.get("score")
        try:
            score = float(raw_score) if raw_score is not None else None
        except (TypeError, ValueError):
            score = None
        detail = r.get("detail") if isinstance(r.get("detail"), str) else ""
        if not _is_scored_verdict(verdict):
            failed.append(
                {
                    "block_id": it["block_id"],
                    "category": it["category"],
                    "verdict": verdict,
                    "prob_yes": score,
                    "detail": detail,
                }
            )
            continue
        if score is None or not (0.0 < score <= 1.0):
            failed.append(
                {
                    "block_id": it["block_id"],
                    "category": it["category"],
                    "verdict": verdict,
                    "prob_yes": score,
                    "detail": detail or "scored verdict but 0.0/-1.0/invalid score treated as failure",
                }
            )
            continue
        scored.append(
            {
                "block_id": it["block_id"],
                "category": it["category"],
                "candidate_digest": candidate_digest(it["candidate"]),
                "candidate_chars": len(it["candidate"]),
                "region_score": score,
                "prob_no": r.get("prob_no"),
                "verdict": "scored",
                "detail": detail,
                "model": model,
            }
        )
    # items without any result row -> failed
    for it in batch_items:
        if it["block_id"] not in used:
            failed.append(
                {
                    "block_id": it["block_id"],
                    "category": it["category"],
                    "verdict": "missing_result",
                    "prob_yes": None,
                    "detail": "no result row returned for this item",
                }
            )
    return scored, failed


def summarize_scores(
    scored: List[Dict[str, Any]], failed: List[Dict[str, Any]], extra_note: Optional[str] = None
) -> Dict[str, Any]:
    by_cat: Dict[str, Dict[str, Any]] = {}
    for s in scored:
        c = by_cat.setdefault(s["category"], {"total": 0, "scored": 0, "mean_region_score": None, "_sum": 0.0})
        c["total"] += 1
        c["scored"] += 1
        c["_sum"] += float(s["region_score"])
    for f in failed:
        c = by_cat.setdefault(f["category"], {"total": 0, "scored": 0, "mean_region_score": None, "_sum": 0.0})
        c["total"] += 1
    for c in by_cat.values():
        c["mean_region_score"] = round(c["_sum"] / c["scored"], 6) if c["scored"] else None
        c.pop("_sum", None)
    note = RELATIVE_ONLY_NOTE if not extra_note else (RELATIVE_ONLY_NOTE + " " + extra_note)
    return {
        "total_items": len(scored) + len(failed),
        "scored": len(scored),
        "failed": len(failed),
        "by_category": by_cat,
        "note": note,
    }


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def http_get_json(url: str, timeout: float = 5.0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return (data if isinstance(data, dict) else None), None
    except Exception as exc:  # noqa: BLE001
        return None, f"{type(exc).__name__}: {exc}"


def http_post_json(
    url: str, body: Dict[str, Any], *, api_key: Optional[str] = None, timeout: float = 120.0
) -> Dict[str, Any]:
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ConnectionError(f"cannot reach Jev service at {url}: {exc.reason}") from exc
    except TimeoutError as exc:
        raise ConnectionError(f"timed out after {timeout:g}s calling {url}") from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise RuntimeError(f"non-JSON response from {url}: {raw[:300]!r}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"unexpected response from {url}: {raw[:300]!r}")
    return data


# ---------------------------------------------------------------------------
# main scoring flow
# ---------------------------------------------------------------------------
def _assemble_doc(
    payload: Dict[str, Any],
    *,
    payloads_path: Optional[str],
    api_mode: str,
    endpoint: str,
    model_used: str,
    render_env: Dict[str, Any],
    scored: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
    batches: Optional[List[Dict[str, Any]]] = None,
    extra_note: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": SCORES_SCHEMA,
        "doc": payload.get("doc"),
        "source_ir": payload.get("source_ir"),
        "source_payloads": payloads_path,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_used,
        "api_mode": api_mode,
        "endpoint": endpoint,
        "render_env": render_env,
        "batches": batches or [],
        "summary": summarize_scores(scored, failed, extra_note=extra_note),
        "scores": scored,
        "failed": failed,
    }


def score_payloads_systemone(
    payload: Dict[str, Any],
    *,
    payloads_path: Optional[str] = None,
    url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 600.0,
    jobs: int = DEFAULT_SYSTEMONE_JOBS,
    render_mode: str = "auto",
    tracecell_src: Optional[str] = None,
    existing_doc: Optional[Dict[str, Any]] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
    healthz_timeout: float = 5.0,
) -> Dict[str, Any]:
    """Score payloads via llama.cpp ``/v1/systemone`` (one request per item).

    * ``files`` order is [original block crop, rendered candidate text].
    * Rendered candidate images come from :mod:`paddleocr_ir.jev_render`
      (``tracecell`` if importable, else ``pil_fallback``); formula/table
      categories are rendered as plain text → ``render_degraded=True``.
    * Concurrent (``jobs``), resume-friendly (items already ``scored`` in
      ``existing_doc`` are kept and skipped) and incremental: ``on_progress``
      is called with the partial document after every completed item.
    """
    items = payload.get("items") if isinstance(payload, dict) else None
    errors = validate_payload_items(items)
    if errors:
        raise ValueError("invalid payloads: " + "; ".join(errors[:5]))
    if not isinstance(jobs, int) or isinstance(jobs, bool) or jobs < 1:
        raise ValueError(f"invalid --jobs {jobs!r} (must be a positive integer)")

    endpoint = resolve_systemone_url(url)
    base = llama_base_url(endpoint)
    render_fn, render_backend = jev_render.resolve_renderer(render_mode, tracecell_src)

    # service info (non-fatal)
    health, h_err = http_get_json(base.rstrip("/") + "/health", timeout=healthz_timeout)
    health_url = base.rstrip("/") + "/health"
    if health is None:
        health, h_err = http_get_json(base.rstrip("/") + "/healthz", timeout=healthz_timeout)
        health_url = base.rstrip("/") + "/healthz"
    models_info, m_err = http_get_json(base.rstrip("/") + "/v1/models", timeout=healthz_timeout)
    detected_model = None
    if isinstance(models_info, dict) and isinstance(models_info.get("data"), list) and models_info["data"]:
        first = models_info["data"][0]
        if isinstance(first, dict) and isinstance(first.get("id"), str):
            detected_model = first["id"]
    model_used = (model or detected_model or "MiniCPM-OCR-Jev (llama.cpp /v1/systemone)").strip()

    render_env = {
        "api_mode": "systemone",
        "endpoint": endpoint,
        "base_url": base,
        "health_url": health_url,
        "healthz_url": healthz_url_for(endpoint),
        "health": health,
        "health_error": h_err,
        "models_url": base.rstrip("/") + "/v1/models",
        "models": models_info,
        "models_error": m_err,
        "model": model_used,
        "render_backend": render_backend,
        "playwright_available": jev_render.playwright_available(),
        "tracecell_importable": jev_render.tracecell_importable(tracecell_src),
        "render_note": (
            "Chromium (tracecell.render via Playwright) — closest to the official renderer"
            if render_backend == "tracecell"
            else "PIL fallback (jev_render; official geometry constants 18px/line-height 2.0/trim 16px, "
            "local CJK font) — Playwright/Chromium unavailable; absolute scores are shifted vs the "
            "official renderer, candidate ordering is stable"
        ),
        "render_params": {
            "font_size": jev_render.FONT_SIZE,
            "line_height": jev_render.LINE_HEIGHT,
            "trim_padding": jev_render.TRIM_PADDING,
            "max_text_width": jev_render.MAX_TEXT_WIDTH,
            "max_aspect_ratio": jev_render.MAX_ASPECT_RATIO,
        },
        "image_order": ["original_block_crop", "rendered_candidate_text"],
        "degraded_categories": list(jev_render.DEGRADED_CATEGORIES),
    }

    order = {it["block_id"]: i for i, it in enumerate(items)}
    prior_scored: List[Dict[str, Any]] = []
    prior_failed: List[Dict[str, Any]] = []
    prior_ids = set()
    if isinstance(existing_doc, dict):
        for s in existing_doc.get("scores") or []:
            if isinstance(s, dict) and s.get("verdict") == "scored" and s.get("block_id") in order:
                prior_scored.append(s)
                prior_ids.add(s["block_id"])
        for f in existing_doc.get("failed") or []:
            if isinstance(f, dict) and f.get("block_id") in order:
                prior_failed.append(f)
    pending = [it for it in items if it["block_id"] not in prior_ids]

    new_scored: List[Dict[str, Any]] = []
    new_failed: List[Dict[str, Any]] = []
    lock = threading.Lock()

    def _snapshot() -> Dict[str, Any]:
        with lock:
            scored = prior_scored + new_scored
            failed = prior_failed + new_failed
        scored = sorted(scored, key=lambda s: order.get(s.get("block_id"), 10**9))
        failed = sorted(failed, key=lambda f: order.get(f.get("block_id"), 10**9))
        return _assemble_doc(
            payload,
            payloads_path=payloads_path,
            api_mode="systemone",
            endpoint=endpoint,
            model_used=model_used,
            render_env=render_env,
            scored=scored,
            failed=failed,
            batches=[{"api_mode": "systemone", "items": len(items), "jobs": int(jobs), "render_backend": render_backend}],
            extra_note=SYSTEMONE_DEGRADED_NOTE,
        )

    def _work(it: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        bid = it["block_id"]
        cat = it["category"]
        try:
            render_png = render_fn(it["candidate"])
        except Exception as exc:  # noqa: BLE001
            return (
                "failed",
                {
                    "block_id": bid,
                    "category": cat,
                    "verdict": "render_error",
                    "prob_yes": None,
                    "detail": f"candidate render failed: {type(exc).__name__}: {exc}",
                },
            )
        body = build_systemone_request(it, render_png)
        try:
            data = http_post_json(endpoint, body, timeout=timeout)
        except ConnectionError as exc:
            return "conn_error", {"block_id": bid, "detail": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return (
                "failed",
                {
                    "block_id": bid,
                    "category": cat,
                    "verdict": "systemone_error",
                    "prob_yes": None,
                    "detail": f"{type(exc).__name__}: {exc}",
                },
            )
        try:
            prob = parse_systemone_response(data)
        except Exception as exc:  # noqa: BLE001
            return (
                "failed",
                {
                    "block_id": bid,
                    "category": cat,
                    "verdict": "parse_error",
                    "prob_yes": None,
                    "detail": str(exc),
                },
            )
        if not (0.0 < prob <= 1.0):
            return (
                "failed",
                {
                    "block_id": bid,
                    "category": cat,
                    "verdict": "scored",
                    "prob_yes": prob,
                    "detail": "0.0/invalid probability treated as failure",
                },
            )
        return (
            "scored",
            {
                "block_id": bid,
                "category": cat,
                "candidate_digest": candidate_digest(it["candidate"]),
                "candidate_chars": len(it["candidate"]),
                "region_score": prob,
                "prob_no": round(1.0 - prob, 6),
                "verdict": "scored",
                "detail": "",
                "model": model_used,
                "render": render_backend,
                "render_backend": render_backend,
                "render_degraded": jev_render.render_degraded(cat),
            },
        )

    abort_error: Optional[ConnectionError] = None
    if pending:
        with ThreadPoolExecutor(max_workers=int(jobs)) as ex:
            futs = {ex.submit(_work, it): it for it in pending}
            for fut in as_completed(futs):
                kind, val = fut.result()
                if kind == "conn_error":
                    abort_error = ConnectionError(val.get("detail") or "Jev service connection failed")
                    for f in futs:
                        f.cancel()
                    break
                with lock:
                    (new_scored if kind == "scored" else new_failed).append(val)
                if on_progress is not None:
                    try:
                        on_progress(_snapshot())
                    except Exception:  # noqa: BLE001 - progress flush must never crash scoring
                        pass
    doc = _snapshot()
    if abort_error is not None:
        raise ConnectionError(str(abort_error))
    return doc


def score_payloads(
    payload: Dict[str, Any],
    *,
    payloads_path: Optional[str] = None,
    url: Optional[str] = None,
    api_mode: str = "rm_score",
    openai_url: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    timeout: float = 120.0,
    batch_size: int = MAX_ITEMS_PER_REQUEST,
    healthz_timeout: float = 5.0,
    jobs: int = DEFAULT_SYSTEMONE_JOBS,
    render_mode: str = "auto",
    tracecell_src: Optional[str] = None,
    existing_doc: Optional[Dict[str, Any]] = None,
    on_progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Score all payload items and return a ``jev-scores/1`` document."""
    api_mode = normalize_api_mode(api_mode)
    if api_mode == "systemone":
        return score_payloads_systemone(
            payload,
            payloads_path=payloads_path,
            url=url,
            model=model,
            timeout=timeout,
            jobs=jobs,
            render_mode=render_mode,
            tracecell_src=tracecell_src,
            existing_doc=existing_doc,
            on_progress=on_progress,
            healthz_timeout=healthz_timeout,
        )
    items = payload.get("items") if isinstance(payload, dict) else None
    errors = validate_payload_items(items)
    if errors:
        raise ValueError("invalid payloads: " + "; ".join(errors[:5]))

    if api_mode == "rm_score":
        endpoint = resolve_rm_score_url(url)
        req_model = None
    else:
        endpoint = resolve_openai_url(openai_url)
        req_model = (model or os.environ.get("JEV_MODEL") or DEFAULT_OPENAI_MODEL).strip()
        if api_key is None:
            api_key = os.environ.get("JEV_API_KEY")

    hz_url = healthz_url_for(endpoint)
    healthz, hz_err = http_get_json(hz_url, timeout=healthz_timeout)
    if healthz is not None:
        healthz = {
            k: healthz.get(k)
            for k in (
                "status",
                "backend",
                "scorer",
                "render",
                "input_forms",
                "settings",
                "served_model",
                "prompt_selfcheck",
                "threshold_default",
            )
            if k in healthz
        }

    batches = chunk_items(items, batch_size)
    all_scored: List[Dict[str, Any]] = []
    all_failed: List[Dict[str, Any]] = []
    response_models: List[str] = []
    batch_shapes: List[Dict[str, Any]] = []
    for bi, batch in enumerate(batches):
        if api_mode == "rm_score":
            body = build_rm_score_request(batch)
        else:
            body = build_openai_chat_request(batch, model=req_model or DEFAULT_OPENAI_MODEL)
        data = http_post_json(endpoint, body, api_key=api_key, timeout=timeout)
        results, resp_model = parse_response_results(data, api_mode)
        if resp_model:
            response_models.append(resp_model)
        scored, failed = classify_results(batch, results, resp_model or "")
        all_scored.extend(scored)
        all_failed.extend(failed)
        batch_shapes.append({"batch": bi, "items": len(batch), "results": len(results)})

    if api_mode == "rm_score":
        model_used = _service_model_from_healthz(healthz) or "minicpm-ocr-jev (rm_score)"
    else:
        model_used = response_models[0] if response_models else (req_model or DEFAULT_OPENAI_MODEL)
    for s in all_scored:
        s["model"] = model_used

    render_env = {
        "api_mode": api_mode,
        "endpoint": endpoint,
        "healthz_url": hz_url,
        "healthz": healthz,
        "healthz_error": hz_err,
        "render": (healthz or {}).get("render"),
        "scorer": (healthz or {}).get("scorer"),
        "backend": (healthz or {}).get("backend"),
        "settings": (healthz or {}).get("settings"),
        "served_model": (healthz or {}).get("served_model"),
        "prompt_selfcheck": (healthz or {}).get("prompt_selfcheck"),
        "threshold_default": (healthz or {}).get("threshold_default"),
    }
    return {
        "schema_version": SCORES_SCHEMA,
        "doc": payload.get("doc"),
        "source_ir": payload.get("source_ir"),
        "source_payloads": payloads_path,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model_used,
        "api_mode": api_mode,
        "endpoint": endpoint,
        "render_env": render_env,
        "batches": batch_shapes,
        "summary": summarize_scores(all_scored, all_failed),
        "scores": all_scored,
        "failed": all_failed,
    }


def _load_payloads(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if not isinstance(payload, dict):
        raise ValueError("payloads.json must be a JSON object")
    return payload


def _plan_batches(
    payload: Dict[str, Any],
    api_mode: str,
    batch_size: int,
    jobs: int = DEFAULT_SYSTEMONE_JOBS,
    render_mode: str = "auto",
    tracecell_src: Optional[str] = None,
) -> Dict[str, Any]:
    api_mode = normalize_api_mode(api_mode)
    items = payload.get("items") or []
    errors = validate_payload_items(items)
    by_cat: Dict[str, int] = {}
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            c = str(it.get("category"))
            by_cat[c] = by_cat.get(c, 0) + 1
    plan: Dict[str, Any] = {
        "ok": not errors,
        "errors": errors[:20],
        "doc": payload.get("doc"),
        "api_mode": api_mode,
        "items": len(items) if isinstance(items, list) else 0,
        "by_category": by_cat,
        "candidate_chars_total": sum(
            len(it.get("candidate") or "") for it in items if isinstance(it, dict)
        ),
        "max_candidate_chars": max(
            [len(it.get("candidate") or "") for it in items if isinstance(it, dict)] or [0]
        ),
        "policy": payload.get("candidate_policy"),
    }
    if api_mode == "systemone":
        degraded = sum(1 for it in items if isinstance(it, dict) and jev_render.render_degraded(it.get("category")))
        try:
            _fn, backend = jev_render.resolve_renderer(render_mode, tracecell_src)
            render_error = None
        except Exception as exc:  # noqa: BLE001
            backend = None
            render_error = f"{type(exc).__name__}: {exc}"
        plan.update(
            {
                "request_mode": "one_request_per_item",
                "jobs": int(jobs),
                "render_mode_requested": render_mode,
                "render_backend": backend,
                "render_error": render_error,
                "degraded_items": degraded,
                "degraded_categories": list(jev_render.DEGRADED_CATEGORIES),
                "image_order": ["original_block_crop", "rendered_candidate_text"],
                "note": RELATIVE_ONLY_NOTE + " " + SYSTEMONE_DEGRADED_NOTE,
            }
        )
        if render_error:
            plan["ok"] = False
    else:
        batches = chunk_items(items, batch_size) if not errors else []
        plan.update(
            {
                "batch_count": len(batches),
                "batch_sizes": [len(b) for b in batches],
                "note": RELATIVE_ONLY_NOTE,
            }
        )
    return plan


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Score Jev payloads -> jev-scores/1 JSON (relative ranking only)")
    p.add_argument("--payloads", required=True, help="payloads.json produced by jev_prepare")
    p.add_argument("--out", default=None, help="output scores JSON path (default: <payloads dir>/scores.json)")
    p.add_argument(
        "--url",
        default=None,
        help="endpoint: rm_score ($JEV_URL or http://127.0.0.1:8030/v1/rm/score) or "
        "systemone ($JEV_SYSTEMONE_URL or http://127.0.0.1:18499/v1/systemone; a base URL is accepted)",
    )
    p.add_argument(
        "--api",
        choices=["rm_score", "openai_chat", "systemone", "llama_cpp"],
        default="rm_score",
        help="API route: rm_score (Docker Jev 8030, default), openai_chat (minicpm_ocr_jev), "
        "systemone (llama.cpp GGUF /v1/systemone 18499)",
    )
    p.add_argument("--openai-url", default=None, help="openai_chat mode endpoint (or $JEV_OPENAI_URL / $JEV_BASE_URL+ /chat/completions)")
    p.add_argument("--api-key", default=None, help="bearer token for openai_chat mode (or $JEV_API_KEY)")
    p.add_argument("--model", default=None, help=f"model for openai_chat mode (or $JEV_MODEL; default {DEFAULT_OPENAI_MODEL})")
    p.add_argument("--timeout", type=float, default=None, help="HTTP timeout seconds (default: 120, or 600 for systemone)")
    p.add_argument("--batch-size", type=int, default=MAX_ITEMS_PER_REQUEST, help="items per request for rm_score/openai_chat (max 64)")
    p.add_argument("--jobs", type=int, default=DEFAULT_SYSTEMONE_JOBS, help="systemone: concurrent requests (default 4)")
    p.add_argument("--render", choices=["auto", "tracecell", "pil"], default="auto", help="systemone: candidate text renderer (default auto: tracecell if importable, else pil)")
    p.add_argument("--tracecell-src", default=None, help="systemone: path to TraceCell repo/src to import tracecell.render (or env TRACECELL_SRC)")
    p.add_argument("--no-resume", action="store_true", help="systemone: ignore already-scored items in an existing --out file")
    p.add_argument("--check-only", action="store_true", help="validate payloads and print the request plan without calling the service")
    p.add_argument("--check-service", action="store_true", help="probe the service health endpoint and exit 0 only when status=ok")
    p.add_argument("--doc", default=None, help="override doc name in the output")
    args = p.parse_args(argv)

    try:
        payload_path = Path(args.payloads)
        payload = _load_payloads(payload_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[jev_score] ERROR: cannot read payloads {args.payloads}: {exc}", file=sys.stderr)
        return 1

    try:
        api_mode = normalize_api_mode(args.api)
    except ValueError as exc:
        print(f"[jev_score] ERROR: {exc}", file=sys.stderr)
        return 1
    tracecell_src = args.tracecell_src or os.environ.get("TRACECELL_SRC") or None
    timeout = args.timeout if args.timeout is not None else (600.0 if api_mode == "systemone" else 120.0)

    if args.check_service:
        try:
            if api_mode == "rm_score":
                endpoint = resolve_rm_score_url(args.url)
            elif api_mode == "systemone":
                endpoint = resolve_systemone_url(args.url)
            else:
                endpoint = resolve_openai_url(args.openai_url)
        except ValueError as exc:
            print(f"[jev_score] ERROR: {exc}", file=sys.stderr)
            return 1
        if api_mode == "systemone":
            base = llama_base_url(endpoint).rstrip("/")
            cand_urls = [base + "/health", base + "/healthz"]
        else:
            cand_urls = [healthz_url_for(endpoint)]
        probed = None
        for u in cand_urls:
            data, err = http_get_json(u, timeout=min(10.0, max(1.0, timeout)))
            probed = {"url": u, "healthz": data, "error": err}
            if data is not None:
                break
        ok = bool(probed and isinstance(probed.get("healthz"), dict) and probed["healthz"].get("status") == "ok")
        out = {"ok": ok, "api_mode": api_mode, "endpoint": endpoint, **(probed or {})}
        if api_mode == "systemone":
            # A generic llama-server on 18499 may be serving a VLM (e.g. MiniCPM-OCR-1.0) rather than
            # the Jev decision model; /v1/systemone then answers HTTP 501 "not a decision model".
            models_info, m_err = http_get_json(base + "/v1/models", timeout=min(10.0, max(1.0, timeout)))
            ids: List[str] = []
            if isinstance(models_info, dict):
                for m in (models_info.get("data") or []) + (models_info.get("models") or []):
                    if isinstance(m, dict):
                        mid = m.get("id") or m.get("model") or m.get("name")
                        if isinstance(mid, str) and mid:
                            ids.append(mid)
            out["model_ids"] = sorted(set(ids))
            out["models_error"] = m_err
            if ok and ids and not any("jev" in i.lower() for i in ids):
                out["ok"] = False
                out["warning"] = (
                    "health is ok but the loaded model id does not contain 'jev' — "
                    "this llama-server is probably not serving the Jev decision model "
                    "(/v1/systemone returns 501); point --url at the Jev server or free the port"
                )
        print(json.dumps(out, ensure_ascii=False)[:2000])
        return 0 if out.get("ok") else 1

    if args.check_only:
        plan = _plan_batches(
            payload,
            api_mode,
            args.batch_size,
            jobs=args.jobs,
            render_mode=args.render,
            tracecell_src=tracecell_src,
        )
        print(json.dumps(plan, ensure_ascii=False))
        return 0 if plan["ok"] else 1

    out_path = Path(args.out) if args.out else payload_path.parent / "scores.json"
    existing_doc: Optional[Dict[str, Any]] = None
    if api_mode == "systemone" and not args.no_resume and out_path.is_file():
        try:
            existing_doc = json.loads(out_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing_doc = None

    def _flush(doc: Dict[str, Any]) -> None:  # incremental, resume-friendly write
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_name(out_path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=2)
            os.replace(tmp, out_path)
        except OSError:
            pass

    try:
        doc = score_payloads(
            payload,
            payloads_path=str(payload_path.resolve()),
            url=args.url,
            api_mode=api_mode,
            openai_url=args.openai_url,
            api_key=args.api_key,
            model=args.model,
            timeout=timeout,
            batch_size=args.batch_size,
            jobs=args.jobs,
            render_mode=args.render,
            tracecell_src=tracecell_src,
            existing_doc=existing_doc,
            on_progress=_flush if api_mode == "systemone" else None,
        )
        if args.doc:
            doc["doc"] = args.doc
    except ConnectionError as exc:
        print(f"[jev_score] ERROR: {exc}", file=sys.stderr)
        if api_mode == "systemone":
            print(
                "[jev_score] hint: llama.cpp Jev service is not reachable. Start it with: "
                "llama-server -m MiniCPM-OCR-Jev-Q4_K_M.gguf --mmproj mmproj-model-f16.gguf "
                "-c 8192 --port 18499 (see TraceCell docs/deployment.md) or set "
                "--url / JEV_SYSTEMONE_URL; inputs can be validated offline with --check-only. "
                "Already-scored items (if any) were flushed to --out and will be resumed.",
                file=sys.stderr,
            )
        else:
            print(
                "[jev_score] hint: Jev service is not reachable. Start the local Jev Docker service "
                "on 127.0.0.1:8030 (see MiniCPM-OCR docs/minicpm_ocr_jev_tutorial_zh.md) or set "
                "JEV_URL / --url; inputs can be validated offline with --check-only.",
                file=sys.stderr,
            )
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"[jev_score] ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)
    except OSError as exc:
        print(f"[jev_score] ERROR: cannot write {out_path}: {exc}", file=sys.stderr)
        return 1

    s = doc["summary"]
    print(
        json.dumps(
            {
                "ok": True,
                "out": str(out_path.resolve()),
                "doc": doc.get("doc"),
                "model": doc.get("model"),
                "api_mode": doc.get("api_mode"),
                "scored": s["scored"],
                "failed": s["failed"],
                "total_items": s["total_items"],
                "render_backend": (doc.get("render_env") or {}).get("render_backend"),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
