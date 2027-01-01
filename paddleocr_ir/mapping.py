"""Label normalization for the ocr-ir/1 public type set.

The finalized IR contract (MinerU + PaddleOCR alignment) defines the common
``blocks[].type`` vocabulary as:

    text, doc_title, paragraph_title, header, footer, page_number, list,
    image, seal, chart, table, table_caption, table_footnote, formula, other

PaddleOCR-VL emits PP-DocLayoutV4 ``block_label`` values.  We map each raw
label to one common type and keep the original label in ``source_label``.
When the mapped type differs from the raw label, the raw label is additionally
stored in ``sub_type`` (otherwise ``sub_type`` is ``None``).
"""

from __future__ import annotations

from typing import Optional, Tuple

# Common type vocabulary (order kept stable for documentation/tests).
COMMON_TYPES: Tuple[str, ...] = (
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
)

# PP-DocLayoutV4 / PaddleOCR-VL raw labels -> common type.
# Notes on the finalized contract:
#   * figure_title -> table_caption (contract folds figure captions into it)
#   * footnote / vision_footnote -> table_footnote
#   * display_formula / inline_formula / formula / formula_number -> formula
#   * number -> page_number (PP-DocLayout ``number`` is the page number class)
#   * header_image / footer_image are layout noise classes -> header/footer
#   * vertical_text / content / abstract / reference* are prose -> text
LABEL_TO_TYPE = {
    # titles
    "doc_title": "doc_title",
    "title": "doc_title",
    "document_title": "doc_title",
    "paragraph_title": "paragraph_title",
    "sub_title": "paragraph_title",
    "section_title": "paragraph_title",
    # prose / text-like
    "text": "text",
    "vertical_text": "text",
    "content": "text",
    "abstract": "text",
    "algorithm": "text",
    "reference": "text",
    "reference_content": "text",
    "aside_text": "text",
    "text_block": "text",
    # tables
    "table": "table",
    "table_title": "table_caption",
    "table_caption": "table_caption",
    "figure_title": "table_caption",
    "figure_caption": "table_caption",
    "chart_title": "table_caption",
    # footnotes
    "footnote": "table_footnote",
    "vision_footnote": "table_footnote",
    "table_footnote": "table_footnote",
    # images / charts / seals
    "image": "image",
    "figure": "image",
    "picture": "image",
    "chart": "chart",
    "seal": "seal",
    "stamp": "seal",
    # page furniture
    "header": "header",
    "header_image": "header",
    "footer": "footer",
    "footer_image": "footer",
    "page_number": "page_number",
    "number": "page_number",
    "page_no": "page_number",
    # formulas
    "formula": "formula",
    "display_formula": "formula",
    "inline_formula": "formula",
    "formula_number": "formula",
    "equation": "formula",
    # lists
    "list": "list",
    "list_item": "list",
    "ordered_list": "list",
    "unordered_list": "list",
}

# Block types that the adapter crops out of the rendered page image and saves
# under ``<output_dir>/block_images/{block_id}.png``.
CROP_TYPES = frozenset({"image", "chart", "seal"})
# Raw labels that are cropped even though they normalize to header/footer.
CROP_LABELS = frozenset({"image", "chart", "seal", "header_image", "footer_image"})

# Common types treated as table-related for optional ``parent_table`` links.
TABLE_CAPTION_TYPES = frozenset({"table_caption", "table_footnote"})

# ---------------------------------------------------------------------------
# geometry_flags (optional IR extension, item 19)
# ---------------------------------------------------------------------------
# Allowed values for ``blocks[].geometry_flags`` (extensible; unknown values are
# rejected by schema validation).
GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT = "bbox_shorter_than_content"
ALLOWED_GEOMETRY_FLAGS = (GEOMETRY_FLAG_BBOX_SHORTER_THAN_CONTENT,)

# Heuristic constants for ``bbox_shorter_than_content`` (200 DPI page pixel frame):
#   * the block's content (``text``) has >= 2 non-empty lines (split on "\n"), AND
#   * bbox height h = source_bbox_px[3] - source_bbox_px[1] satisfies
#         h < 45 px   OR   h < (page median block bbox height) * 1.3
# The flag is only computed for text-like blocks (type == "text", or raw
# ``source_label`` in TEXT_LIKE_LABELS); formula/table/image/seal/chart/etc.
# are never flagged.  It is a *marker only*: bbox/polygon are never modified.
GEOMETRY_BBOX_SHORT_HEIGHT_PX = 45.0
GEOMETRY_BBOX_MEDIAN_RATIO = 1.3
TEXT_LIKE_LABELS = frozenset(
    {
        "text",
        "vertical_text",
        "content",
        "abstract",
        "algorithm",
        "reference",
        "reference_content",
        "aside_text",
    }
)


def normalize_label(raw_label: Optional[str]) -> Tuple[str, Optional[str]]:
    """Map a PaddleOCR-VL ``block_label`` to ``(type, sub_type)``.

    Unknown / empty labels fall back to ``("other", <raw label or None>)``.
    ``sub_type`` keeps the original raw label whenever it carries information
    beyond the common type (i.e. raw label != mapped type).
    """
    raw = (raw_label or "").strip()
    key = raw.lower()
    mapped = LABEL_TO_TYPE.get(key, "other")
    if raw and key != mapped:
        sub_type: Optional[str] = raw
    else:
        sub_type = None
    return mapped, sub_type


def is_crop_block(block_type: str, source_label: Optional[str]) -> bool:
    """Whether a block should be cropped from the page image."""
    label = (source_label or "").strip().lower()
    return block_type in CROP_TYPES or label in CROP_LABELS


# ---------------------------------------------------------------------------
# language support (capabilities.language) — issue #8 A1
# ---------------------------------------------------------------------------
# Provenance (code / docs in this repository):
#   * PP-OCRv6 medium/small: 50 languages — docs/version3.x/algorithm/PP-OCRv6/
#     PP-OCRv6.md §四 "语言支持": 简体中文、繁体中文、英文、日文 + 46 种拉丁语系语言
#     (code list: paddleocr/_utils/langs.py LATIN_LANGS - {"pi"} plus
#     {"ch", "chinese_cht", "en", "japan"}, see paddleocr/_pipelines/ocr.py
#     _PPOCRV6_LANGS).  Used for table-cell text (default --ocr-engine ppocrv6).
#   * PaddleOCR-VL-1.8 recognition: docs/version3.x/algorithm/PaddleOCR-VL/
#     PaddleOCR-VL-1.8.md — MDPBench 17 languages (not enumerated in the doc)
#     and CMLOCRBench "八种少数民族文字": 藏文、传统蒙古文、维吾尔语、哈萨克语、
#     凉山规范彝文、朝鲜语、壮语、白语.
# Codes are BCP-47-like short codes (zh, zh-Hant, en, ja, ...); the 8 minority
# scripts use bo, mn-Mong, ug, kk, ii, ko, za, bca (Central Bai).
PPOCRV6_CORE_LANG_CODES = ("zh", "zh-Hant", "en", "ja")
PPOCRV6_LATIN_LANG_CODES = (
    "fr", "de", "it", "es", "pt", "nl", "pl", "ro", "cs", "sv", "no", "da",
    "fi", "hu", "tr", "vi", "id", "ms", "az", "af", "bs", "hr", "cy", "et",
    "ga", "is", "ku", "lt", "lv", "mt", "mi", "oc", "sk", "sl", "sq", "sw",
    "tl", "uz", "la", "sr-Latn", "ca", "eu", "gl", "lb", "rm", "qu",
)
VL18_MINORITY_LANG_CODES = ("bo", "mn-Mong", "ug", "kk", "ii", "ko", "za", "bca")
SUPPORTED_LANGUAGES = tuple(
    PPOCRV6_CORE_LANG_CODES + PPOCRV6_LATIN_LANG_CODES + VL18_MINORITY_LANG_CODES
)


def default_capabilities(**overrides) -> dict:
    """Fixed-key capability matrix for the PaddleOCR-VL backend.

    Core contract keys: block_bbox, cell_bbox, reading_order, html_tables,
    confidence, polygon, page_image, image_crops, multi_page_postprocess,
    chart_seal_default_image.  Issue #8 adds the KunOCR capability keys
    (block_polygon, region_status, region_score, streaming, kie, rotation_auto,
    native_text_layer, language, chart_to_table, seal, formula); their base
    defaults here are conservative (false/none/[]) and the runner overrides
    them with the values actually used by the run (--chart/--seal,
    --doc-orientation, ...).

    Cell-level boxes come from PaddleOCR table recognition run on each table
    block (``cell_bbox=True``); polygons come from PaddleOCR-VL ``block_quad``
    (blocks) and rectangular cell boxes (cells) (``polygon=True``).
    """
    caps = {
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
        # issue #8 keys — conservative defaults; runner sets actual per-run values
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
    }
    caps.update(overrides)
    return caps
