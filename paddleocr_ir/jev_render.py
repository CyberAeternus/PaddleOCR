"""Candidate-text rendering for the Jev llama.cpp (``/v1/systemone``) route.

The llama.cpp Jev route asks llama-server to compare the **original block
crop** against a **rendered image of the candidate text** (original first,
rendered second — order matters).  This module produces that rendered PNG.

Two backends:

* ``tracecell`` — uses ``tracecell.render.render_text`` when the TraceCell
  package is importable (installed, or on sys.path via ``--tracecell-src`` /
  ``TRACECELL_SRC``).  TraceCell follows the official ``render_label.py``
  plain-text path (18px, line-height 2.0, official font stack, 16px white
  trim, aspect-ratio rewrap) and uses Playwright/Chromium when available, so
  absolute scores are closest to the official numbers.
* ``pil_fallback`` — self-contained PIL rendering with the same plain-text
  geometry (18px font, line-height 2.0, 16px white trim, 1200px wrap width).
  Absolute scores shift versus the official renderer, but candidate ordering
  is stable.  Fonts are picked from the local OS (Microsoft YaHei / SimSun on
  Windows, Noto CJK on Linux, PingFang on macOS, then PIL default).

Neither backend implements the official KaTeX (formula) or HTML-table
renderers: formula/table candidates are rendered as plain text (HTML tags are
shown literally), so their scores are **degraded** — use them for relative
ordering only, never as an absolute quality judgement.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import Callable, Optional, Tuple

FONT_SIZE = 18
LINE_HEIGHT = 2.0
TRIM_PADDING = 16
MAX_ASPECT_RATIO = 8
MIN_TEXT_WIDTH = 480
MAX_TEXT_WIDTH = 1200
DEGRADED_CATEGORIES = ("formula", "table")

_FONT_CANDIDATES = (
    # Windows
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)

RenderFn = Callable[[str], bytes]


def _load_font(size: int):
    from PIL import ImageFont

    for path in _FONT_CANDIDATES:
        try:
            if Path(path).is_file():
                return ImageFont.truetype(path, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # pragma: no cover
        return None


def trim_white_border(png_bytes: bytes, padding: int = TRIM_PADDING) -> bytes:
    """Crop the white border of a rendered PNG, keeping ``padding`` px."""
    from PIL import Image, ImageChops

    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    background = Image.new(image.mode, image.size, "white")
    bbox = ImageChops.difference(image, background).getbbox()
    if not bbox:
        return png_bytes
    left = max(bbox[0] - padding, 0)
    top = max(bbox[1] - padding, 0)
    right = min(bbox[2] + padding, image.width)
    bottom = min(bbox[3] + padding, image.height)
    cropped = image.crop((left, top, right, bottom))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def render_text_pil(text: str) -> bytes:
    """Plain-text PIL rendering (official geometry constants, local fonts)."""
    from PIL import Image, ImageDraw

    font = _load_font(FONT_SIZE)
    max_text_width = MAX_TEXT_WIDTH - TRIM_PADDING * 2

    def _width(s: str) -> float:
        if font is None:
            return len(s) * FONT_SIZE * 0.6
        try:
            return float(font.getlength(s))
        except Exception:
            return len(s) * FONT_SIZE * 0.6

    lines: list[str] = []
    for raw_line in str(text or "").split("\n"):
        current = ""
        for ch in raw_line:
            cand = current + ch
            if _width(cand) > max_text_width and current:
                lines.append(current)
                current = ch
            else:
                current = cand
        lines.append(current)
    if not lines:
        lines = [""]

    line_h = int(FONT_SIZE * LINE_HEIGHT)
    height = line_h * len(lines) + TRIM_PADDING * 2
    width = MAX_TEXT_WIDTH
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    y = TRIM_PADDING
    for line in lines:
        if line:
            draw.text((TRIM_PADDING, y), line, font=font, fill="black")
        y += line_h
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return trim_white_border(buf.getvalue())


def _import_tracecell_render(tracecell_src: Optional[str] = None) -> Optional[RenderFn]:
    try:
        from tracecell.render import render_text  # type: ignore

        return render_text
    except Exception:
        pass
    if not tracecell_src:
        return None
    src = Path(tracecell_src)
    if not src.exists():
        return None
    # accept either the repo root (with src/tracecell) or the src dir itself
    candidates = [src / "src", src]
    for cand in candidates:
        if (cand / "tracecell").is_dir():
            p = str(cand)
            if p not in sys.path:
                sys.path.insert(0, p)
            try:
                from tracecell.render import render_text  # type: ignore

                return render_text
            except Exception:
                return None
    return None


def playwright_available() -> bool:
    """Whether the Playwright package is importable (Chromium renderer possible)."""
    try:
        import playwright  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def tracecell_importable(tracecell_src: Optional[str] = None) -> bool:
    """Whether ``tracecell.render.render_text`` can be imported (installed or from src)."""
    return _import_tracecell_render(tracecell_src) is not None


def resolve_renderer(
    mode: str = "auto", tracecell_src: Optional[str] = None
) -> Tuple[RenderFn, str]:
    """Return ``(render_fn, backend_name)``.

    ``mode``:
      * ``auto`` — use ``tracecell.render`` only when it is importable **and**
        Playwright is available (TraceCell's Chromium path is closest to the
        official renderer); otherwise use the self-contained PIL fallback
        (which has proper CJK fonts on Windows/Linux/macOS).  Note: TraceCell's
        own PIL fallback only looks for Linux Noto fonts and would drop to
        Pillow's built-in Aileron font (no CJK) on Windows, so it is not used
        implicitly.
      * ``tracecell`` — require TraceCell (forces its Chromium path if
        Playwright is available, else its own PIL fallback).
      * ``pil`` — force this module's PIL fallback.
    """
    mode = (mode or "auto").strip().lower()
    if mode not in ("auto", "tracecell", "pil"):
        raise ValueError(f"invalid --render mode {mode!r} (expected auto|tracecell|pil)")
    if mode in ("auto", "tracecell"):
        tc = _import_tracecell_render(tracecell_src)
        if tc is not None and (mode == "tracecell" or playwright_available()):
            return tc, "tracecell"
        if mode == "tracecell":
            raise RuntimeError(
                "tracecell.render is not importable; install 'tracecell[render]' or pass --tracecell-src"
            )
    return render_text_pil, "pil_fallback"


def render_degraded(category: Optional[str]) -> bool:
    """Formula/table candidates are rendered as plain text -> degraded score."""
    return str(category or "") in DEGRADED_CATEGORIES
