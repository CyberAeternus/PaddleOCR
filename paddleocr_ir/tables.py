"""Tiny HTML-table grid parser (stdlib only).

Used for two purposes:
  * derive ``(n_row, n_col)`` from the HTML string PaddleOCR-VL puts into
    ``table`` blocks (``parse_table_shape``);
  * parse a table HTML into its logical grid — each cell with
    ``row_col/row_span/col_span`` and inner HTML — which is used to validate
    that generated table HTML matches the cell grid (``parse_table_grid``).

Handles ``rowspan`` / ``colspan`` occupancy, tolerates malformed HTML,
ignores nested tables, and returns ``(None, None)`` whenever the shape cannot
be determined.
"""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any, Dict, List, Optional, Set, Tuple


def _to_span(value: Optional[str]) -> int:
    """Parse rowspan/colspan attribute; invalid values collapse to 1."""
    if value is None:
        return 1
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return 1
    if n < 1:
        return 1
    # Guard against absurd values in malformed markup.
    return min(n, 1000)


class _TableGridParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth = 0  # <table> nesting depth
        self.saw_table = False
        self.row_count = 0  # number of <tr> (or implicit rows) seen
        self.occupied: List[Set[int]] = []  # occupied columns per grid row
        self.max_col = 0
        self._current_col = 0
        self._cur_row = 0  # 0-based logical row index
        self.cells: List[Dict[str, Any]] = []
        self._open_cell: Optional[Dict[str, Any]] = None

    def _new_row(self) -> None:
        self._close_cell()
        self.row_count += 1
        self._cur_row = self.row_count - 1
        while len(self.occupied) <= self._cur_row:
            self.occupied.append(set())
        self._current_col = 0

    def _close_cell(self) -> None:
        if self._open_cell is not None:
            self._open_cell["inner_html"] = "".join(self._open_cell.pop("_parts", []))
            self._open_cell = None

    def _occupy(self, row_idx: int, col: int, rowspan: int, colspan: int) -> None:
        for r in range(row_idx, row_idx + rowspan):
            while len(self.occupied) <= r:
                self.occupied.append(set())
            for c in range(col, col + colspan):
                self.occupied[r].add(c)
                if c + 1 > self.max_col:
                    self.max_col = c + 1

    def _next_free_col(self, row_idx: int, start: int) -> int:
        row = self.occupied[row_idx] if row_idx < len(self.occupied) else set()
        col = start
        while col in row:
            col += 1
        return col

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "table":
            self.saw_table = True
            self.depth += 1
            return
        if self.depth > 1:
            return  # inside a nested table: ignore its rows/cells
        if tag == "tr":
            self._new_row()
        elif tag in ("td", "th"):
            self._close_cell()  # tolerate unclosed previous cell
            if self.row_count == 0:
                self._new_row()  # cell without an explicit <tr>
            attr_map = {str(k).lower(): v for k, v in attrs}
            rowspan = _to_span(attr_map.get("rowspan"))
            colspan = _to_span(attr_map.get("colspan"))
            col = self._next_free_col(self._cur_row, self._current_col)
            self._occupy(self._cur_row, col, rowspan, colspan)
            self._current_col = col + colspan
            cell = {
                "row": self._cur_row,
                "col": col,
                "row_span": rowspan,
                "col_span": colspan,
                "_parts": [],
            }
            self._open_cell = cell
            self.cells.append(cell)

    def handle_startendtag(self, tag, attrs):
        # Self-closing <td/> etc.: treat like a start tag (followed by end).
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self._open_cell is not None and self.depth <= 1:
            self._open_cell["_parts"].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag == "table":
            if self.depth > 0:
                self.depth -= 1
            if self.depth == 0:
                self._close_cell()
            return
        if self.depth > 1:
            return
        if tag == "tr":
            self._close_cell()
            self._current_col = 0
        elif tag in ("td", "th"):
            self._close_cell()
        # Counting happens on start tags so unclosed cells in malformed HTML
        # are still counted once.

    def close(self):
        super().close()
        self._close_cell()


def parse_table_grid(html: Optional[str]) -> Dict[str, Any]:
    """Parse table HTML into a logical grid.

    Returns ``{"n_row": int|None, "n_col": int|None, "cells": [...]}`` where
    each cell (document order) is
    ``{"row", "col", "row_span", "col_span", "inner_html"}``.
    ``n_row``/``n_col`` are ``None`` when no table cells could be parsed.
    """
    if not html or not isinstance(html, str):
        return {"n_row": None, "n_col": None, "cells": []}
    if "<t" not in html.lower():  # cheap reject: no <table>/<tr>/<td> at all
        return {"n_row": None, "n_col": None, "cells": []}
    parser = _TableGridParser()
    try:
        parser.feed(html)
        parser.close()
    except Exception:
        return {"n_row": None, "n_col": None, "cells": []}
    if not parser.cells:
        return {"n_row": None, "n_col": None, "cells": []}
    n_row = max(parser.row_count, len(parser.occupied))
    n_col = parser.max_col
    if n_row <= 0 or n_col <= 0:
        return {"n_row": None, "n_col": None, "cells": []}
    cells = [
        {
            "row": c["row"],
            "col": c["col"],
            "row_span": c["row_span"],
            "col_span": c["col_span"],
            "inner_html": c.get("inner_html", ""),
        }
        for c in parser.cells
    ]
    return {"n_row": n_row, "n_col": n_col, "cells": cells}


def parse_table_shape(html: Optional[str]) -> Tuple[Optional[int], Optional[int]]:
    """Return ``(n_row, n_col)`` for an HTML table string, or ``(None, None)``."""
    grid = parse_table_grid(html)
    return grid["n_row"], grid["n_col"]
