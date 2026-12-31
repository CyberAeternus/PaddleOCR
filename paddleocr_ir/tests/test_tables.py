import unittest

from paddleocr_ir.tables import parse_table_shape


class TestTableShape(unittest.TestCase):
    def test_simple_table(self):
        html = (
            "<table><thead><tr><th>A</th><th>B</th><th>C</th></tr></thead>"
            "<tbody><tr><td>1</td><td>2</td><td>3</td></tr></tbody></table>"
        )
        self.assertEqual(parse_table_shape(html), (2, 3))

    def test_colspan(self):
        html = (
            "<table><tr><td colspan=2>A</td><td>B</td></tr>"
            "<tr><td>1</td><td>2</td><td>3</td></tr></table>"
        )
        self.assertEqual(parse_table_shape(html), (2, 3))

    def test_rowspan(self):
        html = (
            "<table><tr><td rowspan=2>A</td><td>B</td></tr>"
            "<tr><td>C</td></tr><tr><td>D</td><td>E</td></tr></table>"
        )
        self.assertEqual(parse_table_shape(html), (3, 2))

    def test_rowspan_and_colspan(self):
        html = (
            "<table>"
            "<tr><td rowspan=2 colspan=2>A</td><td>B</td></tr>"
            "<tr><td>C</td></tr>"
            "</table>"
        )
        # Row 0: A occupies cols 0-1, B col 2. Row 1: cols 0-1 occupied, C col 2.
        self.assertEqual(parse_table_shape(html), (2, 3))

    def test_ragged_rows(self):
        html = "<table><tr><td>a</td></tr><tr><td>b</td><td>c</td><td>d</td></tr></table>"
        self.assertEqual(parse_table_shape(html), (2, 3))

    def test_malformed_missing_close_tags(self):
        html = "<table><tr><td>a<td>b<tr><td>c<td>d</table>"
        self.assertEqual(parse_table_shape(html), (2, 2))

    def test_invalid_span_values_collapse_to_one(self):
        html = (
            "<table><tr><td rowspan='abc' colspan='0'>a</td><td>b</td></tr>"
            "<tr><td>c</td><td>d</td></tr></table>"
        )
        self.assertEqual(parse_table_shape(html), (2, 2))

    def test_nested_table_ignored(self):
        html = (
            "<table><tr><td>outer<table><tr><td>x</td><td>y</td></tr></table></td>"
            "<td>b</td></tr></table>"
        )
        self.assertEqual(parse_table_shape(html), (1, 2))

    def test_non_table_returns_none(self):
        for value in ("", None, "plain text", "<p>not a table</p>", "<table></table>"):
            with self.subTest(value=value):
                self.assertEqual(parse_table_shape(value), (None, None))

    def test_garbage_html_returns_none_or_shape(self):
        n_row, n_col = parse_table_shape("<table><tr><td")
        # Unterminated single cell is still a 1x1 grid; must not raise.
        self.assertIn((n_row, n_col), ((1, 1), (None, None)))


if __name__ == "__main__":
    unittest.main()
