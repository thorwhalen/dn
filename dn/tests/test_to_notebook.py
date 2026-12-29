"""``markdown_to_notebook``: which lines become code cells, and which stay prose."""

import pytest

from dn import markdown_to_notebook


def _cells(markdown):
    """``(cell type, text)`` of each cell."""
    cells = markdown_to_notebook(markdown)["cells"]
    return [(c["cell_type"], "".join(c["source"]).strip("\n")) for c in cells]


@pytest.mark.parametrize(
    "info", ["c++", "python title=x", "{python}", " python", "python ", "objective-c"]
)
def test_any_info_string_opens_a_code_cell(info):
    text = f"Before.\n\n```{info}\na = 1\n```\n\nBetween.\n\n```python\nb = 2\n```\n\nAfter."
    assert _cells(text) == [
        ("markdown", "Before."),
        ("code", "a = 1"),
        ("markdown", "Between."),
        ("code", "b = 2"),
        ("markdown", "After."),
    ]


def test_a_longer_or_tilde_fence_holds_shorter_ones():
    text = "````md\n```python\nx\n```\n````\n\nProse.\n\n~~~\ny\n~~~\n"
    assert _cells(text) == [
        ("code", "```python\nx\n```"),
        ("markdown", "Prose."),
        ("code", "y"),
    ]


def test_code_of_a_list_item_loses_the_indent_of_its_fence():
    text = "1. Do this:\n\n   ```python\n   if x:\n       y()\n   ```\n\n2. Then that.\n"
    assert _cells(text) == [
        ("markdown", "1. Do this:"),
        ("code", "if x:\n    y()"),
        ("markdown", "2. Then that."),
    ]


def test_a_fence_right_after_a_bullet():
    text = "- ```python\n  x = 1\n  ```\n\nProse.\n"
    assert _cells(text) == [("code", "x = 1"), ("markdown", "Prose.")]


def test_a_block_that_ends_with_its_item_keeps_its_last_line():
    assert _cells("- ```\n  x = 1\n\nProse.\n") == [
        ("code", "x = 1"),
        ("markdown", "Prose."),
    ]


def test_a_fence_never_closed_stays_in_the_prose_around_it():
    text = "Prose.\n\n```python\nx = 1"
    assert _cells(text) == [("markdown", text)]


def test_windows_line_ends():
    text = "Prose.\r\n\r\n```python\r\nx = 1\r\ny = 2\r\n```\r\n"
    assert _cells(text.encode()) == [("markdown", "Prose."), ("code", "x = 1\ny = 2")]


def test_code_at_the_margin_is_left_as_it_is():
    text = "```make\nall:\n\techo  a\n```\n"
    assert _cells(text) == [("code", "all:\n\techo  a")]


def test_a_block_without_code_gives_no_cell():
    assert _cells("a\n\n```\n```\n\nb\n") == [("markdown", "a"), ("markdown", "b")]
