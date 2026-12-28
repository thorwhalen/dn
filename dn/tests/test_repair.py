"""Tests for the markdown repair functions."""

import time

import pytest

from dn.repair import fenced_code_chunks
from dn.repair import fix_empty_links, fix_multiline_links, repair_markdown


@pytest.mark.parametrize(
    "md",
    [
        "![](fig.png)",
        "![ ](fig.png)",
        "[![](fig.png)](http://x.com)",
        "[![A cat](cat.png)](http://x.com)",
        "text ![](a.png)![](b.png) text",
    ],
)
def test_images_are_not_empty_links(md):
    assert fix_empty_links(md) == md
    assert repair_markdown(md) == md


def test_empty_links_next_to_images_are_removed():
    assert fix_empty_links("![](a.png)[](http://x.com)") == "![](a.png)"
    assert fix_empty_links("[](http://x.com)![](a.png)") == "![](a.png)"


@pytest.mark.parametrize(
    "md, expected",
    [
        ("[Card\n![](a.png)](http://x.com)", "[Card](http://x.com) — ![](a.png)"),
        (
            "[Card\n\n![A cat](a.png)\n\nMore](http://x.com)",
            "[Card](http://x.com) — ![A cat](a.png) More",
        ),
        ("[![](a.png)\n\nCard](http://x.com)", "[![](a.png)](http://x.com) — Card"),
        (
            "[![A cat\nasleep](a.png)\nCard](http://x.com)",
            "[![A cat asleep](a.png)](http://x.com) — Card",
        ),
        ("![A cat\n\nasleep](a.png)", "![A cat](a.png) — asleep"),  # as before
        ("[\n![](a.png)\n](http://x.com)", "[\n![](a.png)\n](http://x.com)"),
    ],
)
def test_a_multiline_link_keeps_its_own_target_and_its_images(md, expected):
    assert fix_multiline_links(md) == expected


def test_repair_a_page_with_images_and_links():
    page = """# Kites

![](kite.png)

[](http://x.com/anchor)Read [the guide](http://x.com/guide).

[![](thumb.png)](http://x.com/gallery)

[Box kites

![](box.png)

Easy to build.](http://x.com/box)

[Delta kites
Fast.](http://x.com/delta)
"""
    assert repair_markdown(page) == """# Kites

![](kite.png)

Read [the guide](http://x.com/guide).

[![](thumb.png)](http://x.com/gallery)

[Box kites](http://x.com/box) — ![](box.png) Easy to build.

[Delta kites](http://x.com/delta) — Fast.
"""


@pytest.mark.parametrize(
    "md, expected",
    [
        ("[A\n\\[b\nc](u)", "[A](u) — \\[b c"),
        ("[Kite \\[1\\]\nfast](u)", "[Kite \\[1\\]](u) — fast"),
        ("[Kite!\r\nfast](u)", "[Kite!](u) — fast"),
        # a bracket that opens nothing, before a link
        ("arr[0\nthen [a](u)", "arr[0\nthen [a](u)"),
        ("\\[not a link\nbut [a\nb](u)", "\\[not a link\nbut [a](u) — b"),
    ],
)
def test_other_brackets_around_multiline_links(md, expected):
    assert fix_multiline_links(md) == expected


def test_an_escaped_mark_before_an_empty_link_is_not_an_image():
    assert fix_empty_links("Hello\\![](u)") == "Hello\\!"


@pytest.mark.parametrize("unit", ["[a](b \n", "[![a](b ", "![a](b ", "[a\n", "[![" + " " * 20])
def test_unclosed_links_take_little_time(unit):
    start = time.perf_counter()
    fix_multiline_links("[x](y) " + unit * 20_000)  # seconds when quadratic
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize(
    "md, expected",
    [
        ("\\\\[a\nb](u)", "\\\\[a](u) \u2014 b"),
        ("\\\\\\[a\nb](u)", "\\\\\\[a\nb](u)"),  # the third one escapes the bracket
        ("[![A cat\n\nasleep](a.png)\nCard](u)", "[![A cat asleep](a.png)](u) \u2014 Card"),
    ],
)
def test_escaped_backslashes_and_blank_lines_in_an_alt_text(md, expected):
    assert fix_multiline_links(md) == expected


BROKEN, FIXED = "[a\nb](u) [](v)\n", "[a](u) \u2014 b \n"


@pytest.mark.parametrize("line_end", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "opens, closes",
    [("```", "```"), ("```md", "```"), ("  ~~~", "~~~~"), ("````", "```\n````"), ("~~~", "```\n~~~  ")],
)
def test_links_in_a_code_block_are_left_alone(opens, closes, line_end):
    code = f"{opens}\n{BROKEN}{closes}\n".replace("\n", line_end)
    assert repair_markdown(BROKEN + code + BROKEN) == FIXED + code + FIXED


@pytest.mark.parametrize(
    "stray", ["```\n", "a ``` b\n", "```inline``` code\n", "    ```\n", "~~~~\n~~~\n"]
)
def test_a_fence_that_opens_no_block_keeps_nothing_from_being_repaired(stray):
    assert repair_markdown(stray + BROKEN) == stray + FIXED


@pytest.mark.parametrize("unit", ["[](", "\\\\", "```\n", "````a\n", "[](u\n```\n"])
def test_empty_links_and_fences_never_closed_take_little_time(unit):
    start = time.perf_counter()
    repair_markdown("[](y) " + unit * 40_000)  # seconds when quadratic
    assert time.perf_counter() - start < 2


@pytest.mark.parametrize("marker", ["- ", "* ", "1. ", "10. ", "- 1. ", "-   "])
def test_a_code_block_that_starts_a_list_item_is_one(marker):
    block = f"{marker}```\n{' ' * len(marker)}[a\n"
    block += f"{' ' * len(marker)}b](u)\n{' ' * len(marker)}```\n\n"
    plain = f"x\n\n```\n{BROKEN}```\n"
    assert repair_markdown(block + BROKEN + plain) == block + FIXED + plain


def test_a_link_around_a_code_block_is_left_as_it_is():
    card = "[Title\n\n```\ncode\n```\n\nmore](http://x.com)"
    assert repair_markdown(card) == card


def test_a_block_never_closed_ends_with_its_list_item():
    item = f"- ```\n  {BROKEN.strip().replace(chr(10), chr(10) + '  ')}\n\n"
    plain = f"x\n\n```\n{BROKEN}```\n"
    assert repair_markdown(item + BROKEN + plain) == item + FIXED + plain


def test_a_fence_with_a_language_after_an_open_item_starts_a_block_of_its_own():
    blocks = f"- ```\n  a\n```py\n{BROKEN}```\n"
    assert repair_markdown(blocks + BROKEN) == blocks + FIXED


@pytest.mark.parametrize("marker", ["-\t", "1.\t", "-\t-\t", "- [ ] ", "* [x] ", "1. [X] "])
@pytest.mark.parametrize("indent", ["marker", "item", "tab"])
def test_a_tab_or_a_checkbox_before_the_fence(marker, indent):
    item = marker.split("[")[0]
    width = len((marker if indent == "marker" else item).expandtabs(4))
    margin = "\t" * -(-width // 4) if indent == "tab" else " " * width
    block = f"{marker}```\n{margin}[a\n{margin}b](u)\n{margin}```\n"
    assert repair_markdown(block + BROKEN) == block + FIXED


def test_a_checkbox_outside_a_list_opens_no_block():
    stray = "[ ] ```\n"
    assert repair_markdown(stray + BROKEN + "```\n") == stray + FIXED + "```\n"


@pytest.mark.parametrize("item", ["", "1. run\n\n   "])
def test_a_closing_fence_behind_a_tab_leaves_the_code_as_it_is(item):
    block = f"{item}```\n{BROKEN}\t```\n"
    assert repair_markdown(block) == block


@pytest.mark.parametrize("marker, most", [("", 3), ("- ", 5), ("- [ ] ", 9)])
def test_a_closing_fence_is_indented_as_its_item_or_three_more(marker, most):
    code = " " * (2 if marker else 0) + "a\n"
    for spaces, closed in ((most, True), (most + 1, None)):
        block = f"{marker}```\n{code}{' ' * spaces}```\n"
        assert list(fenced_code_chunks(block)) == [(closed, block)], spaces


def test_a_blank_line_does_not_end_the_block_of_an_item():
    block = f"- ```\n  a\n\n  {BROKEN.strip().replace(chr(10), chr(10) + '  ')}\n  ```\n"
    assert repair_markdown(block) == block


@pytest.mark.parametrize(
    "text", ["10. outer\n    * inner\n      more\n\n", "* outer\n  * inner\n  more\n\n"]
)
def test_a_fence_can_continue_an_outer_item_after_a_nested_list(text):
    code = "    ~~~\n    a\n\n    b\n    ~~~\n"
    assert list(fenced_code_chunks(text + code)) == [(False, text), (True, code)]


@pytest.mark.parametrize("prefix", ["", "* a\n  * b\n\nplain text\n\n"])
def test_four_spaces_outside_a_list_do_not_open_a_fence(prefix):
    text = prefix + "    ```\n    a\n    ```\n"
    assert list(fenced_code_chunks(text)) == [(False, text)]


def test_an_outdented_closing_fence_also_ends_its_list_item():
    code = "10. ```\n    a\n```\n"
    text = "    ```\n    b\n    ```\n"
    assert list(fenced_code_chunks(code + text)) == [(True, code), (False, text)]


@pytest.mark.parametrize("line", ["- - -", "* * *", "---", "***"])
def test_a_thematic_break_opens_no_list_item(line):
    text = f"{line}\n\n    ```\n\n"
    code = f"```\n{BROKEN.strip()}\n```\n"
    assert list(fenced_code_chunks(text + code)) == [(False, text), (True, code)]
