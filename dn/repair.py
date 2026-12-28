"""Markdown repair and cleanup utilities.

Pure string→string transforms for fixing common markdown artifacts.
These arise from web scraping, AI-generated text, format conversion,
or copy-paste from rich-text sources.

Main entry point::

    >>> from dn.repair import repair_markdown
    >>> repair_markdown('[Title\\n\\nDescription.](http://x.com)')
    '[Title](http://x.com) — Description.'

Individual fixers can be used standalone or composed.
"""

import re
from collections import Counter
from functools import partial
from typing import Callable, Iterator, Optional

_IMAGE = r"!\[[^\]]*\]\([^)]*\)"
_IMAGE_RE = re.compile(_IMAGE)
# A link (or image) whose text holds no bracket except escaped ones and those of whole
# images, so that the match cannot start at a link's bracket and end inside an image it
# contains. (Runs of ordinary characters are matched whole, for speed and memory.) The
# backslashes before it, in pairs, escape one another and not the bracket.
_LINK_RE = re.compile(
    rf"(?<!\\)((?:\\\\)*)\[([^\[\]!\\]*(?:(?:{_IMAGE}|!|\\[\s\S])[^\[\]!\\]*)*)\]\(([^)]+)\)"
)
_LINE_RE = re.compile(r"[^\n]*\n|[^\n]+")
_EMPTY_LINK_RE = re.compile(r"(?<!(?<!\\)!)\[\s*\]\([^)]+\)")
_ITEM_RE = re.compile(r"(?:[-*+]|\d{1,9}[.)]) {1,4}")
_BREAK_RE = re.compile(r" *(?:(?:- *){3,}|(?:\* *){3,})$")  # `- - -` is no list
_FENCE_RE = re.compile(r"((?:\[[ xX]\] {1,4})?)(?:(`{3,})[^`\n]*|(~{3,})[^\n]*)$")


def _width(indent: str) -> int:
    """The columns ``indent`` takes, a tab going to the next multiple of four."""
    return len(indent.expandtabs(4))


def _opening_fence(line: str, margins: list[int]) -> Optional[tuple[str, int, int]]:
    """Follow open list items, even when their fences come after a paragraph."""
    line = line.rstrip("\r\n").expandtabs(4)
    indent = len(line) - len(line.lstrip(" "))
    if indent == len(line):  # blank lines leave the items open
        return
    while indent < margins[-1]:
        margins.pop()
    if indent > margins[-1] + 3 or _BREAK_RE.match(line):
        return

    start = indent
    while item := _ITEM_RE.match(line, start):
        start = item.end()
        margins.append(start)
    if opens := _FENCE_RE.match(line, start):
        checkbox, ticks, tildes = opens.groups()
        if checkbox and start == indent:
            return
        # A fence that can stand on its own still admits unindented code.
        margin = 0 if start == indent and indent <= 3 else margins[-1]
        return ticks or tildes, margin, margins[-1] + len(checkbox) + 3


def fenced_code_chunks(md: str) -> Iterator[tuple[Optional[bool], str]]:
    """Split ``md`` into ``(is_code, text)`` chunks: the fenced code blocks, and the rest.

    ``is_code`` is ``None`` for a last chunk whose fence is never closed: the caller says
    whether that is code. A block that starts a list's item ends with the item, so that
    code which is not indented as the item is comes out as text (CommonMark says so too).

    >>> list(fenced_code_chunks("a\\n```\\nb\\n```\\nc"))
    [(False, 'a\\n'), (True, '```\\nb\\n```\\n'), (False, 'c')]
    >>> list(fenced_code_chunks("- ```\\n  b\\nc\\n```\\nd"))
    [(True, '- ```\\n  b\\n'), (False, 'c\\n'), (None, '```\\nd')]
    """
    chunk, fence = [], ""
    margins = [0]  # the page, then the content column of each open list item
    margin = most = 0  # of an item's lines, and of its closing fence
    for line in _LINE_RE.findall(md):
        if fence:
            mark = line.strip()
            indent = _width(line[: len(line) - len(line.lstrip(" \t"))])
            # A closing fence behind a tab closes, whatever the column: an open block
            # would leave the code after it to the fixers.
            spaces = len(line) - len(line.lstrip(" "))
            if mark.startswith(fence) and not mark.strip(fence[0]) and spaces <= most:
                while indent < margins[-1]:
                    margins.pop()
                yield True, "".join([*chunk, line])
                chunk, fence = [], ""
                continue
            if not mark or indent >= margin:
                chunk.append(line)
                continue
            yield True, "".join(chunk)  # the item ends, and its block with it
            chunk, fence = [], ""
        if opens := _opening_fence(line, margins):
            if chunk:
                yield False, "".join(chunk)
            chunk = []
            fence, margin, most = opens
        chunk.append(line)
    if chunk:
        yield (None if fence else False), "".join(chunk)


def _outside_fenced_code(fix: Callable[[str], str], md: str) -> str:
    """Apply ``fix`` to what is not in a fenced code block.

    A fence that is never closed is taken for text, so that a stray one does not keep the
    rest of a page from being repaired.

    >>> _outside_fenced_code(str.upper, "a\\n```\\nb\\n```\\nc")
    'A\\n```\\nb\\n```\\nC'
    """
    chunks, text = [], ""
    for is_code, chunk in fenced_code_chunks(md):
        if is_code:
            chunks += [fix(text), chunk]
            text = ""
        else:
            text += chunk
    return "".join([*chunks, fix(text)])


def repair_markdown(md: str) -> str:
    """Fix common markdown rendering issues.

    Applies all available fixers in sequence:

    1. **Multi-line links**: ``[text with\\nnewlines](url)`` → single-line link
       with description appended after an em-dash.
    2. **Empty links**: ``[](url)`` → removed (images are kept, alt text or not).

    Fenced code blocks are left as they are.

    This is useful as a post-processing step on any markdown, regardless of
    how it was generated.

    Parameters
    ----------
    md : str
        Markdown text to repair.

    Returns
    -------
    str
        Repaired markdown text.

    Examples
    --------
    >>> repair_markdown('[Title\\n\\nDescription.](http://x.com)')
    '[Title](http://x.com) — Description.'
    >>> repair_markdown('[Good link](http://x.com)')
    '[Good link](http://x.com)'
    >>> repair_markdown('before [](http://empty) after')
    'before  after'
    """
    md = fix_multiline_links(md)
    md = fix_empty_links(md)
    return md


def fix_multiline_links(md: str) -> str:
    """Fix markdown links whose text spans multiple lines.

    Collapses ``[title\\ndescription](url)`` into
    ``[title](url) — description``.

    Parameters
    ----------
    md : str
        Markdown text.

    Returns
    -------
    str
        Text with multi-line links collapsed.

    Examples
    --------
    >>> fix_multiline_links('[Hello\\n\\nWorld](http://x.com)')
    '[Hello](http://x.com) — World'
    >>> fix_multiline_links('[Single line](http://x.com)')
    '[Single line](http://x.com)'

    An image inside the link's text stays whole:

    >>> fix_multiline_links('[Hello\\n![](fig.png)](http://x.com)')
    '[Hello](http://x.com) — ![](fig.png)'
    """

    def _collapse_link(match):
        before, text, url = match.groups()
        if "\n" not in text:
            return match.group(0)
        # A newline in an image's alt text is not a break between two lines of the link
        full_text = _IMAGE_RE.sub(
            lambda m: " ".join(filter(None, map(str.strip, m.group(0).split("\n")))),
            text,
        )
        lines = [line.strip() for line in full_text.split("\n") if line.strip()]
        if len(lines) <= 1:
            return match.group(0)  # Not actually multi-line
        title = lines[0]
        desc = " ".join(lines[1:])
        return f"{before}[{title}]({url}) — {desc}"

    return _outside_fenced_code(partial(_sub_links, _LINK_RE, _collapse_link), md)


def _sub_links(link_re: re.Pattern, repl, md: str) -> str:
    """``link_re.sub``, in linear time on links that are never closed.

    No link ends after the last ``)``: looking there takes quadratic time on ``[a](b [a](b``.
    """
    end = md.rfind(")") + 1
    return link_re.sub(repl, md[:end]) + md[end:]


def fix_empty_links(md: str) -> str:
    """Remove empty links like ``[](url)``.

    Examples
    --------
    >>> fix_empty_links('before [](http://x.com) after')
    'before  after'
    >>> fix_empty_links('[real](http://x.com)')
    '[real](http://x.com)'

    An image without alt text is not an empty link:

    >>> fix_empty_links('![](fig.png) and [![](fig.png)](http://x.com)')
    '![](fig.png) and [![](fig.png)](http://x.com)'
    """
    return _outside_fenced_code(partial(_sub_links, _EMPTY_LINK_RE, ""), md)


def remove_hyperlink_crap(string: str) -> str:
    r"""Remove unwanted hyperlink artifacts from text.

    Cleans up common artifacts from AI-generated or copy-pasted text:

    - ChatGPT UTM tracking: ``?utm_source=chatgpt.com``
    - ChatGPT citation markers: ``oai_citation:\d+‡``
    - Double hyperlinks: ``[[X](Y)](Y)`` → ``[X](Y)``
      (common when copying from Claude)

    Parameters
    ----------
    string : str
        Text to clean.

    Returns
    -------
    str
        Cleaned text.

    Examples
    --------
    >>> remove_hyperlink_crap('See [here](http://x.com?utm_source=chatgpt.com)')
    'See [here](http://x.com)'
    >>> remove_hyperlink_crap('[[Title](http://x.com)](http://x.com)')
    '[Title](http://x.com)'
    """
    string = string.replace("?utm_source=chatgpt.com", "")
    string = string.replace("&utm_source=chatgpt.com", "")
    string = re.sub(r"oai_citation:\d*‡", "", string)

    # Remove double hyperlinks: [[X](Y)](Y) -> [X](Y)
    # Tolerant of trailing-slash differences
    pattern = r"\[\[([^\]]+)\]\(([^)]+?)/?\)\]\(\2/?\)"
    replacement = r"[\1](\2)"
    string = re.sub(pattern, replacement, string)

    return string


def remove_improperly_double_newlines(string: str) -> str:
    r"""Remove spurious double newlines caused by whitespace-only lines.

    Replaces patterns like ``\n   \n`` (newline, spaces, newline) with a
    single newline. Also normalizes ``\r\n`` and ``\n\r`` to ``\n``.

    Parameters
    ----------
    string : str
        Text to clean.

    Returns
    -------
    str
        Text with spurious double newlines removed.

    Examples
    --------
    >>> remove_improperly_double_newlines("a\n\nb\n  \nc")
    'a\n\nb\nc'
    """
    string = string.replace("\n\r", "\n").replace("\r\n", "\n")
    return re.sub(r"\n +\n", "\n", string)


def _dflt_protect_repeated(line: str) -> bool:
    """Structural markdown lines that must be allowed to repeat freely.

    These tokens legitimately recur all over a document; removing them by frequency
    would wreck formatting. We protect blank lines, code fences, and table-separator /
    horizontal-rule rows.

    >>> _dflt_protect_repeated("")
    True
    >>> _dflt_protect_repeated("```python")
    True
    >>> _dflt_protect_repeated("---|---|---")
    True
    >>> _dflt_protect_repeated("  * [Nav link](/page)")
    False
    """
    s = line.strip()
    if s == "":
        return True
    if s.startswith("```") or s.startswith("~~~"):
        return True
    # markdown table-separator / horizontal-rule rows: only | : - and spaces (with a dash)
    if "-" in s and re.fullmatch(r"[|:\-\s]+", s):
        return True
    return False


def strip_repeated_lines(
    md: str,
    *,
    min_repeats: int = 30,
    protect: Callable[[str], bool] = _dflt_protect_repeated,
    keep_first: bool = False,
) -> str:
    """Remove boilerplate lines that recur throughout scraped/aggregated markdown.

    Web-scrape and multi-page aggregates are dominated by chrome that repeats on every
    page -- navigation sidebars, header/footer menus, cookie banners. Such a file can be
    >95% duplicated boilerplate. This drops every line (compared ignoring its trailing
    newline) whose total occurrence count exceeds ``min_repeats``, leaving the unique
    content behind.

    Structural markdown lines (blank lines, code fences, table separators) are protected
    by ``protect`` so formatting survives no matter how often they recur. Pair this with
    :func:`remove_improperly_double_newlines` afterwards to tidy the gaps left behind.

    Parameters
    ----------
    md : str
        The markdown text.
    min_repeats : int
        Lines occurring strictly more than this many times are removed. Defaults to 30.
    protect : Callable[[str], bool]
        Predicate; lines for which it returns True are always kept. Defaults to
        protecting blank lines, code fences and table separators.
    keep_first : bool
        If True, keep the first occurrence of each removed line (e.g. to retain one copy
        of a nav menu as a table of contents). Defaults to False (remove all occurrences,
        since boilerplate is pure noise in an AI context).

    Returns
    -------
    str
        The markdown with repeated boilerplate removed.

    Examples
    --------
    >>> md = "# Real title\\nNAV\\nunique A\\nNAV\\nunique B\\nNAV\\nunique C\\nNAV\\n"
    >>> print(strip_repeated_lines(md, min_repeats=2))
    # Real title
    unique A
    unique B
    unique C
    <BLANKLINE>
    >>> print(strip_repeated_lines(md, min_repeats=2, keep_first=True))
    # Real title
    NAV
    unique A
    unique B
    unique C
    <BLANKLINE>
    """
    lines = md.splitlines(keepends=True)
    counts = Counter(ln.rstrip("\n") for ln in lines)
    out = []
    seen = set()
    for ln in lines:
        key = ln.rstrip("\n")
        if counts[key] > min_repeats and not protect(ln):
            if keep_first and key not in seen:
                seen.add(key)
                out.append(ln)
            continue  # drop this (repeated, unprotected) line
        out.append(ln)
    return "".join(out)
