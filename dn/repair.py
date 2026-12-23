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
from typing import Callable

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
# An opening fence, maybe on the first line of a list's item
_FENCE_RE = re.compile(
    r"( {0,3}(?:(?:[-*+]|\d{1,9}[.)]) {1,4})*)(?:(`{3,})[^`\n]*|(~{3,})[^\n]*)$"
)


def _outside_fenced_code(fix: Callable[[str], str], md: str) -> str:
    """Apply ``fix`` to what is not in a fenced code block.

    A fence that is never closed is taken for text, so that a stray one does not keep the
    rest of a page from being repaired.

    >>> _outside_fenced_code(str.upper, "a\\n```\\nb\\n```\\nc")
    'A\\n```\\nb\\n```\\nC'
    """
    if "```" not in md and "~~~" not in md:
        return fix(md)
    chunks, text, code = [], [], []
    fence, margin = "", 0
    for line in _LINE_RE.findall(md):
        if fence:
            code.append(line)
            mark = line.strip()
            is_indented = len(line) - len(line.lstrip(" ")) > margin + 3
            if mark.startswith(fence) and not mark.strip(fence[0]) and not is_indented:
                chunks += [fix("".join(text)), "".join(code)]
                text, code, fence = [], [], ""
        elif opens := _FENCE_RE.match(line.rstrip("\r\n")):
            before, *fences = opens.groups()
            code, fence, margin = [line], next(filter(None, fences)), 0
            if (
                before.strip()
            ):  # in a list, the closing fence is indented as the item is
                margin = len(before)
        else:
            text.append(line)
    return "".join([*chunks, fix("".join(text + code))])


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
