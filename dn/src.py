"""
Converting things to markdown

This module provides tools to convert various file formats (PDF, Word, Excel, PowerPoint, HTML)
to markdown format. It includes:
- Default converters for common file formats
- Functions to convert bytes to markdown
- Store-based converters for processing multiple files
"""

# Note: This module is also vendored in dn package
# TODO: Keep in sync and centralize when makes sense

import codecs
import json
import re
from functools import partial
import contextlib
import base64
import io
from typing import (
    Dict,
    Optional,
    Any,
    Union,
)
from collections.abc import Callable, Mapping, MutableMapping, Iterable

from dol import Files, TextFiles

from dn.util import (
    fullpath,
    identity,
    is_url,
    url_to_contents,
    save_to_file_and_return_file,
)
from dn.ebook import (
    AUTOWIRED_EBOOK_FORMATS,
    EBOOK_FORMATS,
    register_ebook_converters,
    sniff_ebook_format,
)
from dn.repair import fenced_code_chunks
from dn.ocr import (
    DFLT_MIN_CHARS_PER_PAGE,
    ocr_is_available,
    ocr_pdf_pages,
)

# Import libraries with error suppression
ignore_import_errors = contextlib.suppress(ImportError)

# Initialize the default converters dictionary
dflt_converters: dict[str, Callable[[bytes], str]] = {}

dflt_md_inner_file_header = "###"

# PDF Conversion
with ignore_import_errors:
    import pypdf

    def pdf_to_markdown(
        pdf_bytes: bytes,
        *,
        md_inner_file_header=dflt_md_inner_file_header,
        ocr: Union[bool, str] = "auto",
        ocr_min_chars_per_page: int = DFLT_MIN_CHARS_PER_PAGE,
        ocr_dpi: Optional[int] = None,
        ocr_lang: Optional[str] = None,
        ocr_max_workers: Optional[int] = None,
        headings: str = "pages",
    ) -> str:
        """Convert PDF to markdown text.

        Args:
            pdf_bytes: The PDF file's bytes.
            md_inner_file_header: Header level for the per-page headings.
            ocr: What to do about pages with no extractable text.

                ``'auto'`` (default)
                    OCR only when the PDF has *no* text layer at all -- i.e. a
                    scanned book, where the alternative is an empty result.
                    Requires the OCR stack; without it, conversion proceeds
                    without OCR rather than failing, and an OCR error is
                    swallowed in favour of the plain-extraction result.
                ``True``
                    OCR every text-less page, even in a PDF that is mostly text
                    (scanned plates, inserts). Raises if OCR is unavailable or
                    fails.
                ``False``
                    Never OCR.

            ocr_min_chars_per_page: Below this many extracted characters, a page
                counts as having no text layer.
            ocr_dpi: Rendering resolution, defaults to :data:`dn.ocr.DFLT_OCR_DPI`.
            ocr_lang: Tesseract language pack(s), e.g. ``'eng+fra'``.
            ocr_max_workers: Concurrent OCR workers.
            headings: ``'pages'`` (default) heads each page ``Page N``;
                ``'outline'`` heads each of the PDF's bookmarks instead (``#`` per
                outline level, cut as :func:`dn.sections.pdf_sections` cuts), with
                an HTML comment where each new page starts. A PDF without
                bookmarks falls back to ``'pages'``, with a warning.

        Returns:
            Markdown text.

        Raises:
            ValueError: If ``ocr`` is not ``'auto'``, ``True``, or ``False``, or
                ``headings`` is not ``'pages'`` or ``'outline'``.
            dn.ocr.OcrError: If ``ocr=True`` and OCR is unavailable or fails.

        Note:
            OCR costs roughly a second per page. Under ``'auto'`` a text PDF
            never pays it -- not even one with blank or figure-only pages, since
            the whole document must be text-less for OCR to engage.
        """
        if ocr not in (True, False, "auto"):
            raise ValueError(
                f"ocr must be 'auto', True, or False; got {ocr!r}. "
                "(A truthy string is not a way to disable OCR.)"
            )
        if headings not in ("pages", "outline"):
            raise ValueError(f"headings must be 'pages' or 'outline'; got {headings!r}")

        pdf_reader = pypdf.PdfReader(io.BytesIO(pdf_bytes))
        texts = [page.extract_text() or "" for page in pdf_reader.pages]

        if ocr is not False:
            empty = [
                i
                for i, text in enumerate(texts)
                if len(text.strip()) < ocr_min_chars_per_page
            ]
            # 'auto' targets scanned documents only: every page text-less. A
            # text PDF with a few plate pages is left alone, because OCRing it
            # would cost minutes for a handful of figure captions.
            engage = bool(empty) and (
                len(empty) == len(texts) if ocr == "auto" else True
            )
            if engage and (ocr is True or ocr_is_available()):
                ocr_kwargs = {
                    key: value
                    for key, value in (
                        ("dpi", ocr_dpi),
                        ("lang", ocr_lang),
                        ("max_workers", ocr_max_workers),
                    )
                    if value is not None
                }
                try:
                    for page_number, text in ocr_pdf_pages(
                        pdf_bytes, pages=empty, **ocr_kwargs
                    ).items():
                        texts[page_number] = text
                except Exception:
                    # 'auto' is opportunistic: a missing language pack or a
                    # render failure must not take down a whole directory
                    # conversion. ocr=True asked for it, so it gets the error.
                    if ocr is True:
                        raise

        if headings == "outline":
            md = _outline_markdown(pdf_reader, texts)
            if md is not None:
                return md
        return "\n\n".join(
            f"{md_inner_file_header} Page {i + 1}\n\n{text}"
            for i, text in enumerate(texts)
        )

    def _outline_markdown(pdf_reader, texts) -> Optional[str]:
        """The pages' ``texts`` cut at the PDF's bookmarks, one heading each; None
        (with a warning) when the PDF has no bookmarks."""
        import warnings

        from dn.sections import (
            DFLT_HEADER_CHARS,
            FRONT_MATTER_TITLE,
            _find_title,
            pdf_outline,
            pdf_sections,
        )

        if not pdf_outline(pdf_reader):
            warnings.warn(
                "headings='outline': this PDF has no bookmarks; using page headings",
                stacklevel=3,
            )
            return None
        sections = pdf_sections(
            pdf_reader, page_text=lambda page: texts[page.page_number]
        )
        blocks = []
        for s in sections:
            text = s.text
            if s.title == FRONT_MATTER_TITLE:
                blocks.append(text)
                continue
            found = _find_title(text, s.title)
            if found is not None and len(text[: found[0]].strip()) <= DFLT_HEADER_CHARS:
                text = text[
                    found[1] :
                ]  # the heading says it (a running header goes too)
            blocks.append(f"{'#' * min(s.level, 6)} {s.title}\n\n{text.strip()}")
        return "\n\n".join(b for b in blocks if b.strip())

    dflt_converters["pdf"] = pdf_to_markdown

# Microsoft Office Conversion
with ignore_import_errors:
    import mammoth  # for .docx  # pip install mammoth

    def docx_to_markdown(docx_bytes: bytes) -> str:
        """Convert DOCX to markdown."""
        result = mammoth.convert_to_markdown(io.BytesIO(docx_bytes))
        return result.value

    dflt_converters["docx"] = docx_to_markdown
    dflt_converters["doc"] = docx_to_markdown

# Excel Conversion
with ignore_import_errors:
    import pandas as pd  # pip install pandas, openpyxl

    def excel_to_markdown(
        excel_bytes: bytes, *, md_inner_file_header=dflt_md_inner_file_header
    ) -> str:
        """Convert Excel files to markdown tables."""
        # Support both xls and xlsx
        dfs = pd.read_excel(io.BytesIO(excel_bytes), sheet_name=None)
        markdown_output = []

        for sheet_name, df in dfs.items():
            markdown_output.append(f"{md_inner_file_header} Sheet: {sheet_name}\n")
            # Convert DataFrame to markdown table
            markdown_output.append(df.to_markdown(index=False))
            markdown_output.append("\n")

        return "\n".join(markdown_output)

    dflt_converters["xlsx"] = excel_to_markdown
    dflt_converters["xls"] = excel_to_markdown

# PowerPoint Conversion
with ignore_import_errors:
    import pptx  # pip install python-pptx

    def _pptx_table_to_markdown(table) -> str:
        """A slide's table as a markdown table, its first row as the header."""

        def _cell_text(cell) -> str:
            text = "" if cell.is_spanned else cell.text  # merged into another cell
            return " ".join(text.split()).replace("|", "\\|")

        rows = [[_cell_text(cell) for cell in row.cells] for row in table.rows]
        if not rows:
            return ""
        header, *body = rows
        rows = [header, ["---"] * len(header), *body]
        return "\n".join(f"| {' | '.join(row)} |" for row in rows)

    def _pptx_shape_texts(shapes) -> Iterable[str]:
        """The text of each shape, tables and the shapes inside groups included."""
        for shape in shapes:
            if hasattr(shape, "shapes"):  # a group
                yield from _pptx_shape_texts(shape.shapes)
            elif getattr(shape, "has_table", False):
                # blank lines around it, or the table does not render as one
                yield f"\n{_pptx_table_to_markdown(shape.table)}\n"
            elif hasattr(shape, "text"):
                yield shape.text

    def pptx_to_markdown(
        pptx_bytes: bytes,
        *,
        md_inner_file_header=dflt_md_inner_file_header,
        include_notes: bool = True,
    ) -> str:
        """Convert PowerPoint to markdown: ``### Slide N``, its shapes' text, its notes.

        Tables become markdown tables, and grouped shapes are read like any other.

        The speaker notes of a slide that has some follow its text under a ``Notes:``
        line; ``include_notes=False`` leaves them out.
        """
        presentation = pptx.Presentation(io.BytesIO(pptx_bytes))
        slides = []

        for i, slide in enumerate(presentation.slides, 1):
            slide_text = [f"{md_inner_file_header} Slide {i}\n"]

            # Extract text from various elements
            slide_text.extend(_pptx_shape_texts(slide.shapes))

            if include_notes and slide.has_notes_slide:
                frame = slide.notes_slide.notes_text_frame
                notes = frame.text.strip() if frame is not None else ""
                if notes:
                    slide_text.append(f"\nNotes:\n{notes}")

            slides.append("\n".join(slide_text))

        return "\n\n".join(slides)

    dflt_converters["pptx"] = pptx_to_markdown
    dflt_converters["ppt"] = pptx_to_markdown

# HTML Conversion
# Defaults for the HTML->Markdown conversion (markdownify's MarkdownConverter
# options). Kept module-level and named the same as the equivalent constant in
# thorwhalen/scraped and thorwhalen/citeget, which replaced html2text (GPL-3.0-
# or-later) with markdownify (MIT) the same way -- see thorwhalen/dn#3.
HTML_TO_MARKDOWN_DEFAULTS = {
    "heading_style": "ATX",  # "# Title", not the underlined setext form
    "bullets": "*",
    "escape_underscores": False,  # keeps identifiers like ``foo_bar`` readable
    "escape_asterisks": False,
}


def _outside_code_fences(markdown: str) -> Iterable[tuple]:
    """Split *markdown* into ``(is_fenced_code, text)`` chunks.

    An unterminated fence keeps everything after it marked as code, which is
    the conservative choice: whitespace inside code is content.

    >>> list(_outside_code_fences("a\\n```\\nb\\n```\\nc\\n"))
    [(False, 'a\\n'), (True, '```\\nb\\n```\\n'), (False, 'c\\n')]
    """
    for is_code, text in fenced_code_chunks(markdown):
        yield is_code is not False, text


def _collapse_blank_runs(markdown: str) -> str:
    """Collapse runs of blank lines to a single one, *outside code blocks*.

    Two blank lines between top-level ``def``s is PEP 8, so a global
    ``re.sub(r"\\n{3,}", "\\n\\n", ...)`` would silently rewrite the source code
    on every technical page converted. Fenced regions pass through untouched.

    >>> _collapse_blank_runs("a\\n\\n\\n\\nb\\n")
    'a\\n\\nb\\n'
    >>> _collapse_blank_runs("```\\na\\n\\n\\n\\nb\\n```\\n")
    '```\\na\\n\\n\\n\\nb\\n```\\n'
    """
    return "".join(
        text if is_code else re.sub(r"\n{3,}", "\n\n", text)
        for is_code, text in _outside_code_fences(markdown)
    )


with ignore_import_errors:
    from markdownify import MarkdownConverter  # pip install markdownify

    class _MarkdownConverter(MarkdownConverter):
        def convert_list(self, el, text, parent_tags):
            """A nested list, apart from the text after it: markdownify joins the two."""
            markdown = super().convert_list(el, text, parent_tags)
            after = next((s for s in el.next_siblings if str(s).strip()), None)
            if "li" in parent_tags and after and after.name not in ("ul", "ol"):
                markdown += "\n\n"
            return markdown

        convert_ul = convert_ol = convert_list

    def html_text_to_markdown(html: str, **markdownify_options) -> str:
        """Convert HTML text to markdown; :func:`html_to_markdown` takes its bytes."""
        options = {**HTML_TO_MARKDOWN_DEFAULTS, **markdownify_options}
        return _collapse_blank_runs(_MarkdownConverter(**options).convert(html))

    def html_to_markdown(html_bytes: bytes, **markdownify_options) -> str:
        """Convert HTML to markdown.

        Args:
            html_bytes: Raw HTML bytes.
            markdownify_options: Options overriding
                :data:`HTML_TO_MARKDOWN_DEFAULTS`, passed to ``markdownify``'s
                ``MarkdownConverter``.
        """
        # Decode bytes to string
        html_str = html_bytes.decode("utf-8", errors="ignore")
        return html_text_to_markdown(html_str, **markdownify_options)

    dflt_converters["html"] = html_to_markdown

#: Other names of the html format; a table of converters needs only ``"html"``.
HTML_ALIASES = ("htm", "xhtml", "shtml")


# Plain text (markdown included)

#: Formats whose text is already the markdown: it is decoded and otherwise left alone.
PLAIN_TEXT_FORMATS = ("md", "markdown", "txt", "text")

# Encodings a byte order mark names. UTF-32 first: its mark starts with UTF-16's.
_ENCODING_OF_BOM = {
    codecs.BOM_UTF32_LE: "utf-32",
    codecs.BOM_UTF32_BE: "utf-32",
    codecs.BOM_UTF16_LE: "utf-16",
    codecs.BOM_UTF16_BE: "utf-16",
}
_WIDE_BOMS = tuple(_ENCODING_OF_BOM)
# Control characters that text files do not hold (tab, newlines, form feed, backspace
# and escape are allowed: logs and terminal captures have them).
_NOT_TEXT_RE = re.compile(rb"[\x00-\x07\x0b\x0e-\x1a\x1c-\x1f]")
_MARKUP_START_RE = re.compile(rb"(?:\xef\xbb\xbf)?\s*<[a-zA-Z!?/]")
_SPACES_RE = re.compile(rb"\s*")
_HTML_FIRST_TAG_RE = re.compile(rb"<(?:!doctype\s+html|html)(?=[\s>])", re.IGNORECASE)
# What may come before that tag: an XML declaration, a comment
_ENDS_OF_PROLOGUE = {b"<?": b"?>", b"<!--": b"-->"}
_PDF_HEADER_LINE_RE = re.compile(rb"(?:\A(?:\xef\xbb\xbf)?\s*|[\r\n])%PDF-")
_PDF_OBJECT_LINE_RE = re.compile(rb"[\r\n]\d+ \d+ obj\b")


def _is_html_page(data: bytes) -> bool:
    """Whether *data* is a whole HTML page: its first tag says so.

    >>> _is_html_page(b"<!-- a page --> <html>"), _is_html_page(b"<!-- <html> -->")
    (True, False)
    """
    pos = len(codecs.BOM_UTF8) if data.startswith(codecs.BOM_UTF8) else 0
    while True:
        pos = _SPACES_RE.match(data, pos).end()
        start = next((s for s in _ENDS_OF_PROLOGUE if data.startswith(s, pos)), None)
        if start is None:
            return bool(_HTML_FIRST_TAG_RE.match(data, pos))
        end = _ENDS_OF_PROLOGUE[start]
        found = data.find(end, pos + len(start))
        if found < 0:
            return False
        pos = found + len(end)


def _decode_invalid_utf8(data: bytes) -> str:
    """Decode bytes that are not valid UTF-8: damaged UTF-8, or Windows-1252.

    Damaged UTF-8 still has more valid characters above ASCII than invalid bytes.
    """
    text = data.decode("utf-8-sig", errors="replace")
    n_invalid = text.count("\ufffd") - data.count("\ufffd".encode())
    n_valid = sum(char > "\x7f" for char in text) - n_invalid
    if n_valid >= n_invalid or data.startswith(codecs.BOM_UTF8):
        return text
    try:
        return data.decode("cp1252")
    except UnicodeDecodeError:
        return data.decode("latin-1")  # takes any byte


def plain_text_to_markdown(text_bytes: bytes) -> str:
    r"""Decode plain text, keeping its blank lines, indentation and angle brackets.

    UTF-8, or UTF-16 or UTF-32 with a byte order mark, else Windows-1252. UTF-8 with
    some invalid bytes (a file cut inside a character) is still read as UTF-8. Line ends
    become ``\n``, as when Python reads a text file.

    >>> plain_text_to_markdown(b"# T\r\n\r\n    x = List<int>\r\n")
    '# T\n\n    x = List<int>\n'
    """
    bom = next(filter(text_bytes.startswith, _WIDE_BOMS), None)
    if bom:
        text = text_bytes.decode(_ENCODING_OF_BOM[bom], errors="replace")
    else:
        try:
            text = text_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = _decode_invalid_utf8(text_bytes)
    return text.replace("\r\n", "\n").replace("\r", "\n")


for _format in PLAIN_TEXT_FORMATS:
    dflt_converters[_format] = plain_text_to_markdown


def _is_binary(data: bytes) -> bool:
    """Whether *data* is surely not plain text."""
    if data.startswith(_WIDE_BOMS):
        return False
    return _is_pdf(data) or b"\x00" in data or _is_wrapped_pdf(data)


def _is_wrapped_pdf(data: bytes) -> bool:
    """Whether *data* is a PDF with other bytes before its header, and not a text quoting one.

    What was sent along with a PDF (a multipart boundary, a warning of the server) may also
    follow it: then only blank space before the header, or bytes that are no UTF-8, tell.
    """
    header = _PDF_HEADER_LINE_RE.search(data[:1024])
    if not (header and _PDF_OBJECT_LINE_RE.search(data) and b"%%EOF" in data):
        return False
    return (
        data.rstrip().endswith(b"%%EOF")
        or bool(re.match(rb"(?:\xef\xbb\xbf)?\s*%PDF-", data))
        or not _is_utf8(data)
    )


def _is_utf8(data: bytes) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _looks_like_plain_text(data: bytes) -> bool:
    """Whether *data*, of unknown format, is text and not markup.

    >>> _looks_like_plain_text(b"a < b"), _looks_like_plain_text(b"<p>a</p>")
    (True, False)
    """
    if data.startswith(_WIDE_BOMS):
        return True
    return not (
        _is_binary(data) or _NOT_TEXT_RE.search(data) or _MARKUP_START_RE.match(data)
    )


def _converter_for(input_format: str, data: bytes, converters: Mapping):
    """The converter registered for *input_format*, or None.

    None too when the format is plain text and *data* is another document (a PDF, a
    whole HTML page or a notebook saved as ``.txt``), so that the content decides.
    """
    converter = converters.get(input_format)
    if converter is None and input_format in HTML_ALIASES:
        return converters.get("html")
    if converter is plain_text_to_markdown and (
        _is_binary(data)
        or _is_html_page(data)
        or (data.lstrip().startswith(b"{") and _is_ipynb(data))
    ):
        return None
    return converter


def _formats_to_try(data: bytes, converters: Mapping) -> list[str]:
    """The formats to try, in order, on *data* whose format could not be detected.

    Text comes first when *data* looks like it: the HTML converter accepts anything,
    and removes blank lines, indentation and whatever is in angle brackets.
    """
    formats = ["pdf", "docx", "html", "xlsx", "ipynb", "pptx"]
    if converters.get("txt") is plain_text_to_markdown and _looks_like_plain_text(data):
        formats.insert(0, "txt")
    return [fmt for fmt in formats if fmt in converters]


# Fallback converter (default)
def default_fallback(b: bytes, input_format: str) -> str:
    """Fallback converter that attempts basic text extraction."""
    try:
        # Try decoding with different encodings
        encodings = ["utf-8", "latin-1", "ascii", "utf-16"]
        for encoding in encodings:
            try:
                return b.decode(encoding)
            except UnicodeDecodeError:
                continue

        # If decoding fails, convert to base64 for preservation
        return f"# Conversion Failed for {input_format}\n\n```\n{base64.b64encode(b).decode('utf-8')}\n```"
    except Exception as e:
        return f"# Conversion Error\n\nCould not convert {input_format}: {str(e)}"


# def bytes_to_markdown(
#     b: bytes,
#     input_format: str,
#     *,
#     converters: Dict[str, Callable[[bytes], str]] = dflt_converters,
#     fallback: Callable = default_fallback,
# ) -> str:
#     """
#     Convert bytes of a given format to markdown text.

#     Args:
#         b (bytes): Input bytes to convert
#         input_format (str): Format of the input (e.g., 'pdf', 'docx')
#         converters (Dict[str, Callable]): Dictionary of format-specific converters
#         fallback (Callable): Fallback conversion method

#     Returns:
#         str: Markdown-formatted text

#     See also: https://github.com/thorwhalen/aix/discussions/3#discussioncomment-12387852
#     """
#     converter = converters.get(input_format.lower(), None)
#     if converter is not None:
#         return converter(b)
#     else:
#         return fallback(b, input_format)


def add_dflt_converter(input_format: str, converter: Callable[[bytes], str]) -> None:
    """Add (or change) a default converter for a given input format."""
    dflt_converters[input_format.lower()] = converter


# --------------------------------------------------------------------------------------
# Convert Jupyter notebooks to Markdown

import os
from collections.abc import Sequence, Callable
from contextlib import suppress

from dol import Pipe

ignore_import_errors = suppress(ImportError, ModuleNotFoundError)

installed_packages = set()

with ignore_import_errors:
    from nbconvert.preprocessors import Preprocessor
    from nbconvert import MarkdownExporter

    installed_packages.add("nbconvert")

with ignore_import_errors:
    import nbformat

    installed_packages.add("nbformat")


def truncate_text(text: str, *, max_chars=200) -> str:
    if len(text) > max_chars:
        cutoff = max_chars
        first_part = text[: int(0.75 * cutoff)]
        last_part = text[-int(0.25 * cutoff) :]
        return f"{first_part}\n...\n{last_part}"
    return text


# TODO: Here's the default is to save md in file. Good default? What are the behaviors of dflt_converters?
# TODO: There's a hubcap.tools.notebook_to_markdown
#       --> Should these be merged?
# TODO: Also there's test2doc.notebook_utils.ensure_notebook_dict that givs us the json
# TODO: Generalize to get more control over output (and source) transformation control
def notebook_to_markdown(
    src_notebook: str | None = None,
    *,
    target_file: str | None = None,  # "*.md"
    output_processors: Sequence[Callable[[str], str]] = (truncate_text,),
    read_encoding: str = "utf-8",
    write_encoding: str = "utf-8",
    include_outputs: bool = True,
):
    """
    Converts a Jupyter notebook to Markdown, applying a output text processors.

    Args:
        src_notebook (str): Path to the source notebook or URL.
        target_file (str, optional): Path to save the converted Markdown file. If None, returns the Markdown content.
            If it starts with ``'*'``, the ``'*'`` is replaced with the source notebook name.
            Popular value for target_file is ``'*.md'``.
        output_processors (Sequence[Callable], optional): List of functions to process cell outputs.
        read_encoding (str): Encoding for reading the source notebook.
        write_encoding (str): Encoding for writing the Markdown file.
        include_outputs (bool): ``False`` leaves every cell's outputs out: code and
            Markdown cells only. Notebooks that embed outputs (images, tables) reach
            tens or hundreds of MB, and the text a reader wants is in the cells.
            See also :func:`strip_notebook_outputs`.


    """

    if src_notebook is None:
        import ipynbname  # pip install ipynbname

        src_notebook = str(ipynbname.path())

    if isinstance(src_notebook, dict):
        src_notebook = json.dumps(src_notebook)

    if isinstance(src_notebook, str) and src_notebook.startswith("~"):
        # Expand user directory
        src_notebook = os.path.expanduser(src_notebook)

    if is_url(src_notebook):
        src_content = url_to_contents(src_notebook)
        src_notebook = save_to_file_and_return_file(src_content)
    elif not isinstance(src_notebook, str) or not os.path.exists(src_notebook):
        src_content = src_notebook
        src_notebook = save_to_file_and_return_file(src_content)

    class TruncateOutputPreprocessor(Preprocessor):
        """Preprocessor that truncates long outputs in Jupyter Notebook cells."""

        def __init__(self, output_processors, include_outputs=True, **kwargs) -> None:
            super().__init__(**kwargs)
            self.include_outputs = include_outputs
            self.output_processors = output_processors
            if self.output_processors:
                self.process_output = Pipe(*output_processors)
            else:
                self.process_output = identity

        def preprocess_cell(self, cell, resources, index):
            if not self.include_outputs and "outputs" in cell:
                cell.outputs = []
            if "outputs" in cell:
                for output in cell.outputs:
                    # Case 1: Traditional text output
                    if isinstance(output, dict):
                        if "text" in output:
                            output["text"] = self.process_output(output["text"])

                        # Case 2: Rich MIME-based data (e.g. text/html, text/plain, etc.)
                        if "data" in output:
                            # Clear all the existing fields
                            output.clear()

                            # Convert it to a 'stream'-type output
                            # 'text' is valid only when 'output_type' is 'stream' or 'error'
                            output["output_type"] = "stream"
                            output["name"] = "stdout"  # required for 'stream'
                            output["text"] = "HTML output truncated. (Data removed)\n"
            return cell, resources

    # Load notebook
    with open(src_notebook, encoding=read_encoding) as f:
        nb = nbformat.read(f, as_version=4)

    # Configure exporter with preprocessor
    # Templates come from nbconvert and Jupyter's folders, not from the current folder
    exporter = MarkdownExporter(extra_template_basedirs=[])

    exporter.register_preprocessor(
        TruncateOutputPreprocessor(output_processors, include_outputs=include_outputs),
        enabled=True,
    )

    # Convert notebook
    body, _ = exporter.from_notebook_node(nb)

    if target_file is not None:
        if target_file.startswith("*"):
            src_notebook_no_ext = os.path.splitext(src_notebook)[0]
            target_file = target_file.replace("*", src_notebook_no_ext, 1)

        # Save markdown file
        with open(target_file, "w", encoding=write_encoding) as f:
            f.write(body)

        return target_file
    else:
        # If no target file is specified, return the markdown content
        return body


dflt_converters["ipynb"] = notebook_to_markdown


def strip_notebook_outputs(
    src: str, dst: str | None = None, *, attachments: bool = False
) -> str:
    """Write a copy of the notebook ``src`` without outputs and execution counts.

    Use it before archiving a notebook in git or sending it anywhere: embedded outputs
    are what make notebooks huge. ``attachments=True`` also drops the images pasted
    into Markdown cells. ``dst`` defaults to ``src`` with ``.stripped`` before the
    extension; ``src`` itself is never changed. Returns the path written.
    """
    base, ext = os.path.splitext(src)
    dst = dst if dst is not None else f"{base}.stripped{ext}"
    if os.path.exists(dst) and os.path.samefile(src, dst):
        raise ValueError("dst must differ from src: the source is never overwritten")
    nb = nbformat.read(src, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
        if attachments:
            cell.pop("attachments", None)
    nbformat.write(nb, dst)
    return dst


# --------------------------------------------------------------------------------------

"""
Functions for detecting content types and converting various formats to markdown.
"""

import io
import binascii
from dataclasses import dataclass
import mimetypes
from typing import Optional, Dict, Any, Union
from collections.abc import Callable
from pathlib import Path
from functools import partial


def _is_pdf(data: bytes) -> bool:
    """Check if bytes represent a PDF file by looking for the PDF header signature."""
    return data[:5] == b"%PDF-"


def _is_docx(data: bytes) -> bool:
    """Check if bytes represent a DOCX file by looking for the ZIP signature and checking if it contains word/document.xml."""
    if data[:4] != b"PK\x03\x04":  # ZIP file signature
        return False

    try:
        with io.BytesIO(data) as f:
            import zipfile

            with zipfile.ZipFile(f) as zip_ref:
                return any("word/document.xml" in name for name in zip_ref.namelist())
    except zipfile.BadZipFile:
        return False


def _is_xlsx(data: bytes) -> bool:
    """Check if bytes represent an XLSX file by looking for the ZIP signature and checking if it contains xl/workbook.xml."""
    if data[:4] != b"PK\x03\x04":  # ZIP file signature
        return False

    try:
        with io.BytesIO(data) as f:
            import zipfile

            with zipfile.ZipFile(f) as zip_ref:
                return any("xl/workbook.xml" in name for name in zip_ref.namelist())
    except zipfile.BadZipFile:
        return False


def _is_pptx(data: bytes) -> bool:
    """Check if bytes represent a PPTX file by looking for the ZIP signature and checking if it contains ppt/presentation.xml."""
    if data[:4] != b"PK\x03\x04":  # ZIP file signature
        return False

    try:
        with io.BytesIO(data) as f:
            import zipfile

            with zipfile.ZipFile(f) as zip_ref:
                return any(
                    "ppt/presentation.xml" in name for name in zip_ref.namelist()
                )
    except zipfile.BadZipFile:
        return False


def _is_html(data: bytes) -> bool:
    """Check if bytes likely represent an HTML file."""
    try:
        text = data.decode("utf-8", errors="ignore").lower()
        return (
            text.strip().startswith("<!doctype html")
            or text.strip().startswith("<html")
            or "<html" in text[:1000]
        )
    except Exception:
        return False


def _is_ipynb(data: bytes) -> bool:
    """Check if bytes represent a Jupyter notebook by checking for JSON with notebook structure."""
    try:
        import json

        notebook = json.loads(data)
        return "cells" in notebook and "metadata" in notebook and "nbformat" in notebook
    except Exception:
        return False


def _detect_with_python_magic(data: bytes) -> str | None:
    """
    Attempt to detect content type using python-magic if available.

    Returns:
        String format identifier or None if detection failed or library not available
    """
    try:
        import magic

        mime = magic.from_buffer(data, mime=True)

        # Map mime types to format identifiers
        if mime == "application/pdf":
            return "pdf"
        elif mime in (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
        ):
            return "docx"
        elif mime in (
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.ms-excel",
        ):
            return "xlsx"
        elif mime in (
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.ms-powerpoint",
        ):
            return "pptx"
        elif mime in ("text/html", "application/xhtml+xml"):
            return "html"
        elif mime == "application/json":
            # Need to check if it's specifically a Jupyter notebook
            try:
                if _is_ipynb(data):
                    return "ipynb"
            except Exception:
                pass
            return None
    except (ImportError, Exception):
        return None

    return None


def _detect_content_type(
    data: bytes, key: str | None = None, *, verbose: bool = False
) -> str:
    """
    Detect the content type of the given bytes using multiple strategies.

    Args:
        data: The byte data to analyze
        key: Optional filename that can be used for extension-based detection
        verbose: Whether to print detection information

    Returns:
        String representing the detected format (e.g., 'pdf', 'docx', etc.)
    """

    def _log(msg):
        if verbose:
            key_info = f"[{key}] " if key else ""
            print(f"{key_info}{msg}")

    # Try python-magic first if available
    magic_result = _detect_with_python_magic(data)
    if magic_result:
        _log(f"Detected content type via python-magic: {magic_result}")
        return magic_result

    # Fall back to signature-based detection
    if _is_pdf(data):
        _log("Detected PDF via signature")
        return "pdf"
    elif _is_docx(data):
        _log("Detected DOCX via internal structure")
        return "docx"
    elif _is_xlsx(data):
        _log("Detected XLSX via internal structure")
        return "xlsx"
    elif _is_pptx(data):
        _log("Detected PPTX via internal structure")
        return "pptx"
    elif _is_ipynb(data):
        _log("Detected Jupyter notebook via structure")
        return "ipynb"
    elif _is_html(data):
        _log("Detected HTML via content pattern")
        return "html"

    ebook_format = sniff_ebook_format(data)
    if ebook_format is not None:
        _log(f"Detected {ebook_format} via signature")
        return ebook_format

    # Try to use extension from the key if available
    if key:
        extension = Path(key).suffix.lstrip(".").lower()
        if extension in HTML_ALIASES:
            extension = "html"
        if extension in AUTOWIRED_EBOOK_FORMATS or extension in (
            "pdf",
            "docx",
            "doc",
            "xlsx",
            "xls",
            "pptx",
            "ppt",
            "html",
            "ipynb",
        ):
            _log(f"Detected content type via filename extension: {extension}")
            return extension

        # Also try mimetypes module for extension-based detection
        mime_type, _ = mimetypes.guess_type(key)
        if mime_type:
            if mime_type == "application/pdf":
                _log("Detected PDF via mimetypes")
                return "pdf"
            elif mime_type in (
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                "application/msword",
            ):
                _log("Detected Word document via mimetypes")
                return "docx"
            elif mime_type in (
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                "application/vnd.ms-excel",
            ):
                _log("Detected Excel document via mimetypes")
                return "xlsx"
            elif mime_type in (
                "application/vnd.openxmlformats-officedocument.presentationml.presentation",
                "application/vnd.ms-powerpoint",
            ):
                _log("Detected PowerPoint document via mimetypes")
                return "pptx"
            elif mime_type in ("text/html", "application/xhtml+xml"):
                _log("Detected HTML via mimetypes")
                return "html"

    # Additional text-based detection for JSON/Jupyter notebooks
    try:
        # Try to decode first ~1000 bytes to see if it's text
        sample = data[:1000].decode("utf-8", errors="ignore")

        # Check for JSON structure that might be a notebook
        if sample.strip().startswith("{") and "}" in sample:
            try:
                if _is_ipynb(data):
                    _log("Detected Jupyter notebook via JSON pattern")
                    return "ipynb"
            except Exception:
                pass
    except Exception:
        pass

    _log("Could not determine content type")
    return "unknown"


def try_to_convert_to_markdown(
    data: bytes,
    key: str | None = None,
    *,
    converters: dict[str, Callable] | None = None,
    verbose: bool = False,
) -> str | None:
    """
    Attempts to identify the content type of the given bytes and convert it to markdown
    using appropriate converters from dn.src.

    Args:
        data: The byte data to convert
        key: Optional identifier/filename to help with content detection and for verbose output
        converters: Optional dictionary of content type to converter function mappings
                   If None, uses the default converters from contexts module
        verbose: Whether to print information about the conversion process

    Returns:
        Markdown string if conversion successful, None otherwise


    """
    if converters is None:
        converters = dflt_converters

    def _log(msg):
        if verbose:
            key_info = f"[{key}] " if key else ""
            print(f"{key_info}{msg}")

    # A plain text name wins over the content, which may quote HTML
    extension = get_extension(key) if key else ""
    if _converter_for(extension, data, converters) is plain_text_to_markdown:
        content_type = extension
    else:
        content_type = _detect_content_type(data, key, verbose=verbose)
        if content_type == "html" and extension in {*HTML_ALIASES} & {*converters}:
            content_type = extension  # a converter of the caller's own

    if content_type == "unknown":
        _log("Could not detect content type. Trying common formats...")

        for fmt in _formats_to_try(data, converters):
            _log(f"Attempting conversion as {fmt}...")
            try:
                result = bytes_to_markdown(data, fmt, converters=converters)
                _log(f"Successfully converted content as {fmt}")
                return result
            except Exception as e:
                _log(f"Failed to convert as {fmt}: {str(e)}")

        _log("Could not convert content with any available converter")
        return None

    # Content type detected, try the corresponding converter
    if content_type in converters:
        try:
            result = bytes_to_markdown(data, content_type, converters=converters)
            _log(f"Successfully converted {content_type} to markdown")
            return result
        except Exception as e:
            _log(f"Failed to convert {content_type} to markdown: {str(e)}")
            return None
    else:
        _log(f"No converter available for {content_type}")
        return None


# --------------------------------------------------------------------------------------
# Markdown stores


def get_extension(path: str) -> str:
    """Get the extension of a file path."""
    return Path(path).suffix.lstrip(".").lower()


def extensions_not_supported_by_converters(
    paths: str | Iterable[str], converters: Iterable = dflt_converters
):
    """
    Returns a set of file extensions that are not supported by the given converters.

    Args:
        paths (str or Iterable): A list of file paths or the root directory to check for paths.
        converters (dict): An iterable of extensions supported by the converters.
            By default, it's the default converters (a dict, so keys are considered).

    Returns:
        set: A set of file extensions that are not supported by the given converters.

    """
    if isinstance(paths, str):
        paths = Files(paths)

    paths_extensions = {get_extension(path) for path in paths}
    supported_extensions = set(converters)

    return paths_extensions - supported_extensions


def _resolve_src_bytes_store_and_target_text_store(src_files, target_store):
    """
    Resolves the source bytes store and target text store.
    """
    if isinstance(src_files, str):
        src_rootdir = fullpath(src_files)
        src_files = Files(src_rootdir)
    else:
        if hasattr(src_files, "rootdir"):
            src_rootdir = src_files.rootdir
        else:
            src_rootdir = None

    if target_store is None:
        target_store = dict()

    if isinstance(target_store, str):
        target_store = TextFiles(target_store)

    return src_files, target_store


# def bytes_store_to_markdown_store(
#     src_files: Union[str, Mapping[str, bytes]],
#     target_store: Union[str, MutableMapping[str, bytes]] = None,
#     *,
#     converters: Dict[str, Callable[[bytes], str]] = dflt_converters,
#     verbose: bool = False,
#     old_to_new_key: Callable[[str], str] = lambda x: x + ".md",
#     target_store_egress: Callable[[Mapping], Any] = identity,
# ):
#     """
#     Converts files to markdown using the specified converters.

#     Tip: You can use `target_store_egress=aggregate_store` to get an aggregate string
#     as your output.
#     """
#     src_files, target_store = _resolve_src_bytes_store_and_target_text_store(
#         src_files, target_store
#     )
#     _bytes_to_markdown = partial(bytes_to_markdown, converters=converters)

#     for src_key, src_bytes in src_files.items():
#         if verbose:
#             print(f"Converting {src_key} to markdown")
#         ext = get_extension(src_key)
#         target_key = old_to_new_key(src_key)
#         target_store[target_key] = _bytes_to_markdown(src_bytes, ext)

#     return target_store_egress(target_store)


# --------------------------------------------------------------------------------------
# What a conversion did: the per-file extraction record


def _name_of(converter) -> str:
    return getattr(converter, "__name__", None) or type(converter).__name__


@dataclass(frozen=True)
class ExtractionRecord:
    """What converting one file did, so "no text" can be told from "it failed".

    ``converter`` is the name of the converter that ran, or ``'fallback'`` when none
    handled the format (the fallback only decodes bytes as text: for a format dn does
    not support, such as Keynote, what comes out is not the document's text).
    ``empty`` is true when the conversion succeeded and produced no text (a scan that
    needs OCR, an empty sheet). ``error`` is the exception's text when the conversion
    failed and produced nothing. ``failed_attempts`` lists converters that raised
    before the one that produced the text (or the fallback did): a non-empty tuple
    with ``error`` None means the text is from a later attempt, not from a failure.
    """

    key: str | None = None
    input_format: str | None = None
    converter: str | None = None
    bytes_in: int = 0
    chars_out: int = 0
    empty: bool = False
    error: str | None = None
    failed_attempts: tuple[str, ...] = ()

    @property
    def supported(self) -> bool:
        """False when no converter handled the format (the fallback ran or nothing did)."""
        return self.converter not in (None, "fallback")


def extract_with_record(
    b: bytes, input_format: str | None = None, **kwargs
) -> tuple[str, ExtractionRecord]:
    """Convert like :func:`bytes_to_markdown`, and say what happened; never raises.

    A conversion that raises gives ``("", record)`` with ``record.error`` set. Takes
    the keyword arguments of :func:`bytes_to_markdown` (``key=...`` names the file in
    the record).

    >>> text, rec = extract_with_record(b"plain words", "txt", converters={})
    >>> (rec.converter, rec.supported, rec.empty, rec.chars_out)
    ('fallback', False, False, 11)
    >>> text, rec = extract_with_record(b"", "txt", converters={"txt": lambda b: b.decode()})
    >>> (rec.supported, rec.empty)
    (True, True)
    """
    if "record" in kwargs:
        raise TypeError("extract_with_record fills its own record; do not pass one")
    info: dict = {}
    key = kwargs.get("key")
    try:
        text = bytes_to_markdown(b, input_format, record=info, **kwargs)
    except Exception as error:  # noqa: BLE001 - the point is to report, not to raise
        info["error"] = f"{type(error).__name__}: {error}"
        info["failed_attempts"] = tuple(info.get("failed_attempts", ()))
        return "", ExtractionRecord(key=key, bytes_in=len(b), **info)
    info["failed_attempts"] = tuple(info.get("failed_attempts", ()))
    return text, ExtractionRecord(
        key=key,
        bytes_in=len(b),
        chars_out=len(text),
        empty=not text.strip(),
        **info,
    )


def bytes_to_markdown(
    b: bytes,
    input_format: str | None = None,
    *,
    key: str | None = None,
    converters: dict[str, Callable[[bytes], str]] = dflt_converters,
    fallback: Callable = default_fallback,
    ext_to_input_format: Callable[[str], str] = lambda x: x,
    try_bytes_detection: bool = True,
    verbose: bool = False,
    record: dict | None = None,
) -> str:
    """
    Convert bytes to markdown text using a flexible detection strategy.

    The function follows this logic to find a converter:
    1. If input_format is provided, use it directly to find a converter (but a PDF, an
       HTML page or a notebook said to be plain text goes to step 3)
    2. If input_format is None but key is provided, extract format using ext_to_input_format
    3. If try_bytes_detection is True, attempt content-type detection from bytes
    4. If no converter found through above methods, use the fallback

    Args:
        b (bytes): Input bytes to convert
        input_format (str, optional): Format of the input (e.g., 'pdf', 'docx')
        key (str, optional): Filename or identifier to help with format detection
        converters (Dict[str, Callable]): Dictionary of format-specific converters
        fallback (Callable): Fallback conversion method
        ext_to_input_format (Callable): Function to extract format from key
        try_bytes_detection (bool): Whether to try content detection from bytes
        verbose (bool): Whether to print detection information
        record (dict, optional): Filled with what happened: ``input_format`` and
            ``converter`` (the converter's name, or ``'fallback'`` when none handled
            the format). See :func:`extract_with_record`.

    Returns:
        str: Markdown-formatted text

    Examples:
        # Convert with explicit format
        md = bytes_to_markdown(pdf_bytes, 'pdf')

        # Convert using filename extension
        md = bytes_to_markdown(file_bytes, key='document.docx')

        # Convert using only content-based detection
        md = bytes_to_markdown(file_bytes, input_format=None,
                              ext_to_input_format=None)

        # Convert with explicit format and disable content detection
        md = bytes_to_markdown(file_bytes, 'xlsx', try_bytes_detection=False)
    """

    def _log(msg):
        if verbose:
            key_info = f"[{key}] " if key else ""
            print(f"{key_info}{msg}")

    def _convert(converter, fmt):
        if record is not None:
            record.update(input_format=fmt, converter=_name_of(converter))
        try:
            return converter(b)
        except Exception as error:
            if record is not None:  # a failure that a later attempt may hide
                attempts = record.setdefault("failed_attempts", [])
                attempts.append(f"{fmt}: {type(error).__name__}: {error}")
            raise

    # Strategy 1: Use provided input_format
    if input_format is not None:
        _log(f"Using provided input format: {input_format}")
        format_key = input_format.lower()
        converter = _converter_for(format_key, b, converters)
        if converter is not None:
            return _convert(converter, format_key)

    # Strategy 2: Extract format from key
    if input_format is None and key is not None and ext_to_input_format is not None:
        try:
            ext = get_extension(key)
            format_key = ext_to_input_format(ext).lower()
            _log(f"Detected format from key: {format_key}")
            converter = _converter_for(format_key, b, converters)
            if converter is not None:
                return _convert(converter, format_key)
        except Exception as e:
            _log(f"Error extracting format from key: {str(e)}")

    # Strategy 3: Detect from bytes content
    if try_bytes_detection:
        try:
            _log("Attempting content-based format detection")
            content_type = _detect_content_type(b, key, verbose=verbose)
            if content_type != "unknown":
                _log(f"Detected content type: {content_type}")
                converter = converters.get(content_type.lower())
                if converter is not None:
                    return _convert(converter, content_type.lower())

            # If unknown, try common formats in a reasonable order
            if content_type == "unknown":
                _log("Could not detect content type. Trying common formats...")
                for fmt in _formats_to_try(b, converters):
                    _log(f"Attempting conversion as {fmt}...")
                    try:
                        result = _convert(converters[fmt], fmt)
                        _log(f"Successfully converted content as {fmt}")
                        return result
                    except Exception as e:
                        _log(f"Failed to convert as {fmt}: {str(e)}")
        except Exception as e:
            _log(f"Error during content detection: {str(e)}")

    # Strategy 4: Use fallback
    _log("Using fallback converter")
    detected_format = input_format or (key and get_extension(key)) or "unknown"
    if record is not None:
        record.update(input_format=detected_format, converter="fallback")
    return fallback(b, detected_format)


def bytes_store_to_markdown_store(
    src_files: str | Mapping[str, bytes],
    target_store: str | MutableMapping[str, bytes] = None,
    *,
    converters: dict[str, Callable[[bytes], str]] = dflt_converters,
    fallback: Callable = default_fallback,
    ext_to_input_format: Callable[[str], str] = lambda x: x,
    try_bytes_detection: bool = True,
    verbose: bool = False,
    old_to_new_key: Callable[[str], str] = lambda x: x + ".md",
    target_store_egress: Callable[[Mapping], Any] = identity,
    records: MutableMapping[str, "ExtractionRecord"] | None = None,
) -> Any:
    """
    Converts files to markdown using the enhanced bytes_to_markdown function.

    Args:
        src_files: Source files as a directory path or mapping
        target_store: Target store for markdown output
        converters: Dictionary of format-specific converters
        fallback: Fallback conversion method
        ext_to_input_format: Function to extract format from key
        try_bytes_detection: Whether to try content detection from bytes
        verbose: Whether to print detection information
        old_to_new_key: Function to transform source keys to target keys
        target_store_egress: Function to process the target store before returning
        records: A mapping filled with one :class:`ExtractionRecord` per source key
            (converter used, bytes in, characters out, ``empty``, ``error``). Given
            one, a file whose conversion raises no longer stops the run: it gets a
            record with the error and no target entry.

    Returns:
        Result of applying target_store_egress to the target store

    Examples:
        # Convert all files in a directory using extension detection
        result = bytes_store_to_markdown_store('path/to/files', 'path/to/output')

        # Convert using content-based detection
        result = bytes_store_to_markdown_store('path/to/files', 'path/to/output',
                                             ext_to_input_format=None)
    """
    src_files, target_store = _resolve_src_bytes_store_and_target_text_store(
        src_files, target_store
    )

    for src_key, src_bytes in src_files.items():
        if verbose:
            print(f"Converting {src_key} to markdown")

        target_key = old_to_new_key(src_key)
        if records is not None:
            text, records[src_key] = extract_with_record(
                src_bytes,
                key=src_key,
                converters=converters,
                fallback=fallback,
                ext_to_input_format=ext_to_input_format,
                try_bytes_detection=try_bytes_detection,
                verbose=verbose,
            )
            if records[src_key].error is None:
                target_store[target_key] = text
            continue
        target_store[target_key] = bytes_to_markdown(
            src_bytes,
            input_format=None,  # We'll detect from key or bytes
            key=src_key,
            converters=converters,
            fallback=fallback,
            ext_to_input_format=ext_to_input_format,
            try_bytes_detection=try_bytes_detection,
            verbose=verbose,
        )

    return target_store_egress(target_store)


# --------------------------------------------------------------------------------------
# Ebook Conversion (EPUB, MOBI, AZW3, ...)
#
# Ebook backends lean on external binaries (calibre, pandoc) rather than importable
# packages, so unlike the converters above they can't be gated behind an ImportError
# suppressor. They are registered unconditionally; dn.ebook raises an error naming
# what to install if none of its backends is available. See dn/ebook.py.

register_ebook_converters(dflt_converters)
