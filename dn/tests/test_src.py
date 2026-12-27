"""
Tests for the markdown conversion functions in dn.

These tests cover realistic user stories for converting various file formats to markdown
using the bytes_to_markdown and bytes_store_to_markdown_store functions.
"""

import os
import pytest
from typing import Dict, Any
from collections.abc import Callable
from pathlib import Path

from dn.tests.utils_for_testing_dn import test_data_dir
from dol import Files

from dn.src import bytes_to_markdown, bytes_store_to_markdown_store


# Helper function to read the expected content
def _get_expected_content(filename: str) -> str:
    """Read the expected content for a specific file from the test data"""
    with open(
        os.path.join(test_data_dir, f"{filename}.md"), encoding="utf-8"
    ) as f:
        return f.read()


def test_bytes_to_markdown_with_explicit_format():
    """
    User story: I have a PDF file as bytes and I know its format.
    I want to convert it directly to markdown without any guessing.
    """
    test_key = "test.pdf"
    # Get the PDF file content
    src_files = Files(test_data_dir)
    pdf_bytes = src_files[test_key]

    # Convert with explicit format
    markdown_content = bytes_to_markdown(pdf_bytes, "pdf")

    # Verify it worked correctly
    assert "Page 1" in markdown_content, f"md conversion of {test_key} not as expected"
    # Whitespace-normalized: pypdf's extract_text() word-spacing (single space,
    # double space, or a line break between words) is a pypdf-version/layout
    # detail, not content this test cares about -- pinning to one exact form
    # made this test break on every pypdf upgrade even though the extracted
    # text was fully intact. See thorwhalen/dn#5.
    normalized = " ".join(markdown_content.split())
    assert (
        "This is a title" in normalized
    ), f"md conversion of {test_key} not as expected: {markdown_content!r}"


def test_bytes_to_markdown_with_key_detection():
    """
    User story: I have a DOCX file and its filename, but I don't want to
    manually specify the format. I want the function to extract the format from the filename.
    """
    test_key = "test.docx"
    # Get the DOCX file content
    src_files = Files(test_data_dir)
    docx_bytes = src_files[test_key]

    # Convert using the key (filename) for format detection
    markdown_content = bytes_to_markdown(docx_bytes, input_format=None, key="test.docx")

    # Verify it worked correctly
    assert "This is a title" in markdown_content, f"md conversion of {test_key} not as expected"
    assert "This is Heading 1" in markdown_content, f"md conversion of {test_key} not as expected"


def test_bytes_to_markdown_with_content_detection():
    """
    User story: I have a file as bytes but I don't know its format or original filename.
    I want the function to analyze the bytes and determine the format automatically.
    """
    test_key = "test.html"
    # Get the HTML file content
    src_files = Files(test_data_dir)
    html_bytes = src_files[test_key]

    # Convert using content-based detection
    markdown_content = bytes_to_markdown(
        html_bytes,
        input_format=None,
        key=None,
        ext_to_input_format=None,
        try_bytes_detection=True,
        verbose=True,  # Enable verbose to see detection messages
    )

    # Verify it worked correctly
    assert "Heading 1" in markdown_content, f"md conversion of {test_key} not as expected"
    assert "This is a paragraph" in markdown_content, f"md conversion of {test_key} not as expected"


def test_bytes_to_markdown_with_fallback():
    """
    User story: I have a file in an unsupported format. I want the system to
    handle the failure gracefully and provide a reasonable fallback.
    """
    # Create some bytes that don't match any known format
    unknown_bytes = b"This is some random text that doesn't match any known format"

    # Convert with fallback
    markdown_content = bytes_to_markdown(unknown_bytes, "unknown_format")

    # Verify it fell back to the default fallback
    assert (
        "Conversion Failed" in markdown_content
        or "This is some random text" in markdown_content
    )


def test_bytes_to_markdown_excel_conversion():
    """
    User story: I have an Excel file with data tables that I want to convert
    to markdown tables for documentation.
    """
    test_key = "test.xlsx"
    # Get the Excel file content
    src_files = Files(test_data_dir)
    xlsx_bytes = src_files[test_key]

    # Convert with explicit format
    markdown_content = bytes_to_markdown(xlsx_bytes, "xlsx")

    # Verify it created markdown tables correctly
    assert "Sheet: Sheet1" in markdown_content, f"md conversion of {test_key} not as expected"
    assert "hourly_fee" in markdown_content, f"md conversion of {test_key} not as expected"
    assert "hours" in markdown_content, f"md conversion of {test_key} not as expected"
    assert "total" in markdown_content, f"md conversion of {test_key} not as expected"


def test_bytes_store_to_markdown_store_directory():
    """
    User story: I have a directory with multiple files in different formats.
    I want to batch convert all supported files to markdown and store them in memory.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # Setup target store as an in-memory dictionary
    target_store = {}

    # Convert all files in directory to markdown
    result = bytes_store_to_markdown_store(src_files, target_store, verbose=True)

    # Check that the result is the target_store
    assert result is target_store

    # Verify that the supported file types were converted correctly
    supported_files = [
        "test.docx",
        "test.pptx",
        "test.pdf",
        "test.html",
        "test.xlsx",
        "test.txt",
        "test.md",
        "test.ipynb",
    ]

    for filename in supported_files:
        assert f"{filename}.md" in target_store, f"{filename} not found in target_store"
        assert len(target_store[f"{filename}.md"]) > 0, f"{filename} conversion failed"


def test_bytes_store_to_markdown_store_selective_conversion():
    """
    User story: I have a collection of files but only want to convert specific file types.
    I want to control which files get converted based on their extensions.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # Setup a dict with only docx and pdf files
    filtered_files = {
        k: v for k, v in src_files.items() if k.endswith('.docx') or k.endswith('.pdf')
    }

    # Setup target store as an in-memory dictionary
    target_store = {}

    # Convert only the filtered files
    bytes_store_to_markdown_store(filtered_files, target_store)

    # Verify that only the expected files were converted
    assert len(target_store) == 2
    assert "test.docx.md" in target_store
    assert "test.pdf.md" in target_store
    assert "test.xlsx.md" not in target_store


def test_bytes_store_to_markdown_store_with_custom_key_transform():
    """
    User story: I want to convert files to markdown but need to customize
    the output filenames to match a specific naming convention.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # Filter to only include a few files for simplicity
    filtered_files = {
        k: v for k, v in src_files.items() if k in ['test.docx', 'test.pdf']
    }

    # Setup target store
    target_store = {}

    # Define a custom key transformation function
    def custom_key_transform(key: str) -> str:
        # Remove the extension and add "-markdown.md"
        base_name = os.path.splitext(key)[0]
        return f"{base_name}-markdown.md"

    # Convert with custom key transformation
    bytes_store_to_markdown_store(
        filtered_files, target_store, old_to_new_key=custom_key_transform
    )

    # Verify the custom naming worked
    assert "test-markdown.md" in target_store
    assert "test.docx.md" not in target_store
    assert "test.pdf.md" not in target_store


def test_bytes_store_to_markdown_store_with_custom_egress():
    """
    User story: After converting files to markdown, I want to aggregate all the content
    into a single markdown document with sections for each file.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # Filter to only include a few files for simplicity
    filtered_files = {
        k: v for k, v in src_files.items() if k in ['test.docx', 'test.pdf']
    }

    # Define a custom egress function to aggregate content
    def aggregate_content(store: dict[str, str]) -> str:
        """Combine all markdown content into a single document with headers."""
        result = "# Combined Markdown Document\n\n"

        for filename, content in store.items():
            result += f"## {filename}\n\n{content}\n\n---\n\n"

        return result

    # Convert and aggregate
    aggregated_content = bytes_store_to_markdown_store(
        filtered_files, {}, target_store_egress=aggregate_content
    )

    # Verify the aggregation worked
    assert isinstance(aggregated_content, str)
    assert "# Combined Markdown Document" in aggregated_content
    assert "## test.docx.md" in aggregated_content
    assert "## test.pdf.md" in aggregated_content


def test_bytes_store_to_markdown_store_with_byte_detection_disabled():
    """
    User story: I want to process files strictly by their extensions and
    disable content-based detection for improved performance.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # Create a file with mismatched extension and content
    mismatched_bytes = src_files["test.docx"]  # This is a DOCX file
    test_files = {"fake.xlsx": mismatched_bytes}  # But we'll name it as XLSX

    # Convert without content detection
    target_store = {}
    bytes_store_to_markdown_store(
        test_files, target_store, try_bytes_detection=False  # Disable content detection
    )

    # The system should try to convert as xlsx (based on extension) but might fail
    # We're not testing the specific output, just that it processed based on extension
    assert "fake.xlsx.md" in target_store


def test_file_content_matches_expected():
    """
    User story: I want to ensure that the Markdown conversion produces the expected output
    for each supported file format.
    """
    # Setup source files from test directory
    src_files = Files(test_data_dir)

    # List of supported file formats to test
    supported_files = [
        "test.docx",
        "test.pptx",
        "test.pdf",
        "test.html",
        "test.xlsx",
        "test.txt",
        "test.md",
        "test.ipynb",
    ]

    # For each supported format, test against expected content
    for filename in supported_files:
        # Get file content and expected result
        file_bytes = src_files[filename]

        # Convert to markdown
        converted = bytes_to_markdown(file_bytes, os.path.splitext(filename)[1][1:])

        # Assert content meets basic expectations based on file type
        if "docx" in filename:
            assert "This is a title" in converted, f"md conversion of {filename} not as expected"
            assert "This is Heading 1" in converted, f"md conversion of {filename} not as expected"
        elif "pptx" in filename:
            assert "Slide" in converted, f"md conversion of {filename} not as expected"
        elif "pdf" in filename:
            assert "Page 1" in converted, f"md conversion of {filename} not as expected"
        elif "html" in filename:
            assert "Heading 1" in converted, f"md conversion of {filename} not as expected"
        elif "xlsx" in filename:
            assert "Sheet:" in converted, f"md conversion of {filename} not as expected"
            assert "hourly_fee" in converted, f"md conversion of {filename} not as expected"
        elif "ipynb" in filename:
            assert "Header 1" in converted, f"md conversion of {filename} not as expected"
            assert "code block" in converted, f"md conversion of {filename} not as expected"


def test_bytes_store_to_markdown_store_with_custom_converters():
    """
    User story: I want to use my own custom converter for a specific file format.
    """
    # Setup source files
    src_files = Files(test_data_dir)

    # Filter to only include text files
    text_files = {k: v for k, v in src_files.items() if k.endswith('.txt')}

    # Define a custom converter for text files
    def custom_txt_converter(b: bytes) -> str:
        """A simple custom converter that adds some formatting to text files."""
        text = b.decode('utf-8', errors='ignore')
        lines = text.split('\n')
        result = f"# Custom Converted Text File\n\n"

        for line in lines:
            if line.strip():
                result += f"> {line}\n"

        return result

    # Create a converters dictionary with our custom converter
    custom_converters = {"txt": custom_txt_converter}

    # Setup target store
    target_store = {}

    # Convert using custom converters
    bytes_store_to_markdown_store(
        text_files, target_store, converters=custom_converters
    )

    # Verify our custom converter was used
    assert "test.txt.md" in target_store
    assert "# Custom Converted Text File" in target_store["test.txt.md"]
    assert ">" in target_store["test.txt.md"]


# --- dn#18: pptx notes, notebooks without outputs, extraction records -----------------


def _pptx_with_notes(tmp_path):
    pptx = pytest.importorskip("pptx")
    prs = pptx.Presentation()
    first = prs.slides.add_slide(prs.slide_layouts[5])
    first.shapes.title.text = "Intro"
    first.notes_slide.notes_text_frame.text = "Say hello slowly"
    prs.slides.add_slide(prs.slide_layouts[5]).shapes.title.text = "No notes here"
    path = tmp_path / "deck.pptx"
    prs.save(path)
    return path.read_bytes()


def test_pptx_speaker_notes_follow_their_slide_and_can_be_left_out(tmp_path):
    data = _pptx_with_notes(tmp_path)
    md = bytes_to_markdown(data, "pptx")
    assert "Notes:\nSay hello slowly" in md
    assert md.count("Notes:") == 1  # the slide without notes gets no header
    from dn.src import pptx_to_markdown

    assert "Say hello slowly" not in pptx_to_markdown(data, include_notes=False)


def _notebook(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    nb = nbformat.v4.new_notebook()
    code = nbformat.v4.new_code_cell("print('hi')")
    code.outputs = [nbformat.v4.new_output("stream", name="stdout", text="OUTPUT-TEXT\n")]
    code.execution_count = 3
    nb.cells = [nbformat.v4.new_markdown_cell("# Title"), code]
    path = tmp_path / "nb.ipynb"
    nbformat.write(nb, str(path))
    return path


def test_notebook_outputs_can_be_omitted(tmp_path):
    pytest.importorskip("nbconvert")
    from dn.src import notebook_to_markdown

    path = _notebook(tmp_path)
    assert "OUTPUT-TEXT" in notebook_to_markdown(str(path))
    md = notebook_to_markdown(str(path), include_outputs=False)
    assert "OUTPUT-TEXT" not in md and "print('hi')" in md and "# Title" in md


def test_notebook_templates_do_not_come_from_the_current_folder(tmp_path, monkeypatch):
    pytest.importorskip("nbconvert")
    from dn.src import notebook_to_markdown

    path = _notebook(tmp_path)
    expected = notebook_to_markdown(str(path))
    (tmp_path / "markdown").mkdir()
    (tmp_path / "markdown" / "index.md.j2").write_text("local template")
    monkeypatch.chdir(tmp_path)
    assert notebook_to_markdown(str(path)) == expected


def test_strip_notebook_outputs_writes_a_copy_and_never_the_source(tmp_path):
    nbformat = pytest.importorskip("nbformat")
    from dn.src import strip_notebook_outputs

    path = _notebook(tmp_path)
    out = strip_notebook_outputs(str(path))
    assert out.endswith("nb.stripped.ipynb")
    cell = nbformat.read(out, as_version=4).cells[1]
    assert cell.outputs == [] and cell.execution_count is None
    assert "OUTPUT-TEXT" in path.read_text()  # the source is untouched
    with pytest.raises(ValueError):
        strip_notebook_outputs(str(path), str(path))


def test_extraction_record_tells_empty_from_failed_from_unsupported():
    from dn.src import extract_with_record, ExtractionRecord

    def boom(b):
        raise RuntimeError("bad file")

    converters = {"txt": lambda b: b.decode(), "bad": boom}
    text, ok = extract_with_record(b"words", "txt", converters=converters)
    assert (text, ok.supported, ok.empty, ok.error, ok.chars_out) == ("words", True, False, None, 5)
    _, empty = extract_with_record(b"  ", "txt", converters=converters)
    assert empty.empty and empty.error is None
    text, failed = extract_with_record(b"x", "bad", key="a.bad", converters=converters)
    assert text == "" and "RuntimeError: bad file" in failed.error and failed.key == "a.bad"
    _, unsupported = extract_with_record(b"x", "key", converters=converters)
    assert unsupported.converter == "fallback" and not unsupported.supported


def test_store_conversion_fills_records_and_survives_a_failing_file():
    def boom(b):
        raise RuntimeError("bad file")

    src = {"a.txt": b"hello", "b.bad": b"x", "c.key": b"\x00\x01"}
    out, records = {}, {}
    bytes_store_to_markdown_store(
        src,
        out,
        converters={"txt": lambda b: b.decode(), "bad": boom},
        try_bytes_detection=False,
        records=records,
    )
    assert set(out) == {"a.txt.md", "b.bad.md", "c.key.md"}  # same as without records
    assert records["b.bad"].error is None  # the fallback produced text, as without records
    assert "bad file" in records["b.bad"].failed_attempts[0]
    assert records["c.key"].converter == "fallback" and records["c.key"].error is None
    assert records["a.txt"].bytes_in == 5


def test_a_later_converter_that_succeeds_leaves_no_error_but_notes_the_failed_attempt():
    from dn.src import extract_with_record

    def bad(b):
        raise ValueError("boom")

    text, rec = extract_with_record(
        b"\x00\x01zz",
        converters={"pdf": bad, "docx": lambda b: "good"},
        ext_to_input_format=None,
    )
    assert text == "good" and rec.error is None and rec.converter == "<lambda>"
    assert rec.failed_attempts and "boom" in rec.failed_attempts[0]
    with pytest.raises(TypeError):
        extract_with_record(b"x", "txt", record={})


def test_strip_notebook_outputs_refuses_a_symlink_or_hard_link_to_the_source(tmp_path):
    pytest.importorskip("nbformat")
    from dn.src import strip_notebook_outputs

    path = _notebook(tmp_path)
    link = tmp_path / "link.ipynb"
    link.symlink_to(path)
    hard = tmp_path / "hard.ipynb"
    os.link(path, hard)
    for alias in (link, hard):
        with pytest.raises(ValueError):
            strip_notebook_outputs(str(path), str(alias))
    assert "OUTPUT-TEXT" in path.read_text()


# --- plain text is decoded, not read as HTML ------------------------------------------

PLAIN = "# Title\n\nUse `List<int>` or <br> here.\n\n\n    indented = code\n\n- a\n  - b\n"


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(key="notes.md"),
        dict(key="NOTES.TXT"),
        dict(key="notes.markdown"),
        dict(input_format="md"),
        dict(input_format="txt"),
        dict(key="script.py"),  # no converter is registered for it
        dict(key="README"),
        dict(),
    ],
)
def test_plain_text_is_returned_as_it_is(kwargs):
    assert bytes_to_markdown(PLAIN.encode(), **kwargs) == PLAIN


def test_markdown_that_quotes_html_is_still_markdown():
    text = "# A page\n\n```\n<html>\n  <body>\n```\n"
    assert bytes_to_markdown(text.encode(), key="page.md") == text
    from dn.src import try_to_convert_to_markdown

    assert try_to_convert_to_markdown(text.encode(), key="page.md") == text
    assert try_to_convert_to_markdown(PLAIN.encode()) == PLAIN


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1252"])
def test_plain_text_encodings_and_line_ends(encoding):
    data = "caf\u00e9 \u201cquoted\u201d\r\n\r\nend\r\n".encode(encoding)
    expected = "caf\u00e9 \u201cquoted\u201d\n\nend\n"
    assert bytes_to_markdown(data, key="a.txt") == expected
    assert bytes_to_markdown(data) == expected


def test_a_binary_document_named_txt_is_converted_by_its_content():
    src_files = Files(test_data_dir)
    for name, text in {"test.pdf": "Page 1", "test.docx": "This is Heading 1"}.items():
        assert text in bytes_to_markdown(src_files[name], key="misnamed.txt")
        assert text in bytes_to_markdown(src_files[name], "txt")


def test_utf8_text_with_a_few_invalid_bytes_is_still_utf8():
    text = "caf\u00e9 \u65e5\u672c\u8a9e"
    assert bytes_to_markdown(text.encode() + b"\xe3\x81", key="a.txt").startswith(text)
    log = bytes_to_markdown(text.encode() + b"\xff end", key="a.log")
    assert log == text + "\ufffd end"
    assert bytes_to_markdown("a caf\u00e9".encode("utf-32"), key="a.txt") == "a caf\u00e9"
    for text in ("caf\ufffd ok", "\u00e9 \ufffd \ufffd \ufffd"):  # valid, though it says otherwise
        assert bytes_to_markdown(text.encode(), key="a.txt") == text
    assert bytes_to_markdown(b"\xef\xbb\xbfa \xff b", key="a.txt") == "a \ufffd b"


@pytest.mark.parametrize("name", ["html", "htm", "xhtml", "shtml"])
def test_html_that_starts_with_text(name):
    html = b"Intro <b>bold</b><p>Two</p>"
    for md in (bytes_to_markdown(html, name), bytes_to_markdown(html, key=f"a.{name}")):
        assert "**bold**" in md and "<" not in md
    from dn.src import dflt_converters, try_to_convert_to_markdown

    assert "**bold**" in try_to_convert_to_markdown(html, f"a.{name}")
    own = {**dflt_converters, "html": lambda b: "OWN"}
    assert bytes_to_markdown(html, name, converters=own) == "OWN"
    assert bytes_to_markdown(html, key=f"a.{name}", converters=own) == "OWN"


@pytest.mark.parametrize(
    "text",
    [
        "We look for\n%PDF- first.\n\n    List<int>\n\nThe main objective is speed.\n",
        "<html-viewer src=x>\n\n    List<int>\n",
    ],
)
def test_text_that_only_resembles_a_document_is_text(text):
    assert bytes_to_markdown(text.encode(), key="a.md") == text


@pytest.mark.parametrize("first", ["<?xml version='1.0'?>\n<!DOCTYPE html>", "<!-- a --><!-- b -->"])
def test_a_page_may_start_with_a_declaration_or_a_comment(first):
    page = f"{first}\n<html><body><h1>T</h1></body></html>".encode()
    md = bytes_to_markdown(page, key="a.txt")
    assert "# T" in md and "<h1>" not in md


def test_a_whole_page_or_notebook_named_as_text_is_converted(tmp_path):
    from dn.src import try_to_convert_to_markdown

    page = b"\n<!DOCTYPE html>\n<html><body><h1>T</h1></body></html>"
    notebook = _notebook(tmp_path).read_bytes()
    for name in ("txt", "md"):
        assert "# T" in bytes_to_markdown(page, name)
        assert "<" not in bytes_to_markdown(page, key=f"a.{name}")
        assert "nbformat" not in bytes_to_markdown(notebook, key=f"a.{name}")
    pdf = b"\n" + Files(test_data_dir)["test.pdf"]
    assert "Page 1" in bytes_to_markdown(pdf, key="a.txt")
    own = {"txt": lambda b: "OWN", "pdf": lambda b: "PDF"}
    assert try_to_convert_to_markdown(pdf[1:], "a.txt", converters=own) == "PDF"


def test_html_of_unknown_name_is_still_converted():
    for html in (b"<p>one <b>two</b></p>", b"\n<!-- c --><h1>T</h1>"):
        assert "<" not in bytes_to_markdown(html)


def test_plain_text_record_and_custom_converters():
    from dn.src import extract_with_record

    _, rec = extract_with_record(PLAIN.encode(), key="a.md")
    assert (rec.converter, rec.supported) == ("plain_text_to_markdown", True)
    # a caller's own table decides alone: its "txt" is not used for other names
    own = {"txt": lambda b: "OWN"}
    assert bytes_to_markdown(b"hi", key="a.txt", converters=own) == "OWN"
    assert bytes_to_markdown(b"hi", key="a.log", converters=own) == "hi"


# --- slides: tables and groups --------------------------------------------------------


def test_pptx_tables_and_groups_are_read(tmp_path):
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches

    box = (Inches(1), Inches(1), Inches(2), Inches(1))
    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    slide.shapes.title.text = "Kites"
    table = slide.shapes.add_table(3, 2, *box).table
    cells = [["Kind", "Speed"], ["Delta | wide", "fast\nin wind"], ["All", "hidden"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            table.cell(r, c).text = text
    table.cell(2, 1).text = ""
    table.cell(2, 0).merge(table.cell(2, 1))
    group = slide.shapes.add_group_shape()
    group.shapes.add_textbox(*box).text_frame.text = "In a group"
    inner = group.shapes.add_group_shape()
    inner.shapes.add_textbox(*box).text_frame.text = "In a nested group"
    slide.shapes.add_textbox(*box).text_frame.text = "After"
    path = tmp_path / "deck.pptx"
    prs.save(path)

    md = bytes_to_markdown(path.read_bytes(), "pptx")
    expected_table = (
        "\n\n| Kind | Speed |\n| --- | --- |\n"
        "| Delta \\| wide | fast in wind |\n| All |  |\n\n"
    )
    assert expected_table in md
    parts = ["Kites", "| Kind", "In a group", "In a nested group", "After"]
    assert [md.index(p) for p in parts] == sorted(md.index(p) for p in parts)


# --- rare inputs of the format detection ----------------------------------------------


def _ascii_pdf(text="Kites"):
    """A small PDF of printable characters only."""
    stream = f"BT /F1 24 Tf 72 700 Td ({text}) Tj ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R"
        " /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf, starts = "%PDF-1.4\n", []
    for n, body in enumerate(objects, 1):
        starts.append(len(pdf))
        pdf += f"{n} 0 obj\n{body}\nendobj\n"
    rows = "".join(f"{start:010} 00000 n \n" for start in starts)
    trailer = f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{len(pdf)}\n%%EOF\n"
    return (f"{pdf}xref\n0 6\n0000000000 65535 f \n{rows}{trailer}").encode("ascii")


@pytest.mark.parametrize("before", [b"", b" ", b"\xef\xbb\xbf", b"\xef\xbb\xbf\r\n", b"\n"])
@pytest.mark.parametrize("key", [None, "download", "a.txt"])
def test_a_pdf_of_printable_characters_is_read_as_a_pdf(before, key):
    pytest.importorskip("pypdf")
    md = bytes_to_markdown(before + _ascii_pdf(), key=key)
    assert "Kites" in md and "endobj" not in md


@pytest.mark.parametrize("key", [None, "download", "a.txt", "a.md"])
@pytest.mark.parametrize(
    "before, comment, after",
    [
        (b"\n", b"", b"\nWarning: headers already sent\n"),
        (b"--b\r\n\r\n", b"%\xe2\xe3\xcf\xd3\n", b"\r\n--b--\r\n"),
    ],
)
def test_a_pdf_with_other_bytes_around_it_is_read_as_a_pdf(before, comment, after, key):
    pytest.importorskip("pypdf")
    pdf = _ascii_pdf().replace(b"%PDF-1.4\n", b"%PDF-1.4\n" + comment, 1)
    md = bytes_to_markdown(before + pdf + after, key=key)
    assert "Kites" in md and "endobj" not in md


def test_a_page_that_quotes_a_pdf_is_text():
    whole = _ascii_pdf().decode()
    for quoted in (whole, whole[: whole.index("2 0 obj")]):
        text = f"# The format\n\n```\n{quoted}```\n"
        for key in ("a.md", None):
            assert bytes_to_markdown(text.encode(), key=key) == text


def test_a_long_first_comment_takes_little_memory():
    import tracemalloc

    from dn.src import _converter_for, dflt_converters

    page = b"<!-- " + b"kite " * 200_000 + b"--> <html><p>T</p></html>"
    tracemalloc.start()
    try:
        assert _converter_for("txt", page, dflt_converters) is None
        assert tracemalloc.get_traced_memory()[1] < 5 * len(page)
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", ["htm", "xhtml", "shtml", "HTM"])
def test_a_converter_of_the_callers_own_for_another_name_of_html_is_used(name):
    from dn.src import dflt_converters, try_to_convert_to_markdown

    page = b"<html><p>T</p></html>"
    for table in ({}, dflt_converters):
        own = {**table, name.lower(): lambda b: "OWN"}
        assert try_to_convert_to_markdown(page, f"a.{name}", converters=own) == "OWN"
        assert bytes_to_markdown(page, key=f"a.{name}", converters=own) == "OWN"


@pytest.mark.parametrize("after", ["then run it", "<b>then</b> run it", "<p>then run it</p>"])
def test_text_after_a_nested_list_starts_a_line_of_its_own(after):
    pytest.importorskip("markdownify")
    from dn.src import html_to_markdown

    html = f"<ul><li>a<ol><li><pre>x\n\n\n\ny</pre></li></ol>{after}</li></ul>"
    *block, blank, last = html_to_markdown(html.encode()).splitlines()
    assert block[0] == "* a" and block[-1].strip() == "```"
    assert blank == "" and last.replace("*", "") == "  then run it"
    assert block[2:5] == ["     x", "", ""]  # blank lines in a code block are kept


def test_nested_lists_that_follow_one_another_stay_together():
    pytest.importorskip("markdownify")
    from dn.src import html_to_markdown

    html = b"<ul><li>a<ul><li>b</li></ul>\n<ol><li>c</li></ol></li><li>d</li></ul>"
    assert "\n\n" not in html_to_markdown(html).strip()


def test_text_after_a_nested_bulleted_list_starts_a_line_of_its_own():
    pytest.importorskip("markdownify")
    from dn.src import html_to_markdown

    html = b"<ol><li>a<ul><li><pre>x</pre></li></ul>then run it</li></ol>"
    *_, fence, blank, last = html_to_markdown(html).splitlines()
    assert (fence.strip(), blank, last.strip()) == ("```", "", "then run it")


def test_blank_lines_in_a_block_that_is_never_closed_are_kept():
    pytest.importorskip("markdownify")
    from dn.src import html_text_to_markdown

    page = "<p>a</p><p>~~~</p><p>b</p><pre>x\n\n\n\ny</pre>"
    assert "x\n\n\n\ny" in html_text_to_markdown(page)


def test_html_text_takes_the_options_of_markdownify():
    pytest.importorskip("markdownify")
    from dn.src import html_text_to_markdown

    page = "<h1>T</h1><p>a</p>"
    assert html_text_to_markdown(page).startswith("# T")
    assert "===" not in html_text_to_markdown(page)
    assert html_text_to_markdown(page, heading_style="underlined").startswith("T\n=")


def test_html_text_has_no_run_of_blank_lines_outside_code():
    pytest.importorskip("markdownify")
    from dn.src import html_text_to_markdown

    page = "<p>a</p><p>x<br><br><br><br>y</p><pre>c\n\n\n\nd</pre>"
    text, code = html_text_to_markdown(page).split("```")[:2]
    assert "\n\n\n" not in text and "c\n\n\n\nd" in code


def test_blank_lines_in_code_after_text_in_a_nested_list_are_kept():
    pytest.importorskip("markdownify")
    from dn.src import html_text_to_markdown

    html = "<ol><li>t<ol><li>u<pre>c\n\n\n\nd</pre></li></ol></li></ol>"
    code = html_text_to_markdown(html).split("```")[1].strip()
    assert [line.strip() for line in code.splitlines()] == ["c", "", "", "", "d"]
