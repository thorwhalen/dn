> built 2026-12-29 21:11 UTC from 7dc9d23 (main) · dn 0.0.31. Details: build_info.json

# index.html.md

# dn

Markdown parsing and generation: convert notebooks, PDF, Word, Excel, PowerPoint, HTML, ebooks and scanned pages to Markdown, and cut a long Markdown document into addressable sections.

```bash
pip install dn
```

Each format needs its own small dependency, installed on demand: see [Optional Dependencies]().

# Examples

## To and from jupyter notebooks

```python
from dn import markdown_to_notebook

sample_markdown = """# Sample Notebook

This is a markdown cell with some explanation.

~~~python
# This is a code cell
print("Hello, World!") x = 42 print(f"The answer is {x}")
~~~

## Another Section

More markdown content here.

~~~python
# Another code cell
def greet(name):
    return f"Hello, {name}!"


print(greet("Jupyter"))
~~~

Final markdown cell."""

# the sample uses ~~~ for code fences, so that it can sit inside this fenced block
sample_markdown = sample_markdown.replace("~~~", "`" * 3)
```

Test basic functionality

```python
notebook = markdown_to_notebook(sample_markdown)
print(f"Created notebook with {len(notebook['cells'])} cells")
```

Test with file output

```python
output_path = markdown_to_notebook(sample_markdown, egress="./sample_notebook.ipynb")
print(f"Saved notebook to: {output_path}")
```

```none
Created notebook with 5 cells
Saved notebook to: /path/to/sample_notebook.ipynb
```

```python
from dn import notebook_to_markdown

md_string = notebook_to_markdown(notebook)
print(md_string)
```

```none
# Sample Notebook

This is a markdown cell with some explanation.



```python
# This is a code cell
print("Hello, World!")
x = 42
print(f"The answer 
...
nt(greet("Jupyter"))

```

Final markdown cell.
```

## … and other formats

```python
from dn import pdf_to_markdown  # requires pypdf
```

```python
from dn import docx_to_markdown  # requires mammoth
```

```python
from dn import excel_to_markdown  # requires pandas
```

```python
from dn import pptx_to_markdown  # requires python-pptx
```

```python
from dn import html_to_markdown  # requires markdownify
```

## Optional Dependencies

This package supports converting various file formats to Markdown, with each format requiring specific dependencies:

```none
Format      Required Package(s)
----------- -----------------
PDF         pypdf
Word        mammoth
Excel       pandas, openpyxl, tabulate
PowerPoint  python-pptx
HTML        markdownify
Notebooks   nbconvert, nbformat
Ebooks      calibre and/or pandoc (system tools) -- see below
Scanned PDF tesseract (system tool) + pytesseract, PyMuPDF
```

**Installation Options**

You can install these dependencies after the fact, if and when package complains it needs some specific resource.

You can also install these when installing `dn`, like so:

```bash
    # Install with minimal dependencies
    pip install dn

    # Install with support for specific formats
    pip install dn[pdf]               # PDF conversion support
    pip install dn[word]              # Word document support
    pip install dn[excel]             # Excel support
    pip install dn[powerpoint]        # PowerPoint support
    pip install dn[html]              # HTML conversion
    pip install dn[notebook]          # Jupyter Notebook support
    pip install dn[ebook]             # EPUB (pure-python backend)
    pip install dn[ocr]               # OCR for scanned PDFs
    pip install dn[docling]           # PDF tables and headings via Docling (heavy: torch, models)

    # Install multiple format support
    pip install dn[pdf,word,excel]    # Multiple formats

    # Install all optional dependencies
    pip install dn[all]
```

`dn[all]` leaves out `docling`. The default PDF converter returns flat text under `### Page N` headers; Docling recovers tables and section headings, at 50 to 200 times the time and a torch install. Choose it per call, through the `converters=` seam:

```python
from dn.src import bytes_to_markdown
from dn.docling_pdf import docling_converters

md = bytes_to_markdown(pdf_bytes, "pdf", converters=docling_converters())
```

or for the whole process with `add_dflt_converter("pdf", docling_pdf_to_markdown)`.

## Ebooks (EPUB, MOBI, AZW3, …)

`dn` converts ebooks to markdown through a registry of interchangeable backends, tried best-first:

```none
Backend          Needs                  Notes
---------------- ---------------------- ------------------------------------
calibre_pandoc   calibre + pandoc       Best fidelity; all ebook formats
pandoc           pandoc                 EPUB/FB2/ODT/RTF; loses CSS emphasis
calibre_txt      calibre                All formats; noisier output
ebooklib         pip install dn[ebook]  EPUB only; no external binary
```

Calibre and pandoc are system tools, not pip packages. Ask what you have, and how to get the rest:

```python
from dn import check_ebook_requirements

check_ebook_requirements()
```

Then convert a path, a URL, or bytes:

```python
from dn import ebook_to_markdown

md = ebook_to_markdown("book.mobi")
```

Ebook formats also route through the generic entry point, detected from the filename or from the file’s own leading bytes:

```python
from dn import bytes_to_markdown

md = bytes_to_markdown(epub_bytes, key="book.epub")
md = bytes_to_markdown(epub_bytes)  # format sniffed from the bytes
```

Add your own strategy — or a whole new format — with `register_ebook_backend`.

Note that only unambiguous ebook extensions are auto-detected. Several formats calibre reads are usually something else entirely (`.rb` is Ruby far more often than Rocket eBook, `.pdb` is usually a Protein Data Bank file), so those never get claimed from a filename; convert them by asking: `ebook_to_markdown(src, input_format='rb')`.

**What cannot be converted.** DRM-protected ebooks (Amazon KFX/AZW, Adobe-DRM EPUB) are encrypted: no backend can read them, and you must remove the DRM yourself — where you are legally entitled to — before converting. Image-only containers (CBZ, CBR, DJVU) hold no text layer and are deliberately excluded from `EBOOK_FORMATS`. Scanned *PDFs* are handled – see the OCR section below.

## Sections: a long document as addressable pieces

A book or a report is easier to search, cite and read as a list of sections than as one string. `pdf_sections` cuts a PDF’s text at its outline (its bookmarks); `markdown_sections` cuts markdown at its headings. Both return the same `Section` records, in reading order, and a section’s own text stops where its first sub-section starts, so the sections together hold the whole text.

```python
from dn import pdf_sections, markdown_sections, pdf_outline

sections = pdf_sections("book.pdf")  # needs dn[pdf]
s = sections[40]
(
    s.key,
    s.path,
    s.page_start,
    s.label_start,
)  # ('0040-the-repository-pattern', ('Part I', 'The Repository Pattern'), 61, '33')
s.text  # that section only, with <!-- page 34 --> markers inside

pdf_outline("book.pdf", max_level=1)  # the chapters: (level, title, page, label)
markdown_sections(open("report.md").read())  # line_start / line_end instead of pages
```

`max_level` (default 3) sets how deep the cut goes; deeper headings stay inside their parent. Keys are stable for the same input and `max_level`: outline entry number *k*, counted in page order, is `seq` *k*, and `seq` 0 is reserved for the text before the first entry. For an ebook, compose: `markdown_sections(ebook_to_markdown('book.epub'))`. A PDF with no bookmarks raises and says what to pass: `outline=[OutlineEntry(level, title, page), ...]` for the headings you know. For a scanned book whose printed numbers differ from the PDF’s page numbers, pass `page_label=lambda page: str(page - 2)` to label every page (an entry’s own `label` covers only the page it starts on); `strict=True` refuses an outline whose pages go backwards. `page_text=` swaps the text extractor (an OCR result, another library).

## Scanned PDFs (OCR)

A scanned book is a PDF full of *pictures* of pages, so ordinary text extraction returns nothing. `dn` notices and runs OCR on exactly those pages:

```python
from dn import pdf_to_markdown

md = pdf_to_markdown(scanned_pdf_bytes)  # OCRs the pages that have no text
md = pdf_to_markdown(pdf_bytes, ocr=False)  # opt out (OCR costs ~1s/page)
```

`'auto'` engages only when the document has *no* text layer anywhere — the scanned-book case, where the alternative is an empty result. A text PDF never pays the OCR cost, not even one with blank or figure-only pages. For a PDF that’s mostly text with a few scanned inserts, ask explicitly:

```python
md = pdf_to_markdown(pdf_bytes, ocr=True)  # OCR every text-less page
```

`'auto'` is also opportunistic: if OCR is unavailable or fails, you still get the plain-extraction result. `ocr=True` raises instead.

This needs the Tesseract binary plus `pip install dn[ocr]`:

```python
from dn import check_ocr_requirements

check_ocr_requirements()
```

# Markdown stores

User story: I have a directory with multiple files in different formats.

I want to batch convert all supported files to markdown and store them in memory.

```python
from dn import Files, bytes_store_to_markdown_store

from dn.tests.utils_for_testing_dn import test_data_dir

# Setup source files from test directory
src_files = Files(test_data_dir)

# Setup target store as an in-memory dictionary
target_store = {}

# Convert all files in directory to markdown
result = bytes_store_to_markdown_store(src_files, target_store, verbose=False)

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

print(
    f"\nSupported files (given what packages are installed here): {supported_files}\n"
)

for filename in supported_files:
    assert f"{filename}.md" in target_store, f"{filename} not found in target_store"
    assert len(target_store[f"{filename}.md"]) > 0, f"{filename} conversion failed"
```

```none
invalid pdf header: b'PK\x03\x04\n'
EOF marker not found
EOF marker not found
invalid pdf header: b'PK\x03\x04\x14'
EOF marker not found
invalid pdf h
...
df header: b'PK\x03\x04\x14'
EOF marker not found



Supported files (given what packages are installed here): ['test.docx', 'test.pptx', 'test.pdf', 'test.html', 'test.xlsx', 'test.txt', 'test.md', 'test.ipynb']
```

# Convert this notebook into a markdown for the README.md

```python
from dn import notebook_to_markdown

notebook_to_markdown(
    "~/Dropbox/py/proj/t/dn/misc/dn_readme.ipynb", target_file="../README.md"
)
```

```none
HTML output truncated. (Data removed)
```

```python

```


# api.html.md

# API reference

| [`dn`](_autosummary/dn.html.md#module-dn)   | Tools for markdown parsing and generation.   |
|-----------------------------------------------------------------|----------------------------------------------|


# _autosummary/dn.html.md

# dn

Tools for markdown parsing and generation.

### Modules

| [`docling_pdf`](_autosummary/dn.docling_pdf.html.md#module-dn.docling_pdf)   | An opt-in PDF converter backed by Docling: real tables and section headings.   |
|--------------------------------------------------------------------------------------|--------------------------------------------------------------------------------|
| [`ebook`](_autosummary/dn.ebook.html.md#module-dn.ebook)               | Convert ebook formats (EPUB, MOBI, AZW3, FB2, LIT, ...) to markdown.           |
| [`ocr`](_autosummary/dn.ocr.html.md#module-dn.ocr)                   | Read text out of PDFs that have no text layer, by OCR.                         |
| [`repair`](_autosummary/dn.repair.html.md#module-dn.repair)             | Markdown repair and cleanup utilities.                                         |
| [`sections`](_autosummary/dn.sections.html.md#module-dn.sections)         | Split a document into addressable sections.                                    |
| [`src`](_autosummary/dn.src.html.md#module-dn.src)                   | Converting things to markdown                                                  |
| [`to`](_autosummary/dn.to.html.md#module-dn.to)                     | Converting markdown to other formats                                           |
| [`util`](_autosummary/dn.util.html.md#module-dn.util)                 | General utilities for dn                                                       |


# _autosummary/dn.docling_pdf.html.md

# dn.docling_pdf

An opt-in PDF converter backed by Docling: real tables and section headings.

`dn`’s default PDF converter (pypdf, with OCR for scanned books) is fast and light,
and it returns flat text under `### Page N` headers: a table becomes one line of
numbers, a section heading an ordinary line. [Docling](https://github.com/docling-project/docling)
(MIT code, models under CDLA-Permissive-2.0, hosted by the LF AI & Data Foundation)
recovers the layout: markdown tables and headings. It is also 50 to 200 times slower,
installs torch and downloads its models on first use, so it is never a default. Weighed
in addaix/contaix#24.

Use it for one call, through the existing `converters=` seam:

```default
from dn.src import bytes_to_markdown
from dn.docling_pdf import docling_converters
md = bytes_to_markdown(pdf_bytes, "pdf", converters=docling_converters())
```

or make it this process’s default PDF converter:

```default
from dn.src import add_dflt_converter
from dn.docling_pdf import docling_pdf_to_markdown
add_dflt_converter("pdf", docling_pdf_to_markdown)
```

`pip install 'dn[docling]'` installs it. Importing this module costs nothing: Docling
is imported on the first conversion.

```pycon
>>> docling_converters(base={"docx": str})["pdf"] is docling_pdf_to_markdown
True
```

### Module Attributes

| [`INSTALL_HINT`](_autosummary/dn.docling_pdf.html.md#dn.docling_pdf.INSTALL_HINT)   | How to get the extra (named in the error when Docling is missing).   |
|-----------------------------------------------------------------|----------------------------------------------------------------------|

### Functions

| [`docling_converters`](_autosummary/dn.docling_pdf.html.md#dn.docling_pdf.docling_converters)([base])                    | `base` (default: `dn.src.dflt_converters`) with Docling for `"pdf"`.            |
|------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|
| [`docling_is_available`](_autosummary/dn.docling_pdf.html.md#dn.docling_pdf.docling_is_available)()                        | True when the `docling` package can be imported (nothing is imported to check). |
| [`docling_pdf_to_markdown`](_autosummary/dn.docling_pdf.html.md#dn.docling_pdf.docling_pdf_to_markdown)(pdf_bytes, \*[, ...]) | Convert PDF bytes to markdown with Docling, keeping tables and headings.        |

### dn.docling_pdf.INSTALL_HINT *= "pip install 'dn[docling]'"*

How to get the extra (named in the error when Docling is missing).

### dn.docling_pdf.docling_converters(base=None)

`base` (default: `dn.src.dflt_converters`) with Docling for `"pdf"`.

A copy: the process’s defaults are left alone.

* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### dn.docling_pdf.docling_is_available()

True when the `docling` package can be imported (nothing is imported to check).

```pycon
>>> isinstance(docling_is_available(), bool)
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### dn.docling_pdf.docling_pdf_to_markdown(pdf_bytes, `*`, document_converter=None, name='document.pdf')

Convert PDF bytes to markdown with Docling, keeping tables and headings.

* **Parameters:**
  * **pdf_bytes** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – The PDF file’s bytes.
  * **document_converter** – A configured `docling.document_converter.DocumentConverter`
    (OCR, table mode, accelerator…). Default: one built on first use and kept
    for the process, since building one loads the models.
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The file name Docling is told; only its extension matters.
* **Raises:**
  [**ImportError**](https://docs.python.org/3/builtins/exceptions.html#ImportError) – Docling is not installed (the message says how to install it).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/dn.ebook.html.md

# dn.ebook

Convert ebook formats (EPUB, MOBI, AZW3, FB2, LIT, …) to markdown.

Ebooks are containers of styled HTML, so the quality of the markdown you get out
depends on two things: resolving the publisher’s CSS (which is where emphasis and
structure usually live) and rendering the result without leaving HTML soup behind.
No single pure-python library does both well, so this module is organized as a
**backend registry**: several conversion strategies, each declaring what it needs
and which formats it handles, tried in preference order.

The simple case is a one-liner – point it at a file and get markdown back:

```pycon
>>> md = ebook_to_markdown('book.epub')
```

The registry is open: inspect it, reorder it, or add your own strategy.

```pycon
>>> 'calibre_pandoc' in ebook_backends()
True
```

Backends shipped, in default preference order:

`calibre_pandoc`
: Calibre’s `ebook-convert` normalizes the ebook into DOCX – which resolves
  CSS classes into real character formatting – and then `pandoc` renders
  clean GitHub-flavored markdown. Best fidelity, and covers every format
  calibre reads.

`pandoc`
: Pandoc reading the ebook directly. No calibre needed, but limited to the
  formats pandoc understands, and it cannot resolve class-based emphasis, so
  italics and bold from CSS-styled ebooks are lost.

`calibre_txt`
: Calibre’s own markdown-flavored TXT output. No pandoc needed, but it escapes
  punctuation aggressively and flattens nested blockquotes.

`ebooklib`
: Pure python (`ebooklib` + `markdownify`). EPUB only, but needs no external
  binary.

Neither calibre nor pandoc is a python package. Call [`check_ebook_requirements()`](_autosummary/dn.ebook.html.md#dn.ebook.check_ebook_requirements)
for a report of what is available and how to install what is not.

```pycon
>>> report = check_ebook_requirements(verbose=False)
>>> sorted(report) == sorted(ebook_backends())
True
```

### Module Attributes

| [`EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.EBOOK_FORMATS)           | Formats [`ebook_to_markdown()`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_to_markdown) will attempt when asked explicitly.                                        |
|--------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`AUTOWIRED_EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.AUTOWIRED_EBOOK_FORMATS) | The subset of [`EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.EBOOK_FORMATS) wired into `dn`'s converter registry and filename-based content detection. |

### Functions

| [`ebook_formats`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_formats)()                                  | Every format some registered backend claims, right now.                       |
|---------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|
| [`ebook_to_markdown`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_to_markdown)(src, \*[, input_format, ...])  | Convert an ebook to markdown.                                                 |
| [`ebook_backends`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_backends)([input_format])                   | Names of all registered backends, in the order they'd be tried.               |
| [`available_ebook_backends`](_autosummary/dn.ebook.html.md#dn.ebook.available_ebook_backends)([input_format])         | Names of registered backends whose requirements are actually met.             |
| [`register_ebook_backend`](_autosummary/dn.ebook.html.md#dn.ebook.register_ebook_backend)(name, convert, \*, ...)   | Register an ebook-to-markdown backend.                                        |
| [`register_ebook_converters`](_autosummary/dn.ebook.html.md#dn.ebook.register_ebook_converters)(converters, \*[, ...]) | Add `format -> (bytes -> markdown)` entries for ebook formats.                |
| [`check_ebook_requirements`](_autosummary/dn.ebook.html.md#dn.ebook.check_ebook_requirements)(\*[, verbose])          | Report which ebook backends are usable, and how to install the missing ones.  |
| [`sniff_ebook_format`](_autosummary/dn.ebook.html.md#dn.ebook.sniff_ebook_format)(data)                         | Guess an ebook format from its leading bytes.                                 |
| [`find_ebook_convert`](_autosummary/dn.ebook.html.md#dn.ebook.find_ebook_convert)()                             | Find Calibre's `ebook-convert` binary, or `None` if it isn't installed.       |
| [`find_pandoc`](_autosummary/dn.ebook.html.md#dn.ebook.find_pandoc)()                                    | Find the `pandoc` binary, or `None` if it isn't installed.                    |
| [`calibre_pandoc_to_markdown`](_autosummary/dn.ebook.html.md#dn.ebook.calibre_pandoc_to_markdown)(src[, ...])           | Convert an ebook to markdown via Calibre's DOCX output, rendered by pandoc.   |
| [`pandoc_to_markdown`](_autosummary/dn.ebook.html.md#dn.ebook.pandoc_to_markdown)(src[, input_format, ...])     | Convert an ebook to markdown with pandoc alone (no calibre).                  |
| [`calibre_txt_to_markdown`](_autosummary/dn.ebook.html.md#dn.ebook.calibre_txt_to_markdown)(src[, input_format])     | Convert an ebook to markdown using Calibre's markdown-flavored TXT output.    |
| [`ebooklib_to_markdown`](_autosummary/dn.ebook.html.md#dn.ebook.ebooklib_to_markdown)(src[, input_format, ...])   | Convert an EPUB to markdown in pure python, via `ebooklib` and `markdownify`. |

### Classes

| [`EbookBackend`](_autosummary/dn.ebook.html.md#dn.ebook.EbookBackend)(name, convert, is_available[, ...])   | A strategy for turning an ebook file into markdown.   |
|-----------------------------------------------------------------------------------------------------|-------------------------------------------------------|

### Exceptions

| [`EbookConversionError`](_autosummary/dn.ebook.html.md#dn.ebook.EbookConversionError)   | Raised when an ebook could not be converted to markdown.   |
|-------------------------------------------------------------------------|------------------------------------------------------------|

### dn.ebook.AUTOWIRED_EBOOK_FORMATS *= frozenset({'azw', 'azw3', 'azw4', 'chm', 'epub', 'fb2', 'fbz', 'htmlz', 'kepub', 'lit', 'lrf', 'mobi', 'odt', 'pmlz', 'pobi', 'rtf', 'txtz', 'updb'})*

The subset of [`EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.EBOOK_FORMATS) wired into `dn`’s converter registry
and filename-based content detection.

Several extensions calibre reads are *predominantly* something else:
`.rb` is Ruby source far more often than Rocket eBook, `.pdb` is a
Protein Data Bank or debug-symbol file far more often than PalmDoc, `.prc`
and `.snb` and `.tcr` are ambiguous, `.opf` is a manifest rather than a
book, and `.textile` is a markup language. Auto-claiming those would route
ordinary source files through calibre – slow, and failing where the plain
text fallback used to succeed. They stay convertible on explicit request via
`ebook_to_markdown(src, input_format='rb')`.

### dn.ebook.EBOOK_FORMATS *= frozenset({'azw', 'azw3', 'azw4', 'chm', 'epub', 'fb2', 'fbz', 'htmlz', 'kepub', 'lit', 'lrf', 'mobi', 'odt', 'opf', 'pdb', 'pml', 'pmlz', 'pobi', 'prc', 'rb', 'rtf', 'snb', 'tcr', 'textile', 'txtz', 'updb'})*

Formats [`ebook_to_markdown()`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_to_markdown) will attempt when asked explicitly.

Deliberately excludes formats `dn` already converts natively (`pdf`,
`docx`, `html`, `xlsx`, `pptx`, `ipynb`) so registering these
converters never shadows a lighter-weight one, and excludes image containers
(`cbz`, `djvu`, …) which hold no extractable text.

Being in here does *not* mean the extension is auto-detected – see
[`AUTOWIRED_EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.AUTOWIRED_EBOOK_FORMATS).

### *class* dn.ebook.EbookBackend(name, convert, is_available, formats=None, priority=50, requires=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

A strategy for turning an ebook file into markdown.

#### name

Registry key.

* **Type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

#### convert

`(src_path, input_format) -> markdown`.

* **Type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]

#### is_available

`() -> bool`, whether this backend’s requirements are met.

* **Type:**
  [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]

#### formats

Formats handled, or `None` for “everything in EBOOK_FORMATS”.

* **Type:**
  [`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`frozenset`](https://docs.python.org/3/builtins/stdtypes.html#frozenset)]

#### priority

Backends are tried in ascending priority (lowest first).

* **Type:**
  [`int`](https://docs.python.org/3/builtins/functions.html#int)

#### requires

Human-readable requirement names, used by
[`check_ebook_requirements()`](_autosummary/dn.ebook.html.md#dn.ebook.check_ebook_requirements).

* **Type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)

#### handles(input_format)

Whether this backend claims support for `input_format`.

```pycon
>>> backend = EbookBackend('x', lambda s, f: '', lambda: True)
>>> backend.handles('mobi'), backend.handles('cbz')
(True, False)
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### *exception* dn.ebook.EbookConversionError

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

Raised when an ebook could not be converted to markdown.

### dn.ebook.available_ebook_backends(input_format=None)

Names of registered backends whose requirements are actually met.

* **Parameters:**
  **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If given, restrict to backends that handle that format.
* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)
* **Returns:**
  Backend names, best first. Empty if nothing is installed.

```pycon
>>> available_ebook_backends()
('calibre_pandoc', 'pandoc', 'calibre_txt')
```

### dn.ebook.calibre_pandoc_to_markdown(src, input_format=None, `*`, to_format='gfm-raw_html', extract_media=None)

Convert an ebook to markdown via Calibre’s DOCX output, rendered by pandoc.

The DOCX detour is the point: calibre resolves the ebook’s CSS into real
character formatting, so italics and bold survive as `*emphasis*` instead of
being dropped with the `<span class="calibre3">` wrappers that carried them.

* **Parameters:**
  * **src** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the ebook file.
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ebook format. Unused here (calibre dispatches on the file
    extension); accepted so backends share one signature.
  * **to_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Pandoc output target.
  * **extract_media** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Directory to write embedded images to. If `None`, image
    references are kept but the files are not extracted.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.

### dn.ebook.calibre_txt_to_markdown(src, input_format=None)

Convert an ebook to markdown using Calibre’s markdown-flavored TXT output.

A fallback for when pandoc isn’t available. Calibre understands its own CSS so
emphasis survives, but it escapes punctuation aggressively (`\(` for `(`)
and flattens nested blockquotes onto one line.

* **Parameters:**
  * **src** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the ebook file.
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ebook format. Unused (calibre dispatches on the extension).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.

### dn.ebook.check_ebook_requirements(`*`, verbose=True)

Report which ebook backends are usable, and how to install the missing ones.

* **Parameters:**
  **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Print a human-readable report as well as returning it.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Returns:**
  `{backend_name: {'available', 'requires', 'formats', 'install'}}`.

### Example

```pycon
>>> report = check_ebook_requirements(verbose=False)
>>> report['calibre_pandoc']['requires']
('calibre', 'pandoc')
```

### dn.ebook.ebook_backends(input_format=None)

Names of all registered backends, in the order they’d be tried.

* **Parameters:**
  **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – If given, restrict to backends that handle that format.
* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)
* **Returns:**
  Backend names, best first.

```pycon
>>> ebook_backends()[0]
'calibre_pandoc'
>>> 'ebooklib' in ebook_backends('mobi')  # ebooklib is EPUB-only
False
```

### dn.ebook.ebook_formats()

Every format some registered backend claims, right now.

[`EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.EBOOK_FORMATS) is the built-in baseline; registering a backend with
an explicit `formats` adds to it. Derived live rather than snapshotted, so
a custom backend for a new format is visible to
[`register_ebook_converters()`](_autosummary/dn.ebook.html.md#dn.ebook.register_ebook_converters) and to error messages.

```pycon
>>> 'epub' in ebook_formats()
True
```

* **Return type:**
  [`frozenset`](https://docs.python.org/3/builtins/stdtypes.html#frozenset)

### dn.ebook.ebook_to_markdown(src, `*`, input_format=None, backend=None, fallback=True)

Convert an ebook to markdown.

Accepts whatever you have on hand – raw bytes, a file path, or a URL – and
picks the best available backend unless you name one.

* **Parameters:**
  * **src** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Ebook bytes, a path to an ebook file, or a URL to fetch one from.
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ebook format (e.g. `'mobi'`). Inferred from the file
    extension, then from the leading bytes, when not given.
  * **backend** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Name of the backend to use. When `None`, backends are tried in
    preference order (see [`ebook_backends()`](_autosummary/dn.ebook.html.md#dn.ebook.ebook_backends)).
  * **fallback** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If a chosen backend fails mid-conversion, try the next available
    one. Set `False` to let the first failure propagate.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.
* **Raises:**
  [**EbookConversionError**](_autosummary/dn.ebook.html.md#dn.ebook.EbookConversionError) – If the format can’t be determined, no backend is
      available, or every attempted backend failed. The message names the
      missing requirements.

### Examples

```pycon
>>> ebook_to_markdown('book.epub')
'# Chapter One\n\n...'
>>> ebook_to_markdown(mobi_bytes, input_format='mobi')
'...'
```

### dn.ebook.ebooklib_to_markdown(src, input_format=None, `*`, item_separator='\\n\\n')

Convert an EPUB to markdown in pure python, via `ebooklib` and `markdownify`.

Needs no external binary, but only reads EPUB, and cannot resolve class-based
emphasis (the CSS is never applied), so styled italics and bold are lost.

* **Parameters:**
  * **src** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the EPUB file.
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ebook format. Only `'epub'` is supported.
  * **item_separator** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text placed between successive document items.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.

### dn.ebook.find_ebook_convert()

Find Calibre’s `ebook-convert` binary, or `None` if it isn’t installed.

```pycon
>>> find_ebook_convert()
'/Applications/calibre.app/Contents/MacOS/ebook-convert'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### dn.ebook.find_pandoc()

Find the `pandoc` binary, or `None` if it isn’t installed.

```pycon
>>> find_pandoc()
'/opt/homebrew/bin/pandoc'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### dn.ebook.pandoc_to_markdown(src, input_format=None, `*`, to_format='gfm-raw_html', extract_media=None)

Convert an ebook to markdown with pandoc alone (no calibre).

* **Parameters:**
  * **src** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path)]) – Path to the ebook file.
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Ebook format, used as pandoc’s `-f`. Inferred from the
    file extension when `None`.
  * **to_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Pandoc output target.
  * **extract_media** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Directory to write embedded images to.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.

### dn.ebook.register_ebook_backend(name, convert, `*`, is_available, formats=None, priority=50, requires=(), force=False)

Register an ebook-to-markdown backend.

* **Parameters:**
  * **name** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Registry key. Re-registering an existing name needs `force=True`.
  * **convert** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – `(src_path, input_format) -> markdown`.
  * **is_available** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – `() -> bool`, checked before the backend is tried.
  * **formats** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Formats handled. `None` means all of [`EBOOK_FORMATS`](_autosummary/dn.ebook.html.md#dn.ebook.EBOOK_FORMATS).
  * **priority** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Backends are tried in ascending priority (lowest first).
  * **requires** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Human-readable requirement names, for the requirements report.
  * **force** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Overwrite an existing registration under the same name.
* **Return type:**
  [`EbookBackend`](_autosummary/dn.ebook.html.md#dn.ebook.EbookBackend)
* **Returns:**
  The registered [`EbookBackend`](_autosummary/dn.ebook.html.md#dn.ebook.EbookBackend).
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If `name` is already registered and `force` is False.

### Example

```pycon
>>> backend = register_ebook_backend(
...     'shouty',
...     lambda src, fmt: 'HELLO',
...     is_available=lambda: True,
...     formats=['epub'],
...     priority=99,
... )
>>> try:
...     backend.handles('epub'), backend.handles('mobi')
... finally:
...     _ = _ebook_backends.pop('shouty')
(True, False)
```

### dn.ebook.register_ebook_converters(converters, `*`, formats=None, force=False)

Add `format -> (bytes -> markdown)` entries for ebook formats.

Used to wire this module into `dn.src.dflt_converters` so that
`bytes_to_markdown` handles ebooks. Entries are registered whether or not a
backend is installed: calling one without calibre or pandoc raises an
[`EbookConversionError`](_autosummary/dn.ebook.html.md#dn.ebook.EbookConversionError) naming what to install, which beats silently
falling through to a base64 dump of the file.

* **Parameters:**
  * **converters** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)) – The registry to add to.
  * **formats** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Formats to register.
  * **force** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Replace existing entries for these formats.
* **Return type:**
  [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)
* **Returns:**
  The (mutated) `converters` mapping.

### Example

```pycon
>>> registry = {}
>>> _ = register_ebook_converters(registry)
>>> 'mobi' in registry and 'epub' in registry
True
```

### dn.ebook.sniff_ebook_format(data)

Guess an ebook format from its leading bytes.

Recognizes EPUB (a zip whose first entry declares the epub mimetype) and the
MOBI/AZW family (a PalmDB header whose type field is `BOOKMOBI`).

* **Parameters:**
  **data** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – Leading bytes of the file (at least 68 bytes to detect MOBI).
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)
* **Returns:**
  Format name (e.g. `'epub'`), or `None` if unrecognized.

### Examples

```pycon
>>> sniff_ebook_format(b'not an ebook') is None
True
>>> sniff_ebook_format(b'\x00' * 60 + b'BOOKMOBI' + b'rest')
'mobi'
```


# _autosummary/dn.ocr.html.md

# dn.ocr

Read text out of PDFs that have no text layer, by OCR.

A scanned book is a PDF full of *pictures* of pages. `pypdf` and friends
extract nothing from it – not an error, just an empty string – so
`dn.src.pdf_to_markdown()` silently produces a markdown file with headers and
no content. The fix is optical character recognition: render each page to an
image and run it through Tesseract.

The everyday use is not to call this module at all. `pdf_to_markdown` consults
it automatically for pages that yield no text, so scanned PDFs simply work:

```pycon
>>> from dn import pdf_to_markdown
>>> md = pdf_to_markdown(scanned_pdf_bytes)  # OCRs the empty pages
```

Call it directly when you want control over resolution, language, or which pages
to process:

```pycon
>>> md = ocr_pdf_to_markdown(pdf_bytes, dpi=400, lang='eng+fra')
```

OCR is slow – expect roughly a second per page – and needs two things that are
not pure-python dependencies: the Tesseract binary, and PyMuPDF to rasterize
pages. [`check_ocr_requirements()`](_autosummary/dn.ocr.html.md#dn.ocr.check_ocr_requirements) reports what’s present and how to install
what isn’t.

```pycon
>>> report = check_ocr_requirements(verbose=False)
>>> sorted(report)
['pymupdf', 'pytesseract', 'tesseract']
```

### Module Attributes

| [`DFLT_OCR_DPI`](_autosummary/dn.ocr.html.md#dn.ocr.DFLT_OCR_DPI)   | Rendering resolution.       |
|-----------------------------------------------------------------|-----------------------------|
| [`DFLT_OCR_LANG`](_autosummary/dn.ocr.html.md#dn.ocr.DFLT_OCR_LANG)  | Tesseract language pack(s). |

### Functions

| [`ocr_pdf_to_markdown`](_autosummary/dn.ocr.html.md#dn.ocr.ocr_pdf_to_markdown)(pdf_bytes, \*[, dpi, ...])   | OCR an entire PDF and return it as markdown, one section per page.   |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| [`ocr_pdf_pages`](_autosummary/dn.ocr.html.md#dn.ocr.ocr_pdf_pages)(pdf_bytes, \*[, pages, dpi, ...])  | OCR selected pages of a PDF.                                         |
| [`check_ocr_requirements`](_autosummary/dn.ocr.html.md#dn.ocr.check_ocr_requirements)(\*[, verbose])            | Report what OCR needs, what's present, and how to install the rest.  |
| [`find_tesseract`](_autosummary/dn.ocr.html.md#dn.ocr.find_tesseract)()                                 | Find the `tesseract` binary, or `None` if it isn't installed.        |
| [`ocr_is_available`](_autosummary/dn.ocr.html.md#dn.ocr.ocr_is_available)()                               | Whether everything needed to OCR a PDF is present.                   |

### Exceptions

| [`OcrError`](_autosummary/dn.ocr.html.md#dn.ocr.OcrError)   | Raised when OCR could not be performed.   |
|-------------------------------------------------------------|-------------------------------------------|

### dn.ocr.DFLT_OCR_DPI *= 300*

Rendering resolution. 300 DPI is the usual floor for reliable OCR of body
text; below it Tesseract starts dropping small type and footnotes.

### dn.ocr.DFLT_OCR_LANG *= 'eng'*

Tesseract language pack(s). Combine with ‘+’, e.g. `'eng+fra'`.

### *exception* dn.ocr.OcrError

Bases: [`RuntimeError`](https://docs.python.org/3/builtins/exceptions.html#RuntimeError)

Raised when OCR could not be performed.

### dn.ocr.check_ocr_requirements(`*`, verbose=True)

Report what OCR needs, what’s present, and how to install the rest.

* **Parameters:**
  **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Print a human-readable report as well as returning it.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Returns:**
  `{requirement: {'available': bool, 'install': str | None}}`.

### Example

```pycon
>>> report = check_ocr_requirements(verbose=False)
>>> set(report['tesseract']) == {'available', 'install'}
True
```

### dn.ocr.find_tesseract()

Find the `tesseract` binary, or `None` if it isn’t installed.

```pycon
>>> find_tesseract()
'/opt/homebrew/bin/tesseract'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)

### dn.ocr.ocr_is_available()

Whether everything needed to OCR a PDF is present.

```pycon
>>> isinstance(ocr_is_available(), bool)
True
```

* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### dn.ocr.ocr_pdf_pages(pdf_bytes, `*`, pages=None, dpi=300, lang='eng', max_workers=None)

OCR selected pages of a PDF.

Pages are rendered in small batches and OCR’d concurrently. Tesseract runs as
a subprocess, so threads genuinely parallelize it, and batching keeps the
rendered images from piling up in memory on a long book.

* **Parameters:**
  * **pdf_bytes** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – The PDF file’s bytes.
  * **pages** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]]) – Zero-based page numbers to OCR. `None` means every page.
  * **dpi** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Rendering resolution. Higher is slower and usually more accurate.
  * **lang** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Tesseract language pack(s), e.g. `'eng'` or `'eng+fra'`.
  * **max_workers** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Concurrent OCR workers. Defaults to the CPU count, capped
    at 8.
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)
* **Returns:**
  `{page_number: text}` for the requested pages.
* **Raises:**
  [**OcrError**](_autosummary/dn.ocr.html.md#dn.ocr.OcrError) – If Tesseract, pytesseract, or PyMuPDF is missing, if
      `max_workers` or `dpi` is not positive, or if a page number is
      out of range.

### dn.ocr.ocr_pdf_to_markdown(pdf_bytes, `*`, dpi=300, lang='eng', md_inner_file_header='###', max_workers=None)

OCR an entire PDF and return it as markdown, one section per page.

* **Parameters:**
  * **pdf_bytes** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – The PDF file’s bytes.
  * **dpi** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Rendering resolution.
  * **lang** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Tesseract language pack(s).
  * **md_inner_file_header** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Header level used for the per-page headings.
  * **max_workers** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Concurrent OCR workers.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)
* **Returns:**
  Markdown text.
* **Raises:**
  [**OcrError**](_autosummary/dn.ocr.html.md#dn.ocr.OcrError) – If the OCR stack is not installed.

### Example

```pycon
>>> md = ocr_pdf_to_markdown(scanned_pdf_bytes)
'### Page 1\n\nTHE VISUAL DISPLAY...'
```


# _autosummary/dn.repair.html.md

# dn.repair

Markdown repair and cleanup utilities.

Pure string→string transforms for fixing common markdown artifacts.
These arise from web scraping, AI-generated text, format conversion,
or copy-paste from rich-text sources.

Main entry point:

```default
>>> from dn.repair import repair_markdown
>>> repair_markdown('[Title\n\nDescription.](http://x.com)')
'[Title](http://x.com) — Description.'
```

Individual fixers can be used standalone or composed.

### Functions

| [`fenced_code_chunks`](_autosummary/dn.repair.html.md#dn.repair.fenced_code_chunks)(md)                           | Split `md` into `(is_code, text)` chunks: the fenced code blocks, and the rest.   |
|---------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| [`fix_empty_links`](_autosummary/dn.repair.html.md#dn.repair.fix_empty_links)(md)                              | Remove empty links like `[](url)`.                                                |
| [`fix_multiline_links`](_autosummary/dn.repair.html.md#dn.repair.fix_multiline_links)(md)                          | Fix markdown links whose text spans multiple lines.                               |
| [`remove_hyperlink_crap`](_autosummary/dn.repair.html.md#dn.repair.remove_hyperlink_crap)(string)                    | Remove unwanted hyperlink artifacts from text.                                    |
| [`remove_improperly_double_newlines`](_autosummary/dn.repair.html.md#dn.repair.remove_improperly_double_newlines)(string)        | Remove spurious double newlines caused by whitespace-only lines.                  |
| [`repair_markdown`](_autosummary/dn.repair.html.md#dn.repair.repair_markdown)(md)                              | Fix common markdown rendering issues.                                             |
| [`strip_repeated_lines`](_autosummary/dn.repair.html.md#dn.repair.strip_repeated_lines)(md, \*[, min_repeats, ...]) | Remove boilerplate lines that recur throughout scraped/aggregated markdown.       |

### dn.repair.fenced_code_chunks(md)

Split `md` into `(is_code, text)` chunks: the fenced code blocks, and the rest.

`is_code` is `None` for a last chunk whose fence is never closed: the caller says
whether that is code. A block that starts a list’s item ends with the item, so that
code which is not indented as the item is comes out as text (CommonMark says so too).

```pycon
>>> list(fenced_code_chunks("a\n```\nb\n```\nc"))
[(False, 'a\n'), (True, '```\nb\n```\n'), (False, 'c')]
>>> list(fenced_code_chunks("- ```\n  b\nc\n```\nd"))
[(True, '- ```\n  b\n'), (False, 'c\n'), (None, '```\nd')]
```

* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/typing.html#typing.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`bool`](https://docs.python.org/3/builtins/functions.html#bool)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]

### dn.repair.fix_empty_links(md)

Remove empty links like `[](url)`.

### Examples

```pycon
>>> fix_empty_links('before [](http://x.com) after')
'before  after'
>>> fix_empty_links('[real](http://x.com)')
'[real](http://x.com)'
```

An image without alt text is not an empty link:

```pycon
>>> fix_empty_links('![](fig.png) and [![](fig.png)](http://x.com)')
'![](fig.png) and [![](fig.png)](http://x.com)'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.repair.fix_multiline_links(md)

Fix markdown links whose text spans multiple lines.

Collapses `[title\ndescription](url)` into
`[title](url) — description`.

* **Parameters:**
  **md** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Markdown text.
* **Returns:**
  Text with multi-line links collapsed.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> fix_multiline_links('[Hello\n\nWorld](http://x.com)')
'[Hello](http://x.com) — World'
>>> fix_multiline_links('[Single line](http://x.com)')
'[Single line](http://x.com)'
```

An image inside the link’s text stays whole:

```pycon
>>> fix_multiline_links('[Hello\n![](fig.png)](http://x.com)')
'[Hello](http://x.com) — ![](fig.png)'
```

### dn.repair.remove_hyperlink_crap(string)

Remove unwanted hyperlink artifacts from text.

Cleans up common artifacts from AI-generated or copy-pasted text:

- ChatGPT UTM tracking: `?utm_source=chatgpt.com`
- ChatGPT citation markers: `oai_citation:\d+‡`
- Double hyperlinks: `[[X](Y)](Y)` → `[X](Y)`
  (common when copying from Claude)

* **Parameters:**
  **string** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to clean.
* **Returns:**
  Cleaned text.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> remove_hyperlink_crap('See [here](http://x.com?utm_source=chatgpt.com)')
'See [here](http://x.com)'
>>> remove_hyperlink_crap('[[Title](http://x.com)](http://x.com)')
'[Title](http://x.com)'
```

### dn.repair.remove_improperly_double_newlines(string)

Remove spurious double newlines caused by whitespace-only lines.

Replaces patterns like `\n   \n` (newline, spaces, newline) with a
single newline. Also normalizes `\r\n` and `\n\r` to `\n`.

* **Parameters:**
  **string** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Text to clean.
* **Returns:**
  Text with spurious double newlines removed.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> remove_improperly_double_newlines("a\n\nb\n  \nc")
'a\n\nb\nc'
```

### dn.repair.repair_markdown(md)

Fix common markdown rendering issues.

Applies all available fixers in sequence:

1. **Multi-line links**: `[text with\nnewlines](url)` → single-line link
   with description appended after an em-dash.
2. **Empty links**: `[](url)` → removed (images are kept, alt text or not).

Fenced code blocks are left as they are.

This is useful as a post-processing step on any markdown, regardless of
how it was generated.

* **Parameters:**
  **md** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Markdown text to repair.
* **Returns:**
  Repaired markdown text.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> repair_markdown('[Title\n\nDescription.](http://x.com)')
'[Title](http://x.com) — Description.'
>>> repair_markdown('[Good link](http://x.com)')
'[Good link](http://x.com)'
>>> repair_markdown('before [](http://empty) after')
'before  after'
```

### dn.repair.strip_repeated_lines(md, \*, min_repeats=30, protect=<function \_dflt_protect_repeated>, keep_first=False)

Remove boilerplate lines that recur throughout scraped/aggregated markdown.

Web-scrape and multi-page aggregates are dominated by chrome that repeats on every
page – navigation sidebars, header/footer menus, cookie banners. Such a file can be
>95% duplicated boilerplate. This drops every line (compared ignoring its trailing
newline) whose total occurrence count exceeds `min_repeats`, leaving the unique
content behind.

Structural markdown lines (blank lines, code fences, table separators) are protected
by `protect` so formatting survives no matter how often they recur. Pair this with
[`remove_improperly_double_newlines()`](_autosummary/dn.repair.html.md#dn.repair.remove_improperly_double_newlines) afterwards to tidy the gaps left behind.

* **Parameters:**
  * **md** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The markdown text.
  * **min_repeats** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Lines occurring strictly more than this many times are removed. Defaults to 30.
  * **protect** ([`Callable`](https://docs.python.org/3/library/typing.html#typing.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`bool`](https://docs.python.org/3/builtins/functions.html#bool)]) – Predicate; lines for which it returns True are always kept. Defaults to
    protecting blank lines, code fences and table separators.
  * **keep_first** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, keep the first occurrence of each removed line (e.g. to retain one copy
    of a nav menu as a table of contents). Defaults to False (remove all occurrences,
    since boilerplate is pure noise in an AI context).
* **Returns:**
  The markdown with repeated boilerplate removed.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> md = "# Real title\nNAV\nunique A\nNAV\nunique B\nNAV\nunique C\nNAV\n"
>>> print(strip_repeated_lines(md, min_repeats=2))
# Real title
unique A
unique B
unique C

>>> print(strip_repeated_lines(md, min_repeats=2, keep_first=True))
# Real title
NAV
unique A
unique B
unique C
```


# _autosummary/dn.sections.html.md

# dn.sections

Split a document into addressable sections.

A long document (a book, a report) is easier to search, cite and read when it is
a sequence of sections, each with a stable key, a title, its place in the
hierarchy and a locator (page range for a PDF, line range for markdown), than
when it is one big string. This module produces that sequence:

- [`pdf_outline()`](_autosummary/dn.sections.html.md#dn.sections.pdf_outline): a PDF’s bookmarks as [`OutlineEntry`](_autosummary/dn.sections.html.md#dn.sections.OutlineEntry) records.
- [`pdf_sections()`](_autosummary/dn.sections.html.md#dn.sections.pdf_sections): the PDF’s text, cut at its outline entries.
- [`markdown_sections()`](_autosummary/dn.sections.html.md#dn.sections.markdown_sections): markdown text, cut at its headings (ATX `#` and
  setext underlines).
- [`ebook_sections()`](_autosummary/dn.sections.html.md#dn.sections.ebook_sections): an EPUB’s text, cut at its own table of contents (the
  publisher’s hierarchy, whatever headings the converter emits).

All `*_sections` functions return the same [`Section`](_autosummary/dn.sections.html.md#dn.sections.Section) records, in
reading order, and a section’s own text stops where its first sub-section
starts. Together the sections hold the whole text (give or take whitespace, and
a markdown preamble made only of HTML comments, which is dropped).

**Keys are stable** for the same input and the same `max_level`: in a PDF,
outline entry number *k*, counted in page order, gets `seq` *k* (`seq` 0 is reserved for the
text before the first entry, whether or not there is any), so a change of text
extractor moves boundaries but never renumbers.

For an ebook without a usable table of contents, compose with the converter:
`markdown_sections(dn.ebook_to_markdown('book.epub'))`.

```pycon
>>> md = '''# Guide
... Intro.
... ## Setup
... Install it.
... ## Use
... Run it.
... '''
>>> for s in markdown_sections(md):
...     print(s.key, s.level, ' > '.join(s.path), (s.line_start, s.line_end))
0000-guide 1 Guide (1, 2)
0001-setup 2 Guide > Setup (3, 4)
0002-use 2 Guide > Use (5, 6)
```

### Module Attributes

| [`DFLT_HEADER_CHARS`](_autosummary/dn.sections.html.md#dn.sections.DFLT_HEADER_CHARS)   | Text above a section's title on its page is taken as a running header or a "CHAPTER 2" label, and kept with the section, when it is at most this long (about one printed line) and it is a running header (it heads a neighbouring page too) or a chapter label.   |
|----------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_HEADER_SPAN`](_autosummary/dn.sections.html.md#dn.sections.DFLT_HEADER_SPAN)    | 2 covers books whose odd and even pages carry different headers.                                                                                                                                                                                                   |

### Functions

| [`ebook_sections`](_autosummary/dn.sections.html.md#dn.sections.ebook_sections)(ebook, \*[, max_level, ...])       | Cut an EPUB at its own table of contents.                                                                             |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [`markdown_sections`](_autosummary/dn.sections.html.md#dn.sections.markdown_sections)(markdown, \*[, max_level, ...]) | Cut markdown at its headings of level `max_level` or shallower.                                                       |
| [`pdf_outline`](_autosummary/dn.sections.html.md#dn.sections.pdf_outline)(pdf, \*[, max_level])                 | Read a PDF's outline (its bookmarks) as a flat list of [`OutlineEntry`](_autosummary/dn.sections.html.md#dn.sections.OutlineEntry). |
| [`pdf_sections`](_autosummary/dn.sections.html.md#dn.sections.pdf_sections)(pdf, \*[, max_level, outline, ...])  | Cut a PDF's text at its outline entries.                                                                              |
| [`slugify`](_autosummary/dn.sections.html.md#dn.sections.slugify)(title, \*[, max_length])                  | Reduce `title` to lowercase ASCII letters, digits and hyphens.                                                        |

### Classes

| [`OutlineEntry`](_autosummary/dn.sections.html.md#dn.sections.OutlineEntry)(level, title, page[, label, ...])    | One bookmark of a PDF outline.   |
|----------------------------------------------------------------------------------------------------|----------------------------------|
| [`Section`](_autosummary/dn.sections.html.md#dn.sections.Section)(seq, level, title, path, text, \*[, ...]) | One section of a document.       |

### dn.sections.DFLT_HEADER_CHARS *= 80*

Text above a section’s title on its page is taken as a running header or a
“CHAPTER 2” label, and kept with the section, when it is at most this long
(about one printed line) and it is a running header (it heads a neighbouring
page too) or a chapter label. Other text is the end of the previous section.

### dn.sections.DFLT_HEADER_SPAN *= 2*

2 covers books
whose odd and even pages carry different headers.

* **Type:**
  Pages either side of a page searched for its running header

### *class* dn.sections.OutlineEntry(level, title, page, label=None, path=(), top=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One bookmark of a PDF outline.

`page` is the 1-based physical page; `label` is the number printed on
that page (`'xii'`, `'37'`), which is the physical number as a string
when the PDF declares no page labels. `path` holds the titles from the
outermost ancestor bookmark down to this one. `top` is the vertical
coordinate the bookmark points at (PDF points from the page’s bottom), when
its destination gives one: [`pdf_sections()`](_autosummary/dn.sections.html.md#dn.sections.pdf_sections) cuts there when the title
cannot be found in the text. In an outline you build for
[`pdf_sections()`](_autosummary/dn.sections.html.md#dn.sections.pdf_sections), `label` sets the printed number it reports.

### *class* dn.sections.Section(seq, level, title, path, text, `*`, page_start=None, page_end=None, label_start=None, label_end=None, line_start=None, line_end=None, href=None)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

One section of a document.

`seq` is the section’s position in reading order and, with the slug of
its title, forms its `key`. `path` holds the titles from the outermost
ancestor down to the section itself. The locator fields are keyword-only:
page fields are set for PDFs, line fields (1-based, inclusive) for markdown.

#### href *: [Optional](https://docs.python.org/3/library/typing.html#typing.Optional)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]* *= None*

the table-of-contents target (`'ch02.xhtml#s3'`).

* **Type:**
  For an EPUB section

#### *property* key *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

`'0042-the-title'`.

* **Type:**
  A stable, sortable identifier

#### *property* slug *: [str](https://docs.python.org/3/builtins/stdtypes.html#str)*

A filename-safe form of the title.

### dn.sections.ebook_sections(ebook, `*`, max_level=3, to_markdown=None)

Cut an EPUB at its own table of contents.

Each entry’s section starts at its target (a document, or an element inside
it by `id`) and ends where the next section starts, in reading (spine)
order, so a chapter holding several entries is cut inside. The hierarchy is
the publisher’s, whatever headings the text has. Text before the first entry
becomes a `'(front matter)'` section.

* **Parameters:**
  * **ebook** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – EPUB bytes, a path, or a binary stream.
  * **max_level** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Deepest table-of-contents level that starts a section.
  * **to_markdown** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – `html -> markdown` for each spine document; defaults to
    markdownify with dn’s settings (as `dn.ebook_to_markdown`’s
    `ebooklib` backend).
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)
* **Returns:**
  A list of [`Section`](_autosummary/dn.sections.html.md#dn.sections.Section) (`href` set). Entry number *k* of the table
  of contents has `seq` *k* (from 1); `seq` 0 is the front matter. An
  entry whose target is not in the book gets an empty section, so keys
  never shift.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If the book has no table of contents; the message says what
      to use instead.

```pycon
>>> sections = ebook_sections('book.epub')
>>> sections[3].key, sections[3].path, sections[3].href
('0003-setup', ('Guide', 'Setup'), 'ch01.xhtml#setup')
```

### dn.sections.markdown_sections(markdown, `*`, max_level=3, first_seq=0, parents=())

Cut markdown at its headings of level `max_level` or shallower.

ATX headings (`# Title`) and setext headings (a paragraph underlined with
`===` for level 1 or `---` for level 2) count; a setext heading’s title
is its whole paragraph, on one line. Deeper headings stay inside their parent
section, and headings inside fenced code are ignored. Text before the first heading becomes a
`'(preamble)'` section unless it is blank or only HTML comments.

* **Parameters:**
  * **markdown** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The markdown text.
  * **max_level** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Deepest heading level that starts a section.
  * **first_seq** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – `seq` of the first section, to number several documents
    (the chapters of a book) as one sequence.
  * **parents** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Titles to prepend to every section’s `path`.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)
* **Returns:**
  A list of [`Section`](_autosummary/dn.sections.html.md#dn.sections.Section), in reading order. Line numbers count
  `\n`-separated lines.

```pycon
>>> [s.title for s in markdown_sections('hello\n# A\n#### deep\n# B')]
['(preamble)', 'A', 'B']
>>> [(s.level, s.title) for s in markdown_sections('Title\n=====\ntext\n\nPart\n----')]
[(1, 'Title'), (2, 'Part')]
```

### dn.sections.pdf_outline(pdf, `*`, max_level=None)

Read a PDF’s outline (its bookmarks) as a flat list of [`OutlineEntry`](_autosummary/dn.sections.html.md#dn.sections.OutlineEntry).

A bookmark that only groups others (no destination of its own) takes the
page of its first descendant. A bookmark whose destination cannot be
resolved, and that has no descendant to borrow from, is left out, with a
warning that says how many were. A PDF without bookmarks gives an empty list.

* **Parameters:**
  * **pdf** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – PDF bytes, a path, a binary stream, or an open `pypdf.PdfReader`.
  * **max_level** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`int`](https://docs.python.org/3/builtins/functions.html#int)]) – Keep only entries this deep (1 = chapters only).
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)

```pycon
>>> pdf_outline('book.pdf', max_level=1)
[OutlineEntry(level=1, title='Preface', page=13, label='xi', path=('Preface',)), ...]
```

### dn.sections.pdf_sections(pdf, `*`, max_level=3, outline=None, page_text=None, page_marker='\\n\\n<!-- page {label} -->\\n\\n', page_label=None, strict=False, header_chars=80, header_span=2)

Cut a PDF’s text at its outline entries.

A section starts where its title is found on its outline page and ends
where the next section starts. When the title cannot be located (it is an
image, or the extractor garbled it), the section starts at the line its
bookmark points at, when the bookmark gives a `top` coordinate and the
default extractor is used; else at the top of its page, or right after the
previous section’s title when they share a page. Text before the first
entry becomes a `'(front matter)'` section.

* **Parameters:**
  * **pdf** ([`Union`](https://docs.python.org/3/library/typing.html#typing.Union)[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes), [`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – PDF bytes, a path, a binary stream, or an open `pypdf.PdfReader`.
  * **max_level** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Deepest outline level that starts a section.
  * **outline** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)]) – The entries to cut at, as [`OutlineEntry`](_autosummary/dn.sections.html.md#dn.sections.OutlineEntry) records, in
    place of the PDF’s own bookmarks: for a PDF that has none (one
    entry per chapter you know the page of, or one per page).
  * **page_text** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)]) – `page -> str`, to swap the text extractor (an OCR result,
    another library). Defaults to pypdf’s `page.extract_text()`.
  * **page_marker** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Inserted where a new page starts *inside* a section, so a
    reader can cite the page. A format string with `{label}` (the
    printed page number) and `{page}` (the 1-based physical page).
    `None` for no markers.
  * **page_label** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`int`](https://docs.python.org/3/builtins/functions.html#int)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – `page -> str`, the printed number of a 1-based physical
    page, for `label_start`, `label_end` and the markers (a scanned
    book: `lambda page: str(page - 2)`). When omitted, the `label`
    of a caller-built `outline` entry is used for its page only: the
    other pages (markers, `label_end`) keep the PDF’s own page labels,
    or their physical numbers, so pass `page_label` when the printed
    numbers are offset from those.
  * **strict** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Raise if an entry’s page is not in the PDF, or the entries’
    pages go backwards, instead of clamping and sorting them (for a hand-made outline, that is likely a typo).
  * **header_chars** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – Text above a section’s title on its page stays with that
    section when it is at most this long (a running header, a “CHAPTER
    2” label, an epigraph), unless a line of it ends a sentence and is
    not a running header (it does not also head a page within
    `header_span` pages, digits aside): that is the previous section’s
    last line spilling onto the page, and it ends that section.
  * **header_span** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – How many pages either side are searched for a running
    header.
* **Return type:**
  [`list`](https://docs.python.org/3/builtins/stdtypes.html#list)
* **Returns:**
  A list of [`Section`](_autosummary/dn.sections.html.md#dn.sections.Section), in reading order. Entry number *k* (from 1),
  counted in page order among the entries within `max_level`, has `seq`
  *k* (`strict=True` refuses an outline where that is not the order
  given); `seq` 0 is the front matter.
* **Raises:**
  [**ValueError**](https://docs.python.org/3/builtins/exceptions.html#ValueError) – If there is no outline to cut at; the message says what to
      pass instead. With `strict`, also if an entry’s page is outside the
      PDF or before the previous entry’s.

```pycon
>>> sections = pdf_sections('book.pdf')
>>> sections[40].key, sections[40].page_start, sections[40].label_start
('0040-the-repository-pattern', 61, '33')
```

### dn.sections.slugify(title, `*`, max_length=60)

Reduce `title` to lowercase ASCII letters, digits and hyphens.

Accents are folded; a title with nothing left gives `'section'`.

```pycon
>>> slugify('Chapter 2: Pythonic Code!')
'chapter-2-pythonic-code'
>>> slugify('Café déjà vu'), slugify('***')
('cafe-deja-vu', 'section')
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/dn.src.html.md

# dn.src

Converting things to markdown

This module provides tools to convert various file formats (PDF, Word, Excel, PowerPoint, HTML)
to markdown format. It includes:

- Default converters for common file formats
- Functions to convert bytes to markdown
- Store-based converters for processing multiple files

### Module Attributes

| [`HTML_ALIASES`](_autosummary/dn.src.html.md#dn.src.HTML_ALIASES)       | Other names of the html format; a table of converters needs only `"html"`.   |
|---------------------------------------------------------------------|------------------------------------------------------------------------------|
| [`PLAIN_TEXT_FORMATS`](_autosummary/dn.src.html.md#dn.src.PLAIN_TEXT_FORMATS) | it is decoded and otherwise left alone.                                      |

### Functions

| [`add_dflt_converter`](_autosummary/dn.src.html.md#dn.src.add_dflt_converter)(input_format, converter)     | Add (or change) a default converter for a given input format.                                                                 |
|--------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------|
| [`bytes_store_to_markdown_store`](_autosummary/dn.src.html.md#dn.src.bytes_store_to_markdown_store)(src_files[, ...]) | Converts files to markdown using the enhanced bytes_to_markdown function.                                                     |
| [`bytes_to_markdown`](_autosummary/dn.src.html.md#dn.src.bytes_to_markdown)(b[, input_format, key, ...])  | Convert bytes to markdown text using a flexible detection strategy.                                                           |
| [`default_fallback`](_autosummary/dn.src.html.md#dn.src.default_fallback)(b, input_format)               | Fallback converter that attempts basic text extraction.                                                                       |
| [`extensions_not_supported_by_converters`](_autosummary/dn.src.html.md#dn.src.extensions_not_supported_by_converters)(paths)   | Returns a set of file extensions that are not supported by the given converters.                                              |
| [`extract_with_record`](_autosummary/dn.src.html.md#dn.src.extract_with_record)(b[, input_format])          | Convert like [`bytes_to_markdown()`](_autosummary/dn.src.html.md#dn.src.bytes_to_markdown), and say what happened; never raises.       |
| [`get_extension`](_autosummary/dn.src.html.md#dn.src.get_extension)(path)                             | Get the extension of a file path.                                                                                             |
| [`notebook_to_markdown`](_autosummary/dn.src.html.md#dn.src.notebook_to_markdown)([src_notebook, ...])       | Converts a Jupyter notebook to Markdown, applying a output text processors.                                                   |
| [`plain_text_to_markdown`](_autosummary/dn.src.html.md#dn.src.plain_text_to_markdown)(text_bytes)              | Decode plain text, keeping its blank lines, indentation and angle brackets.                                                   |
| [`strip_notebook_outputs`](_autosummary/dn.src.html.md#dn.src.strip_notebook_outputs)(src[, dst, attachments]) | Write a copy of the notebook `src` without outputs and execution counts.                                                      |
| `truncate_text`(text, \*[, max_chars])                                                           |                                                                                                                               |
| [`try_to_convert_to_markdown`](_autosummary/dn.src.html.md#dn.src.try_to_convert_to_markdown)(data[, key, ...])    | Attempts to identify the content type of the given bytes and convert it to markdown using appropriate converters from dn.src. |

### Classes

| [`ExtractionRecord`](_autosummary/dn.src.html.md#dn.src.ExtractionRecord)([key, input_format, ...])   | What converting one file did, so "no text" can be told from "it failed".   |
|-----------------------------------------------------------------------------------------------|----------------------------------------------------------------------------|

### *class* dn.src.ExtractionRecord(key=None, input_format=None, converter=None, bytes_in=0, chars_out=0, empty=False, error=None, failed_attempts=())

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

What converting one file did, so “no text” can be told from “it failed”.

`converter` is the name of the converter that ran, or `'fallback'` when none
handled the format (the fallback only decodes bytes as text: for a format dn does
not support, such as Keynote, what comes out is not the document’s text).
`empty` is true when the conversion succeeded and produced no text (a scan that
needs OCR, an empty sheet). `error` is the exception’s text when the conversion
failed and produced nothing. `failed_attempts` lists converters that raised
before the one that produced the text (or the fallback did): a non-empty tuple
with `error` None means the text is from a later attempt, not from a failure.

#### *property* supported *: [bool](https://docs.python.org/3/builtins/functions.html#bool)*

False when no converter handled the format (the fallback ran or nothing did).

### dn.src.HTML_ALIASES *= ('htm', 'xhtml', 'shtml')*

Other names of the html format; a table of converters needs only `"html"`.

### dn.src.PLAIN_TEXT_FORMATS *= ('md', 'markdown', 'txt', 'text')*

it is decoded and otherwise left alone.

* **Type:**
  Formats whose text is already the markdown

### dn.src.add_dflt_converter(input_format, converter)

Add (or change) a default converter for a given input format.

* **Return type:**
  [`None`](https://docs.python.org/3/builtins/constants.html#None)

### dn.src.bytes_store_to_markdown_store(src_files, target_store=None, \*, converters={'azw': functools.partial(<function ebook_to_markdown>, input_format='azw'), 'azw3': functools.partial(<function ebook_to_markdown>, input_format='azw3'), 'azw4': functools.partial(<function ebook_to_markdown>, input_format='azw4'), 'chm': functools.partial(<function ebook_to_markdown>, input_format='chm'), 'docx': functools.partial(<function ebook_to_markdown>, input_format='docx'), 'epub': functools.partial(<function ebook_to_markdown>, input_format='epub'), 'fb2': functools.partial(<function ebook_to_markdown>, input_format='fb2'), 'fbz': functools.partial(<function ebook_to_markdown>, input_format='fbz'), 'htmlz': functools.partial(<function ebook_to_markdown>, input_format='htmlz'), 'ipynb': <function notebook_to_markdown>, 'kepub': functools.partial(<function ebook_to_markdown>, input_format='kepub'), 'lit': functools.partial(<function ebook_to_markdown>, input_format='lit'), 'lrf': functools.partial(<function ebook_to_markdown>, input_format='lrf'), 'markdown': <function plain_text_to_markdown>, 'md': <function plain_text_to_markdown>, 'mobi': functools.partial(<function ebook_to_markdown>, input_format='mobi'), 'odt': functools.partial(<function ebook_to_markdown>, input_format='odt'), 'pmlz': functools.partial(<function ebook_to_markdown>, input_format='pmlz'), 'pobi': functools.partial(<function ebook_to_markdown>, input_format='pobi'), 'rtf': functools.partial(<function ebook_to_markdown>, input_format='rtf'), 'text': <function plain_text_to_markdown>, 'txt': <function plain_text_to_markdown>, 'txtz': functools.partial(<function ebook_to_markdown>, input_format='txtz'), 'updb': functools.partial(<function ebook_to_markdown>, input_format='updb')}, fallback=<function default_fallback>, ext_to_input_format=<function <lambda>>, try_bytes_detection=True, verbose=False, old_to_new_key=<function <lambda>>, target_store_egress=<function identity>, records=None)

Converts files to markdown using the enhanced bytes_to_markdown function.

* **Parameters:**
  * **src_files** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]) – Source files as a directory path or mapping
  * **target_store** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)]) – Target store for markdown output
  * **converters** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Dictionary of format-specific converters
  * **fallback** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – Fallback conversion method
  * **ext_to_input_format** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Function to extract format from key
  * **try_bytes_detection** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to try content detection from bytes
  * **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to print detection information
  * **old_to_new_key** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Function to transform source keys to target keys
  * **target_store_egress** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`Mapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Mapping)], [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Function to process the target store before returning
  * **records** ([`MutableMapping`](https://docs.python.org/3/library/collections.abc.html#collections.abc.MutableMapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`ExtractionRecord`](_autosummary/dn.src.html.md#dn.src.ExtractionRecord)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – A mapping filled with one [`ExtractionRecord`](_autosummary/dn.src.html.md#dn.src.ExtractionRecord) per source key
    (converter used, bytes in, characters out, `empty`, `error`). Given
    one, a file whose conversion raises no longer stops the run: it gets a
    record with the error and no target entry.
* **Return type:**
  [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  Result of applying target_store_egress to the target store

### Examples

# Convert all files in a directory using extension detection
result = bytes_store_to_markdown_store(‘path/to/files’, ‘path/to/output’)

### Convert using content-based detection

result = bytes_store_to_markdown_store(‘path/to/files’, ‘path/to/output’,
: ext_to_input_format=None)

### dn.src.bytes_to_markdown(b, input_format=None, \*, key=None, converters={'azw': functools.partial(<function ebook_to_markdown>, input_format='azw'), 'azw3': functools.partial(<function ebook_to_markdown>, input_format='azw3'), 'azw4': functools.partial(<function ebook_to_markdown>, input_format='azw4'), 'chm': functools.partial(<function ebook_to_markdown>, input_format='chm'), 'docx': functools.partial(<function ebook_to_markdown>, input_format='docx'), 'epub': functools.partial(<function ebook_to_markdown>, input_format='epub'), 'fb2': functools.partial(<function ebook_to_markdown>, input_format='fb2'), 'fbz': functools.partial(<function ebook_to_markdown>, input_format='fbz'), 'htmlz': functools.partial(<function ebook_to_markdown>, input_format='htmlz'), 'ipynb': <function notebook_to_markdown>, 'kepub': functools.partial(<function ebook_to_markdown>, input_format='kepub'), 'lit': functools.partial(<function ebook_to_markdown>, input_format='lit'), 'lrf': functools.partial(<function ebook_to_markdown>, input_format='lrf'), 'markdown': <function plain_text_to_markdown>, 'md': <function plain_text_to_markdown>, 'mobi': functools.partial(<function ebook_to_markdown>, input_format='mobi'), 'odt': functools.partial(<function ebook_to_markdown>, input_format='odt'), 'pmlz': functools.partial(<function ebook_to_markdown>, input_format='pmlz'), 'pobi': functools.partial(<function ebook_to_markdown>, input_format='pobi'), 'rtf': functools.partial(<function ebook_to_markdown>, input_format='rtf'), 'text': <function plain_text_to_markdown>, 'txt': <function plain_text_to_markdown>, 'txtz': functools.partial(<function ebook_to_markdown>, input_format='txtz'), 'updb': functools.partial(<function ebook_to_markdown>, input_format='updb')}, fallback=<function default_fallback>, ext_to_input_format=<function <lambda>>, try_bytes_detection=True, verbose=False, record=None)

Convert bytes to markdown text using a flexible detection strategy.

The function follows this logic to find a converter:

1. If input_format is provided, use it directly to find a converter (but a PDF, an
   HTML page or a notebook said to be plain text goes to step 3)
2. If input_format is None but key is provided, extract format using ext_to_input_format
3. If try_bytes_detection is True, attempt content-type detection from bytes
4. If no converter found through above methods, use the fallback

* **Parameters:**
  * **b** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – Input bytes to convert
  * **input_format** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Format of the input (e.g., ‘pdf’, ‘docx’)
  * **key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Filename or identifier to help with format detection
  * **converters** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – Dictionary of format-specific converters
  * **fallback** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – Fallback conversion method
  * **ext_to_input_format** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Function to extract format from key
  * **try_bytes_detection** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to try content detection from bytes
  * **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to print detection information
  * **record** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Filled with what happened: `input_format` and
    `converter` (the converter’s name, or `'fallback'` when none handled
    the format). See [`extract_with_record()`](_autosummary/dn.src.html.md#dn.src.extract_with_record).
* **Returns:**
  Markdown-formatted text
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

# Convert with explicit format
md = bytes_to_markdown(pdf_bytes, ‘pdf’)

### Convert using filename extension

md = bytes_to_markdown(file_bytes, key=’document.docx’)

### Convert using only content-based detection

md = bytes_to_markdown(file_bytes, input_format=None,
: ext_to_input_format=None)

### Convert with explicit format and disable content detection

md = bytes_to_markdown(file_bytes, ‘xlsx’, try_bytes_detection=False)

### dn.src.default_fallback(b, input_format)

Fallback converter that attempts basic text extraction.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.src.extensions_not_supported_by_converters(paths, converters={'azw': functools.partial(<function ebook_to_markdown>, input_format='azw'), 'azw3': functools.partial(<function ebook_to_markdown>, input_format='azw3'), 'azw4': functools.partial(<function ebook_to_markdown>, input_format='azw4'), 'chm': functools.partial(<function ebook_to_markdown>, input_format='chm'), 'docx': functools.partial(<function ebook_to_markdown>, input_format='docx'), 'epub': functools.partial(<function ebook_to_markdown>, input_format='epub'), 'fb2': functools.partial(<function ebook_to_markdown>, input_format='fb2'), 'fbz': functools.partial(<function ebook_to_markdown>, input_format='fbz'), 'htmlz': functools.partial(<function ebook_to_markdown>, input_format='htmlz'), 'ipynb': <function notebook_to_markdown>, 'kepub': functools.partial(<function ebook_to_markdown>, input_format='kepub'), 'lit': functools.partial(<function ebook_to_markdown>, input_format='lit'), 'lrf': functools.partial(<function ebook_to_markdown>, input_format='lrf'), 'markdown': <function plain_text_to_markdown>, 'md': <function plain_text_to_markdown>, 'mobi': functools.partial(<function ebook_to_markdown>, input_format='mobi'), 'odt': functools.partial(<function ebook_to_markdown>, input_format='odt'), 'pmlz': functools.partial(<function ebook_to_markdown>, input_format='pmlz'), 'pobi': functools.partial(<function ebook_to_markdown>, input_format='pobi'), 'rtf': functools.partial(<function ebook_to_markdown>, input_format='rtf'), 'text': <function plain_text_to_markdown>, 'txt': <function plain_text_to_markdown>, 'txtz': functools.partial(<function ebook_to_markdown>, input_format='txtz'), 'updb': functools.partial(<function ebook_to_markdown>, input_format='updb')})

Returns a set of file extensions that are not supported by the given converters.

* **Parameters:**
  * **paths** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – A list of file paths or the root directory to check for paths.
  * **converters** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)) – An iterable of extensions supported by the converters.
    By default, it’s the default converters (a dict, so keys are considered).
* **Returns:**
  A set of file extensions that are not supported by the given converters.
* **Return type:**
  [*set*](https://docs.python.org/3/builtins/stdtypes.html#set)

### dn.src.extract_with_record(b, input_format=None, \*\*kwargs)

Convert like [`bytes_to_markdown()`](_autosummary/dn.src.html.md#dn.src.bytes_to_markdown), and say what happened; never raises.

A conversion that raises gives `("", record)` with `record.error` set. Takes
the keyword arguments of [`bytes_to_markdown()`](_autosummary/dn.src.html.md#dn.src.bytes_to_markdown) (`key=...` names the file in
the record).

```pycon
>>> text, rec = extract_with_record(b"plain words", "txt", converters={})
>>> (rec.converter, rec.supported, rec.empty, rec.chars_out)
('fallback', False, False, 11)
>>> text, rec = extract_with_record(b"", "txt", converters={"txt": lambda b: b.decode()})
>>> (rec.supported, rec.empty)
(True, True)
```

* **Return type:**
  [`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`ExtractionRecord`](_autosummary/dn.src.html.md#dn.src.ExtractionRecord)]

### dn.src.get_extension(path)

Get the extension of a file path.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.src.notebook_to_markdown(src_notebook=None, \*, target_file=None, output_processors=(<function truncate_text>, ), read_encoding='utf-8', write_encoding='utf-8', include_outputs=True)

Converts a Jupyter notebook to Markdown, applying a output text processors.

* **Parameters:**
  * **src_notebook** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Path to the source notebook or URL.
  * **target_file** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Path to save the converted Markdown file. If None, returns the Markdown content.
    If it starts with `'*'`, the `'*'` is replaced with the source notebook name.
    Popular value for target_file is `'*.md'`.
  * **output_processors** ([`Sequence`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Sequence)[[`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)[[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)], [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]]) – List of functions to process cell outputs.
  * **read_encoding** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Encoding for reading the source notebook.
  * **write_encoding** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Encoding for writing the Markdown file.
  * **include_outputs** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – `False` leaves every cell’s outputs out: code and
    Markdown cells only. Notebooks that embed outputs (images, tables) reach
    tens or hundreds of MB, and the text a reader wants is in the cells.
    See also [`strip_notebook_outputs()`](_autosummary/dn.src.html.md#dn.src.strip_notebook_outputs).

### dn.src.plain_text_to_markdown(text_bytes)

Decode plain text, keeping its blank lines, indentation and angle brackets.

UTF-8, or UTF-16 or UTF-32 with a byte order mark, else Windows-1252. UTF-8 with
some invalid bytes (a file cut inside a character) is still read as UTF-8. Line ends
become `\n`, as when Python reads a text file.

```pycon
>>> plain_text_to_markdown(b"# T\r\n\r\n    x = List<int>\r\n")
'# T\n\n    x = List<int>\n'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.src.strip_notebook_outputs(src, dst=None, `*`, attachments=False)

Write a copy of the notebook `src` without outputs and execution counts.

Use it before archiving a notebook in git or sending it anywhere: embedded outputs
are what make notebooks huge. `attachments=True` also drops the images pasted
into Markdown cells. `dst` defaults to `src` with `.stripped` before the
extension; `src` itself is never changed. Returns the path written.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.src.try_to_convert_to_markdown(data, key=None, `*`, converters=None, verbose=False)

Attempts to identify the content type of the given bytes and convert it to markdown
using appropriate converters from dn.src.

* **Parameters:**
  * **data** ([`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – The byte data to convert
  * **key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional identifier/filename to help with content detection and for verbose output
  * **converters** ([`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)] | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional dictionary of content type to converter function mappings
    If None, uses the default converters from contexts module
  * **verbose** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to print information about the conversion process
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)
* **Returns:**
  Markdown string if conversion successful, None otherwise


# _autosummary/dn.to.html.md

# dn.to

Converting markdown to other formats

### Module Attributes

| [`to_mrkdwn`](_autosummary/dn.to.html.md#dn.to.to_mrkdwn)(markdown)   | Short alias, the name this converter had in `correspond`.   |
|------------------------------------------------------------------------|-------------------------------------------------------------|

### Functions

| [`markdown_to_mrkdwn`](_autosummary/dn.to.html.md#dn.to.markdown_to_mrkdwn)(markdown)                 | Common Markdown as Slack `mrkdwn`: bold, italic, strike, links, headings, lists, code, quotes, tables as code.   |
|-----------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------|
| [`markdown_to_notebook`](_autosummary/dn.to.html.md#dn.to.markdown_to_notebook)(markdown, \*[, egress]) | Convert markdown content to Jupyter notebook format.                                                             |
| [`to_mrkdwn`](_autosummary/dn.to.html.md#dn.to.to_mrkdwn)(markdown)                          | Short alias, the name this converter had in `correspond`.                                                        |

### dn.to.markdown_to_mrkdwn(markdown)

Common Markdown as Slack `mrkdwn`: bold, italic, strike, links, headings, lists, code, quotes, tables as code.

Only `http`, `https` and `mailto` targets become links: a Markdown link to
`!channel` or `@U123` stays text, so no draft can notify a channel or a person.

```pycon
>>> markdown_to_mrkdwn("# Release\n- **new**: _faster_ export\n- ~~old~~ gone")
'*Release*\n• *new*: _faster_ export\n• ~old~ gone'
>>> markdown_to_mrkdwn("> quoted <b> & `a < b`")
'> quoted &lt;b&gt; &amp; `a &lt; b`'
>>> markdown_to_mrkdwn("[ping](!channel)")
'ping (!channel)'
```

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### dn.to.markdown_to_notebook(markdown, `*`, egress=None)

Convert markdown content to Jupyter notebook format.

* **Parameters:**
  * **markdown** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Path`](https://docs.python.org/3/library/pathlib.html#pathlib.Path) | [`bytes`](https://docs.python.org/3/builtins/stdtypes.html#bytes)) – Markdown content as string, file path, or bytes
  * **egress** ([`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) | [`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`None`](https://docs.python.org/3/builtins/constants.html#None)) – Optional output handler - callable or filepath string
* **Return type:**
  [`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)] | [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)
* **Returns:**
  Notebook dict or result of egress function

Each fenced code block becomes a code cell, whatever its language and info string.
A fence that is never closed stays in the markdown around it.

```pycon
>>> # Basic usage with string content
>>> content = "# Test\n\n```python\nprint('hello')\n```"
>>> nb = markdown_to_notebook(content)
>>> len(nb['cells'])
2
```

### dn.to.to_mrkdwn(markdown)

Short alias, the name this converter had in `correspond`.

* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)


# _autosummary/dn.util.html.md

# dn.util

General utilities for dn

This module provides core utility functions used throughout the dn package, including:

- File path handling (fullpath)
- URL detection and content retrieval (is_url, url_to_contents)
- File saving utilities (save_to_file_and_return_file)
- Basic helper functions (identity)

### Functions

| [`fullpath`](_autosummary/dn.util.html.md#dn.util.fullpath)(path)                                    | Returns the full path of the given path.                                                              |
|----------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|
| [`identity`](_autosummary/dn.util.html.md#dn.util.identity)(x)                                       | Returns the input unchanged.                                                                          |
| [`is_url`](_autosummary/dn.util.html.md#dn.util.is_url)(path)                                      | Check if the given path is a URL.                                                                     |
| [`save_to_file_and_return_file`](_autosummary/dn.util.html.md#dn.util.save_to_file_and_return_file)([obj, encoder, key]) | Save `encoder(obj)` to a file using a random name in `rootdir` (or a temp directory if not provided). |
| [`url_to_contents`](_autosummary/dn.util.html.md#dn.util.url_to_contents)(url)                              | Fetch the content of a URL.                                                                           |

### dn.util.fullpath(path)

Returns the full path of the given path.

* **Parameters:**
  **path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – The path to convert to a full path.
* **Returns:**
  The full path.
* **Return type:**
  [`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

### Example

```pycon
>>> fullpath('~/Downloads')
'/home/user/Downloads'
```

```pycon
>>> fullpath('.')
'/home/user/python_projects/aix/aix'
```

### dn.util.identity(x)

Returns the input unchanged.

* **Parameters:**
  **x** – Any input
* **Returns:**
  The input unchanged

### dn.util.is_url(path)

Check if the given path is a URL.

* **Parameters:**
  **path** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – Path to check
* **Returns:**
  True if the path is a URL, False otherwise
* **Return type:**
  [`bool`](https://docs.python.org/3/builtins/functions.html#bool)

### dn.util.save_to_file_and_return_file(obj=None, \*, encoder=<function identity>, key=None)

Save `encoder(obj)` to a file using a random name in `rootdir` (or a temp directory if not provided).
Returns the full path to the saved file.
If `obj` is None, returns a partial function with preconfigured `encoder` and
`rootdir`.

* **Parameters:**
  * **obj** – The object to save. If None, return a partial function.
  * **encoder** – A function to encode the object into text or bytes. Defaults to identity.
  * **key** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str) | [`Callable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable)) – The key (by default, filepath) to write to.
    If None, a temporary file is created.
    If a string starting with ‘\*’, the ‘\*’ is replaced with a unique temporary filename.
    If a string that has a ‘\*’ somewhere in the middle, what’s on the left of if is used as a directory
    and the ‘\*’ is replaced with a unique temporary filename. For example
    ‘/tmp/\*_file.ext’ would be replaced with ‘/tmp/oiu8fj9873_file.ext’.
    If a callable, it will be called with obj as input to get the key. One use case
    is to use a function that generates a key based on the object.
* **Returns:**
  Full path to the saved file, or a partial function if `obj` is None.
* **Return type:**
  [*str*](https://docs.python.org/3/builtins/stdtypes.html#str)

### Examples

```pycon
>>> from pathlib import Path
>>> filepath = save_to_file_and_return_file("hello world")
>>> import os
>>> Path(filepath).read_text()
'hello world'
```

The default encoder is identity, so you can save binary data as well:

```pycon
>>> filepath = save_to_file_and_return_file(b"binary data", encoder=lambda x: x)
>>> Path(filepath).read_bytes()
b'binary data'
```

### dn.util.url_to_contents(url)

Fetch the content of a URL.

* **Parameters:**
  **url** ([`str`](https://docs.python.org/3/builtins/stdtypes.html#str)) – URL to fetch
* **Returns:**
  Content of the URL
* **Return type:**
  [*bytes*](https://docs.python.org/3/builtins/stdtypes.html#bytes)
* **Raises:**
  **HTTPError** – If the request fails


# ai-agents.html.md

# For AI agents

`dn` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `dn-repair`

Clean up and repair markdown text. Use when the user has messy markdown with broken links, ChatGPT citation artifacts, empty links, multi-line links, or double newlines. Triggers on “clean markdown”, “fix markdown”, “repair markdown”, “remove chatgpt links”, “fix broken links”.

```bash
gh skill install thorwhalen/dn dn-repair --agent claude-code
```

Source: [`dn/data/skills/dn-repair`](https://github.com/thorwhalen/dn/tree/HEAD/dn/data/skills/dn-repair) (bundled with the pip package).

The bundled skills are also on disk after `pip install dn`, under the package’s `data/skills/` directory; link them into an agent without network access with `skill link-skills <that directory>`.

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/dn/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/dn/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`dn.md`](https://thorwhalen.github.io/dn/dn.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/dn/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 21:11 UTC** from commit 7dc9d23 on branch main, for **dn 0.0.31** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 7dc9d2304836cfe7ecb220726c493d998a1535bb |
| Branch              | main                                     |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/dn         |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/dn                                                                 |
| Run          | 52614476565                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 7dc9d2304836cfe7ecb220726c493d998a1535bb (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #5c5d00                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.0.31, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/dn && cd dn
git checkout 7dc9d2304836cfe7ecb220726c493d998a1535bb
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


