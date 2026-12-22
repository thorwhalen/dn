# dn

Markdown parsing and generation: convert notebooks, PDF, Word, Excel, PowerPoint, HTML, ebooks and scanned pages to Markdown, and cut a long Markdown document into addressable sections.

```bash
pip install dn
```

Each format needs its own small dependency, installed on demand: see [Optional Dependencies](#optional-dependencies).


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

    Created notebook with 5 cells
    Saved notebook to: /path/to/sample_notebook.ipynb



```python
from dn import notebook_to_markdown

md_string = notebook_to_markdown(notebook)
print(md_string)
```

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
    
    


## ... and other formats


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

<!-- wads-docs: skip - needs the docling extra (torch and models) and the reader's pdf_bytes -->
```python
from dn.src import bytes_to_markdown
from dn.docling_pdf import docling_converters

md = bytes_to_markdown(pdf_bytes, "pdf", converters=docling_converters())
```

or for the whole process with `add_dflt_converter("pdf", docling_pdf_to_markdown)`.

## Ebooks (EPUB, MOBI, AZW3, ...)

`dn` converts ebooks to markdown through a registry of interchangeable backends, tried best-first:

    Backend          Needs                  Notes
    ---------------- ---------------------- ------------------------------------
    calibre_pandoc   calibre + pandoc       Best fidelity; all ebook formats
    pandoc           pandoc                 EPUB/FB2/ODT/RTF; loses CSS emphasis
    calibre_txt      calibre                All formats; noisier output
    ebooklib         pip install dn[ebook]  EPUB only; no external binary

Calibre and pandoc are system tools, not pip packages. Ask what you have, and how to get the rest:

```python
from dn import check_ebook_requirements

check_ebook_requirements()
```

Then convert a path, a URL, or bytes:

<!-- wads-docs: skip - needs the reader's own file (book.mobi / book.pdf) -->
```python
from dn import ebook_to_markdown

md = ebook_to_markdown("book.mobi")
```

Ebook formats also route through the generic entry point, detected from the filename or from the file's own leading bytes:

<!-- wads-docs: skip - fragment: the bytes come from the reader's own file -->
```python
from dn import bytes_to_markdown

md = bytes_to_markdown(epub_bytes, key="book.epub")
md = bytes_to_markdown(epub_bytes)  # format sniffed from the bytes
```

Add your own strategy — or a whole new format — with `register_ebook_backend`.

Note that only unambiguous ebook extensions are auto-detected. Several formats calibre reads are usually something else entirely (`.rb` is Ruby far more often than Rocket eBook, `.pdb` is usually a Protein Data Bank file), so those never get claimed from a filename; convert them by asking: `ebook_to_markdown(src, input_format='rb')`.

**What cannot be converted.** DRM-protected ebooks (Amazon KFX/AZW, Adobe-DRM EPUB) are encrypted: no backend can read them, and you must remove the DRM yourself — where you are legally entitled to — before converting. Image-only containers (CBZ, CBR, DJVU) hold no text layer and are deliberately excluded from `EBOOK_FORMATS`. Scanned *PDFs* are handled -- see the OCR section below.

## Sections: a long document as addressable pieces

A book or a report is easier to search, cite and read as a list of sections than as one string. `pdf_sections` cuts a PDF's text at its outline (its bookmarks); `markdown_sections` cuts markdown at its headings. Both return the same `Section` records, in reading order, and a section's own text stops where its first sub-section starts, so the sections together hold the whole text.

<!-- wads-docs: skip - needs the reader's own file (book.mobi / book.pdf) -->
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

`max_level` (default 3) sets how deep the cut goes; deeper headings stay inside their parent. Keys are stable for the same input and `max_level`: outline entry number *k*, counted in page order, is `seq` *k*, and `seq` 0 is reserved for the text before the first entry. For an ebook, compose: `markdown_sections(ebook_to_markdown('book.epub'))`. A PDF with no bookmarks raises and says what to pass: `outline=[OutlineEntry(level, title, page), ...]` for the headings you know. For a scanned book whose printed numbers differ from the PDF's page numbers, pass `page_label=lambda page: str(page - 2)` to label every page (an entry's own `label` covers only the page it starts on); `strict=True` refuses an outline whose pages go backwards. `page_text=` swaps the text extractor (an OCR result, another library).

## Scanned PDFs (OCR)

A scanned book is a PDF full of *pictures* of pages, so ordinary text extraction returns nothing. `dn` notices and runs OCR on exactly those pages:

<!-- wads-docs: skip - fragment: the bytes come from the reader's own file -->
```python
from dn import pdf_to_markdown

md = pdf_to_markdown(scanned_pdf_bytes)  # OCRs the pages that have no text
md = pdf_to_markdown(pdf_bytes, ocr=False)  # opt out (OCR costs ~1s/page)
```

`'auto'` engages only when the document has *no* text layer anywhere — the scanned-book case, where the alternative is an empty result. A text PDF never pays the OCR cost, not even one with blank or figure-only pages. For a PDF that's mostly text with a few scanned inserts, ask explicitly:

<!-- wads-docs: skip - fragment: the bytes come from the reader's own file -->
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
    


# Convert this notebook into a markdown for the README.md


<!-- wads-docs: skip - fragment: the bytes come from the reader's own file -->
```python
from dn import notebook_to_markdown

notebook_to_markdown(
    "~/Dropbox/py/proj/t/dn/misc/dn_readme.ipynb", target_file="../README.md"
)
```

    HTML output truncated. (Data removed)



```python

```
