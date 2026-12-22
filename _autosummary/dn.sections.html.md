# dn.sections

Split a document into addressable sections.

A long document (a book, a report) is easier to search, cite and read when it is
a sequence of sections, each with a stable key, a title, its place in the
hierarchy and a locator (page range for a PDF, line range for markdown), than
when it is one big string. This module produces that sequence:

- [`pdf_outline()`](#dn.sections.pdf_outline): a PDF’s bookmarks as [`OutlineEntry`](#dn.sections.OutlineEntry) records.
- [`pdf_sections()`](#dn.sections.pdf_sections): the PDF’s text, cut at its outline entries.
- [`markdown_sections()`](#dn.sections.markdown_sections): markdown text, cut at its headings (ATX `#` and
  setext underlines).
- [`ebook_sections()`](#dn.sections.ebook_sections): an EPUB’s text, cut at its own table of contents (the
  publisher’s hierarchy, whatever headings the converter emits).

All `*_sections` functions return the same [`Section`](#dn.sections.Section) records, in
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

| [`DFLT_HEADER_CHARS`](#dn.sections.DFLT_HEADER_CHARS)   | Text above a section's title on its page is taken as a running header or a "CHAPTER 2" label, and kept with the section, when it is at most this long (about one printed line) and it is a running header (it heads a neighbouring page too) or a chapter label.   |
|----------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| [`DFLT_HEADER_SPAN`](#dn.sections.DFLT_HEADER_SPAN)    | 2 covers books whose odd and even pages carry different headers.                                                                                                                                                                                                   |

### Functions

| [`ebook_sections`](#dn.sections.ebook_sections)(ebook, \*[, max_level, ...])       | Cut an EPUB at its own table of contents.                                                                             |
|----------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------------------------------------------|
| [`markdown_sections`](#dn.sections.markdown_sections)(markdown, \*[, max_level, ...]) | Cut markdown at its headings of level `max_level` or shallower.                                                       |
| [`pdf_outline`](#dn.sections.pdf_outline)(pdf, \*[, max_level])                 | Read a PDF's outline (its bookmarks) as a flat list of [`OutlineEntry`](#dn.sections.OutlineEntry). |
| [`pdf_sections`](#dn.sections.pdf_sections)(pdf, \*[, max_level, outline, ...])  | Cut a PDF's text at its outline entries.                                                                              |
| [`slugify`](#dn.sections.slugify)(title, \*[, max_length])                  | Reduce `title` to lowercase ASCII letters, digits and hyphens.                                                        |

### Classes

| [`OutlineEntry`](#dn.sections.OutlineEntry)(level, title, page[, label, ...])    | One bookmark of a PDF outline.   |
|----------------------------------------------------------------------------------------------------|----------------------------------|
| [`Section`](#dn.sections.Section)(seq, level, title, path, text, \*[, ...]) | One section of a document.       |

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
its destination gives one: [`pdf_sections()`](#dn.sections.pdf_sections) cuts there when the title
cannot be found in the text. In an outline you build for
[`pdf_sections()`](#dn.sections.pdf_sections), `label` sets the printed number it reports.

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
  A list of [`Section`](#dn.sections.Section) (`href` set). Entry number *k* of the table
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
  A list of [`Section`](#dn.sections.Section), in reading order. Line numbers count
  `\n`-separated lines.

```pycon
>>> [s.title for s in markdown_sections('hello\n# A\n#### deep\n# B')]
['(preamble)', 'A', 'B']
>>> [(s.level, s.title) for s in markdown_sections('Title\n=====\ntext\n\nPart\n----')]
[(1, 'Title'), (2, 'Part')]
```

### dn.sections.pdf_outline(pdf, `*`, max_level=None)

Read a PDF’s outline (its bookmarks) as a flat list of [`OutlineEntry`](#dn.sections.OutlineEntry).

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
  * **outline** ([`Optional`](https://docs.python.org/3/library/typing.html#typing.Optional)[[`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)]) – The entries to cut at, as [`OutlineEntry`](#dn.sections.OutlineEntry) records, in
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
  A list of [`Section`](#dn.sections.Section), in reading order. Entry number *k* (from 1),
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
