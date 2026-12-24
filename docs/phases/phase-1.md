# Phase 1: Ingestion

Turns a PDF, DOCX, TXT or CSV file into clean text whose every character can be traced to a page.

## Steps

| Step | File | What it does |
|---|---|---|
| 1. Check | `files.py` | Reduces the name to a safe one, checks the size, compares the content with the extension |
| 2. Hash | `files.py` | SHA-256 of the bytes; known content stops here, before any parsing |
| 3. Parse | `parsers/` | One function per format, returning raw text and metadata |
| 4. Clean | `cleaning.py` | Repairs extraction artefacts |
| 5. Assemble | `service.py` | Joins the pages and records the span of each |

`errors.py` gives each failure a stable code, `config.py` holds the limits, and `models.py` the types.

```python
from pathlib import Path
from rag_engine.ingestion import DocumentIngestor

document = DocumentIngestor().ingest(Path("samples/employee_handbook.pdf"))
document.page_at(document.text.index("SEC-2024-017"))  # 3
```

## How the less obvious parts work

**Page lookup.** `segments` is sorted by `char_start`, so `page_at` is a binary search. The lookup is
O(log pages) and chunks need not carry page data around.

**Cleaning.** Uses Unicode NFC, not NFKC, which would turn `x²` into `x2`. Removes characters a reader
cannot see, including the Unicode "tag" block that can hide instructions from a human but not from
an LLM. Keeps the zero-width joiners that Persian, Indic scripts and emoji need. All steps are linear in
the input length, and cleaning twice gives the same result as cleaning once.

**Split words.** PDF stores laid-out lines, so `inter-` + `national` is rejoined. `state-of-the-` + `art`,
`GPT-` + `4` and `Anglo-` + `Saxon` are left alone. Other formats are never rejoined, because their
line-end hyphens were typed.

**CSV rows.** Each row becomes `name: Ada | role: Engineer`. A chunk from the middle of a table would
otherwise hold values without their meaning. The delimiter is the one that gives the most uniform
column count over the first 50 rows.

**DOCX.** Tracked changes are read as if accepted. Tables stay in place between paragraphs.

**Damage.** One broken PDF page produces a warning, not a failed document. Unpacked DOCX size is
checked before unpacking, to stop zip bombs.

## Error codes

`source_file_error`, `unsupported_format`, `content_mismatch`, `file_too_large`,
`corrupt_document`, `password_protected`, `empty_document`, `duplicate_document`

## Verify it yourself

After the setup in the [README](../../README.md):

```bash
pytest
```

```bash
python scripts/create_samples.py
```

```bash
python scripts/ingest.py samples
```

Expected (hashes of the PDF and DOCX, and the document ID, differ on each run):

```text
OK    employee_handbook.pdf  PDF  3 pages  135 words  sha256 343ee6278b53
FAIL  not_really_a.pdf  [content_mismatch] The content of the file is not PDF.
OK    nr7_maintenance.docx  DOCX  52 words  sha256 ae21ae24992b
OK    parts.csv  CSV  41 words  sha256 30fd53032aa1
OK    release_notes.txt  TXT  20 words  sha256 0c210c5716f2
FAIL  release_notes_copy.txt  [duplicate_document] This file was already ingested as document …
4 of 6 files ingested.
```

The two failures are intended, so the exit code is 1. Add `--show-text` to see the text with its page
breaks, or `--json` for all metadata.

## Checked beyond the test suite

- 121 PDF and 46 DOCX files from the public pypdf and python-docx repositories, many of them broken on
  purpose: every file either succeeded or failed with one of the codes above.
- For those 46 DOCX files, no text in the main document XML was missing from the output.
- Ten deliberate bugs, introduced one at a time, each made a test fail.

## Known limitations

- Scanned PDFs are rejected as `empty_document`; there is no OCR.
- PDF text follows the order stored in the file. Multi-column pages and tables can come out jumbled,
  and running headers and footers are kept.
- A compound with one hyphen that breaks at a line end is joined: `well-` + `known` becomes `wellknown`.
- DOCX headers, footers, footnotes and comments are not read, and DOCX has no page numbers.
- Text that is neither Unicode nor Windows-1252 may be misread. A warning is attached to any file that
  is not Unicode.
- The first CSV row is always taken as the header.
- Runs of spaces are collapsed, so code indentation is lost.
- Large PDFs are slow: about 55 pages per second in the test above.
- Parsing has size limits but no time limit. Phase 8 has to add one where uploads are processed.
