"""The whole ingestion path, on real files of every format."""

import pytest

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import (
    ContentMismatchError,
    DuplicateDocumentError,
    EmptyDocumentError,
    SourceFileError,
)
from rag_engine.ingestion.models import DocumentFormat
from rag_engine.ingestion.service import DocumentIngestor
from tests.builders import write_docx, write_pdf, write_scanned_pdf


@pytest.fixture
def ingestor():
    return DocumentIngestor()


def test_pdf_offsets_lead_back_to_the_right_page(tmp_path, ingestor):
    path = write_pdf(
        tmp_path / "a.pdf",
        [["Alpha inter-", "national law"], [], ["Gamma"]],
        title="My  Title",
    )
    document = ingestor.ingest(path)

    assert document.text == "Alpha international law\n\nGamma"
    assert [document.text[s.char_start : s.char_end] for s in document.segments] == [
        "Alpha international law",
        "Gamma",
    ]
    assert document.page_at(0) == 1
    assert document.page_at(document.text.index("law")) == 1
    assert document.page_at(document.text.index("Gamma") - 1) == 1
    assert document.page_at(document.text.index("Gamma")) == 3
    assert document.page_at(len(document.text) - 1) == 3
    assert document.metadata.page_count == 3
    assert document.metadata.title == "My Title"
    assert document.word_count == 4


def test_page_lookup_rejects_offsets_outside_the_text(tmp_path, ingestor):
    path = tmp_path / "a.txt"
    path.write_text("abc")
    document = ingestor.ingest(path)
    assert document.page_at(2) is None
    for offset in (-1, 3):
        with pytest.raises(IndexError):
            document.page_at(offset)


def test_every_format_produces_clean_text(tmp_path, ingestor):
    (tmp_path / "a.txt").write_bytes(b"one\r\n\r\n\r\n\r\ntwo  three\x07")
    (tmp_path / "a.csv").write_text("name,note\nAda,\ufb01rst\u200b\n")
    write_docx(tmp_path / "a.docx", "one", "two  three")

    results = {name: ingestor.ingest(tmp_path / name) for name in ("a.txt", "a.csv", "a.docx")}
    assert results["a.txt"].text == "one\n\ntwo three"
    assert results["a.csv"].text == "name: Ada | note: first"
    assert results["a.docx"].text == "one\n\ntwo three"
    assert results["a.docx"].format is DocumentFormat.DOCX


def test_line_end_hyphens_typed_by_an_author_are_kept(tmp_path, ingestor):
    path = tmp_path / "a.txt"
    path.write_text("options: foo-\nbar")
    assert ingestor.ingest(path).text == "options: foo-\nbar"


def test_metadata_is_cleaned_like_text(tmp_path, ingestor):
    path = write_pdf(tmp_path / "a.pdf", [["x"]], title="bad\u200b  title", author="\u200b")
    metadata = ingestor.ingest(path).metadata
    assert metadata.title == "bad title"
    assert metadata.author is None

    table = tmp_path / "a.csv"
    table.write_text("na\u200bme,b\n1,2\n")
    assert ingestor.ingest(table).metadata.attributes["columns"] == ["name", "b"]


def test_takes_name_and_id_from_the_caller(tmp_path, ingestor):
    stored = tmp_path / "0b51"
    stored.write_text("hello")
    document = ingestor.ingest(stored, filename="../My notes.txt", document_id="doc-1")
    assert (document.filename, document.document_id) == ("My notes.txt", "doc-1")
    first, second = (ingestor.ingest(stored, filename="a.txt").document_id for _ in range(2))
    assert first != second


def test_documents_without_text_are_rejected_with_the_reason(tmp_path, ingestor):
    with pytest.raises(EmptyDocumentError, match="OCR"):
        ingestor.ingest(write_scanned_pdf(tmp_path / "scan.pdf"))
    with pytest.raises(EmptyDocumentError):
        ingestor.ingest(write_docx(tmp_path / "blank.docx", " "))
    invisible = tmp_path / "a.txt"
    invisible.write_text("\u200b \n")
    with pytest.raises(EmptyDocumentError):
        ingestor.ingest(invisible)


def test_known_content_is_refused_without_parsing_it(tmp_path):
    path = tmp_path / "copy.pdf"
    path.write_bytes(b"%PDF-1.7 this would fail to parse")
    seen = []

    def find_duplicate(sha256):
        seen.append(sha256)
        return "doc-7"

    with pytest.raises(DuplicateDocumentError) as caught:
        DocumentIngestor(find_duplicate=find_duplicate).ingest(path)
    assert caught.value.existing_document_id == "doc-7"
    assert len(seen[0]) == 64


def test_a_file_that_cannot_be_read_is_an_ingestion_error(tmp_path, ingestor, monkeypatch):
    path = tmp_path / "a.txt"
    path.write_text("x")

    def deny(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("pathlib.Path.open", deny)
    with pytest.raises(SourceFileError):
        ingestor.ingest(path)


def test_batch_records_each_failure_and_carries_on(tmp_path, ingestor):
    good = tmp_path / "good.txt"
    good.write_text("same bytes")
    renamed_copy = tmp_path / "copy.txt"
    renamed_copy.write_text("same bytes")
    fake = tmp_path / "fake.pdf"
    fake.write_text("not a pdf")
    last = write_docx(tmp_path / "last.docx", "end")

    outcomes = list(ingestor.ingest_many([good, renamed_copy, fake, tmp_path / "gone.txt", last]))

    assert [outcome.filename for outcome in outcomes] == [
        "good.txt",
        "copy.txt",
        "fake.pdf",
        "gone.txt",
        "last.docx",
    ]
    assert [outcome.document is not None for outcome in outcomes] == [
        True,
        False,
        False,
        False,
        True,
    ]
    assert isinstance(outcomes[1].error, DuplicateDocumentError)
    assert outcomes[1].error.existing_document_id == outcomes[0].document.document_id
    assert isinstance(outcomes[2].error, ContentMismatchError)
    assert isinstance(outcomes[3].error, SourceFileError)


def test_large_text_is_ingested_whole(tmp_path):
    path = tmp_path / "large.txt"
    path.write_text("".join(f"line {number}\n" for number in range(500_000)))
    document = DocumentIngestor(IngestionConfig()).ingest(path)
    assert document.text.startswith("line 0\nline 1\n")
    assert document.text.endswith("line 499999")
    assert document.word_count == 1_000_000


def test_three_hundred_page_pdf_keeps_its_page_mapping(tmp_path, ingestor):
    path = write_pdf(tmp_path / "a.pdf", [[f"marker{number}x"] for number in range(1, 301)])
    document = ingestor.ingest(path)
    for number in (1, 150, 300):
        assert document.page_at(document.text.index(f"marker{number}x")) == number
