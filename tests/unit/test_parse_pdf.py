import pytest
from pypdf import PdfReader, PdfWriter
from pypdf.generic import NameObject, StreamObject
from reportlab.lib.pdfencrypt import StandardEncryption

from rag_engine.ingestion.config import IngestionConfig
from rag_engine.ingestion.errors import (
    CorruptDocumentError,
    FileTooLargeError,
    PasswordProtectedError,
)
from rag_engine.ingestion.parsers.pdf_parser import parse_pdf
from tests.builders import write_pdf, write_scanned_pdf

CONFIG = IngestionConfig()


def test_numbers_pages_from_one_and_skips_blank_ones(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [["First page"], [], ["Third page", "second line"]])
    raw = parse_pdf(path, CONFIG)
    assert [(s.page_number, s.text.strip()) for s in raw.segments] == [
        (1, "First page"),
        (3, "Third page\nsecond line"),
    ]
    assert raw.metadata.page_count == 3
    assert raw.has_laid_out_lines
    assert raw.warnings == ["No text could be extracted from page 2."]


def test_reads_document_information(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [["x"]], title="Annual Report", author="Ada")
    metadata = parse_pdf(path, CONFIG).metadata
    assert (metadata.title, metadata.author) == ("Annual Report", "Ada")
    assert metadata.created_at is not None
    assert metadata.created_at.tzinfo is not None


def test_malformed_dates_do_not_fail_the_document(tmp_path):
    writer = PdfWriter(clone_from=write_pdf(tmp_path / "src.pdf", [["x"]]))
    writer.add_metadata({"/CreationDate": "yesterday"})
    writer.write(tmp_path / "a.pdf")
    raw = parse_pdf(tmp_path / "a.pdf", CONFIG)
    assert raw.metadata.created_at is None
    assert len(raw.segments) == 1


def test_scanned_page_yields_no_text(tmp_path):
    raw = parse_pdf(write_scanned_pdf(tmp_path / "a.pdf"), CONFIG)
    assert raw.segments == []
    assert raw.metadata.page_count == 1


def test_opens_files_that_only_restrict_permissions(tmp_path):
    encrypt = StandardEncryption("", ownerPassword="owner", canPrint=0, strength=128)
    path = write_pdf(tmp_path / "a.pdf", [["readable"]], encrypt=encrypt)
    assert parse_pdf(path, CONFIG).segments[0].text.strip() == "readable"


@pytest.mark.parametrize("algorithm", ["RC4-128", "AES-256"])
def test_reports_password_protection(tmp_path, algorithm):
    writer = PdfWriter(clone_from=write_pdf(tmp_path / "src.pdf", [["secret"]]))
    writer.encrypt("pw", algorithm=algorithm)
    writer.write(tmp_path / "a.pdf")
    with pytest.raises(PasswordProtectedError):
        parse_pdf(tmp_path / "a.pdf", CONFIG)


@pytest.mark.parametrize("content", [b"%PDF-1.7\n", b"%PDF-1.7\n" + b"garbage " * 500])
def test_broken_files_are_corrupt(tmp_path, content):
    path = tmp_path / "a.pdf"
    path.write_bytes(content)
    with pytest.raises(CorruptDocumentError):
        parse_pdf(path, CONFIG)


def damage_page(source, target, page_index):
    """Give one page a content stream whose filter does not exist."""
    writer = PdfWriter(clone_from=PdfReader(source))
    stream = StreamObject()
    stream.set_data(b"not really compressed")
    stream[NameObject("/Filter")] = NameObject("/NoSuchFilter")
    writer.pages[page_index][NameObject("/Contents")] = writer._add_object(stream)
    writer.write(target)
    return target


def test_one_unreadable_page_does_not_lose_the_others(tmp_path):
    source = write_pdf(tmp_path / "src.pdf", [["one"], ["two"], ["three"]])
    raw = parse_pdf(damage_page(source, tmp_path / "a.pdf", 1), CONFIG)
    assert [s.page_number for s in raw.segments] == [1, 3]
    assert raw.warnings == ["Page 2 is damaged and was skipped."]


def test_a_file_whose_every_page_is_unreadable_is_corrupt(tmp_path):
    source = write_pdf(tmp_path / "src.pdf", [["one"]])
    with pytest.raises(CorruptDocumentError):
        parse_pdf(damage_page(source, tmp_path / "a.pdf", 0), CONFIG)


def test_enforces_page_and_character_limits(tmp_path):
    path = write_pdf(tmp_path / "a.pdf", [["page one text"], ["page two text"]])
    with pytest.raises(FileTooLargeError, match="pages"):
        parse_pdf(path, IngestionConfig(max_pages=1))
    with pytest.raises(FileTooLargeError, match="characters"):
        parse_pdf(path, IngestionConfig(max_characters=20))
